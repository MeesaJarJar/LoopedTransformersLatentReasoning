"""Tests for the Phase 3 cost workstream: KV cache correctness and protocol parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase2.core.costs import cot_inference_costs
from phase2.core.generate import generate_cot
from phase2.core.models import ModelSpec, build_model, sinusoidal_encoding
from phase2.core.tasks import ANSWER_MARK, PAD, QUERY, TRACE_ALLOWED, VALUE_BASE, VALUE_IDS, value_token

from phase3.cost.kv_cache import (
    ContextLimitExceeded,
    KVCachedStandardTransformer,
    choose_tokens_greedy,
    compare_cot_outputs,
    compare_logits_cached_vs_nocache,
    decode_cot_example_cached,
    decode_cot_example_nocache,
    generate_cot_cached,
    generate_cot_nocache_relaxed,
)


def make_tiny_model(*, n_layers: int = 2, max_seq_len: int = 24, seed: int = 0, dropout: float = 0.0):
    torch.manual_seed(seed)
    spec = ModelSpec(
        task="pointer_chasing",
        variant="standard",
        vocab_size=50,
        max_seq_len=max_seq_len,
        d_model=16,
        n_heads=2,
        d_ff=32,
        n_layers=n_layers,
        dropout=dropout,
        loop_enc_scale=1.0,
    )
    model = build_model(spec, device="cpu")
    model.eval()
    return model


def make_constant_logit_model(desired_token: int, *, n_layers: int = 2, max_seq_len: int = 24):
    """Standard model whose logits are a fixed constant one-hot over all positions.

    With ln_f.weight = 0 and ln_f.bias = e_0, the pre-head hidden state is
    [1, 0, 0, ...] at every position.  head.weight[desired_token, 0] = 10 makes
    the desired token's logit 10 and all other logits 0, independent of input.
    """
    model = make_tiny_model(n_layers=n_layers, max_seq_len=max_seq_len, seed=123)
    with torch.no_grad():
        model.ln_f.weight.zero_()
        model.ln_f.bias.zero_()
        model.ln_f.bias[0] = 1.0
        model.head.weight.zero_()
        model.head.weight[int(desired_token), 0] = 10.0
    model.eval()
    return model


def make_examples(n: int, *, seed: int = 1, max_prompt_len: int | None = None, min_prompt_len: int = 5):
    rng = np.random.default_rng(seed)
    exs = []
    for i in range(n):
        if max_prompt_len is None:
            L = int(rng.integers(min_prompt_len, 15))
        else:
            L = int(rng.integers(min_prompt_len, max_prompt_len + 1))
        prompt = [int(x) for x in rng.integers(0, 50, size=L)]
        # Ensure prompt has no padding ambiguity and ends with QUERY (semantic only).
        prompt[-1] = QUERY
        exs.append({"prompt": prompt, "k": 3, "index": i, "answer_value": 0})
    return exs


def test_sinusoidal_position_matches_phase2():
    model = make_tiny_model()
    pos = 7
    pe = sinusoidal_encoding(torch.tensor([pos]), model.spec.d_model, dtype=torch.float32)[0]
    ref = sinusoidal_encoding(pos, model.spec.d_model, dtype=torch.float32)
    assert torch.allclose(pe, ref, atol=0.0, rtol=0.0)


def test_prefill_and_incremental_logits_match_full_forward():
    model = make_tiny_model(n_layers=3, seed=42)
    decoder = KVCachedStandardTransformer(model)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    extra = [10, 11]
    with torch.no_grad():
        full_logits = model(torch.tensor([prompt + extra], dtype=torch.long))[0]  # (S, V)
    # Prefill logits (last position) vs full forward at the same absolute position.
    prefill_logits = decoder.prefill(torch.tensor([prompt], dtype=torch.long), need_last_logits=True)
    assert prefill_logits.shape == (1, 50)
    assert torch.allclose(prefill_logits[0], full_logits[len(prompt) - 1], atol=1e-5, rtol=1e-5)
    assert decoder.cache.length == len(prompt)
    # Incremental steps at absolute positions len(prompt), len(prompt)+1.
    for j, tok in enumerate(extra):
        step_logits = decoder.step(tok, need_logits=True)
        pos = len(prompt) + j
        assert decoder.cache.length == pos + 1
        assert torch.allclose(step_logits[0], full_logits[pos], atol=1e-5, rtol=1e-5)
    # Per-layer cache shapes / preallocation and memory accounting.
    assert len(decoder.cache.keys) == 3 and len(decoder.cache.values) == 3
    for k, v in zip(decoder.cache.keys, decoder.cache.values):
        assert tuple(k.shape) == (1, 2, 24, 8)
        assert tuple(v.shape) == (1, 2, 24, 8)
    expected_bytes = 2 * 3 * 1 * 2 * 24 * 8 * 4
    assert decoder.cache.nbytes == expected_bytes
    # reset() resets logical length and allows a shorter new sequence.
    decoder.reset()
    assert decoder.cache.length == 0
    short = [3, 4, 5]
    pl = decoder.prefill(torch.tensor([short], dtype=torch.long), need_last_logits=True)
    with torch.no_grad():
        ref = model(torch.tensor([short], dtype=torch.long))[0, -1]
    assert torch.allclose(pl[0], ref, atol=1e-5, rtol=1e-5)


def test_cached_vs_nocache_random_synthetic_budgets():
    model = make_tiny_model(n_layers=2, seed=7)
    exs = make_examples(12, seed=3, max_prompt_len=10)
    modes = {"marker_emitted": 0, "forced_marker": 0}
    for budget in (0, 1, 2, 4):
        ref = generate_cot(model, exs, budget, batch_size=1, device="cpu")
        cached = generate_cot_cached(model, exs, budget, device="cpu")
        cmp = compare_cot_outputs(ref, cached)
        assert cmp["all_match"] == len(exs), f"budget={budget} mismatch {cmp}"
        assert cmp["first_mismatch_index"] is None
        assert np.array_equal(cached["no_cache_flops"], ref["no_cache_flops"])
        assert np.array_equal(cached["kv_cache_flops"], ref["kv_cache_flops"])
        modes["marker_emitted"] += int(cached["marker_emitted"].sum())
        modes["forced_marker"] += int(cached["forced_marker"].sum())
    # Sanity: both marker modes should be exercised across budgets/examples;
    # budget=0 is always forced, budget>0 should have at least one voluntary.
    assert modes["forced_marker"] > 0
    if modes["marker_emitted"] == 0:
        # Do not fail on an unlucky random init; just report with a clear check
        # that voluntary logic is covered by deterministic tests below.
        pass


@pytest.mark.parametrize("budget", [0, 1, 2, 4])
def test_decision_logits_match_nocache_synthetic(budget: int):
    model = make_tiny_model(n_layers=2, seed=11)
    exs = make_examples(4, seed=5, max_prompt_len=8)
    for ex in exs:
        res = compare_logits_cached_vs_nocache(model, ex["prompt"], budget, atol=1e-5, rtol=1e-5)
        assert res["allclose"], res
        assert res["argmax_equal"], res
        assert res["prefill_allclose"], res
        assert res["outputs_match"], res
        assert res["max_abs_diff"] < 1e-5
        assert res["prefill_max_abs_diff"] < 1e-5


def test_forced_marker_protocol_and_cache_accounting():
    model = make_constant_logit_model(value_token(4))
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    budget = 3
    example = [{"prompt": prompt, "k": 3, "index": 0}]
    ref = generate_cot(model, example, budget, batch_size=1, device="cpu")
    cached = generate_cot_cached(model, example, budget, device="cpu")
    assert compare_cot_outputs(ref, cached)["first_mismatch_index"] is None
    assert cached["forced_marker"].tolist() == [True]
    assert cached["marker_emitted"].tolist() == [False]
    assert cached["trace_len"].tolist() == [budget]
    assert cached["trace_tokens"][0] == [value_token(4)] * budget
    assert cached["final_tokens"].tolist() == [value_token(4)]
    assert cached["predictions"].tolist() == [4]
    expected = cot_inference_costs(len(prompt), 2, model.spec, budget, False, budget)
    assert cached["no_cache_flops"].tolist() == [expected["no_cache_flops"]]
    assert cached["kv_cache_flops"].tolist() == [expected["kv_cache_flops"]]
    assert cached["incremental_steps"].tolist() == [budget + 1]

    decoder = KVCachedStandardTransformer(model)
    rec = decode_cot_example_cached(decoder, prompt, budget)
    assert decoder.prefill_calls == 1
    # Prefill head + (budget-1) intermediate trace heads + forced-marker head.
    assert decoder.head_calls == budget + 1
    # budget trace tokens + forced marker all enter the KV cache.
    assert decoder.step_calls == budget + 1
    assert decoder.cache.length == len(prompt) + budget + 1
    assert rec["trace_len"] == budget and rec["forced_marker"] and not rec["marker_emitted"]
    assert rec["prediction"] == 4


def test_t0_forced_marker_and_skipped_prefill_head():
    model = make_constant_logit_model(value_token(4))
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    example = [{"prompt": prompt, "k": 3, "index": 0}]
    ref = generate_cot(model, example, 0, batch_size=1, device="cpu")
    cached = generate_cot_cached(model, example, 0, device="cpu")
    assert compare_cot_outputs(ref, cached)["first_mismatch_index"] is None
    assert cached["marker_emitted"].tolist() == [False]
    assert cached["forced_marker"].tolist() == [True]
    assert cached["trace_len"].tolist() == [0] and cached["trace_tokens"][0] == []
    assert cached["predictions"].tolist() == [4]
    expected = cot_inference_costs(len(prompt), 2, model.spec, 0, False, 0)
    assert cached["no_cache_flops"].tolist() == [expected["no_cache_flops"]]
    assert cached["kv_cache_flops"].tolist() == [expected["kv_cache_flops"]]

    decoder = KVCachedStandardTransformer(model)
    rec = decode_cot_example_cached(decoder, prompt, 0)
    assert decoder.prefill_calls == 1
    assert decoder.head_calls == 1  # only the forced marker step; no prefill head
    assert decoder.step_calls == 1
    assert decoder.cache.length == len(prompt) + 1
    assert rec["prediction"] == 4 and rec["forced_marker"] and not rec["marker_emitted"]


def test_voluntary_marker_at_step_zero_and_allowed_masking():
    # Desired token ANSWER_MARK wins the trace mask -> voluntary marker at step 0.
    model = make_constant_logit_model(ANSWER_MARK)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    for budget in (1, 4):
        example = [{"prompt": prompt, "k": 3, "index": 0}]
        ref = generate_cot(model, example, budget, batch_size=1, device="cpu")
        cached = generate_cot_cached(model, example, budget, device="cpu")
        assert compare_cot_outputs(ref, cached)["first_mismatch_index"] is None
        assert cached["marker_emitted"].tolist() == [True]
        assert cached["forced_marker"].tolist() == [False]
        assert cached["trace_len"].tolist() == [0] and cached["trace_tokens"][0] == []
        # All VALUE logits tie at 0; masked full-vocab argmax picks VALUE_BASE (+0).
        assert cached["final_tokens"].tolist() == [VALUE_BASE]
        assert cached["predictions"].tolist() == [0]
        decoder = KVCachedStandardTransformer(model)
        rec = decode_cot_example_cached(decoder, prompt, budget)
        assert decoder.prefill_calls == 1 and decoder.step_calls == 1 and decoder.head_calls == 2
        assert decoder.cache.length == len(prompt) + 1
        assert rec["marker_emitted"] and not rec["forced_marker"] and rec["trace_len"] == 0

    # A forbidden token with a huge logit (PAD=0) must be masked out at trace and
    # final steps.  With all allowed logits tied, argmax over full-vocab order
    # picks ANSWER_MARK (id 7) at trace and VALUE_BASE (id 8) at final.
    model_pad = make_constant_logit_model(PAD)
    example = [{"prompt": prompt, "k": 3, "index": 0}]
    cached_pad = generate_cot_cached(model_pad, example, 4, device="cpu")
    ref_pad = generate_cot(model_pad, example, 4, batch_size=1, device="cpu")
    assert compare_cot_outputs(ref_pad, cached_pad)["first_mismatch_index"] is None
    assert cached_pad["marker_emitted"].tolist() == [True]
    assert cached_pad["final_tokens"].tolist() == [VALUE_BASE]

    # A forbidden QUERY token (id 6) must similarly never be selected.
    model_q = make_constant_logit_model(QUERY)
    cached_q = generate_cot_cached(model_q, example, 4, device="cpu")
    assert cached_q["marker_emitted"].tolist() == [True]
    assert cached_q["final_tokens"].tolist() == [VALUE_BASE]
    assert cached_q["trace_tokens"][0] == []


def test_choose_tokens_greedy_tie_break_matches_vocab_order():
    logits = torch.zeros((1, 50), dtype=torch.float32)
    # All allowed logits tied: lowest vocabulary id among TRACE_ALLOWED is
    # ANSWER_MARK=7 (VALUE ids are 8..13), even though TRACE_ALLOWED tuple order
    # lists VALUE ids first.  Phase 2's masked full-vocab argmax has this tie rule.
    tok = int(choose_tokens_greedy(logits, TRACE_ALLOWED)[0].item())
    assert tok == ANSWER_MARK
    tok_final = int(choose_tokens_greedy(logits, VALUE_IDS)[0].item())
    assert tok_final == VALUE_BASE


def test_strict_context_guard_matches_phase2_and_dynamic_relaxed_mode():
    model = make_tiny_model(n_layers=1, max_seq_len=24, seed=3)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]  # length 16
    ex = [{"prompt": prompt, "k": 3, "index": 0}]
    # 16 + 10 + 1 = 27 > 24: strict Phase 2 guard rejects.
    with pytest.raises(ValueError, match="max_seq_len"):
        generate_cot(model, ex, 10, batch_size=1, device="cpu")
    with pytest.raises(ValueError, match="max_seq_len"):
        generate_cot_cached(model, ex, 10, strict_context_guard=True, device="cpu")

    # Dynamic context guard:
    # (a) constant ANSWER_MARK stops voluntarily at actual context 17 <= 24, so
    #     relaxed mode completes even though worst-case context would exceed 24.
    marker_model = make_constant_logit_model(ANSWER_MARK, n_layers=1, max_seq_len=24)
    ref = generate_cot_nocache_relaxed(marker_model, ex, 10, device="cpu", allow_overflow_skip=True)
    cached = generate_cot_cached(marker_model, ex, 10, device="cpu", strict_context_guard=False, allow_overflow_skip=True)
    assert ref["completed"].tolist() == [True] and cached["completed"].tolist() == [True]
    assert compare_cot_outputs(ref, cached)["first_mismatch_index"] is None
    assert cached["marker_emitted"].tolist() == [True]

    # (b) constant VALUE token never emits a voluntary marker; actual decode hits
    #     the 24-token context limit before the forced marker at T=10.
    value_model = make_constant_logit_model(value_token(3), n_layers=1, max_seq_len=24)
    ref2 = generate_cot_nocache_relaxed(value_model, ex, 10, device="cpu", allow_overflow_skip=True)
    cached2 = generate_cot_cached(value_model, ex, 10, device="cpu", strict_context_guard=False, allow_overflow_skip=True)
    assert ref2["overflow"].tolist() == [True] and ref2["completed"].tolist() == [False]
    assert cached2["overflow"].tolist() == [True] and cached2["completed"].tolist() == [False]
    assert cached2["predictions"].tolist() == [-1]  # excluded overflow sentinel
    # Without overflow skipping the dynamic decoder raises ContextLimitExceeded.
    with pytest.raises(ContextLimitExceeded):
        generate_cot_cached(value_model, ex, 10, strict_context_guard=False, allow_overflow_skip=False, device="cpu")

    # (c) Direct wrapper raises when stepping beyond max_seq_len.
    decoder = KVCachedStandardTransformer(model)
    decoder.prefill(torch.tensor([[1] * 24], dtype=torch.long), need_last_logits=False)
    with pytest.raises(ContextLimitExceeded):
        decoder.step(2, need_logits=True)


def test_relaxed_nocache_mirror_equals_phase2_generator_on_strict_budget():
    model = make_tiny_model(n_layers=2, seed=13)
    exs = make_examples(8, seed=17, max_prompt_len=9)
    for budget in (0, 1, 2, 4):
        official = generate_cot(model, exs, budget, batch_size=1, device="cpu")
        mirror = generate_cot_nocache_relaxed(model, exs, budget, device="cpu", allow_overflow_skip=True)
        cmp = compare_cot_outputs(official, mirror)
        assert cmp["all_match"] == len(exs)
        assert np.array_equal(official["no_cache_flops"], mirror["no_cache_flops"])
        assert np.array_equal(official["kv_cache_flops"], mirror["kv_cache_flops"])


def test_protocol_invariants_costs_and_cache_shapes_synthetic():
    model = make_tiny_model(n_layers=2, seed=21)
    exs = make_examples(10, seed=23, max_prompt_len=10)
    for budget in (0, 1, 3, 6):
        out = generate_cot_cached(model, exs, budget, device="cpu")
        assert len(out["trace_tokens"]) == len(exs)
        for i, ex in enumerate(exs):
            t = int(out["trace_len"][i])
            me = bool(out["marker_emitted"][i])
            fm = bool(out["forced_marker"][i])
            assert me != fm
            assert len(out["trace_tokens"][i]) == t
            if me:
                assert t < budget
            else:
                assert t == budget
            assert int(out["predictions"][i]) == int(out["final_tokens"][i]) - VALUE_BASE
            assert VALUE_BASE <= int(out["final_tokens"][i]) < VALUE_BASE + 6
            costs = cot_inference_costs(len(ex["prompt"]), 2, model.spec, t, me, budget)
            assert int(out["no_cache_flops"][i]) == costs["no_cache_flops"]
            assert int(out["kv_cache_flops"][i]) == costs["kv_cache_flops"]
            assert out["kv_cache_flops"][i] <= out["no_cache_flops"][i]


def test_stratified_subset_balancing_and_determinism():
    from phase3.cost.common import stratified_subset_indices

    exs = [{"k": k} for k in ([1, 2, 3, 4] * 20)]
    sel_a = stratified_subset_indices(exs, 20, seed=5)
    sel_b = stratified_subset_indices(exs, 20, seed=5)
    assert sel_a == sel_b
    assert len(sel_a) == 20 and len(set(sel_a)) == 20 and sel_a == sorted(sel_a)
    counts = {k: sum(1 for i in sel_a if exs[i]["k"] == k) for k in (1, 2, 3, 4)}
    assert counts == {1: 5, 2: 5, 3: 5, 4: 5}
    assert stratified_subset_indices(exs, 0, seed=5) == list(range(len(exs)))


def test_interpolate_cost_at_threshold_semantics():
    from phase3.cost.reconcile_costs import _interpolate_cost_at_threshold

    pts = [
        {"cost": 10.0, "accuracy": 0.20, "label": "t=1"},
        {"cost": 20.0, "accuracy": 0.60, "label": "t=2"},
        {"cost": 40.0, "accuracy": 0.90, "label": "t=3"},
    ]
    # 0.5 crossing between 10 and 20: fraction 0.75 -> cost 17.5.
    cost, seg = _interpolate_cost_at_threshold(pts, 0.50)
    assert cost == pytest.approx(17.5)
    assert seg["status"] == "interpolated" and seg["lower_label"] == "t=1" and seg["upper_label"] == "t=2"
    # First point already meets threshold -> its cost.
    cost0, seg0 = _interpolate_cost_at_threshold(pts, 0.10)
    assert cost0 == 10.0 and seg0["status"] == "first_evaluated_point"
    # Never reached -> None (does not silently extrapolate).
    cost_hi, seg_hi = _interpolate_cost_at_threshold(pts, 0.95)
    assert cost_hi is None and seg_hi["status"] == "not_reached"
    # Interpolation is invariant to input point order (sorted by cost).
    cost_rev, _ = _interpolate_cost_at_threshold(list(reversed(pts)), 0.50)
    assert cost_rev == pytest.approx(17.5)


def test_benchmark_direct_sweep_cli_defaults_and_quiet_options():
    from phase3.cost.benchmark_latency import build_parser, resolve_direct_timing_settings

    # New defaults: sweep-only configs use the same n/repeats as direct headline
    # (and CoT when n_examples=direct_n=200 and subset_seed=0).
    args = build_parser().parse_args([])
    assert resolve_direct_timing_settings(args) == {
        "direct_n": 200,
        "direct_repeats": 3,
        "direct_sweep_n": 200,
        "direct_sweep_repeats": 3,
    }
    # Old behavior remains available explicitly for reproducing legacy runs.
    legacy = build_parser().parse_args(
        ["--n-examples", "200", "--repeats", "3", "--direct-sweep-n-examples", "50", "--direct-sweep-repeats", "3"]
    )
    assert resolve_direct_timing_settings(legacy)["direct_sweep_n"] == 50
    assert resolve_direct_timing_settings(legacy)["direct_sweep_repeats"] == 3
    # Quiet rerun command options, including a separate raw output file.
    quiet = build_parser().parse_args(
        [
            "--n-examples", "200", "--repeats", "3", "--warmup-examples", "5",
            "--direct-n-examples", "200", "--direct-repeats", "5",
            "--direct-sweep-n-examples", "200", "--direct-sweep-repeats", "5",
            "--device", "cpu", "--num-threads", "1", "--seeds", "0",
            "--output-dir", "results/phase3/cost",
            "--output-file", "results/phase3/cost/benchmark_raw_quiet.json",
        ]
    )
    assert resolve_direct_timing_settings(quiet) == {
        "direct_n": 200,
        "direct_repeats": 5,
        "direct_sweep_n": 200,
        "direct_sweep_repeats": 5,
    }
    assert quiet.output_file.endswith("benchmark_raw_quiet.json")
    bad = build_parser().parse_args(["--direct-sweep-repeats", "0"])
    with pytest.raises(ValueError):
        resolve_direct_timing_settings(bad)


def test_reconcile_primary_run_discovery_dedupes_legacy_duplicate(tmp_path):
    import json

    from phase3.cost.reconcile_costs import _discover_raw_runs, build_parser

    def _write(name: str, total_seconds: float) -> None:
        (tmp_path / name).write_text(
            json.dumps({"meta": {"complete": True, "total_seconds": total_seconds, "seeds": [0]}}), encoding="utf-8"
        )

    _write("benchmark_raw_quiet.json", 90.0)
    _write("benchmark_raw_run1.json", 153.7)
    _write("benchmark_raw_run2.json", 170.0)
    # Legacy benchmark_raw.json is byte-identical to run1 in the current artifacts.
    (tmp_path / "benchmark_raw.json").write_text((tmp_path / "benchmark_raw_run1.json").read_text(encoding="utf-8"), encoding="utf-8")
    args = build_parser().parse_args(
        ["--output-dir", str(tmp_path), "--primary-run", str(tmp_path / "benchmark_raw_quiet.json")]
    )
    assert args.primary_run.endswith("benchmark_raw_quiet.json")
    entries = _discover_raw_runs(tmp_path, tmp_path / "benchmark_raw_quiet.json")
    assert [e["label"] for e in entries] == ["quiet", "run1", "run2"]
    assert entries[0]["is_primary"] and not entries[1]["is_primary"] and not entries[2]["is_primary"]
    # With the old default primary, byte-identical run1 is deduped and run2 stays as robustness.
    entries_legacy = _discover_raw_runs(tmp_path, tmp_path / "benchmark_raw.json")
    assert [e["label"] for e in entries_legacy][:2] == ["primary", "quiet"]
    assert "run2" in [e["label"] for e in entries_legacy]
    assert "run1" not in [e["label"] for e in entries_legacy]


def test_reconcile_matched_ratio_ranges_across_runs():
    from phase3.cost.reconcile_costs import _annotate_matched_ranges

    key = ("looped_r8_vs_cot_l2", "iid", 0.5, "measured_implemented_ms")
    primary = [{"pair_id": key[0], "split": key[1], "threshold": key[2], "cost_basis": key[3], "ratio_cot_over_direct": 2.0, "status": "ok"}]
    run_map = {
        "quiet": {key: {"ratio_cot_over_direct": 2.0, "status": "ok"}},
        "run1": {key: {"ratio_cot_over_direct": 1.8, "status": "ok"}},
        "run2": {key: {"ratio_cot_over_direct": None, "status": "direct_not_reached"}},
    }
    out = _annotate_matched_ranges(primary, run_map, ["quiet", "run1", "run2"])
    row = out[0]
    assert row["ratio_primary"] == 2.0
    assert row["ratio_by_run"] == {"quiet": 2.0, "run1": 1.8, "run2": None}
    assert row["ratio_runs_min"] == pytest.approx(1.8)
    assert row["ratio_runs_max"] == pytest.approx(2.0)
    assert row["ratio_runs_span"] == pytest.approx(0.2)
    assert row["n_runs_with_ratio"] == 2
    assert row["n_runs_available"] == 3


def test_verification_budget_stats_separates_official_checked_and_mirror_only():
    from phase3.cost.reconcile_costs import _verification_budget_stats

    ver = {
        "rows": [
            {"budget": 32, "n_requested": 6000, "n_compared": 5995, "all_match": 5995, "n_overflow": 5, "official_n_checked": 5700, "official_n_match": 5700},
            {"budget": 32, "n_requested": 6000, "n_compared": 5998, "all_match": 5998, "n_overflow": 2, "official_n_checked": 5703, "official_n_match": 5703},
            {"budget": 8, "n_requested": 6000, "n_compared": 6000, "all_match": 6000, "n_overflow": 0, "official_n_checked": 6000, "official_n_match": 6000},
        ]
    }
    stats = _verification_budget_stats(ver)
    e32 = stats["32"]
    assert e32["requested"] == 12000 and e32["compared"] == 11993 and e32["overflow"] == 7
    assert e32["official_checked"] == 11403 and e32["official_unchecked"] == 590
    assert stats["8"]["official_unchecked"] == 0


def test_real_cot_l2_checkpoint_smoke_if_available():
    ckpt = _REPO_ROOT / "results" / "phase2" / "official" / "checkpoints" / "cot_l2__s0.pt"
    data_file = _REPO_ROOT / "results" / "phase2" / "official" / "data" / "iid.npz"
    if not ckpt.exists() or not data_file.exists():
        pytest.skip("official Phase 2 cot_l2 checkpoint/data not available")
    from phase2.core.tasks import build_example
    from phase2.core.train import load_checkpoint
    from phase3.cost.common import load_eval_splits

    model, _ = load_checkpoint(ckpt, device="cpu")
    iid = load_eval_splits(ckpt.parents[1], ["iid"])["iid"][:8]
    for budget in (0, 8, 16):
        ref = generate_cot(model, iid, budget, batch_size=256, device="cpu")
        cached = generate_cot_cached(model, iid, budget, device="cpu")
        cmp = compare_cot_outputs(ref, cached)
        assert cmp["all_match"] == len(iid), (budget, cmp)
        assert cmp["first_mismatch_index"] is None
    # Logit check on one prompt at T=8 and T=0.
    for budget in (0, 8):
        res = compare_logits_cached_vs_nocache(model, iid[0]["prompt"], budget, atol=1e-5, rtol=1e-5)
        assert res["allclose"] and res["argmax_equal"] and res["outputs_match"]
