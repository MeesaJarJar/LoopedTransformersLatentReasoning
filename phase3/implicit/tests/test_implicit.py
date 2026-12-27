"""Tests for Phase 3 implicit-depth target-stop pointer chasing."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase3.implicit.models import ModelSpec, build_model, sinusoidal_encoding  # noqa: E402
from phase3.implicit.run_pilot import main as run_pilot_main  # noqa: E402
from phase3.implicit.tasks import (  # noqa: E402
    BOS,
    COUNT_BASE,
    COUNT_IDS,
    EDGE_BASE,
    MAX_COUNT,
    MAX_SEQ_LEN,
    N_COUNTS,
    N_TABLES,
    N_VALUES,
    PROMPT_LEN,
    QUERY,
    QUERY_POS,
    TARGET,
    VALUE_BASE,
    VOCAB_SIZE,
    build_datasets,
    build_example,
    count_token,
    decode_count_token,
    decode_prompt_tokens,
    edge_token,
    first_hit_time,
    id_to_table,
    orbit_until_repeat,
    partition_table_ids,
    prompt_tokens,
    table_to_id,
    value_token,
)
from phase3.implicit.train import (  # noqa: E402
    bce_halt_loop,
    evaluate_condition,
    first_crossing_loop,
    halt_bce_loss,
    halting_entropy,
    halting_expected_steps,
    halting_pmf,
    load_checkpoint,
    ponder_loss,
    save_checkpoint,
    set_seed,
    train_condition,
)


@pytest.fixture(scope="module")
def small_data():
    return build_datasets(
        {"train_size": 30, "eval_size": 15, "k_values": list(range(1, MAX_COUNT + 1))},
        20261226,
    )


def test_vocab_and_prompt_encoding_fixed_length_no_k():
    assert VOCAB_SIZE == COUNT_BASE + N_COUNTS == 53
    assert len(COUNT_IDS) == N_COUNTS == MAX_COUNT == 5
    assert MAX_SEQ_LEN >= PROMPT_LEN == 13
    assert QUERY_POS == PROMPT_LEN - 1 == 12
    # No STEP/STEPS tokens exist anywhere in the vocabulary ids/symbol map.
    from phase3.implicit.tasks import VALUE_SYMBOLS

    names = " ".join(VALUE_SYMBOLS.values())
    assert "STEP" not in names
    for k in range(1, N_COUNTS + 1):
        tok = count_token(k)
        assert decode_count_token(tok) == k
        assert tok == COUNT_BASE + k - 1
    with pytest.raises(ValueError):
        count_token(0)
    with pytest.raises(ValueError):
        count_token(6)

    table = (5, 2, 0, 4, 1, 3)
    toks = prompt_tokens(table, 3, 1)
    assert len(toks) == PROMPT_LEN
    assert toks[0] == BOS and toks[1] == 2 and toks[-1] == QUERY
    assert toks[8] == 3 and toks[9] == value_token(3)  # START
    assert toks[10] == TARGET and toks[11] == value_token(1)  # TARGET
    assert toks[12] == QUERY
    for i in range(N_VALUES):
        assert toks[2 + i] == edge_token(i, table[i])
    assert value_token(0) == VALUE_BASE and edge_token(0, 0) == EDGE_BASE
    dec = decode_prompt_tokens(toks)
    assert dec == {"table": table, "start": 3, "target": 1}
    # k is not encoded: prompts for different desired k with same (table,start,target) are identical
    assert prompt_tokens(table, 3, 1) == toks
    with pytest.raises(ValueError):
        decode_prompt_tokens(toks[:-1])


def test_unique_first_hit_feasibility_and_samples(small_data):
    # K >= 6 is impossible with 6 states: any orbit of length 6 repeats at x_6.
    for tid in range(0, N_TABLES, 137):
        table = id_to_table(tid)
        for s in range(N_VALUES):
            orbit = orbit_until_repeat(table, s)
            assert len(orbit) <= N_VALUES
            # feasible k must satisfy k < len(orbit), so k <= 5 always
            assert max(0, len(orbit) - 1) <= 5
    for s in range(N_VALUES):
        with pytest.raises(ValueError):
            build_example(0, s, 0, 6)  # K=6 must be rejected

    for split in ("train", "iid"):
        exs = small_data["splits"][split]
        for ex in exs:
            assert 1 <= ex["k"] <= 5
            table = ex["table"]
            s, g, k = ex["start"], ex["target"], ex["k"]
            x = s
            seen = [x]
            for step in range(1, k + 1):
                x = table[x]
                if step < k:
                    seen.append(x)
            assert x == g, "target must be f^K(s)"
            assert g not in seen, "target must not appear before step K"
            assert len(set(seen + [g])) == k + 1, "orbit states x_0..x_K must be distinct"
            assert first_hit_time(table, s, g) == k, "K must be the unique first hitting time"
            assert ex["trajectory"][-1] == g
            if k == 1:
                assert ex["trajectory"] == [table[s]]
            assert ex["trajectory"] == [ex["orbit"][j] for j in range(1, k + 1)]
            assert ex["first_hit_time"] == k
            assert ex["answer_token"] == count_token(k)
            assert ex["count_idx"] == k - 1
            # count label consistency: repeating the orbit gives count K
            assert sum(1 for j in range(1, k + 1) if ex["orbit"][j] == g) == 1
    # balanced K in both splits
    for split, n in (("train", 30), ("iid", 15)):
        kh = small_data["meta"]["k_histograms"][split]
        assert sum(kh.values()) == n
        assert set(kh.keys()) == {"1", "2", "3", "4", "5"}
        assert max(kh.values()) - min(kh.values()) <= 1


def test_table_disjoint_split_and_prompt_keys():
    train_pool, eval_pool = partition_table_ids(20261226, 0.8)
    train_pool2, eval_pool2 = partition_table_ids(20261226, 0.8)
    assert train_pool == train_pool2 and eval_pool == eval_pool2
    assert len(train_pool) + len(eval_pool) == N_TABLES
    assert len(set(train_pool)) == len(train_pool)
    assert len(set(eval_pool)) == len(eval_pool)
    assert set(train_pool).isdisjoint(eval_pool)
    assert set(train_pool) | set(eval_pool) == set(range(N_TABLES))

    # save/load dataset and verify overlap metadata on a larger sample
    import tempfile

    from phase3.implicit.tasks import load_dataset, save_dataset

    data = build_datasets({"train_size": 200, "eval_size": 80}, 20261226, return_pools=True)
    meta = data["meta"]
    assert meta["pool_partition"] == {"union_size": N_TABLES, "intersection_size": 0, "covers_all_tables": True}
    assert meta["overlap_counts"] == {"train__iid_prompt_keys": 0, "train__iid_tables": 0}
    assert meta["pool_overlap_count"] == 0
    assert meta["unique_prompts"]["train"] == 200 and meta["unique_prompts"]["iid"] == 80
    tr = data["splits"]["train"]
    ev = data["splits"]["iid"]
    tr_tables = {e["table_id"] for e in tr}
    ev_tables = {e["table_id"] for e in ev}
    assert tr_tables.isdisjoint(ev_tables)
    tr_keys = {(e["table_id"], e["start"], e["target"]) for e in tr}
    ev_keys = {(e["table_id"], e["start"], e["target"]) for e in ev}
    assert len(tr_keys) == len(tr) and len(ev_keys) == len(ev)
    assert tr_keys.isdisjoint(ev_keys)
    assert tr_tables <= set(data["pools"]["train"])
    assert ev_tables <= set(data["pools"]["eval"])
    with tempfile.TemporaryDirectory() as td:
        save_dataset(td, data, pools=data["pools"])
        loaded = load_dataset(td)
        assert loaded["meta"]["sizes"] == {"train": 200, "iid": 80}
        assert len(loaded["splits"]["train"]) == 200 and len(loaded["splits"]["iid"]) == 80
        assert loaded["splits"]["train"][0]["prompt"] == tr[0]["prompt"]
        assert loaded["splits"]["iid"][0]["k"] == ev[0]["k"]
        assert (Path(td) / "data" / "split_meta.json").exists()
        assert (Path(td) / "data" / "table_pools.npz").exists()


def test_halting_pmf_inference_and_ponder_loss():
    torch.manual_seed(0)
    B, T, C = 6, 12, 5
    halt_logits = torch.randn(B, T)
    p = halting_pmf(halt_logits)
    assert p.shape == (B, T)
    assert torch.all(p > 0)
    assert torch.allclose(p.sum(dim=-1), torch.ones(B), atol=1e-6)
    # lambda_T forced to 1: survival S_T equals p_T
    lam = torch.sigmoid(halt_logits[:, : T - 1])
    surv = torch.cumprod(1.0 - lam, dim=-1)
    surv_T = torch.cat([torch.ones(B, 1), surv], dim=1)[:, -1]
    assert torch.allclose(p[:, -1], surv_T, atol=1e-6)
    exp_t = halting_expected_steps(p)
    assert torch.all(exp_t >= 1.0 - 1e-6) and torch.all(exp_t <= T + 1e-6)
    ent = halting_entropy(p)
    assert torch.all(ent >= -1e-6) and torch.all(ent <= math.log(T) + 1e-5)

    # deterministic distribution: halt at t=3 with probability ~1
    hl = torch.full((1, T), -30.0)
    hl[0, 2] = 30.0
    p3 = halting_pmf(hl)
    assert int(p3.argmax(dim=-1).item()) == 2  # 0-based index 2 = t=3
    t_star, fb = first_crossing_loop(p3, 0.5)
    assert int(t_star.item()) == 3 and not bool(fb.item())
    t_star_hi, fb_hi = first_crossing_loop(p3, 1.1)  # impossible threshold -> fallback T
    assert int(t_star_hi.item()) == T and bool(fb_hi.item())
    # threshold sensitivity: crossing at first cumulative >= threshold
    p_manual = torch.tensor([[0.2, 0.3, 0.4, 0.1]])
    assert int(first_crossing_loop(p_manual, 0.5)[0].item()) == 2
    assert int(first_crossing_loop(p_manual, 0.8)[0].item()) == 3
    assert int(first_crossing_loop(p_manual, 0.9)[0].item()) == 3
    assert int(first_crossing_loop(p_manual, 0.91)[0].item()) == 4

    # T=1 edge case
    p1 = halting_pmf(torch.zeros(2, 1))
    assert torch.allclose(p1, torch.ones(2, 1))

    # Ponder loss: beta=0 is mixture CE; beta adds beta * E[t]
    ans = torch.randn(B, T, C, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4, 2])
    loss0, comps0 = ponder_loss(ans, halt_logits, targets, 0.0)
    loss_b, comps_b = ponder_loss(ans, halt_logits, targets, 0.1)
    assert torch.allclose(loss_b - loss0, torch.tensor(0.1 * comps0["expected_t"], dtype=loss_b.dtype), atol=1e-5)
    mix = (p.unsqueeze(-1) * torch.softmax(ans, dim=-1)).sum(dim=1)
    ce_manual = -torch.log(mix[torch.arange(B), targets].clamp(min=1e-12)).mean()
    assert torch.allclose(loss0, ce_manual, atol=1e-5)
    loss_b.backward()
    assert ans.grad is not None and torch.isfinite(ans.grad).all()


def test_bce_loss_oracle_schedule_and_models():
    torch.manual_seed(1)
    spec = ModelSpec(
        variant="looped", vocab_size=VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN, d_model=16, n_heads=2, d_ff=32,
        n_layers=6, loop_enc_scale=0.1, t_max=6, n_counts=N_COUNTS,
    )
    model = build_model(spec)
    B = 4
    ids = torch.randint(0, 20, (B, PROMPT_LEN))
    targets = torch.tensor([0, 2, 4, 1])  # K = 1,3,5,2
    ans, halt = model.forward_all(ids, torch.ones_like(ids), n_loops=6, return_all=True, return_halt=True)
    assert ans.shape == (B, 6, N_COUNTS) and halt.shape == (B, 6)
    loss, comps = halt_bce_loss(ans, halt, targets)
    assert torch.isfinite(loss)
    # manual BCE + CE at loop K
    k = targets
    hz = torch.zeros((B, 6))
    hz[torch.arange(B), k] = 1.0
    bce = torch.nn.functional.binary_cross_entropy_with_logits(halt, hz)
    ce = torch.nn.functional.cross_entropy(ans[torch.arange(B), k, :], k)
    assert abs(comps["bce_hazard"] - float(bce.item())) < 1e-6
    assert abs(comps["ce_answer_at_K"] - float(ce.item())) < 1e-6
    assert abs(float(loss.item()) - float((bce + ce).item())) < 1e-6
    # bce_halt_loop picks first marginal >= 0.5, fallback T
    hp = torch.tensor([[0.1, 0.9, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]])
    ht, fb = bce_halt_loop(hp, 0.5)
    assert ht.tolist() == [2, 4] and fb.tolist() == [False, True]

    # oracleK / forward_per_row: each row must equal a standalone forward_all at n_loops=k
    n_steps = [1, 3, 5, 2]
    per_row = model.forward_per_row(ids, torch.ones_like(ids), n_steps)
    for i, k_i in enumerate(n_steps):
        single = model.forward_all(ids[i : i + 1], torch.ones_like(ids[i : i + 1]), n_loops=k_i, return_all=False)
        assert torch.allclose(per_row[i : i + 1], single, atol=1e-5), f"per-row mismatch at row {i}, k={k_i}"
    # readout time feature actually differs across loop steps
    assert not torch.allclose(
        sinusoidal_encoding(1, 16) * 0.1, sinusoidal_encoding(2, 16) * 0.1
    )
    # deterministic init
    set_seed(7)
    m1 = build_model(spec)
    set_seed(7)
    m2 = build_model(spec)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


def test_eval_prediction_alignment_uses_one_based_count_labels(small_data):
    eval_examples = small_data["splits"]["iid"]
    k_np = np.asarray([e["k"] for e in eval_examples])
    spec = ModelSpec(
        variant="looped", vocab_size=VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN, d_model=16, n_heads=2, d_ff=32,
        n_layers=6, loop_enc_scale=0.1, t_max=6, n_counts=N_COUNTS,
    )

    class _OracleOneHot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.spec = spec

        def forward_per_row(self, input_ids, attention_mask, n_steps):
            kk = torch.as_tensor(n_steps, dtype=torch.long)
            out = torch.full((input_ids.shape[0], N_COUNTS), -10.0)
            out[torch.arange(input_ids.shape[0]), kk - 1] = 10.0
            return out

    ev_oracle = evaluate_condition(_OracleOneHot(), eval_examples, {"id": "dummy_oracle", "kind": "oracleK"})
    assert ev_oracle["metrics"]["accuracy"] == 1.0
    assert all(v["accuracy"] == 1.0 for v in ev_oracle["metrics"]["by_k"].values())
    assert np.array_equal(ev_oracle["per_example"]["pred_count"], k_np)
    assert sum(ev_oracle["metrics"]["pred_histogram"].values()) == len(eval_examples)

    class _HaltAtThree(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.spec = spec

        def forward_all(self, input_ids, attention_mask=None, n_loops=None, return_all=False, return_halt=False):
            B, T, C = input_ids.shape[0], int(n_loops), N_COUNTS
            ans = torch.full((B, T, C), -10.0)
            for t in range(T):
                ans[:, t, min(t, C - 1)] = 10.0  # loop t+1 prefers COUNT_{t+1}
            halt = torch.full((B, T), -30.0)
            halt[:, 2] = 30.0  # deterministic halt at loop t=3
            return (ans, halt) if return_halt else ans

    ev_halt = evaluate_condition(_HaltAtThree(), eval_examples, {"id": "dummy_halt", "kind": "looped_halt", "beta": 0.0})
    m = ev_halt["metrics"]
    expected_acc = float(np.mean(k_np == 3))
    assert abs(m["accuracy"] - expected_acc) < 1e-12
    assert abs(m["hard_halt_accuracy"] - expected_acc) < 1e-12
    assert abs(m["mixture_accuracy"] - expected_acc) < 1e-12  # mixture also resolves to COUNT_3 here
    assert abs(m["halt_exact_rate"] - expected_acc) < 1e-12
    assert abs(m["halt_early_rate"] - float(np.mean(k_np > 3))) < 1e-12
    assert abs(m["halt_late_rate"] - float(np.mean(k_np < 3))) < 1e-12
    assert set(np.unique(ev_halt["per_example"]["pred_hard"]).tolist()) == {3}
    assert set(np.unique(ev_halt["per_example"]["halt_loop"]).tolist()) == {3}
    assert m["pred_histogram"]["3"] == len(eval_examples)


def test_tiny_end_to_end_all_kinds_and_checkpoint(small_data, tmp_path):
    examples = small_data["splits"]["train"]
    eval_examples = small_data["splits"]["iid"]
    spec = ModelSpec(
        variant="looped", vocab_size=VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN, d_model=16, n_heads=2, d_ff=32,
        n_layers=6, loop_enc_scale=0.1, t_max=6, n_counts=N_COUNTS,
    )
    train_cfg = {"epochs": 1, "batch_size": 16, "lr": 2e-3, "weight_decay": 0.01}
    for kind, beta, arch in [
        ("looped_halt", 0.05, "looped"),
        ("looped_halt_bce", None, "looped"),
        ("oracleK", None, "looped"),
        ("fixed12", None, "looped"),
        ("std_c_r12", None, "standard"),
    ]:
        sp = ModelSpec(**{**spec.__dict__, "variant": arch})
        set_seed(20261226)
        model = build_model(sp)
        cond = {"id": f"tiny_{kind}", "kind": kind, "beta": beta, "arch": arch}
        train_info = train_condition(model, examples, cond, train_cfg, device="cpu", seed=20261226, log_fn=None)
        assert math.isfinite(train_info["final_loss"])
        ev = evaluate_condition(model, eval_examples, cond, device="cpu", batch_size=16)
        m = ev["metrics"]
        assert 0.0 <= m["accuracy"] <= 1.0
        assert m["n"] == len(eval_examples)
        json.dumps(m)  # metrics JSON-serializable
        if kind == "looped_halt":
            assert 0.0 <= m["halt_exact_rate"] <= 1.0
            assert abs(m["halt_exact_rate"] + m["halt_early_rate"] + m["halt_late_rate"] - 1.0) < 1e-6
            assert m["halt_pmf_entropy_mean"] is not None
            assert set(m["halt_threshold_sensitivity"].keys()) == {"0.3", "0.5", "0.7"}
            assert ev["per_example"]["halt_pmf"].shape == (len(eval_examples), 6)
        if kind == "oracleK":
            assert abs(m["cost"]["mean_loop_passes"] - float(np.mean([e["k"] for e in eval_examples]))) < 1e-6
        if kind == "fixed12":
            assert m["cost"]["mean_loop_passes"] == 6.0  # tiny T_max in this test
        if kind == "std_c_r12":
            assert m["cost"]["mean_loop_passes"] == 6.0

        if kind == "looped_halt_bce":
            ckpt = save_checkpoint(tmp_path / "tiny.pt", model, cond["id"])
            loaded, payload = load_checkpoint(ckpt, device="cpu")
            ev2 = evaluate_condition(loaded, eval_examples, cond, device="cpu", batch_size=16)
            assert abs(ev2["metrics"]["accuracy"] - m["accuracy"]) < 1e-9
            assert payload["condition_id"] == cond["id"]


def test_tiny_pilot_runner_artifacts(tmp_path):
    # End-to-end deterministic tiny run of the CLI runner into a temp directory.
    out = tmp_path / "pilot_tiny"
    rc = run_pilot_main(
        [
            "--output-dir", str(out),
            "--train-size", "24",
            "--eval-size", "10",
            "--epochs", "1",
            "--batch-size", "12",
            "--t-max", "6",
            "--device", "cpu",
            "--only", "looped_halt_b0.05,oracleK,fixed12",
            "--log-every", "1",
        ]
    )
    assert rc == 0
    for name in ("summary.json", "summary.md", "metrics.csv", "by_k.csv", "halt_timing.csv",
                 "training_curves.csv", "run_meta.json", "run_timings.json", "run.log"):
        assert (out / name).exists(), f"missing artifact {name}"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["data_meta"]["overlap_counts"] == {"train__iid_prompt_keys": 0, "train__iid_tables": 0}
    assert summary["data_meta"]["pool_overlap_count"] == 0
    ids = [c["condition"]["id"] for c in summary["conditions"]]
    assert ids == ["looped_halt_b0.05", "oracleK", "fixed12"]
    for c in summary["conditions"]:
        m = c["eval"]["metrics"]
        assert 0.0 <= m["accuracy"] <= 1.0
        assert (out / c["checkpoint"]).exists()
        assert (out / c["eval"]["per_example_npz"]).exists()
        assert (out / "conditions" / f"{c['condition']['id']}.json").exists()
    log_text = (out / "run.log").read_text(encoding="utf-8")
    assert "[done]" in log_text and "feasibility_note" in log_text
