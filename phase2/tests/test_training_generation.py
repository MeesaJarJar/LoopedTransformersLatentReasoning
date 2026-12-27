from __future__ import annotations

import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phase2.core import tasks as T
from phase2.core.costs import cot_inference_costs, direct_inference_costs
from phase2.core.generate import (
    evaluate_cot_outputs,
    evaluate_direct_adaptive,
    evaluate_direct_predictions,
    generate_cot,
    generate_direct,
)
from phase2.core.models import ModelSpec, build_model
from phase2.core.train import (
    build_cot_samples,
    build_direct_samples,
    collate_samples,
    load_checkpoint,
    looped_aux_loss,
    sample_hrt_steps,
    save_checkpoint,
    train_model,
)
from phase2.core.utils import set_seed


def _spec(variant="looped", n_layers=2, d_model=16, n_heads=4, d_ff=32, max_seq_len=48, **kw):
    return ModelSpec(
        task="pointer_chasing",
        variant=variant,
        vocab_size=50,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
        dropout=0.0,
        **kw,
    )


def _toy_examples(ks=(1, 2, 3, 4), n_per_k=1, table_id=1234, seed=0):
    rng = random.Random(seed)
    exs = []
    for k in ks:
        for _ in range(n_per_k):
            exs.append(T.build_example(table_id, rng.randrange(6), k))
            table_id = (table_id * 7 + 13) % T.N_TABLES
    return exs


def _biased_model(kind: str):
    model = build_model(_spec("standard", n_layers=1)).eval()
    with torch.no_grad():
        model.ln_f.weight.zero_()
        model.ln_f.bias.zero_()
        model.ln_f.bias[0] = 100.0
        model.head.weight.zero_()
        if kind == "marker":
            model.head.weight[T.ANSWER_MARK, 0] = 2.0
            model.head.weight[T.VALUE_BASE + 3, 0] = 1.0
        elif kind == "values":
            model.head.weight[T.VALUE_BASE + 0, 0] = 2.0
            model.head.weight[T.ANSWER_MARK, 0] = 0.01
        else:
            raise ValueError(kind)
    return model


# ---------------------------------------------------------------------------
# Sample construction
# ---------------------------------------------------------------------------
def test_direct_training_samples_shapes_and_labels():
    exs = _toy_examples(ks=(1, 3, 8), n_per_k=2, seed=1)
    sdata = build_direct_samples(exs)
    samples = sdata["samples"]
    assert len(samples) == len(exs) == sdata["stats"]["n_samples"] == sdata["stats"]["n_full"]
    assert sdata["sample_k"] == [e["k"] for e in exs]
    for ex, (x, y) in zip(exs, samples):
        assert len(x) == len(y) == len(ex["prompt"])
        assert x == ex["prompt"]
        non_ignore = [(i, v) for i, v in enumerate(y) if v != -100]
        assert len(non_ignore) == 1
        assert non_ignore[0][0] == len(x) - 1
        assert non_ignore[0][1] == T.value_token(ex["answer_value"])


def test_cot_training_samples_full_and_truncated_prefixes():
    exs = _toy_examples(ks=(1, 2, 3, 5, 8), n_per_k=1, seed=2) * 40  # 200 examples
    budgets = [0, 1, 2, 4, 8, 12, 16]

    full_only = build_cot_samples(exs, budgets, seed=5, truncation_fraction=0.0)
    assert full_only["stats"]["n_samples"] == len(exs)
    assert full_only["stats"]["n_truncated"] == 0
    for ex, (x, y) in zip(exs, full_only["samples"]):
        target = ex["cot_target"]
        assert len(target) == ex["k"] + 1
        assert x == (ex["prompt"] + target)[:-1]
        assert len(x) == len(ex["prompt"]) + ex["k"]
        # labels: all target positions supervised, prompt positions ignored
        P = len(ex["prompt"])
        assert y[: P - 1] == [-100] * (P - 1)
        assert y[P - 1 :] == target

    trunc = build_cot_samples(exs, budgets, seed=5, truncation_fraction=1.0)
    stats = trunc["stats"]
    assert stats["n_full"] == len(exs)
    # k=1 has trace length 0 -> no cutoff strictly smaller than k-1 -> no truncated samples
    n_k1 = sum(1 for e in exs if e["k"] == 1)
    assert stats["n_truncated"] == len(exs) - n_k1
    assert stats["n_samples"] == len(exs) + len(exs) - n_k1
    # cutoffs drawn from budgets strictly smaller than k-1: for k<=8, {0,1,2,4}
    assert set(int(k) for k in stats["cutoff_histogram"]) <= {0, 1, 2, 4}
    assert sum(stats["cutoff_histogram"].values()) == stats["n_truncated"]
    # examine every full and truncated sample in order
    idx = 0
    n_trunc_checked = 0
    for ex in exs:
        P = len(ex["prompt"])
        trace = [T.value_token(v) for v in ex["trajectory"][:-1]]
        final_tok = T.value_token(ex["answer_value"])
        target = ex["cot_target"]
        # full sample
        x, y = trunc["samples"][idx]
        idx += 1
        assert x == (ex["prompt"] + target)[:-1]
        assert y[P - 1 :] == target
        cutoffs = [b for b in budgets if b < ex["k"] - 1]
        if not cutoffs:
            continue
        x, y = trunc["samples"][idx]
        idx += 1
        n_trunc_checked += 1
        c = len(x) - P - 1
        assert c in cutoffs and 0 <= c < ex["k"] - 1
        assert x == ex["prompt"] + trace[:c] + [T.ANSWER_MARK]
        non_ignore = [(i, v) for i, v in enumerate(y) if v != -100]
        assert non_ignore == [(len(x) - 1, final_tok)]
        assert len(x) - 1 >= P  # loss only on the final answer after the marker context
    assert idx == len(trunc["samples"])
    assert n_trunc_checked == len(exs) - n_k1
    # probability 0.5 gives roughly half of eligible examples truncated
    half = build_cot_samples(exs, budgets, seed=5, truncation_fraction=0.5)
    eligible = len(exs) - n_k1
    assert 0 < half["stats"]["n_truncated"] < eligible
    assert 0.35 * eligible < half["stats"]["n_truncated"] < 0.65 * eligible
    # deterministic for same seed
    half2 = build_cot_samples(exs, budgets, seed=5, truncation_fraction=0.5)
    assert half["stats"] == half2["stats"]
    assert half["samples"] == half2["samples"]
    assert half["sample_k"] == half2["sample_k"]


def test_cot_samples_cutoffs_for_small_k():
    # k=2: trace length 1 -> only cutoff 0 is strictly smaller
    exs = _toy_examples(ks=(2,), n_per_k=50, seed=3)
    s = build_cot_samples(exs, [0, 1, 2, 4], seed=1, truncation_fraction=1.0)
    assert set(s["stats"]["cutoff_histogram"]) == {"0"}
    # k=3: trace length 2 -> cutoffs {0, 1}
    exs3 = _toy_examples(ks=(3,), n_per_k=100, seed=4)
    s3 = build_cot_samples(exs3, [0, 1, 2, 4], seed=1, truncation_fraction=1.0)
    assert set(s3["stats"]["cutoff_histogram"]) <= {"0", "1"}
    assert s3["stats"]["cutoff_histogram"].get("1", 0) > 0 and s3["stats"]["cutoff_histogram"].get("0", 0) > 0
    # k=8: trace length 7 -> budgets 8,12,16 are never cutoffs
    exs8 = _toy_examples(ks=(8,), n_per_k=100, seed=5)
    s8 = build_cot_samples(exs8, [0, 1, 2, 4, 8, 12, 16], seed=1, truncation_fraction=1.0)
    assert set(s8["stats"]["cutoff_histogram"]) <= {"0", "1", "2", "4"}


def test_collate_samples_padding():
    samples = [([1, 2, 3], [-100, -100, 3]), ([4, 5], [4, -100])]
    ids, labels, attn = collate_samples(samples, pad_id=T.PAD)
    assert ids.shape == (2, 3) == labels.shape == attn.shape
    assert ids[0].tolist() == [1, 2, 3]
    assert ids[1].tolist() == [4, 5, 0] and attn[1].tolist() == [1, 1, 0]
    assert labels[1].tolist() == [4, -100, -100]
    assert torch.equal(attn[0], torch.tensor([1, 1, 1]))


# ---------------------------------------------------------------------------
# Seeding, training, HRT
# ---------------------------------------------------------------------------
def test_deterministic_seeding_and_training():
    spec = _spec("looped", n_layers=2)
    set_seed(123)
    m1 = build_model(spec)
    set_seed(123)
    m2 = build_model(spec)
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k])
    set_seed(124)
    m3 = build_model(spec)
    assert not torch.equal(m1.token_emb.weight, m3.token_emb.weight)

    exs = _toy_examples(ks=(1, 2, 3, 4, 5), n_per_k=4, seed=7)
    samples = build_direct_samples(exs)["samples"]
    set_seed(50)
    a = build_model(spec)
    set_seed(50)
    b = build_model(spec)
    hist_a = train_model(a, samples, epochs=2, batch_size=8, lr=0.002, device="cpu", seed=9, log_fn=None)
    hist_b = train_model(b, samples, epochs=2, batch_size=8, lr=0.002, device="cpu", seed=9, log_fn=None)
    losses_a = [r["mean_loss"] for r in hist_a["loss_history"]]
    losses_b = [r["mean_loss"] for r in hist_b["loss_history"]]
    assert all(abs(x - y) < 1e-9 for x, y in zip(losses_a, losses_b))
    assert hist_a["epochs"] == 2 and hist_a["batch_size"] == 8 and hist_a["n_samples"] == len(samples)
    assert hist_a["final_loss"] == pytest.approx(losses_a[-1])
    # different model seed -> different first loss
    set_seed(51)
    c = build_model(spec)
    hist_c = train_model(c, samples, epochs=1, batch_size=8, lr=0.002, device="cpu", seed=9, log_fn=None)
    assert abs(hist_c["loss_history"][0]["mean_loss"] - losses_a[0]) > 1e-6


def test_hrt_step_sampling_and_training_smoke():
    rng = random.Random(0)
    draws = [sample_hrt_steps([1, 2, 8], 12, rng) for _ in range(1000)]
    for row in draws:
        assert 1 <= row[0] <= 12 and 2 <= row[1] <= 12 and 8 <= row[2] <= 12
    assert min(r[0] for r in draws) == 1 and max(r[0] for r in draws) == 12
    assert min(r[2] for r in draws) == 8 and max(r[2] for r in draws) == 12
    rng2 = random.Random(0)
    draws2 = [sample_hrt_steps([1, 2, 8], 12, rng2) for _ in range(1000)]
    assert draws == draws2
    with pytest.raises(ValueError):
        sample_hrt_steps([13], 12, rng)

    exs = _toy_examples(ks=(1, 2, 3, 4), n_per_k=4, seed=8)
    sdata = build_direct_samples(exs)
    model = build_model(_spec("looped", n_layers=5))
    hist = train_model(
        model,
        sdata["samples"],
        epochs=2,
        batch_size=8,
        lr=0.002,
        device="cpu",
        seed=3,
        sample_k=sdata["sample_k"],
        hrt={"r_train_max": 5},
        log_fn=None,
    )
    assert hist["hrt"] == {"r_train_max": 5}
    for rec in hist["loss_history"]:
        assert 1.0 <= rec["mean_r_eff"] <= 5.0
        assert np.isfinite(rec["mean_loss"])
    # eval at arbitrary loops 1..16 works for the HRT model
    one = [T.build_example(42, 1, 4)]
    for t in (1, 4, 8, 12, 16):
        out = generate_direct(model, one, n_steps=t, device="cpu")
        assert out["predictions"].shape == (1,)
    with pytest.raises(ValueError):
        train_model(model, sdata["samples"], epochs=1, batch_size=8, lr=0.002, device="cpu", seed=3, log_fn=None, hrt={"r_train_max": 5})


# ---------------------------------------------------------------------------
# Direct generation / early-exit sweep
# ---------------------------------------------------------------------------
def test_direct_generation_early_exit_shapes_and_costs():
    exs = _toy_examples(ks=(1, 2, 3, 4, 8), n_per_k=2, seed=10)
    looped = build_model(_spec("looped", n_layers=2)).eval()
    for t in (1, 2, 3, 4, 8, 12, 16):
        out = generate_direct(looped, exs, n_steps=t, batch_size=4, device="cpu")
        assert out["n_steps"] == t
        assert out["predictions"].shape == (len(exs),)
        assert out["pred_tokens"].shape == (len(exs),)
        assert np.all((out["predictions"] >= 0) & (out["predictions"] < 6))
        assert np.all(np.asarray(out["pred_tokens"]) >= T.VALUE_BASE)
        assert out["no_cache_flops"].shape == (len(exs),)
        assert np.all(out["no_cache_flops"] >= out["kv_cache_flops"])
        assert np.all(out["kv_cache_flops"] > 0)
        for i, ex in enumerate(exs):
            c = direct_inference_costs(len(ex["prompt"]), t, looped.spec)
            assert out["no_cache_flops"][i] == c["no_cache_flops"]
            assert out["kv_cache_flops"][i] == c["kv_cache_flops"]
        ev = evaluate_direct_predictions(exs, out["predictions"])
        assert ev["n"] == len(exs) and 0.0 <= ev["overall"] <= 1.0
        assert set(ev["by_k"]) == {str(k) for k in (1, 2, 3, 4, 8)}
        total_n = sum(v["n"] for v in ev["by_k"].values())
        assert total_n == len(exs)
        assert abs(sum(v["accuracy"] * v["n"] for v in ev["by_k"].values()) / len(exs) - ev["overall"]) < 1e-9

    std = build_model(_spec("standard", n_layers=3)).eval()
    for t in (1, 2, 3):
        out = generate_direct(std, exs, n_steps=t, device="cpu")
        assert out["predictions"].shape == (len(exs),)
    with pytest.raises(ValueError):
        generate_direct(std, exs, n_steps=4, device="cpu")
    with pytest.raises(ValueError):
        generate_direct(looped, exs, n_steps=0, device="cpu")


def test_cycle_coincidence_adjusted_direct_evaluation():
    # 2-cycle 0 <-> 1, fixed points 2,3,4,5
    table = (1, 0, 2, 3, 4, 5)
    tid = T.table_to_id(table)
    ex_a = T.build_example(tid, 0, 3)  # x: 1, 0, 1 -> f^1(s)=1 == f^3(s)=1 (cycle-coincident at t=1)
    ex_b = T.build_example(tid, 0, 2)  # x: 1, 0    -> f^1(s)=1 != f^2(s)=0 (non-coincident at t=1)
    ex_c = T.build_example(tid, 0, 1)  # x: 1       -> k <= t (always non-coincident at t>=1)
    exs = [ex_a, ex_b, ex_c]
    preds = np.asarray([1, 1, 1], dtype=np.int64)  # always answer f^1(s) = 1
    ev = evaluate_direct_predictions(exs, preds, t=1)
    assert ev["correct"].tolist() == [True, False, True]
    assert ev["overall"] == pytest.approx(2.0 / 3.0)
    assert ev["noncoincident"].tolist() == [False, True, True]
    cs = ev["cycle_shortcut"]
    assert cs["t"] == 1
    assert cs["n_examples_t_lt_k"] == 2 and cs["n_coincident_t_lt_k"] == 1
    assert cs["coincidence_rate_among_t_lt_k"] == pytest.approx(0.5)
    assert cs["coincidence_rate_overall"] == pytest.approx(1.0 / 3.0)
    assert cs["n_noncoincident"] == 2
    assert cs["noncoincident_accuracy"] == pytest.approx(0.5)
    assert cs["oracle_shortcut_accuracy"] == pytest.approx(2.0 / 3.0)
    assert ev["by_k"]["3"]["n_t_lt_k"] == 1 and ev["by_k"]["3"]["coincidence_rate"] == pytest.approx(1.0)
    assert ev["by_k"]["3"]["n_noncoincident"] == 0 and ev["by_k"]["3"]["noncoincident_accuracy"] is None
    assert ev["by_k"]["2"]["coincidence_rate"] == pytest.approx(0.0)
    assert ev["by_k"]["2"]["noncoincident_accuracy"] == pytest.approx(0.0)
    assert ev["by_k"]["1"]["n_noncoincident"] == 1 and ev["by_k"]["1"]["noncoincident_accuracy"] == pytest.approx(1.0)

    # At t=3 no example has t < k, so raw accuracy equals non-coincident accuracy.
    ev3 = evaluate_direct_predictions(exs, np.asarray([ex_a["answer_value"], ex_b["answer_value"], 5]), t=3)
    cs3 = ev3["cycle_shortcut"]
    assert cs3["n_examples_t_lt_k"] == 0 and cs3["n_coincident_t_lt_k"] == 0
    assert cs3["n_noncoincident"] == 3
    assert cs3["noncoincident_accuracy"] == pytest.approx(ev3["overall"])
    # Without t, no cycle_shortcut block is produced.
    assert "cycle_shortcut" not in evaluate_direct_predictions(exs, preds)


# ---------------------------------------------------------------------------
# CoT budget protocol
# ---------------------------------------------------------------------------
def test_cot_budget_protocol_forced_marker():
    exs = _toy_examples(ks=(1, 2, 3, 4), n_per_k=1, seed=11)
    model = _biased_model("values")
    for budget in (0, 1, 2, 4):
        out = generate_cot(model, exs, budget=budget, batch_size=2, device="cpu")
        assert out["budget"] == budget and out["depth"] == 1
        assert out["predictions"].shape == (len(exs),)
        assert np.all(out["predictions"] == 0)
        for i, ex in enumerate(exs):
            assert bool(out["forced_marker"][i]) is True
            assert bool(out["marker_emitted"][i]) is False
            assert int(out["trace_len"][i]) == budget
            assert out["trace_tokens"][i] == [T.VALUE_BASE + 0] * budget
            c = cot_inference_costs(len(ex["prompt"]), 1, model.spec, budget, False, budget)
            assert out["no_cache_flops"][i] == c["no_cache_flops"]
            assert out["kv_cache_flops"][i] == c["kv_cache_flops"]
            assert out["no_cache_flops"][i] > out["kv_cache_flops"][i] > 0
        ev = evaluate_cot_outputs(exs, out)
        row = ev["row"]
        assert row["overall"]["n"] == len(exs)
        assert row["overall"]["forced_marker_rate"] == 1.0
        assert row["overall"]["marker_emitted_rate"] == 0.0
        assert row["overall"]["mean_trace_len"] == float(budget)
        assert row["cost"]["mean_no_cache_flops"] == pytest.approx(float(out["no_cache_flops"].mean()))
        assert row["cost"]["mean_kv_cache_flops"] == pytest.approx(float(out["kv_cache_flops"].mean()))
        assert set(row["by_k"]) == {"1", "2", "3", "4"}
        targets = np.asarray([int(ex["answer_value"]) for ex in exs])
        # the biased model always answers VALUE(0)
        assert np.array_equal(ev["per_example"]["final_correct"], targets == 0)
        assert row["overall"]["final_accuracy"] == pytest.approx(float(np.mean(targets == 0)))
        if budget == 0:
            assert row["overall"]["trace_prefix_exact_rate"] == 1.0
            assert row["overall"]["trace_step_accuracy_micro"] is None


def test_cot_budget_protocol_voluntary_marker_at_step_zero():
    exs = _toy_examples(ks=(1, 2, 3, 4), n_per_k=1, seed=12)
    model = _biased_model("marker")
    # T=0 always forces the marker
    out0 = generate_cot(model, exs, budget=0, batch_size=4, device="cpu")
    assert np.all(out0["forced_marker"]) and not np.any(out0["marker_emitted"])
    assert np.all(out0["trace_len"] == 0)
    assert np.all(out0["predictions"] == 3)
    for budget in (1, 2, 4, 12):
        out = generate_cot(model, exs, budget=budget, batch_size=3, device="cpu")
        assert np.all(out["marker_emitted"]) and not np.any(out["forced_marker"])
        assert np.all(out["trace_len"] == 0)
        assert all(len(tr) == 0 for tr in out["trace_tokens"])
        assert np.all(out["predictions"] == 3)
        for i, ex in enumerate(exs):
            c = cot_inference_costs(len(ex["prompt"]), 1, model.spec, 0, True, budget)
            assert out["no_cache_flops"][i] == c["no_cache_flops"]
            assert out["kv_cache_flops"][i] == c["kv_cache_flops"]
            assert out["no_cache_flops"][i] > out["kv_cache_flops"][i] > 0
        ev = evaluate_cot_outputs(exs, out)
        assert ev["row"]["overall"]["marker_emitted_rate"] == 1.0
        assert ev["row"]["overall"]["forced_marker_rate"] == 0.0
        assert ev["row"]["overall"]["trace_prefix_exact_rate"] == 1.0
        assert ev["row"]["overall"]["trace_step_accuracy_micro"] is None
        targets = np.asarray([int(ex["answer_value"]) for ex in exs])
        assert ev["row"]["overall"]["final_accuracy"] == pytest.approx(float(np.mean(targets == 3)))


def test_cot_generation_cost_formulas_random_model():
    torch.manual_seed(0)
    exs = _toy_examples(ks=(2, 4, 8), n_per_k=2, seed=13)
    model = build_model(_spec("standard", n_layers=2)).eval()
    for budget in (0, 1, 2, 4):
        out = generate_cot(model, exs, budget=budget, batch_size=3, device="cpu")
        for i, ex in enumerate(exs):
            tl = int(out["trace_len"][i])
            me = bool(out["marker_emitted"][i])
            fm = bool(out["forced_marker"][i])
            assert me != fm
            if me:
                assert 0 <= tl < budget and len(out["trace_tokens"][i]) == tl
            else:
                assert tl == budget and len(out["trace_tokens"][i]) == budget
            assert all(tok in T.VALUE_IDS for tok in out["trace_tokens"][i])
            c = cot_inference_costs(len(ex["prompt"]), 2, model.spec, tl, me, budget)
            assert out["no_cache_flops"][i] == c["no_cache_flops"]
            assert out["kv_cache_flops"][i] == c["kv_cache_flops"]
            assert out["no_cache_flops"][i] > out["kv_cache_flops"][i] > 0
        ev = evaluate_cot_outputs(exs, out)
        pe = ev["per_example"]
        for key, arr in pe.items():
            assert len(arr) == len(exs)
        assert np.all((pe["trace_steps_emitted"] >= 0) & (pe["trace_steps_emitted"] <= max(budget, 1) + 1))
        assert np.all(pe["trace_step_correct"] <= pe["trace_steps_emitted"])


def test_cot_max_seq_len_boundary_k16():
    ex = [T.build_example(999, 0, 16)]
    model48 = build_model(_spec("standard", n_layers=1, max_seq_len=48)).eval()
    out = generate_cot(model48, ex, budget=16, batch_size=1, device="cpu")
    assert out["predictions"].shape == (1,)
    assert out["trace_len"][0] <= 16
    c = cot_inference_costs(len(ex[0]["prompt"]), 1, model48.spec, int(out["trace_len"][0]), bool(out["marker_emitted"][0]), 16)
    assert out["no_cache_flops"][0] == c["no_cache_flops"]
    # max_seq_len=44: budget 16 needs context 28+16+1=45 -> rejected; budget 15 needs 44 -> works
    model44 = build_model(_spec("standard", n_layers=1, max_seq_len=44)).eval()
    with pytest.raises(ValueError):
        generate_cot(model44, ex, budget=16, batch_size=1, device="cpu")
    out15 = generate_cot(model44, ex, budget=15, batch_size=1, device="cpu")
    assert out15["predictions"].shape == (1,)

# ---------------------------------------------------------------------------
# Adaptive-k loops and latent auxiliary supervision (pilot retry variants)
# ---------------------------------------------------------------------------
def test_adaptive_k_per_example_loops_equivalence_and_costs():
    torch.manual_seed(21)
    model = build_model(_spec("looped", n_layers=8, max_seq_len=48)).eval()
    # Includes OOD k up to 16 (requires loops beyond the training maximum 8)
    ks = [1, 2, 5, 8, 12, 16]
    exs = []
    for i, k in enumerate(ks):
        tid = (1000 + 37 * i) % T.N_TABLES
        exs.append(T.build_example(tid, i % 6, k))

    # 1) Batched per-row loop counts equal individual forwards at each k.
    max_steps = max(ks)
    S = max(len(ex["prompt"]) for ex in exs)
    ids = torch.zeros((len(exs), S), dtype=torch.long)
    attn = torch.zeros((len(exs), S), dtype=torch.long)
    for i, ex in enumerate(exs):
        L = len(ex["prompt"])
        ids[i, :L] = torch.as_tensor(ex["prompt"], dtype=torch.long)
        attn[i, :L] = 1
    steps = torch.as_tensor(ks, dtype=torch.long)
    logits_batch = model(ids, attention_mask=attn, n_steps=steps)
    for i, ex in enumerate(exs):
        L = len(ex["prompt"])
        single = model(torch.as_tensor([ex["prompt"]], dtype=torch.long), n_steps=ks[i])
        assert torch.allclose(logits_batch[i, L - 1], single[0, L - 1], atol=1e-5), f"k={ks[i]}"
    assert torch.isfinite(logits_batch).all()
    assert max_steps == 16

    # 2) generate_direct with per-example k equals individual generate_direct calls,
    #    and per-example costs use depth = k_i.
    out_batch = generate_direct(model, exs, n_steps=ks, batch_size=2, device="cpu")
    assert out_batch["predictions"].shape == (len(exs),)
    assert out_batch["n_steps"] is None
    assert out_batch["n_steps_per_example"].tolist() == ks
    for i, (ex, k) in enumerate(zip(exs, ks)):
        out_one = generate_direct(model, [ex], n_steps=int(k), batch_size=1, device="cpu")
        assert int(out_batch["predictions"][i]) == int(out_one["predictions"][0])
        c = direct_inference_costs(len(ex["prompt"]), int(k), model.spec)
        assert out_batch["no_cache_flops"][i] == c["no_cache_flops"] == out_one["no_cache_flops"][0]
        assert out_batch["kv_cache_flops"][i] == c["kv_cache_flops"] == out_one["kv_cache_flops"][0]
        assert out_batch["no_cache_flops"][i] >= out_batch["kv_cache_flops"][i] > 0
    # costs increase with k for same prompt length class
    ex_k1 = T.build_example(7, 0, 1)
    ex_k3 = T.build_example(7, 0, 3)
    o1 = generate_direct(model, [ex_k1], n_steps=1, device="cpu")
    o3 = generate_direct(model, [ex_k3], n_steps=3, device="cpu")
    assert o3["no_cache_flops"][0] > o1["no_cache_flops"][0]

    # 3) Validation errors
    with pytest.raises(ValueError):
        generate_direct(model, exs, n_steps=[1, 2, 3], device="cpu")  # wrong length
    with pytest.raises(ValueError):
        generate_direct(model, exs, n_steps=[1, 0, 2, 3, 4, 5], device="cpu")  # non-positive loop count
    std = build_model(_spec("standard", n_layers=2)).eval()
    with pytest.raises(ValueError):
        generate_direct(std, exs[:2], n_steps=[1, 2], device="cpu")
    with pytest.raises(ValueError):
        std(torch.zeros((1, 10), dtype=torch.long), n_steps=torch.tensor([2]))


def test_evaluate_direct_adaptive_fields():
    ks = [1, 2, 3, 8, 12, 16]
    exs = [T.build_example((17 + i) % T.N_TABLES, i % 6, k) for i, k in enumerate(ks)]
    targets = np.asarray([ex["answer_value"] for ex in exs], dtype=np.int64)
    preds = targets.copy()
    preds[0] = (preds[0] + 1) % 6  # one wrong (k=1)
    ev = evaluate_direct_adaptive(exs, preds)
    assert ev["n"] == len(exs)
    assert ev["overall"] == pytest.approx(5.0 / 6.0)
    assert ev["noncoincident"].all()
    cs = ev["cycle_shortcut"]
    assert cs["t"] == "k"
    assert cs["n_examples_t_lt_k"] == 0 and cs["n_coincident_t_lt_k"] == 0
    assert cs["coincidence_rate_overall"] == 0.0 and cs["coincidence_rate_among_t_lt_k"] == 0.0
    assert cs["n_noncoincident"] == len(exs) and cs["noncoincident_accuracy"] == pytest.approx(ev["overall"])
    assert cs["oracle_shortcut_accuracy"] == 1.0
    for k_str, krow in ev["by_k"].items():
        assert krow["n_t_lt_k"] == 0 and krow["coincidence_rate"] == 0.0
        assert krow["n_noncoincident"] == krow["n"]
        assert krow["noncoincident_accuracy"] == krow["accuracy"]
    assert ev["by_k"]["1"]["accuracy"] == 0.0
    assert ev["by_k"]["16"]["accuracy"] == 1.0


def _manual_aux_loss(model, examples, traj_vals, aux_mode, aux_lambda):
    """Per-example reference calculation of the auxiliary objective."""
    final_ces = []
    aux_ces = []
    for ex, traj in zip(examples, traj_vals):
        k = int(ex["k"])
        R = int(model.num_blocks) if aux_mode == "fixed_R" else k
        ids = torch.as_tensor([ex["prompt"]], dtype=torch.long)
        trace = model.forward_trace(ids, n_steps=R)
        final_logits = trace["logits"][0, -1, :]
        final_tok = torch.tensor([T.value_token(ex["answer_value"])], dtype=torch.long)
        final_ces.append(F.cross_entropy(final_logits.unsqueeze(0), final_tok))
        ce_t = []
        for t in range(1, R + 1):
            h = trace["loop_residual"][t - 1][0, -1, :]
            logits = model.head(model.ln_f(h.unsqueeze(0)))[0]
            target_val = int(traj[min(t, k) - 1])  # x_{min(t,k)}
            ce_t.append(F.cross_entropy(logits.unsqueeze(0), torch.tensor([T.value_token(target_val)])))
        aux_ces.append(torch.stack(ce_t).mean())
    final_mean = torch.stack(final_ces).mean()
    aux_mean = torch.stack(aux_ces).mean()
    return final_mean + float(aux_lambda) * aux_mean, final_mean, aux_mean


@pytest.mark.parametrize("aux_mode", ["fixed_R", "adaptive_k"])
@pytest.mark.parametrize("aux_lambda", [0.0, 0.5, 1.0])
def test_looped_aux_loss_target_alignment_fixed_and_adaptive(aux_mode, aux_lambda):
    torch.manual_seed(22)
    model = build_model(_spec("looped", n_layers=4, max_seq_len=48)).eval()
    ks = [1, 2, 3, 4, 2]
    exs = [T.build_example((500 + 11 * i) % T.N_TABLES, i % 6, k) for i, k in enumerate(ks)]
    sdata = build_direct_samples(exs)
    samples = sdata["samples"]
    k_vals = sdata["sample_k"]
    traj_vals = sdata["sample_traj"]
    assert traj_vals == [list(ex["trajectory"]) for ex in exs]

    loss, comps = looped_aux_loss(model, samples, k_vals, traj_vals, aux_mode, aux_lambda, device="cpu")
    expected_total, expected_final, expected_aux = _manual_aux_loss(model, exs, traj_vals, aux_mode, aux_lambda)
    assert torch.isfinite(loss)
    assert float(loss.detach()) == pytest.approx(float(expected_total.detach()), abs=1e-5)
    assert comps["final_loss"] == pytest.approx(float(expected_final.detach()), abs=1e-5)
    assert comps["aux_loss"] == pytest.approx(float(expected_aux.detach()), abs=1e-5)
    # Total = CE_final + lambda * aux by construction
    assert float(loss.detach()) == pytest.approx(comps["final_loss"] + aux_lambda * comps["aux_loss"], abs=1e-6)
    # Gradient check: loss is differentiable and all parameter grads are finite
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0.0


def test_looped_aux_loss_holding_target_semantics():
    """Verify fixed_R aux targets really use x_{min(t,k)} (hold x_k for t >= k)."""
    torch.manual_seed(23)
    model = build_model(_spec("looped", n_layers=5, max_seq_len=48)).eval()
    # k=1 example whose x_1 != x_2; if the implementation wrongly used x_t for t>1,
    # the aux loss would differ.
    table = (1, 0, 2, 3, 4, 5)
    ex = T.build_example(T.table_to_id(table), 0, 1)  # x_1 = 1
    assert ex["trajectory"] == [1]
    sdata = build_direct_samples([ex])
    _, comps_fixed = looped_aux_loss(
        model, sdata["samples"], sdata["sample_k"], sdata["sample_traj"], "fixed_R", 1.0, device="cpu"
    )
    _, expected_final, expected_aux = _manual_aux_loss(model, [ex], sdata["sample_traj"], "fixed_R", 1.0)
    assert comps_fixed["final_loss"] == pytest.approx(float(expected_final.detach()), abs=1e-6)
    assert comps_fixed["aux_loss"] == pytest.approx(float(expected_aux.detach()), abs=1e-6)
    # Manually compute what the loss would be if target at t were x_t (undefined for t>k),
    # or if it were x_1 only at t=1 and x_t otherwise: compare target values directly.
    ids = torch.as_tensor([ex["prompt"]], dtype=torch.long)
    trace = model.forward_trace(ids, n_steps=5)
    ce_hold = []
    ce_wrong = []
    wrong_traj = [1, 2, 3, 4, 5]  # hypothetical x_t sequence if t>k were not held
    for t in range(1, 6):
        h = trace["loop_residual"][t - 1][0, -1, :]
        logits = model.head(model.ln_f(h.unsqueeze(0)))[0].unsqueeze(0)
        ce_hold.append(F.cross_entropy(logits, torch.tensor([T.value_token(1)])))
        ce_wrong.append(F.cross_entropy(logits, torch.tensor([T.value_token(wrong_traj[t - 1])])))
    hold_mean = float(torch.stack(ce_hold).mean().detach())
    wrong_mean = float(torch.stack(ce_wrong).mean().detach())
    assert abs(hold_mean - wrong_mean) > 1e-4  # test is discriminative
    assert comps_fixed["aux_loss"] == pytest.approx(hold_mean, abs=1e-6)


def test_aux_training_modes_smoke_and_checkpoint_variants(tmp_path):
    exs = _toy_examples(ks=(1, 2, 3, 4), n_per_k=3, seed=31)
    sdata = build_direct_samples(exs)
    samples, k_vals, traj_vals = sdata["samples"], sdata["sample_k"], sdata["sample_traj"]

    # fixed_R aux training
    set_seed(101)
    m_fixed = build_model(_spec("looped", n_layers=4))
    hist_fixed = train_model(
        m_fixed, samples, epochs=2, batch_size=6, lr=0.002, device="cpu", seed=5,
        sample_k=k_vals, sample_traj=traj_vals, aux={"mode": "fixed_R", "lambda": 1.0}, log_fn=None,
    )
    assert hist_fixed["aux"] == {"mode": "fixed_R", "lambda": 1.0} and hist_fixed["adaptive"] is False
    for rec in hist_fixed["loss_history"]:
        assert np.isfinite(rec["mean_final_loss"]) and np.isfinite(rec["mean_aux_loss"])
        assert abs(rec["mean_loss"] - (rec["mean_final_loss"] + rec["mean_aux_loss"])) < 1e-6

    # adaptive_k without aux
    set_seed(102)
    m_adapt = build_model(_spec("looped", n_layers=4))
    hist_adapt = train_model(
        m_adapt, samples, epochs=2, batch_size=6, lr=0.002, device="cpu", seed=5,
        sample_k=k_vals, adaptive=True, log_fn=None,
    )
    assert hist_adapt["adaptive"] is True and hist_adapt["aux"] is None
    assert all(np.isfinite(r["mean_loss"]) for r in hist_adapt["loss_history"])

    # adaptive_k with aux
    set_seed(103)
    m_adapt_aux = build_model(_spec("looped", n_layers=4))
    hist_adapt_aux = train_model(
        m_adapt_aux, samples, epochs=2, batch_size=6, lr=0.002, device="cpu", seed=5,
        sample_k=k_vals, sample_traj=traj_vals, aux={"mode": "adaptive_k", "lambda": 1.0}, log_fn=None,
    )
    assert hist_adapt_aux["adaptive"] is True and hist_adapt_aux["aux"] == {"mode": "adaptive_k", "lambda": 1.0}
    for rec in hist_adapt_aux["loss_history"]:
        assert np.isfinite(rec["mean_final_loss"]) and np.isfinite(rec["mean_aux_loss"])

    # checkpoint save/load preserves variant state and extra metadata
    ckpt = tmp_path / "looped_adaptive_aux__s0.pt"
    extra = {
        "cond": {"id": "looped_adaptive_aux", "arch": "looped_adaptive_aux", "eval_mode": "adaptive_k",
                 "training_mode": "aux_adaptive", "aux": {"mode": "adaptive_k", "lambda": 1.0}},
        "seed": 20261234,
    }
    save_checkpoint(ckpt, m_adapt_aux, "looped_adaptive_aux", extra=extra)
    loaded, payload = load_checkpoint(ckpt, device="cpu")
    assert payload["condition_id"] == "looped_adaptive_aux"
    assert payload["extra"]["cond"]["arch"] == "looped_adaptive_aux"
    assert payload["extra"]["cond"]["aux"]["lambda"] == 1.0
    assert loaded.spec == m_adapt_aux.spec
    for k in m_adapt_aux.state_dict():
        assert torch.equal(loaded.state_dict()[k], m_adapt_aux.state_dict()[k])
    # loaded variant handles per-row loop counts up to 16 at eval
    eval_exs = [T.build_example(3, 0, 3), T.build_example(4, 1, 16)]
    o1 = generate_direct(m_adapt_aux.eval(), eval_exs, n_steps=[3, 16], device="cpu")
    o2 = generate_direct(loaded, eval_exs, n_steps=[3, 16], device="cpu")
    assert np.array_equal(o1["predictions"], o2["predictions"])
    assert np.array_equal(o1["no_cache_flops"], o2["no_cache_flops"])

    # invalid combinations
    with pytest.raises(ValueError):
        train_model(m_fixed, samples, epochs=1, batch_size=6, lr=0.002, device="cpu", seed=1, sample_k=k_vals, aux={"mode": "fixed_R"}, log_fn=None)
    with pytest.raises(ValueError):
        train_model(m_fixed, samples, epochs=1, batch_size=6, lr=0.002, device="cpu", seed=1, sample_k=k_vals, sample_traj=traj_vals, aux={"mode": "bogus"}, log_fn=None)
    with pytest.raises(ValueError):
        train_model(m_fixed, samples, epochs=1, batch_size=6, lr=0.002, device="cpu", seed=1, sample_k=k_vals, adaptive=True, sample_traj=traj_vals, aux={"mode": "fixed_R"}, hrt={"r_train_max": 4}, log_fn=None)
    std = build_model(_spec("standard", n_layers=2))
    with pytest.raises(ValueError):
        train_model(std, samples, epochs=1, batch_size=6, lr=0.002, device="cpu", seed=1, sample_k=k_vals, sample_traj=traj_vals, aux={"mode": "fixed_R"}, log_fn=None)
    with pytest.raises(ValueError):
        looped_aux_loss(m_fixed, samples[:2], k_vals[:2], [[0], [0]], "bogus", 1.0)
