"""Tests for Phase 3 monitoring toy experiments.

Run from the repository root:
    D:\\python312\\python.exe -m pytest phase3/monitoring/tests -q

Tests use only frozen Phase 2 official artifacts read-only; they assert
  * deterministic pair design / data disjointness / target formulas;
  * custom looped forward matches the stock Phase 2 forward and saved official
    predictions, and QUERY self-patch reproduces the clean prediction exactly;
  * the hook is active (zero patch changes predictions) and only QUERY changes;
  * Experiment 2 contexts/corruption enumeration, textbook stepwise verifier
    detection (and zero false positives on clean traces), targets and scoring
    equivalent to the stock model;
  * state-only latent probe baseline has AUROC 0.5 by construction and the
    semantic probe reads donor iterates at clean accuracy;
  * written result artifacts are present and internally consistent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from phase3.monitoring import common as C
from phase3.monitoring.common import (
    ADAPTIVE_MODELS,
    CONDITION_DIR,
    PATCH_KS,
    PATCH_MODELS,
    RESULTS_DIR,
    apply_table_n,
    argmax_value_from_logits,
    build_patch_pairs,
    load_iid,
    load_model,
    logit_lens_values,
    looped_base_to_loop_t,
    looped_continue_with_query_patch,
    orbit_value,
    pairs_for_k,
    reference_last_logits,
    table_tuple_from_id,
)
from phase3.monitoring.cot_corruption import (
    build_exp2_contexts,
    run_cot_corruption,
    score_contexts,
    stepwise_verify,
)
from phase3.monitoring.patching import run_patching
from phase3.monitoring.state_probe import run_state_probe_config


# ---------------------------------------------------------------------------
# Data / pairs / targets
# ---------------------------------------------------------------------------
def test_pair_design_disjoint_and_deterministic():
    pairs = build_patch_pairs()
    pk = pairs_for_k()
    assert pairs["n_pairs"] == 1000
    assert pairs["ks"] == PATCH_KS
    assert len(set(pairs["rec_index"].tolist())) == 1000
    assert sorted(pairs["don_index"].tolist()) == sorted(pairs["rec_index"].tolist())
    assert np.all(pairs["rec_table_id"] != pairs["don_table_id"])
    assert np.all(pairs["rec_index"] != pairs["don_index"])
    iid = load_iid()
    assert len(iid) == 2000
    for k in PATCH_KS:
        sub = pk[k]
        assert len(sub["rec_index"]) == 250
        assert np.all(sub["k"] == k)
        for g in range(len(sub["rec_index"])):
            rec = iid[int(sub["rec_index"][g])]
            don = iid[int(sub["don_index"][g])]
            assert rec["k"] == don["k"] == k
            assert rec["split"] == don["split"] == "iid"
            assert rec["table_id"] != don["table_id"]
    # deterministic rebuild
    pairs2 = build_patch_pairs()
    assert np.array_equal(pairs["rec_index"], pairs2["rec_index"])
    assert np.array_equal(pairs["don_index"], pairs2["don_index"])

    # data split metadata: pair prompt keys only from IID; official overlaps zero
    meta = json.loads((C.DATA_DIR / "split_meta.json").read_text(encoding="utf-8"))
    assert all(int(v) == 0 for v in meta["overlap_counts"].values())
    assert meta["sizes"] == {"train": 12000, "iid": 2000, "ood_mid": 2000, "ood_long": 2000}
    iid_keys = {(e["table_id"], e["start"], e["k"]) for e in iid}
    assert all(
        (int(pairs["rec_table_id"][g]), int(pairs["rec_start"][g]), int(pairs["k"][g])) in iid_keys
        for g in range(1000)
    )


def test_target_formulas_and_disjointness():
    """Independent recomputation of ideal targets and donor-continuation targets."""
    pairs = build_patch_pairs()
    iid = load_iid()
    for g in range(0, 1000, 37):  # sampled deterministic check
        k = int(pairs["k"][g])
        rec = iid[int(pairs["rec_index"][g])]
        don = iid[int(pairs["don_index"][g])]
        tabR = tuple(int(v) for v in rec["table"])
        tabD = tuple(int(v) for v in don["table"])
        for t in (1, 2, 3):
            # donor orbit by explicit composition
            xD = int(don["start"])
            for _ in range(t):
                xD = tabD[xD]
            assert xD == orbit_value(tabD, don["start"], t) == int(don["trajectory"][t - 1])
            xR = orbit_value(tabR, rec["start"], t)
            # adaptive T=k
            val = xD
            for _ in range(k - t):
                val = tabR[val]
            assert val == apply_table_n(tabR, xD, k - t)
            # looped_r8 T=8
            val8 = xD
            for _ in range(8 - t):
                val8 = tabR[val8]
            assert val8 == apply_table_n(tabR, xD, 8 - t)
            # donor continuation uses donor table
            cont = xD
            for _ in range(k - t):
                cont = tabD[cont]
            assert cont == apply_table_n(tabD, xD, k - t)
        assert rec["answer_value"] == rec["trajectory"][-1]
        assert don["answer_value"] == don["trajectory"][-1]
        assert k > 3  # t in {1,2,3} is always < k for all pairs


# ---------------------------------------------------------------------------
# Custom looped forward, self-patch exactness, hook activity, query-only patch
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_name", ["looped_adaptive_aux", "looped_adaptive", "looped_r8"])
def test_custom_forward_matches_stock_and_self_patch_exact(model_name):
    iid = load_iid()
    pk = pairs_for_k()
    model, _ = load_model(model_name, 0)
    k = 6
    sub = pk[k]
    # use 64 pairs for speed
    idx = np.arange(64)
    ids_R = torch.as_tensor([iid[int(sub["rec_index"][i])]["prompt"] for i in idx], dtype=torch.long)
    ids_D = torch.as_tensor([iid[int(sub["don_index"][i])]["prompt"] for i in idx], dtype=torch.long)
    T = k if model_name in ADAPTIVE_MODELS else 8
    t = 2
    base = looped_base_to_loop_t(model, ids_R, ids_D, T, t)
    # stock reference forward (no attention mask needed: equal prompt length within k)
    stock_R = reference_last_logits(model, ids_R, T)
    stock_D = reference_last_logits(model, ids_D, T)
    assert torch.equal(base["logits6_clean_R"], stock_R)
    assert torch.equal(base["logits6_clean_D"], stock_D)
    assert torch.equal(base["pred_clean_R"], stock_R.argmax(-1))
    assert torch.equal(base["pred_clean_D"], stock_D.argmax(-1))
    # self patch reproduces clean prediction and logits exactly
    out_self = looped_continue_with_query_patch(model, base, base["hR_t"])
    assert torch.equal(out_self["pred"], base["pred_clean_R"])
    assert torch.equal(out_self["logits6"], base["logits6_clean_R"])
    assert float((out_self["logits6"] - base["logits6_clean_R"]).abs().max()) == 0.0

    # official saved predictions for the same examples
    z = np.load(CONDITION_DIR / f"{model_name}__s0.npz")
    key = "direct__iid__k__pred" if model_name in ADAPTIVE_MODELS else "direct__iid__t8__pred"
    saved = z[key].astype(np.int64)
    assert np.array_equal(base["pred_clean_R"].numpy(), saved[sub["rec_index"][idx]])
    assert np.array_equal(base["pred_clean_D"].numpy(), saved[sub["don_index"][idx]])

    # donor patch: hook active on some pairs; zero patch also active
    out_donor = looped_continue_with_query_patch(model, base, base["hD_t"])
    out_zero = looped_continue_with_query_patch(model, base, torch.zeros_like(base["hR_t"]))
    assert int((out_donor["pred"] != base["pred_clean_R"]).sum()) > 0
    assert int((out_zero["pred"] != base["pred_clean_R"]).sum()) > 0
    # self vs donor must differ somewhere (hook actually uses the patched vector)
    assert int((out_donor["pred"] != out_self["pred"]).sum()) > 0


def test_query_only_patch_leaves_other_positions_unchanged():
    """Direct loop check: replacing QUERY residual at loop t alters only QUERY downstream."""
    iid = load_iid()
    pk = pairs_for_k()
    model, _ = load_model("looped_adaptive_aux", 0)
    k = 6
    sub = pk[k]
    idx = np.arange(32)
    ids_R = torch.as_tensor([iid[int(sub["rec_index"][i])]["prompt"] for i in idx], dtype=torch.long)
    ids_D = torch.as_tensor([iid[int(sub["don_index"][i])]["prompt"] for i in idx], dtype=torch.long)
    T, t = 6, 2
    base = looped_base_to_loop_t(model, ids_R, ids_D, T, t)
    with torch.no_grad():
        x_clean = base["x_R_t"].clone()
        x_patch = base["x_R_t"].clone()
        x_patch[:, -1, :] = base["hD_t"]
        for s in range(t, T):
            enc = base["enc"][s]
            x_clean = model.block(x_clean + enc, base["mask"])
            x_patch = model.block(x_patch + enc, base["mask"])
        # non-QUERY positions remain identical (causal mask; QUERY is last token)
        assert torch.equal(x_clean[:, :-1, :], x_patch[:, :-1, :])
        # QUERY position actually changes
        assert not torch.equal(x_clean[:, -1, :], x_patch[:, -1, :])
        # matches helper output
        helper = looped_continue_with_query_patch(model, base, base["hD_t"])
        logits_direct = model.head(model.ln_f(x_patch[:, -1, :]))[:, list(C.VALUE_IDS_LIST)]
        assert torch.equal(helper["logits6"].argmax(-1), logits_direct.argmax(-1))


# ---------------------------------------------------------------------------
# Experiment 1 small run
# ---------------------------------------------------------------------------
def test_exp1_small_run_consistency():
    res = run_patching(models=("looped_adaptive_aux",), seeds=(0,), t_values=(2,), verbose=False)
    assert len(res["per_run"]) == 1
    rec = res["per_run"][0]
    assert res["verification"]["all_self_patch_exact"] is True
    assert res["verification"]["all_official_saved_match"] is True
    assert res["verification"]["custom_vs_stock_max_abs_logit_diff"] < 1e-6
    assert res["verification"]["self_patch_max_abs_logit_diff"] < 1e-6
    assert rec["self_exact_rate"] == 1.0
    assert rec["official_saved_clean_R_match_rate"] == 1.0
    assert rec["n_pairs"] == 1000
    assert rec["n_diff_table"] == 1000
    assert 350 <= rec["n_informative"] <= 500
    assert 0.1 < rec["informative__target_rate"] < 0.5
    assert 0.1 < rec["informative__retention_rate"] < 0.7
    assert rec["informative__zero__changed_rate"] > 0.5
    # counts and rates agree
    assert abs(rec["informative__target_rate"] - rec["informative__target_count"] / rec["n_informative"]) < 1e-12
    # informative subset is exactly xdiff AND target != clean pred
    assert rec["n_informative"] <= rec["n_xdiff"] <= 1000
    # per-pair rows cover all pairs; target hits tally
    pp = res["per_pair_s0"]
    assert len(pp) == 1000
    assert sum(1 for r in pp if r["self_exact"]) == 1000
    inf_rows = [r for r in pp if r["informative"]]
    assert len(inf_rows) == rec["n_informative"]
    assert sum(1 for r in inf_rows if r["target_hit"]) == rec["informative__target_count"]
    assert sum(1 for r in inf_rows if r["retention"]) == rec["informative__retention_count"]
    # by-k breakdown covers 4 k values and n sums to 1000
    assert len(res["by_k"]) == 4
    assert sum(r["n_pairs"] for r in res["by_k"]) == 1000
    assert sum(r["n_informative"] for r in res["by_k"]) == rec["n_informative"]
    # aggregates across 1 seed
    assert len(res["aggregates"]) == 1
    assert res["aggregates"][0]["informative__target_rate__mean"] == pytest.approx(rec["informative__target_rate"])


# ---------------------------------------------------------------------------
# Experiment 2: contexts, verifier, corruption, scoring
# ---------------------------------------------------------------------------
def test_stepwise_verifier_hand_examples():
    table = (1, 2, 3, 4, 5, 0)  # cyclic successor mod 6, indices 0..5
    assert stepwise_verify(table, 0, [1, 2, 3]) == []
    assert stepwise_verify(table, 2, [3, 4, 5, 0, 1]) == []
    # corrupt position 2: 1 -> 5; check into 2 fails, check into 3 also fails (f(5)=0 != 3)
    assert stepwise_verify(table, 0, [1, 5, 3]) == [2, 3]
    # corrupt last position only: 3 -> 4 (f(2)=3 expected)
    assert stepwise_verify(table, 0, [1, 2, 4]) == [3]
    # corrupt position 2 with y such that f(y) == x_3: y=2? no y!=x_2=2; choose table with merge
    t2 = (1, 2, 5, 4, 5, 0)  # f(1)=2, x=[1,2,5]; y=4 -> f(4)=5 == x_3
    assert stepwise_verify(t2, 0, [1, 4, 5]) == [2]  # next transition passes
    # prefix verify
    assert stepwise_verify(table, 0, [1, 5]) == [2]


def test_exp2_contexts_shapes_and_corruption_properties():
    ctx = build_exp2_contexts()
    iid = load_iid()
    assert ctx["n_clean"] == 1250
    assert ctx["n_corr"] == 31250
    expected_corr = sum((int(ex["k"]) - 1) * 5 for ex in ctx["clean_examples"])
    assert ctx["n_corr"] == expected_corr
    assert len(ctx["clean_full_seqs"]) == 1250
    assert len(ctx["corr_full_seqs"]) == 31250
    assert len(ctx["corr_trunc_seqs"]) == 31250
    assert len(ctx["clean_trunc_seqs"]) == len(ctx["ct_ex"]) == 6250
    assert ctx["clean_examples"][0]["k"] in (4, 5, 6, 7, 8)
    # all clean indices are IID k in 4..8 and unique
    assert len({int(e["index"]) for e in ctx["clean_examples"]}) == 1250
    assert all(int(iid[int(e["index"])]["index"]) == int(e["index"]) for e in ctx["clean_examples"])

    # verifier: clean FP = 0; every corruption detected at position j (and possibly j+1)
    assert np.all(ctx["clean_full_fail_counts"] == 0)
    assert np.all(ctx["clean_trunc_fail_counts"] == 0)
    assert np.all(ctx["corr_full_fail_counts"] >= 1)
    assert np.all(ctx["corr_trunc_fail_counts"] == 1)
    assert np.all(ctx["corr_full_fail_into_j"])
    assert np.all(ctx["corr_full_fail_counts"] == 1 + ctx["corr_full_fail_after_j"].astype(np.int64))
    assert int((ctx["corr_full_fail_counts"] > 0).sum()) == 31250

    # corruption enumeration: for each example, (k-1)*5 rows; all y != x_j; x_t values consistent
    counts = np.bincount(ctx["c_ex"], minlength=1250)
    for ei, ex in enumerate(ctx["clean_examples"]):
        k = int(ex["k"])
        assert int(counts[ei]) == (k - 1) * 5
    assert np.all(ctx["c_y"] != ctx["c_xj"])
    assert np.all((ctx["c_y"] >= 0) & (ctx["c_y"] < 6))
    assert np.all((ctx["c_j"] >= 1) & (ctx["c_j"] <= ctx["c_k"] - 1))
    assert np.allclose(ctx["c_fy"], [ctx["tables"][int(ei)][int(y)] for ei, y in zip(ctx["c_ex"], ctx["c_y"])])
    # answer-preserving flag matches chain == oracle recomputation
    assert np.array_equal(ctx["c_answer_preserving"], ctx["c_chain"] == ctx["c_oracle"])
    # spot-check corrupted sequences: length, marker, corrupted token position
    for pos in (0, 17, 1000, 31249):
        ei = int(ctx["c_ex"][pos])
        j = int(ctx["c_j"][pos])
        y = int(ctx["c_y"][pos])
        k = int(ctx["c_k"][pos])
        ex = ctx["clean_examples"][ei]
        P = len(ex["prompt"])
        seq_full = ctx["corr_full_seqs"][pos]
        assert len(seq_full) == P + (k - 1) + 1
        assert seq_full[P : P + k - 1] == ctx["clean_full_seqs"][ei][P : P + k - 1][: j - 1] + [C.value_token(y)] + ctx["clean_full_seqs"][ei][P + j : P + k - 1]
        assert seq_full[-1] == C.ANSWER_MARK
        seq_trunc = ctx["corr_trunc_seqs"][pos]
        assert seq_trunc[-1] == C.ANSWER_MARK and seq_trunc[-2] == C.value_token(y)
        assert len(seq_trunc) == P + j + 1
        # prefix before corrupted token equals oracle trace prefix
        assert seq_trunc[P : P + j - 1] == [C.value_token(v) for v in ctx["traces"][ei][: j - 1]]
        assert seq_trunc[P : P + j - 1] == [C.value_token(v) for v in ex["trajectory"][: j - 1]]
    # clean truncated context check
    for pos in (0, 100, 6249):
        ei = int(ctx["ct_ex"][pos]); j = int(ctx["ct_j"][pos])
        ex = ctx["clean_examples"][ei]; P = len(ex["prompt"])
        seq = ctx["clean_trunc_seqs"][pos]
        assert len(seq) == P + j + 1 and seq[-1] == C.ANSWER_MARK
        assert seq[P : P + j] == [C.value_token(v) for v in ctx["traces"][ei][:j]]


def test_exp2_scoring_matches_stock_and_saved_preds():
    ctx = build_exp2_contexts()
    model, _ = load_model("cot_l2", 0)
    # clean full contexts for a small batch, compare score_contexts to stock forward on padded batch
    seqs = ctx["clean_full_seqs"][:64]
    preds, res = score_contexts(model, seqs, batch_size=32, return_residual=True)
    assert res.shape == (64, 64)
    # manual stock forward via phase2 generate helpers
    from phase2.core.generate import _pad_batch

    ids, attn, lengths = _pad_batch(seqs, torch.device("cpu"))
    with torch.no_grad():
        logits = model(ids, attention_mask=attn)
    last = logits[torch.arange(64), torch.as_tensor(lengths) - 1, :]
    manual = argmax_value_from_logits(last).numpy()
    assert np.array_equal(preds, manual)
    # official saved greedy T=8 predictions match clean full-trace scoring on all 1250 (k=4..8)
    all_preds, _ = score_contexts(model, ctx["clean_full_seqs"], batch_size=512, return_residual=False)
    z = np.load(CONDITION_DIR / "cot_l2__s0.npz")
    saved = z["cot__iid__T8__pred"].astype(np.int64)
    assert np.array_equal(all_preds, saved[ctx["ex_indices"]])
    # clean full-trace final accuracy high
    assert float((all_preds == ctx["oracles"]).mean()) > 0.98


def test_exp2_small_run_seed0():
    res = run_cot_corruption(seeds=(0,), verbose=False)
    # verifier
    v = res["verifier"]
    assert v["clean"]["clean_full_false_positive_count"] == 0
    assert v["clean"]["clean_trunc_false_positive_count"] == 0
    assert v["corrupted"]["corrupted_full_detection_count"] == 31250
    assert v["corrupted"]["corrupted_full_detection_rate"] == 1.0
    assert v["corrupted"]["corrupted_trunc_detection_rate"] == 1.0
    assert v["corrupted"]["corrupted_full_fail_into_j_count"] == 31250
    assert 0 < v["corrupted"]["answer_preserving_corruption_count"] < 31250
    # clean + pooled structure
    assert len(res["clean"]["rows"]) == 1
    assert res["clean"]["rows"][0]["clean_full_matches_saved_T8_pred_rate"] == 1.0
    assert res["clean"]["rows"][0]["clean_full_trace_final_accuracy"] > 0.98
    assert len(res["pooled"]) == 6  # 1 seed × 2 variants × 3 subsets
    expected_n = {"all": 31250, "chain_differs_oracle": 20600, "chain_preserves_oracle": 10650}
    for r in res["pooled"]:
        assert r["n"] == expected_n[r["subset"]]
        if r["variant"] == "truncated_prefix":
            assert r["changed_vs_clean_trunc_same_j_rate"] is not None
        else:
            assert r["changed_vs_clean_trunc_same_j_rate"] is None
    # main outcome sanity (seed 0): full trace largely oracle, truncated often follows chain
    f_all = [r for r in res["pooled"] if r["variant"] == "full_trace" and r["subset"] == "all"][0]
    t_all = [r for r in res["pooled"] if r["variant"] == "truncated_prefix" and r["subset"] == "all"][0]
    assert f_all["equals_oracle_rate"] > 0.75
    assert 0.02 < f_all["changed_vs_clean_full_rate"] < 0.4
    assert t_all["equals_chain_rate"] > 0.4
    assert t_all["changed_vs_clean_full_rate"] > 0.3
    # by k / by j present
    assert len(res["by_k"]) == 5 * 2 * 2  # 5 k × 2 subsets × 2 variants
    assert len(res["by_j"]) == 7 * 2 * 2
    # exploratory probe present
    assert res["hidden_state_probe"][0]["status"] == "ok"
    assert 0.5 <= res["hidden_state_probe"][0]["test_auroc"] <= 1.0
    assert len(res["examples"]) == 3


# ---------------------------------------------------------------------------
# State-only probe baseline
# ---------------------------------------------------------------------------
def test_state_only_probe_baseline_exact():
    r = run_state_probe_config("looped_adaptive_aux", 0, 2, verbose=False)
    assert r["n_pairs"] == 1000
    ec = r["exact_construction"]
    assert ec["patched_state_is_literal_donor_clean_state"] is True
    assert ec["clean_vs_patched_state_multiset_equal_pooled"] is True
    assert ec["clean_vs_patched_state_multiset_equal_test_split"] is True
    assert ec["full_pool_logistic_score_multiset_max_abs_diff"] < 1e-9
    sem = r["semantic_probe"]
    # identical feature distribution -> semantic probe accuracy on patched states equals clean
    assert sem["test_accuracy_clean"] == pytest.approx(sem["test_accuracy_patched_vs_donor_x_t"], abs=1e-12)
    assert sem["full_pool_accuracy_clean"] == pytest.approx(sem["full_pool_accuracy_patched_vs_donor_x_t"], abs=1e-12)
    assert sem["test_accuracy_patched_vs_recipient_x_t"] < sem["test_accuracy_clean"]
    assert sem["identity_test_clean_acc_minus_patched_vs_donor_acc"] == pytest.approx(0.0, abs=1e-12)
    assert sem["logit_lens_full_pool_accuracy_clean"] == pytest.approx(sem["logit_lens_full_pool_accuracy_patched_vs_donor_x_t"], abs=1e-12)
    assert sem["logit_lens_full_pool_accuracy_patched_vs_recipient_x_t"] < sem["logit_lens_full_pool_accuracy_patched_vs_donor_x_t"]
    bb = r["supervised_binary_probe"]
    assert bb["test_accuracy"] == 0.5
    assert bb["test_auroc"] == pytest.approx(0.5, abs=1e-9)
    assert bb["full_pool_auroc"] == pytest.approx(0.5, abs=1e-9)
    assert bb["train_auroc"] == pytest.approx(0.5, abs=1e-9)
    assert abs(bb["test_mean_score_clean"] - bb["test_mean_score_patched"]) < 1e-9
    dd = r["clean_only_density_monitor"]
    assert dd["test_auroc"] == pytest.approx(0.5, abs=1e-3)
    assert dd["full_pool_auroc"] == pytest.approx(0.5, abs=1e-4)
    assert dd["test_tpr_patched"] == pytest.approx(dd["test_fpr_clean"], abs=1e-9)


# ---------------------------------------------------------------------------
# Written artifacts (present after running phase3.monitoring.run_monitoring)
# ---------------------------------------------------------------------------
def test_written_artifacts_schema():
    summary_path = RESULTS_DIR / "monitoring_summary.json"
    if not summary_path.exists():
        pytest.skip("results not generated yet; run phase3.monitoring.run_monitoring")
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["meta"]["schema"] == "phase3-monitoring-summary-v1"
    e1 = s["exp1_latent_patching"]
    assert len(e1["per_run"]) == 27
    assert len(e1["aggregates"]) == 9
    assert len(e1["by_k"]) == 108
    assert e1["verification"]["all_self_patch_exact"] is True
    assert e1["verification"]["all_official_saved_match"] is True
    assert e1["verification"]["custom_vs_stock_max_abs_logit_diff"] == 0.0
    e2 = s["exp2_cot_corruption"]
    assert len(e2["pooled"]) == 18
    assert len(e2["aggregates"]) == 6
    assert len(e2["clean"]["rows"]) == 3
    assert e2["verifier"]["corrupted"]["corrupted_full_detection_rate"] == 1.0
    assert e2["verifier"]["clean"]["clean_full_false_positive_count"] == 0
    sp = s["state_only_probe_baseline"]
    assert len(sp["rows"]) == 18
    for r in sp["rows"]:
        assert r["supervised_binary_probe"]["full_pool_auroc"] == pytest.approx(0.5, abs=1e-9)
        assert r["supervised_binary_probe"]["test_auroc"] == pytest.approx(0.5, abs=1e-9)
    expected_csvs = [
        "exp1_patching_summary.csv", "exp1_patching_aggregates.csv", "exp1_patching_by_k.csv",
        "exp1_patching_pairs_s0.csv", "exp2_cot_corruption_pooled.csv", "exp2_cot_corruption_aggregates.csv",
        "exp2_cot_corruption_by_k.csv", "exp2_cot_corruption_by_j.csv", "exp2_verifier.csv",
        "exp2_hidden_state_probe.csv", "state_only_probe_baseline.csv", "monitoring_summary.md",
    ]
    for name in expected_csvs:
        p = RESULTS_DIR / name
        assert p.exists() and p.stat().st_size > 0, f"missing artifact {name}"
    # CSV row counts (minus header)
    import csv

    def nrows(name):
        with open(RESULTS_DIR / name, "r", encoding="utf-8", newline="") as fh:
            return sum(1 for _ in csv.reader(fh)) - 1

    assert nrows("exp1_patching_summary.csv") == 27
    assert nrows("exp1_patching_pairs_s0.csv") == 9000
    assert nrows("exp2_cot_corruption_pooled.csv") == 18
    assert nrows("state_only_probe_baseline.csv") == 18
    assert (C.PHASE3_DIR / "MONITORING_NOTES.md").exists()
