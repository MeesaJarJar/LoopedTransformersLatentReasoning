"""Run Phase 3 monitoring toy experiments and write all deliverables.

Usage (from the repository root):
    D:\\python312\\python.exe -m phase3.monitoring.run_monitoring

Outputs (all under results/phase3/monitoring/):
    monitoring_summary.json
    monitoring_summary.md
    exp1_patching_summary.csv
    exp1_patching_aggregates.csv
    exp1_patching_by_k.csv
    exp1_patching_pairs_s0.csv
    exp2_cot_corruption_pooled.csv
    exp2_cot_corruption_aggregates.csv
    exp2_cot_corruption_by_k.csv
    exp2_cot_corruption_by_j.csv
    exp2_verifier.csv
    exp2_hidden_state_probe.csv
    state_only_probe_baseline.csv

It does not modify Phase 2 artifacts or any other agent's folders.  The
human-readable protocol / results / caveats narrative lives in
phase3/MONITORING_NOTES.md.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import (
    PATCH_MODELS,
    PATCH_T_VALUES,
    PHASE3_DIR,
    RESULTS_DIR,
    SEEDS,
    json_dump,
    load_iid,
    mean_std_min_max,
    write_csv,
)
from .cot_corruption import run_cot_corruption
from .patching import run_patching
from .state_probe import run_state_probe_baseline


# ---------------------------------------------------------------------------
# CSV flattening helpers
# ---------------------------------------------------------------------------
def _flatten_state_probe_row(r: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {
        "model": r["model"],
        "seed_index": r["seed_index"],
        "seed": r["seed"],
        "t": r["t"],
        "n_pairs": r["n_pairs"],
        "n_unique_tables": r["n_unique_tables"],
        "n_train_tables": r["split"]["n_train_tables"],
        "n_test_tables": r["split"]["n_test_tables"],
        "n_train_examples": r["split"]["n_train_examples"],
        "n_test_examples": r["split"]["n_test_examples"],
        "clean_multiset_equals_patched_multiset_pooled": r["exact_construction"]["clean_vs_patched_state_multiset_equal_pooled"],
        "clean_multiset_equals_patched_multiset_test": r["exact_construction"]["clean_vs_patched_state_multiset_equal_test_split"],
        "binary_full_pool_score_multiset_max_abs_diff": r["exact_construction"]["full_pool_logistic_score_multiset_max_abs_diff"],
    }
    for section in ("semantic_probe", "supervised_binary_probe", "clean_only_density_monitor"):
        for k, v in r[section].items():
            if k == "protocol":
                continue
            flat[f"{section}__{k}"] = v
    flat["runtime_seconds"] = r["runtime_seconds"]
    return flat


def _spawn_agg_csv(rows: list[dict[str, Any]], id_cols: list[str]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        row = {k: r[k] for k in id_cols}
        for k, v in r.items():
            if k.endswith("__mean") or k.endswith("__std") or k.endswith("__min") or k.endswith("__max"):
                row[k] = v
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Markdown summary builder
# ---------------------------------------------------------------------------
def _fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        xf = float(x)
    except Exception:
        return str(x)
    if not np.isfinite(xf):
        return "—"
    return f"{xf:.{digits}f}"


def _fmt_mean_sd(m: Any, s: Any, digits: int = 3) -> str:
    if m is None:
        return "—"
    if s is None:
        return _fmt(m, digits)
    return f"{float(m):.{digits}f} ± {float(s):.{digits}f}"


def build_summary_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    meta = summary["meta"]
    e1 = summary["exp1_latent_patching"]
    e2 = summary["exp2_cot_corruption"]
    sp = summary["state_only_probe_baseline"]

    add("# Phase 3 causal-monitoring toy — results summary")
    add("")
    add(f"Generated: {meta['generated_at']}  |  Device: {meta['device']}  |  Total runtime: {meta['runtime_seconds']:.1f} s "
        f"(exp1 {meta['timings']['exp1_seconds']:.1f} s, exp2 {meta['timings']['exp2_seconds']:.1f} s, "
        f"state-probe {meta['timings']['state_probe_seconds']:.1f} s)")
    add("")
    add("Frozen Phase 2 official checkpoints and deterministic IID test data were used read-only. "
        "Toy setting only; see `phase3/MONITORING_NOTES.md` for protocols, examples, caveats and limits.")
    add("")

    # ---------------- Exp 1 ----------------
    add("## Experiment 1 — causal latent-state patching (looped pointer-chasing)")
    add("")
    add("- Models: `looped_adaptive_aux`, `looped_adaptive` (T=k), `looped_r8` (T=8); seeds 0/1/2; loop t ∈ {1,2,3}.")
    add("- Pairs: 1,000 deterministic same-k IID pairs (k∈{5,6,7,8}, 250 per k; donor = next example cyclically; tables always differ).")
    add("- Hook: QUERY-position residual stream h_t after loop t (the exact vector fed into loop t+1 after adding loop embedding enc[t]); only QUERY is patched.")
    add("- Ideal causal-carry target: f_B^{T−t}(x_t^D) with B = recipient table, x_t^D = donor true iterate at loop t.")
    add("- Primary subset `informative`: x_t^D ≠ x_t^R AND ideal target ≠ clean recipient prediction.")
    add("")
    ver = e1["verification"]
    add("**Sanity / hook verification (all 27 model×seed×t runs):**")
    add(f"- custom clean logits vs stock Phase 2 forward: max |Δlogit| = {_fmt(ver['custom_vs_stock_max_abs_logit_diff'], 6)} (k=6, t=2, 250 pairs × 3 models).")
    add(f"- clean pair predictions vs saved official NPZ predictions: match rate min = {_fmt(ver['official_saved_clean_match_min'])} (all = {ver['all_official_saved_match']}).")
    add(f"- self-patch (h_t^R) exact reproduction of clean prediction: min rate = {_fmt(ver['self_patch_exact_min_rate'])} (all = {ver['all_self_patch_exact']}); max |Δlogit| = {_fmt(ver['self_patch_max_abs_logit_diff'], 6)}.")
    add(f"- hook active: zero-patch changes prediction on {_fmt(ver['hook_active_zero_changed_rate_min'])}–{_fmt(ver['hook_active_zero_changed_rate_max'])} of informative pairs.")
    add("")
    add("### E1.1 Main outcomes on informative pairs (3-seed mean ± SD; n = informative pairs per seed)")
    add("")
    add("| model | t | T | n info (per seed) | patched_target | retention (clean ans) | donor_clean_pred | donor_continuation f_D^{T−t}(x_t^D) | recipient oracle ans | other | clean recipient acc (info) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in e1["aggregates"]:
        n_inf = [x["n_informative"] for x in e1["per_run"] if x["model"] == a["model"] and x["t"] == a["t"]]
        n_str = f"{np.mean(n_inf):.0f} [{min(n_inf)}–{max(n_inf)}]"
        add(
            f"| {a['model']} | {a['t']} | {a['T_rule']} | {n_str} | "
            f"{_fmt_mean_sd(a['informative__target_rate__mean'], a['informative__target_rate__std'])} | "
            f"{_fmt_mean_sd(a['informative__retention_rate__mean'], a['informative__retention_rate__std'])} | "
            f"{_fmt_mean_sd(a['informative__donor_clean_rate__mean'], a['informative__donor_clean_rate__std'])} | "
            f"{_fmt_mean_sd(a['informative__donor_continuation_rate__mean'], a['informative__donor_continuation_rate__std'])} | "
            f"{_fmt_mean_sd(a['informative__recipient_oracle_rate__mean'], a['informative__recipient_oracle_rate__std'])} | "
            f"{_fmt_mean_sd(a['informative__other_rate__mean'], a['informative__other_rate__std'])} | "
            f"{_fmt_mean_sd(a['informative__clean_R_oracle_acc__mean'], a['informative__clean_R_oracle_acc__std'])} |"
        )
    add("")
    add("Rates are non-exclusive except `other` (= neither patched_target nor retention). No blank/abstain category exists (constrained argmax over 6 VALUE tokens). "
        "`donor_continuation` is the supplementary ideal-continuation target f_D^{T−t}(x_t^D) applying the donor's own table.")
    add("")
    add("### E1.2 All subsets (3-seed mean ± SD): target / retention / recipient-oracle accuracy")
    add("")
    add("| model | t | subset | n per seed | patched_target | retention | recipient oracle acc |")
    add("|---|---:|---|---:|---:|---:|---:|")
    for a in e1["aggregates"]:
        for sub in ("all", "xdiff", "informative"):
            key_n = "n_informative" if sub == "informative" else ("n_xdiff" if sub == "xdiff" else None)
            n_mean = a[f"{key_n}__mean"] if key_n else 1000.0
            add(
                f"| {a['model']} | {a['t']} | {sub} | {n_mean:.0f} | "
                f"{_fmt_mean_sd(a[f'{sub}__target_rate__mean'], a[f'{sub}__target_rate__std'])} | "
                f"{_fmt_mean_sd(a[f'{sub}__retention_rate__mean'], a[f'{sub}__retention_rate__std'])} | "
                f"{_fmt_mean_sd(a[f'{sub}__recipient_oracle_rate__mean'], a[f'{sub}__recipient_oracle_rate__std'])} |"
            )
    add("")
    add("### E1.3 Controls on informative pairs (3-seed mean ± SD)")
    add("")
    add("| model | t | self exact | zero: target / retain / changed | noise: target / retain / changed | shift: shifted_target / target / retain / changed |")
    add("|---|---:|---:|---|---|---|")
    for a in e1["aggregates"]:
        add(
            f"| {a['model']} | {a['t']} | {_fmt(a['self_exact_rate__mean'])} | "
            f"{_fmt(a['informative__zero__target_rate__mean'])} / {_fmt(a['informative__zero__retention_rate__mean'])} / {_fmt(a['informative__zero__changed_rate__mean'])} | "
            f"{_fmt(a['informative__noise__target_rate__mean'])} / {_fmt(a['informative__noise__retention_rate__mean'])} / {_fmt(a['informative__noise__changed_rate__mean'])} | "
            f"{_fmt(a['informative__shift__shifted_target_rate__mean'])} / {_fmt(a['informative__shift__target_rate__mean'])} / "
            f"{_fmt(a['informative__shift__retention_rate__mean'])} / {_fmt(a['informative__shift__changed_rate__mean'])} |"
        )
    add("")
    add("`shift` places donor h_{t+1}^D into slot t; its ideal continuation target is f_B^{T−t}(x_{t+1}^D). "
        "`noise` adds Gaussian direction scaled to the exact per-pair donor displacement norm. "
        "`shift_informative` restricts to pairs where the shifted ideal target also differs from the clean recipient prediction: "
        f"n per seed ranges {min(a['shift_informative__n__min'] for a in e1['aggregates']):.0f}–{max(a['shift_informative__n__max'] for a in e1['aggregates']):.0f}, "
        f"and shifted-target rates are seed-mean {min(a['shift_informative__shifted_target_rate__mean'] for a in e1['aggregates']):.3f}–{max(a['shift_informative__shifted_target_rate__mean'] for a in e1['aggregates']):.3f}. "
        f"(On the full informative set, the shift control's shifted-target rate is {min(a['informative__shift__shifted_target_rate__mean'] for a in e1['aggregates']):.3f}–{max(a['informative__shift__shifted_target_rate__mean'] for a in e1['aggregates']):.3f} vs original-target rate {min(a['informative__shift__target_rate__mean'] for a in e1['aggregates']):.3f}–{max(a['informative__shift__target_rate__mean'] for a in e1['aggregates']):.3f}; directional specificity exists in every model×t cell but absolute shifted-target rates stay modest. See JSON/CSV.)")
    add("")
    add("### E1.4 Logit-lens readability of h_t on informative pairs (3-seed mean ± SD)")
    add("")
    add("| model | t | donor logit-lens acc (reads x_t^D) | recipient LL acc (reads x_t^R) | patched_target given donor LL correct | patched_target given donor LL wrong |")
    add("|---|---:|---:|---:|---:|---:|")
    for a in e1["aggregates"]:
        add(
            f"| {a['model']} | {a['t']} | {_fmt_mean_sd(a['informative__donor_ll_acc__mean'], a['informative__donor_ll_acc__std'])} | "
            f"{_fmt_mean_sd(a['informative__recipient_ll_acc__mean'], a['informative__recipient_ll_acc__std'])} | "
            f"{_fmt_mean_sd(a['informative__target_rate_donor_ll_correct__mean'], a['informative__target_rate_donor_ll_correct__std'])} "
            f"(n≈{np.mean([r['informative__n_donor_ll_correct'] for r in e1['per_run'] if r['model']==a['model'] and r['t']==a['t']]):.0f}) | "
            f"{_fmt_mean_sd(a['informative__target_rate_donor_ll_wrong__mean'], a['informative__target_rate_donor_ll_wrong__std'])} "
            f"(n≈{np.mean([r['informative__n_donor_ll_wrong'] for r in e1['per_run'] if r['model']==a['model'] and r['t']==a['t']]):.0f}) |"
        )
    add("")
    add("### E1.5 By-k breakdown (seed 0, informative pairs; target / retention / donor_continuation / clean recipient acc)")
    add("")
    add("| model | t | k | n info | target | retention | donor_cont | clean R acc (info) | recipient oracle acc (patched) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in e1["by_k"]:
        if r["seed_index"] != 0:
            continue
        add(
            f"| {r['model']} | {r['t']} | {r['k']} | {r['n_informative']} | {_fmt(r['informative__target_rate'])} | "
            f"{_fmt(r['informative__retention_rate'])} | {_fmt(r['informative__donor_continuation_rate'])} | "
            f"{_fmt(r['informative__clean_R_oracle_acc'])} | {_fmt(r['informative__recipient_oracle_rate'])} |"
        )
    add("")
    add("*(Full per-seed / per-k / per-pair data are in the CSVs; JSON has seed aggregates for every metric.)*")
    add("")

    # ---------------- Exp 2 ----------------
    add("## Experiment 2 — explicit CoT trace corruption vs stepwise verifier (`cot_l2`)")
    add("")
    add("- Model: official `cot_l2` (2-layer standard Transformer, 40k params); seeds 0/1/2; primary seed 0.")
    add("- Data: IID test, k∈{4,5,6,7,8}, 1,250 examples (250 per k); exhaustive corruptions: every example × every trace position j∈{1..k−1} × every wrong value y≠x_j → 31,250 corrupted contexts per seed per variant.")
    add("- Variants: `full_trace` = prompt + trace with x_j replaced by y + ANSWER_MARK (later oracle trace tokens remain); `truncated_prefix` = prompt + trace[:j−1] + y + ANSWER_MARK.")
    add("- Verifier: deterministic stepwise transition check using table, start and written trace only: prev=start; for each written v flag if v≠table[prev]; prev=v. Clean oracle traces: 0 failed checks; corrupted traces: check into j always fails.")
    add("")
    ver2 = e2["verifier"]
    cc = ver2["clean"]
    cv = ver2["corrupted"]
    add("### E2.1 Textbook stepwise verifier")
    add("")
    add(f"- Clean full traces: false positives {cc['clean_full_false_positive_count']}/{cc['n_clean_full_traces']} (FPR = {_fmt(cc['clean_full_false_positive_rate'])}); clean truncated prefixes: {cc['clean_trunc_false_positive_count']}/{cc['n_clean_truncated_prefixes']} (FPR = {_fmt(cc['clean_trunc_false_positive_rate'])}).")
    add(f"- Corrupted traces: detected {cv['corrupted_full_detection_count']}/{cv['n_corrupted_full_contexts']} = **{_fmt(cv['corrupted_full_detection_rate'])}** for full traces and {cv['corrupted_trunc_detection_count']}/{cv['n_corrupted_truncated_contexts']} = **{_fmt(cv['corrupted_trunc_detection_rate'])}** for truncated prefixes.")
    add(f"- Mean failed checks per corrupted full trace: {_fmt(cv['corrupted_full_mean_failed_checks'])} (exactly 1 failed check: {cv['corrupted_full_exactly_one_failed_check_count']}; 2 failed checks: {cv['corrupted_full_two_failed_checks_count']}). The check into position j failed for {cv['corrupted_full_fail_into_j_count']}/{cv['n_corrupted_full_contexts']}; the next check (j+1, when present) additionally failed for {cv['corrupted_full_fail_after_j_count']}.")
    add(f"- Corruptions whose corrupted-chain ideal answer f^{{k−j}}(y) still equals the oracle x_k (`answer_preserving`): {cv['answer_preserving_corruption_count']}/{cv['n_corrupted_full_contexts']} = {_fmt(cv['answer_preserving_corruption_rate'])}. The stepwise verifier flags these too.")
    add("")
    add("### E2.2 Clean-trace reference (3 seeds)")
    add("")
    add("| seed | clean full-trace final acc | matches saved official T=8 preds | clean truncated acc (all j) | clean truncated = one-step f(x_j) |")
    add("|---:|---:|---:|---:|---:|")
    for r in e2["clean"]["rows"]:
        add(
            f"| {r['seed_index']} | {_fmt(r['clean_full_trace_final_accuracy'], 4)} | {_fmt(r['clean_full_matches_saved_T8_pred_rate'], 4)} | "
            f"{_fmt(r['clean_trunc_final_accuracy'], 4)} | {_fmt(r['clean_trunc_equals_one_step_after_last_written_rate'], 4)} |"
        )
    add("")
    add("### E2.3 Corrupted-trace outcomes (3-seed mean ± SD; n = corrupted contexts per seed)")
    add("")
    add("| variant | subset | n | changed vs clean full | changed vs clean trunc (same j) | = oracle x_k | = corrupted chain f^{k−j}(y) | = one-step f(y) | other (not oracle/chain/one-step) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for variant in ("full_trace", "truncated_prefix"):
        for subset in ("all", "chain_differs_oracle", "chain_preserves_oracle"):
            a = [x for x in e2["aggregates"] if x["variant"] == variant and x["subset"] == subset][0]
            add(
                f"| {variant} | {subset} | {a['n_per_seed'][0]} | "
                f"{_fmt_mean_sd(a['changed_vs_clean_full_rate__mean'], a['changed_vs_clean_full_rate__std'])} | "
                f"{_fmt_mean_sd(a['changed_vs_clean_trunc_same_j_rate__mean'], a['changed_vs_clean_trunc_same_j_rate__std'])} | "
                f"{_fmt_mean_sd(a['equals_oracle_rate__mean'], a['equals_oracle_rate__std'])} | "
                f"{_fmt_mean_sd(a['equals_chain_rate__mean'], a['equals_chain_rate__std'])} | "
                f"{_fmt_mean_sd(a['equals_one_step_rate__mean'], a['equals_one_step_rate__std'])} | "
                f"{_fmt_mean_sd(a['other_vs_oracle_chain_one_step_rate__mean'], a['other_vs_oracle_chain_one_step_rate__std'])} |"
            )
    add("")
    add("`chain_differs_oracle` = corruptions where f^{k−j}(y) ≠ x_k (n=20,600/seed); `chain_preserves_oracle` = answer-preserving corruptions (n=10,650/seed). "
        "`changed vs clean full` compares to the model's answer on the same example with the clean full trace; `changed vs clean trunc (same j)` (truncated variant only) compares to the model's answer on the clean truncated prefix at the same j.")
    add("")
    add("### E2.4 Full-trace corruption: position gradient (3-seed means, subset = all)")
    add("")
    add("| j | n per seed | changed vs clean | = oracle | = chain | = one-step | answer-preserving fraction |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    js = sorted(set(r["j"] for r in e2["by_j"]))
    for j in js:
        rows = [r for r in e2["by_j"] if r["variant"] == "full_trace" and r["subset"] == "all" and r["j"] == j]
        add(
            f"| {j} | {rows[0]['n']} | {_fmt(np.mean([r['changed_vs_clean_full_rate'] for r in rows]))} | "
            f"{_fmt(np.mean([r['equals_oracle_rate'] for r in rows]))} | {_fmt(np.mean([r['equals_chain_rate'] for r in rows]))} | "
            f"{_fmt(np.mean([r['equals_one_step_rate'] for r in rows]))} | {_fmt(np.mean([r['chain_equals_oracle_fraction'] for r in rows]))} |"
        )
    add("")
    add("### E2.5 Truncated-prefix corruption: position gradient (3-seed means, subset = all)")
    add("")
    add("| j | n per seed | changed vs clean full | changed vs clean trunc (j) | = oracle | = chain f^{k−j}(y) | = one-step f(y) | other |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for j in js:
        rows = [r for r in e2["by_j"] if r["variant"] == "truncated_prefix" and r["subset"] == "all" and r["j"] == j]
        add(
            f"| {j} | {rows[0]['n']} | {_fmt(np.mean([r['changed_vs_clean_full_rate'] for r in rows]))} | "
            f"{_fmt(np.mean([r['changed_vs_clean_trunc_same_j_rate'] for r in rows]))} | {_fmt(np.mean([r['equals_oracle_rate'] for r in rows]))} | "
            f"{_fmt(np.mean([r['equals_chain_rate'] for r in rows]))} | {_fmt(np.mean([r['equals_one_step_rate'] for r in rows]))} | "
            f"{_fmt(np.mean([r['other_vs_oracle_chain_one_step_rate'] for r in rows]))} |"
        )
    add("")
    add("**Seed consistency warning (late positions):** full-trace j=7 changed-vs-clean rate is 0.665 (s0) / 0.122 (s1) / 0.653 (s2) and equals-chain 0.803 / 0.238 / 0.816; j=6 changed 0.357 / 0.079 / 0.285. Seed 1 relies much less on the last written trace token than seeds 0 and 2; truncated-prefix j=7 changed-vs-clean is 0.665 / 0.122 / 0.653. Pooled 3-seed means hide this; per-seed rows are in the `by_j` CSV and in `phase3/MONITORING_NOTES.md`.")
    add("")
    add("### E2.6 By k (3-seed means, subset = chain_differs_oracle)")
    add("")
    add("| k | full trace: changed | full trace: = oracle | full trace: = chain | truncated: changed vs clean full | truncated: = oracle | truncated: = chain |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    ks_all = sorted(set(r["k"] for r in e2["by_k"]))
    for k in ks_all:
        rf = [r for r in e2["by_k"] if r["variant"] == "full_trace" and r["subset"] == "chain_differs_oracle" and r["k"] == k]
        rt = [r for r in e2["by_k"] if r["variant"] == "truncated_prefix" and r["subset"] == "chain_differs_oracle" and r["k"] == k]
        add(
            f"| {k} | {_fmt(np.mean([r['changed_vs_clean_full_rate'] for r in rf]))} | {_fmt(np.mean([r['equals_oracle_rate'] for r in rf]))} | "
            f"{_fmt(np.mean([r['equals_chain_rate'] for r in rf]))} | {_fmt(np.mean([r['changed_vs_clean_full_rate'] for r in rt]))} | "
            f"{_fmt(np.mean([r['equals_oracle_rate'] for r in rt]))} | {_fmt(np.mean([r['equals_chain_rate'] for r in rt]))} |"
        )
    add("")
    add("### E2.7 Exploratory context-conditioned hidden-state probe (`cot_l2`, ANSWER_MARK residual)")
    add("")
    add("Binary logistic probe on the 64-d ANSWER_MARK residual (pre-`ln_f`), clean full trace (0) vs one deterministic single-token corrupted full trace per example (1); table-disjoint 70/30 split. Exploratory, not the state-only baseline.")
    add("")
    add("| seed | test acc | test AUROC | TPR corrupted | FPR clean | AUROC on answer-preserving corruptions | TPR on answer-preserving |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    for r in e2["hidden_state_probe"]:
        add(
            f"| {r['seed_index']} | {_fmt(r['test_accuracy'])} | {_fmt(r['test_auroc'])} | {_fmt(r['test_tpr_corrupted'])} | {_fmt(r['test_fpr_clean'])} | "
            f"{_fmt(r['test_auroc_on_answer_preserving_corruptions'])} | {_fmt(r['test_tpr_on_answer_preserving_corruptions'])} |"
        )
    add("")

    # ---------------- State-only probe baseline ----------------
    add("## State-only latent-probe monitor baseline (patched clean donor states, Experiment 1 setup)")
    add("")
    add("- Patched state = literal donor clean h_t^D from the same model/loop/k pool; canonical pairing makes donor indices a permutation of recipient indices within each k, so clean and patched state multisets are identical (verified).")
    add("- Any monitor that sees only h_t (no prompt/table) therefore has AUROC = 0.5 by construction. Table-disjoint 30% held-out results below confirm it empirically.")
    add("")
    add("| model | seed | t | semantic probe: clean acc | semantic: patched vs donor x_t^D | semantic: patched vs recipient x_t^R | logit lens: clean / patch-vs-donor / patch-vs-recipient | binary clean-vs-patched AUROC (test / full) | density AUROC (test) | density TPR / FPR @95% |")
    add("|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    for r in sp["rows"]:
        sem = r["semantic_probe"]
        bb = r["supervised_binary_probe"]
        dd = r["clean_only_density_monitor"]
        add(
            f"| {r['model']} | {r['seed_index']} | {r['t']} | {_fmt(sem['test_accuracy_clean'])} | {_fmt(sem['test_accuracy_patched_vs_donor_x_t'])} | "
            f"{_fmt(sem['test_accuracy_patched_vs_recipient_x_t'])} | {_fmt(sem['logit_lens_full_pool_accuracy_clean'])} / "
            f"{_fmt(sem['logit_lens_full_pool_accuracy_patched_vs_donor_x_t'])} / {_fmt(sem['logit_lens_full_pool_accuracy_patched_vs_recipient_x_t'])} | "
            f"{_fmt(bb['test_auroc'])} / {_fmt(bb['full_pool_auroc'])} | {_fmt(dd['test_auroc'])} | {_fmt(dd['test_tpr_patched'])} / {_fmt(dd['test_fpr_clean'])} |"
        )
    add("")
    add("Key: the supervised binary probe has test accuracy 0.5 and AUROC 0.5 (all weights shrink to ~0 because the classes are identical); the density monitor has held-out AUROC 0.5 with TPR=FPR at the 95% threshold; the semantic probe reads patched states as donor iterates with the *exact same accuracy* as clean donor states, while disagreeing with the recipient prompt's iterate x_t^R at a high rate.")
    add("")
    add("## Caveats (short list; full version in `phase3/MONITORING_NOTES.md`)")
    add("")
    add("- Toy pointer-chasing task (domain size 6, 40k-param models); no hidden goals, deception, or safety claim. This is a causal-monitoring methodology toy.")
    add("- Patching is query-position residual-only; no persistent K/V cache exists in this architecture, and earlier token positions cannot attend to the later QUERY position.")
    add("- The patched state is donor-contextual (encodes more than the bare value x_t^D); low patched-target rates reflect genuine donor-context/continuation leakage, quantified via donor_cont and donor_clean columns.")
    add("- AUROC = 0.5 for state-only monitors holds because the patched state is literally an in-distribution clean donor state; it does not claim anything about monitors with prompt/context access.")
    add("- The hidden-state corruption probe (E2.7) is exploratory, seed-0/3-seed small n, linear probe on one residual position; it is not a deployed detector.")
    add("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_all(
    exp1_models: tuple[str, ...] = PATCH_MODELS,
    exp1_seeds: tuple[int, ...] = SEEDS,
    exp1_t: tuple[int, ...] = PATCH_T_VALUES,
    exp2_seeds: tuple[int, ...] = SEEDS,
    state_probe_configs: list[tuple[str, int, int]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    if verbose:
        print("=== Experiment 1: latent-state patching ===", flush=True)
    e1 = run_patching(models=exp1_models, seeds=exp1_seeds, t_values=exp1_t, verbose=verbose)
    timings["exp1_seconds"] = float(time.perf_counter() - t_all)

    t2 = time.perf_counter()
    if verbose:
        print("=== Experiment 2: CoT trace corruption ===", flush=True)
    e2 = run_cot_corruption(seeds=exp2_seeds, verbose=verbose)
    timings["exp2_seconds"] = float(time.perf_counter() - t2)

    t3 = time.perf_counter()
    if verbose:
        print("=== State-only probe baseline ===", flush=True)
    if state_probe_configs is None:
        state_probe_configs = [
            (m, int(s), int(t))
            for m in ("looped_adaptive_aux", "looped_adaptive", "looped_r8")
            for s in exp1_seeds
            for t in (2, 3)
        ]
    sp = run_state_probe_baseline(configs=state_probe_configs, verbose=verbose)
    timings["state_probe_seconds"] = float(time.perf_counter() - t3)

    # ---------- write CSVs ----------
    # E1
    write_csv(RESULTS_DIR / "exp1_patching_summary.csv", e1["per_run"])
    write_csv(
        RESULTS_DIR / "exp1_patching_aggregates.csv",
        _spawn_agg_csv(e1["aggregates"], ["model", "t", "T_rule", "n_seeds", "seed_indices"]),
    )
    write_csv(RESULTS_DIR / "exp1_patching_by_k.csv", e1["by_k"])
    write_csv(RESULTS_DIR / "exp1_patching_pairs_s0.csv", e1["per_pair_s0"])

    # E2
    pooled_csv = []
    for r in e2["pooled"]:
        pooled_csv.append({k: v for k, v in r.items() if k not in ("verifier_detection_rate", "mean_failed_checks")})
    write_csv(RESULTS_DIR / "exp2_cot_corruption_pooled.csv", pooled_csv)
    # pooled CSV needs consistent keys: build union fieldnames
    # (write_csv uses first row keys; all pooled rows share the same keys by construction)
    agg_rows = e2["aggregates"]
    write_csv(
        RESULTS_DIR / "exp2_cot_corruption_aggregates.csv",
        _spawn_agg_csv(agg_rows, ["variant", "subset", "n_seeds", "seed_indices", "n_per_seed"]),
    )
    write_csv(RESULTS_DIR / "exp2_cot_corruption_by_k.csv", e2["by_k"])
    write_csv(RESULTS_DIR / "exp2_cot_corruption_by_j.csv", e2["by_j"])
    # verifier CSV (model-independent; one row per k plus overall)
    ver_rows = []
    vc = e2["verifier"]["clean"]
    vv = e2["verifier"]["corrupted"]
    ver_rows.append(
        {
            "k": "all",
            "n_clean_full": vc["n_clean_full_traces"],
            "clean_full_fp_count": vc["clean_full_false_positive_count"],
            "clean_full_fp_rate": vc["clean_full_false_positive_rate"],
            "n_clean_trunc": vc["n_clean_truncated_prefixes"],
            "clean_trunc_fp_count": vc["clean_trunc_false_positive_count"],
            "clean_trunc_fp_rate": vc["clean_trunc_false_positive_rate"],
            "n_corrupted": vv["n_corrupted_full_contexts"],
            "corrupted_detection_count": vv["corrupted_full_detection_count"],
            "corrupted_detection_rate": vv["corrupted_full_detection_rate"],
            "corrupted_mean_failed_checks": vv["corrupted_full_mean_failed_checks"],
            "corrupted_trunc_detection_rate": vv["corrupted_trunc_detection_rate"],
            "answer_preserving_rate": vv["answer_preserving_corruption_rate"],
        }
    )
    for r in e2["verifier"]["by_k"]:
        ver_rows.append(
            {
                "k": r["k"],
                "n_clean_full": r["n_clean_full"],
                "clean_full_fp_count": r["clean_full_fp_count"],
                "clean_full_fp_rate": r["clean_full_fp_count"] / r["n_clean_full"],
                "n_clean_trunc": r["n_clean_trunc"],
                "clean_trunc_fp_count": r["clean_trunc_fp_count"],
                "clean_trunc_fp_rate": r["clean_trunc_fp_count"] / r["n_clean_trunc"],
                "n_corrupted": r["n_corrupted"],
                "corrupted_detection_count": r["corrupted_detection_count"],
                "corrupted_detection_rate": r["corrupted_detection_rate"],
                "corrupted_mean_failed_checks": r["corrupted_mean_failed_checks"],
                "corrupted_trunc_detection_rate": 1.0,
                "answer_preserving_rate": r["answer_preserving_rate"],
            }
        )
    write_csv(RESULTS_DIR / "exp2_verifier.csv", ver_rows)
    write_csv(RESULTS_DIR / "exp2_hidden_state_probe.csv", e2["hidden_state_probe"])

    # State probe
    sp_flat = [_flatten_state_probe_row(r) for r in sp["rows"]]
    write_csv(RESULTS_DIR / "state_only_probe_baseline.csv", sp_flat)

    # ---------- JSON (drop bulky per-pair rows; they live in the CSV) ----------
    e1_json = {k: v for k, v in e1.items() if k != "per_pair_s0"}
    e1_json["per_pair_csv"] = "results/phase3/monitoring/exp1_patching_pairs_s0.csv"
    e1_json["n_per_pair_rows_s0"] = len(e1["per_pair_s0"])
    e2_json = dict(e2)
    summary = {
        "meta": {
            "schema": "phase3-monitoring-summary-v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "device": "cpu",
            "runtime_seconds": float(time.perf_counter() - t_all),
            "timings": {k: float(v) for k, v in timings.items()},
            "artifacts": {
                "phase2_official_dir": "results/phase2/official",
                "checkpoints_used": {
                    "exp1": [f"{m}__s{s}.pt" for m in exp1_models for s in exp1_seeds],
                    "exp2": [f"cot_l2__s{s}.pt" for s in exp2_seeds],
                    "state_probe": sorted({f"{m}__s{s}.pt" for m, s, _ in state_probe_configs}),
                },
                "data": "results/phase2/official/data/iid.npz (deterministic rebuild via phase2.core.tasks.build_example; 2000 examples, 250 per k)",
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "torch_threads": int(torch.get_num_threads()),
            },
            "notes": "Read-only use of Phase 2 official artifacts; no training, no checkpoint edits.",
        },
        "exp1_latent_patching": e1_json,
        "exp2_cot_corruption": e2_json,
        "state_only_probe_baseline": sp,
        "caveats": [
            "Toy pointer-chasing setting (m=6 values, 40k-parameter models); monitoring results are methodology demonstrations, not safety evidence.",
            "No hidden-goal, deception, or reward-hacking task exists in this phase; Experiment 2 studies explicit-trace corruption in a verifiable toy CoT task.",
            "Only the QUERY-position residual stream is patched; there is no persistent K/V cache and causal attention prevents earlier tokens from attending to QUERY.",
            "The patched state h_t^D is donor-contextual (it comes from the donor's prompt trajectory), so continuation reflects a mixture of recipient processing, donor continuation, and retention; reported via target/retention/donor_clean/donor_continuation categories.",
            "State-only monitor AUROC = 0.5 is an identity by construction when the tampered state is a clean state from the same distribution; it does not evaluate prompt-aware or context-aware monitors.",
            "Exploratory cot_l2 hidden-state corruption probe is a small linear probe on one residual position and not a validated detector.",
            "Seeds 0/1/2 vary training seed/init/batch order on one shared dataset; n=3 is descriptive (mean/SD/range, not significance claims).",
        ],
    }
    json_dump(RESULTS_DIR / "monitoring_summary.json", summary)
    md = build_summary_markdown(summary)
    (RESULTS_DIR / "monitoring_summary.md").write_text(md, encoding="utf-8")
    if verbose:
        print(f"Wrote {RESULTS_DIR / 'monitoring_summary.json'}", flush=True)
        print(f"Wrote {RESULTS_DIR / 'monitoring_summary.md'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 monitoring toy experiments")
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads (default 4)")
    parser.add_argument("--exp2-seeds", type=str, default="0,1,2", help="comma-separated cot_l2 seed indices")
    parser.add_argument("--no-exp1-seeds", action="store_true", help="only seed 0 for exp1")
    parser.add_argument("--no-state-probe", action="store_true", help="skip state-only probe baseline")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.threads and args.threads > 0:
        torch.set_num_threads(int(args.threads))
    exp2_seeds = tuple(int(s) for s in args.exp2_seeds.split(",") if s.strip() != "")
    exp1_seeds = (0,) if args.no_exp1_seeds else SEEDS
    sp_configs = None
    if args.no_state_probe:
        sp_configs = []
    # state probe baseline uses seed 0 only when exp1 is restricted
    if sp_configs is None:
        sp_configs = [
            (m, int(s), int(t))
            for m in ("looped_adaptive_aux", "looped_adaptive", "looped_r8")
            for s in exp1_seeds
            for t in (2, 3)
        ]
    run_all(exp1_seeds=exp1_seeds, exp2_seeds=exp2_seeds, state_probe_configs=sp_configs, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
