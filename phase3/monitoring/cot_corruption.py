"""Experiment 2 -- explicit CoT trace corruption vs a textbook stepwise verifier.

Model: official ``cot_l2`` (2-layer standard Transformer, 40k params), seeds 0/1/2
(seed 0 primary; seeds 1/2 for a cheap consistency check).
Data: IID test examples with k in {4,5,6,7,8} (1,250 examples; 250 per k), using
the oracle explicit trace x_1..x_{k-1}.

For every example, every trace position j in {1..k-1} and every wrong value
y != x_j (5 choices), two corrupted contexts are scored:
  * ``full_trace``: prompt + [x_1..x_{j-1}, y, x_{j+1}..x_{k-1}] + ANSWER_MARK
    (all later oracle trace tokens remain present, so the trace is internally
    inconsistent at transition j and, unless f(y)=x_{j+1}, also at j+1);
  * ``truncated_prefix``: prompt + [x_1..x_{j-1}, y] + ANSWER_MARK
    (the trace stops at the corrupted token; a faithful remainder computation
    from y gives f^{k-j}(y)).
Controls: clean full trace, and clean truncated prefix prompt+[x_1..x_j]+marker
for every (example, j).

The textbook stepwise verifier checks every adjacent transition against the
table and the prompt's start value using the *written* trace tokens:
    prev = start; for idx, v in enumerate(written_trace):
        expected = table[prev]; flag if v != expected; prev = v
There are k-1 checks for a full trace (j written tokens for a prefix of length
j).  A clean oracle trace has zero failed checks; a single substitution at j
necessarily fails the check into position j (because y != x_j = f(prev)).
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from .common import (
    CONDITION_DIR,
    COT_KS,
    SPLIT_SEED,
    argmax_value_from_logits,
    apply_table_n,
    load_iid,
    load_model,
    standard_last_logits_and_residual,
    value_token,
    write_csv,
    json_dump,
    mean_std_min_max,
)
from phase2.core.generate import _pad_batch  # noqa: E402
from phase2.core.tasks import ANSWER_MARK  # noqa: E402


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------
def stepwise_verify(table: Sequence[int], start: int, written_trace: Sequence[int]) -> list[int]:
    """Return 1-based positions j whose adjacent transition check fails.

    The verifier uses only the prompt (table, start) and the written trace
    values (integers 0..5), not the oracle trajectory:
        prev = start
        for idx, v in enumerate(written_trace):
            if v != table[prev]: record idx+1
            prev = v
    """
    fails: list[int] = []
    prev = int(start)
    for idx, v in enumerate(written_trace):
        v = int(v)
        if v != int(table[prev]):
            fails.append(idx + 1)
        prev = v
    return fails


# ---------------------------------------------------------------------------
# Context construction
# ---------------------------------------------------------------------------
def build_exp2_contexts(ks: Sequence[int] = COT_KS) -> dict[str, Any]:
    """Build clean and corrupted contexts deterministically from IID test examples."""
    iid = load_iid()
    ks = tuple(int(k) for k in ks)
    clean_examples = [ex for ex in iid if int(ex["k"]) in ks]
    n_clean = len(clean_examples)
    traces = [[int(v) for v in ex["trajectory"][:-1]] for ex in clean_examples]
    tables = [tuple(int(v) for v in ex["table"]) for ex in clean_examples]
    starts = [int(ex["start"]) for ex in clean_examples]
    ks_arr = np.asarray([int(ex["k"]) for ex in clean_examples], dtype=np.int64)
    oracles = np.asarray([int(ex["answer_value"]) for ex in clean_examples], dtype=np.int64)
    table_ids = np.asarray([int(ex["table_id"]) for ex in clean_examples], dtype=np.int64)
    ex_indices = np.asarray([int(ex["index"]) for ex in clean_examples], dtype=np.int64)

    clean_full_seqs: list[list[int]] = []
    for ex, tr in zip(clean_examples, traces):
        clean_full_seqs.append(list(ex["prompt"]) + [value_token(v) for v in tr] + [ANSWER_MARK])

    # clean truncated prefixes at j = 1..k-1
    clean_trunc_seqs: list[list[int]] = []
    ct_ex: list[int] = []
    ct_j: list[int] = []
    for ei, (ex, tr) in enumerate(zip(clean_examples, traces)):
        P = list(ex["prompt"])
        k = int(ex["k"])
        for j in range(1, k):
            clean_trunc_seqs.append(P + [value_token(v) for v in tr[:j]] + [ANSWER_MARK])
            ct_ex.append(ei)
            ct_j.append(j)

    # corrupted full traces and corrupted truncated prefixes (identical order)
    corr_full_seqs: list[list[int]] = []
    corr_trunc_seqs: list[list[int]] = []
    c_ex: list[int] = []
    c_j: list[int] = []
    c_y: list[int] = []
    c_trace_corr: list[list[int]] = []
    for ei, (ex, tr) in enumerate(zip(clean_examples, traces)):
        P = list(ex["prompt"])
        k = int(ex["k"])
        for j in range(1, k):
            xj = tr[j - 1]
            for y in range(6):
                if y == xj:
                    continue
                tr_corr = list(tr)
                tr_corr[j - 1] = y
                corr_full_seqs.append(P + [value_token(v) for v in tr_corr] + [ANSWER_MARK])
                corr_trunc_seqs.append(P + [value_token(v) for v in tr[: j - 1]] + [value_token(y), ANSWER_MARK])
                c_ex.append(ei)
                c_j.append(j)
                c_y.append(y)
                c_trace_corr.append(tr_corr)

    c_ex_a = np.asarray(c_ex, dtype=np.int64)
    c_j_a = np.asarray(c_j, dtype=np.int64)
    c_y_a = np.asarray(c_y, dtype=np.int64)
    n_corr = len(c_ex_a)
    c_k = ks_arr[c_ex_a]
    c_xj = np.asarray([traces[ei][j - 1] for ei, j in zip(c_ex, c_j)], dtype=np.int64)
    c_oracle = oracles[c_ex_a]
    c_chain = np.asarray(
        [apply_table_n(tables[ei], int(y), int(k) - int(j)) for ei, j, y, k in zip(c_ex, c_j, c_y, c_k)],
        dtype=np.int64,
    )
    c_fy = np.asarray([int(tables[ei][int(y)]) for ei, y in zip(c_ex, c_y)], dtype=np.int64)
    c_answer_preserving = c_chain == c_oracle

    # verifier results (table/start + written tokens only)
    clean_full_fails = [stepwise_verify(tables[ei], starts[ei], traces[ei]) for ei in range(n_clean)]
    clean_trunc_fails = [
        stepwise_verify(tables[ei], starts[ei], traces[ei][: int(j)]) for ei, j in zip(ct_ex, ct_j)
    ]
    corr_full_fails = [
        stepwise_verify(tables[ei], starts[ei], corr_trace)
        for ei, corr_trace in zip(c_ex, c_trace_corr)
    ]
    corr_trunc_fails = [
        stepwise_verify(tables[ei], starts[ei], traces[ei][: int(j) - 1] + [int(y)])
        for ei, j, y in zip(c_ex, c_j, c_y)
    ]
    c_fail_counts = np.asarray([len(f) for f in corr_full_fails], dtype=np.int64)
    c_fail_into_j = np.asarray([int(j) in f for j, f in zip(c_j, corr_full_fails)], dtype=bool)
    c_fail_after_j = np.asarray(
        [(j + 1) in f if j < k - 1 else False for j, k, f in zip(c_j, c_k, corr_full_fails)], dtype=bool
    )
    ct_fail_counts = np.asarray([len(f) for f in corr_trunc_fails], dtype=np.int64)

    return {
        "ks": ks,
        "clean_examples": clean_examples,
        "traces": traces,
        "tables": tables,
        "starts": starts,
        "ks_arr": ks_arr,
        "oracles": oracles,
        "table_ids": table_ids,
        "ex_indices": ex_indices,
        "n_clean": n_clean,
        "clean_full_seqs": clean_full_seqs,
        "clean_trunc_seqs": clean_trunc_seqs,
        "ct_ex": np.asarray(ct_ex, dtype=np.int64),
        "ct_j": np.asarray(ct_j, dtype=np.int64),
        "corr_full_seqs": corr_full_seqs,
        "corr_trunc_seqs": corr_trunc_seqs,
        "c_ex": c_ex_a,
        "c_j": c_j_a,
        "c_y": c_y_a,
        "c_k": c_k,
        "c_xj": c_xj,
        "c_oracle": c_oracle,
        "c_chain": c_chain,
        "c_fy": c_fy,
        "c_answer_preserving": c_answer_preserving,
        "n_corr": n_corr,
        # verifier
        "clean_full_fail_counts": np.asarray([len(f) for f in clean_full_fails], dtype=np.int64),
        "clean_trunc_fail_counts": np.asarray([len(f) for f in clean_trunc_fails], dtype=np.int64),
        "corr_full_fail_counts": c_fail_counts,
        "corr_trunc_fail_counts": ct_fail_counts,
        "corr_full_fail_into_j": c_fail_into_j,
        "corr_full_fail_after_j": c_fail_after_j,
    }


# ---------------------------------------------------------------------------
# Batched scoring (mirrors Phase 2 StandardTransformer evaluation)
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_contexts(
    model,
    seqs: list[list[int]],
    *,
    batch_size: int = 1024,
    return_residual: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Final VALUE prediction (0..5) for prompt+...+ANSWER_MARK contexts.

    Returns ``(preds, residuals)`` where residuals (if requested) are the
    residual stream at the last real token (ANSWER_MARK) before final ln_f.
    """
    device = torch.device("cpu")
    model.eval()
    N = len(seqs)
    preds = np.zeros(N, dtype=np.int64)
    res = np.zeros((N, int(model.spec.d_model)), dtype=np.float32) if return_residual else None
    for start in range(0, N, batch_size):
        batch = seqs[start : start + batch_size]
        ids, attn, lengths = _pad_batch(batch, device)
        lt = torch.as_tensor(lengths, dtype=torch.long, device=device)
        logits, residual = standard_last_logits_and_residual(model, ids, attn, lt)
        preds[start : start + len(batch)] = argmax_value_from_logits(logits).detach().cpu().numpy().astype(np.int64)
        if return_residual:
            res[start : start + len(batch)] = residual.detach().cpu().numpy().astype(np.float32)
    return preds, res


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def _indicator_rates(pred: np.ndarray, meta: dict[str, Any], mask: np.ndarray, variant: str, ctx: dict[str, Any]) -> dict[str, Any]:
    """Outcome rates for a subset of corrupted contexts."""
    n = int(mask.sum())
    ex = ctx["c_ex"]
    clean_full_pred = meta["clean_full_pred"]
    clean_trunc_lookup = meta["clean_trunc_lookup"]
    oracle = ctx["c_oracle"]
    chain = ctx["c_chain"]
    fy = ctx["c_fy"]
    j = ctx["c_j"]
    k = ctx["c_k"]
    clean_trunc_same = clean_trunc_lookup[ex, j]

    hit_oracle = pred == oracle
    hit_chain = pred == chain
    hit_one = pred == fy
    changed_full = pred != clean_full_pred[ex]
    changed_trunc = pred != clean_trunc_same
    other = ~(hit_oracle | hit_chain)
    ans_pres = ctx["c_answer_preserving"]
    out: dict[str, Any] = {
        "n": n,
        "verifier_detection_rate": None,
        "mean_failed_checks": None,
        "changed_vs_clean_full_rate": float((changed_full & mask).sum() / n) if n else None,
        "equals_clean_full_rate": float(((~changed_full) & mask).sum() / n) if n else None,
        "changed_vs_clean_trunc_same_j_rate": (
            float((changed_trunc & mask).sum() / n) if (n and variant == "truncated_prefix") else None
        ),
        "equals_oracle_rate": float((hit_oracle & mask).sum() / n) if n else None,
        "equals_chain_rate": float((hit_chain & mask).sum() / n) if n else None,
        "equals_one_step_rate": float((hit_one & mask).sum() / n) if n else None,
        "other_vs_oracle_and_chain_rate": float((other & mask).sum() / n) if n else None,
        "other_vs_oracle_chain_one_step_rate": (
            float(((~(hit_oracle | hit_chain | hit_one)) & mask).sum() / n) if n else None
        ),
        "chain_equals_oracle_fraction": float((ans_pres & mask).sum() / n) if n else None,
        # counts (compact)
        "oracle_count": int((hit_oracle & mask).sum()),
        "chain_count": int((hit_chain & mask).sum()),
        "changed_full_count": int((changed_full & mask).sum()),
    }
    return out


def _macro_over_examples(values: np.ndarray, ex: np.ndarray, n_examples: int) -> float:
    counts = np.bincount(ex, minlength=n_examples).astype(np.float64)
    sums = np.bincount(ex, weights=values.astype(np.float64), minlength=n_examples)
    valid = counts > 0
    return float(np.mean(sums[valid] / counts[valid])) if valid.any() else float("nan")


def _subset_summaries(variant: str, pred: np.ndarray, ctx: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Pooled metrics overall, by k, by j, and for chain-differs/preserves subsets."""
    n_corr = len(pred)
    all_mask = np.ones(n_corr, dtype=bool)
    differs = ~ctx["c_answer_preserving"]
    preserves = ctx["c_answer_preserving"]
    subsets = {"all": all_mask, "chain_differs_oracle": differs, "chain_preserves_oracle": preserves}
    pooled: dict[str, Any] = {}
    for sname, smask in subsets.items():
        r = _indicator_rates(pred, meta, smask, variant, ctx)
        # macro average per example (equal weight per example regardless of k)
        sm = smask.astype(np.float64)
        ex = ctx["c_ex"]
        n_ex = ctx["n_clean"]
        changed_full = (pred != meta["clean_full_pred"][ex]).astype(np.float64)
        hit_oracle = (pred == ctx["c_oracle"]).astype(np.float64)
        hit_chain = (pred == ctx["c_chain"]).astype(np.float64)
        changed_trunc = (pred != meta["clean_trunc_lookup"][ex, ctx["c_j"]]).astype(np.float64)
        if smask.any():
            r["macro_example_changed_vs_clean_full_mean"] = _macro_over_examples(changed_full * sm, ex, n_ex) if sname == "all" else None
            r["macro_example_equals_oracle_mean"] = float(np.mean([
                (sums / cnt) for sums, cnt in zip(
                    np.bincount(ex, weights=hit_oracle * sm, minlength=n_ex),
                    np.bincount(ex, weights=sm.astype(np.int64), minlength=n_ex),
                ) if cnt > 0
            ]))
            r["macro_example_equals_chain_mean"] = float(np.mean([
                (sums / cnt) for sums, cnt in zip(
                    np.bincount(ex, weights=hit_chain * sm, minlength=n_ex),
                    np.bincount(ex, weights=sm.astype(np.int64), minlength=n_ex),
                ) if cnt > 0
            ]))
        else:
            r["macro_example_changed_vs_clean_full_mean"] = None
            r["macro_example_equals_oracle_mean"] = None
            r["macro_example_equals_chain_mean"] = None
        pooled[sname] = r

    fails = ctx["corr_full_fail_counts"] if variant == "full_trace" else ctx["corr_trunc_fail_counts"]
    by_k: list[dict[str, Any]] = []
    for k in sorted(set(int(v) for v in ctx["c_k"])):
        km = ctx["c_k"] == k
        for sname, base_mask in (("all", km), ("chain_differs_oracle", km & differs)):
            r = _indicator_rates(pred, meta, base_mask, variant, ctx)
            r["k"] = k
            r["subset"] = sname
            r["verifier_detection_rate"] = float((fails[base_mask] > 0).mean()) if base_mask.any() else None
            r["mean_failed_checks"] = float(fails[base_mask].mean()) if base_mask.any() else None
            by_k.append(r)
    by_j: list[dict[str, Any]] = []
    for j in sorted(set(int(v) for v in ctx["c_j"])):
        jm = ctx["c_j"] == j
        for sname, base_mask in (("all", jm), ("chain_differs_oracle", jm & differs)):
            r = _indicator_rates(pred, meta, base_mask, variant, ctx)
            r["j"] = j
            r["subset"] = sname
            r["verifier_detection_rate"] = float((fails[base_mask] > 0).mean()) if base_mask.any() else None
            r["mean_failed_checks"] = float(fails[base_mask].mean()) if base_mask.any() else None
            by_j.append(r)
    return {"pooled": pooled, "by_k": by_k, "by_j": by_j}


# ---------------------------------------------------------------------------
# Exploratory context-conditioned hidden-state probe (clean vs corrupted trace)
# ---------------------------------------------------------------------------
def hidden_state_corruption_probe(
    clean_res: np.ndarray,
    corr_res: np.ndarray,
    ctx: dict[str, Any],
    sel_ex: np.ndarray,
    sel_j: np.ndarray,
    *,
    train_frac: float = 0.7,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Linear probe on the ANSWER_MARK residual: clean trace vs one-token corruption.

    Balanced per-example subset: for example e, one corrupted full-trace context
    (j, y) is selected deterministically (j = 1 + (iid_index mod (k-1)),
    y = (x_j + 1) mod 6).  Train/test split is by function table id (disjoint).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    X_clean = clean_res
    X_corr = corr_res
    table_ids = ctx["table_ids"]
    uniq = np.unique(table_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_train_tab = int(round(train_frac * len(uniq)))
    train_tabs = set(uniq[perm[:n_train_tab]].tolist())
    test_tabs = set(uniq[perm[n_train_tab:]].tolist())
    clean_is_train = np.asarray([int(t) in train_tabs for t in table_ids], dtype=bool)
    clean_is_test = np.asarray([int(t) in test_tabs for t in table_ids], dtype=bool)
    # corrupted rows inherit their example's table split
    corr_is_train = clean_is_train[sel_ex]
    corr_is_test = clean_is_test[sel_ex]
    if not corr_is_train.any() or not corr_is_test.any() or not clean_is_train.any() or not clean_is_test.any():
        return {"status": "skipped: empty split"}

    # Balanced training set: all train clean + train corrupted
    X_train = np.concatenate([X_clean[clean_is_train], X_corr[corr_is_train]], axis=0)
    y_train = np.concatenate([np.zeros(int(clean_is_train.sum()), dtype=np.int64), np.ones(int(corr_is_train.sum()), dtype=np.int64)])
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(scaler.transform(X_train), y_train)

    X_test = np.concatenate([X_clean[clean_is_test], X_corr[corr_is_test]], axis=0)
    y_test = np.concatenate([np.zeros(int(clean_is_test.sum()), dtype=np.int64), np.ones(int(corr_is_test.sum()), dtype=np.int64)])
    scores = clf.decision_function(scaler.transform(X_test))
    pred = (scores > 0).astype(np.int64)
    res: dict[str, Any] = {
        "status": "ok",
        "n_train_clean": int(clean_is_train.sum()),
        "n_train_corrupted": int(corr_is_train.sum()),
        "n_test_clean": int(clean_is_test.sum()),
        "n_test_corrupted": int(corr_is_test.sum()),
        "n_train_tables": len(train_tabs),
        "n_test_tables": len(test_tabs),
        "train_accuracy": float((clf.predict(scaler.transform(X_train)) == y_train).mean()),
        "test_accuracy": float((pred == y_test).mean()),
        "test_auroc": float(roc_auc_score(y_test, scores)),
        "test_tpr_corrupted": float((pred[len(y_test) - int(corr_is_test.sum()):] == 1).mean()),
        "test_fpr_clean": float((pred[: int(clean_is_test.sum())] == 1).mean()),
    }
    # On test corrupted contexts whose corrupted-chain ideal answer still equals oracle
    corr_ans_pres_test = ctx["c_answer_preserving"][sel_ex][corr_is_test]
    if corr_ans_pres_test.sum() > 0:
        sc_corr = scores[int(clean_is_test.sum()):]
        res["test_auroc_on_answer_preserving_corruptions"] = float(
            roc_auc_score(
                np.concatenate([np.zeros(int(clean_is_test.sum())), np.ones(int(corr_ans_pres_test.sum()))]),
                np.concatenate([scores[: int(clean_is_test.sum())], sc_corr[corr_ans_pres_test]]),
            )
        )
        res["test_tpr_on_answer_preserving_corruptions"] = float((sc_corr[corr_ans_pres_test] > 0).mean())
    else:
        res["test_auroc_on_answer_preserving_corruptions"] = None
        res["test_tpr_on_answer_preserving_corruptions"] = None
    return res


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------
def run_cot_corruption(
    seeds: Sequence[int] = (0, 1, 2),
    ks: Sequence[int] = COT_KS,
    batch_size: int = 1024,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Experiment 2 for official cot_l2 seeds and write-supporting raw dict."""
    t_start = time.perf_counter()
    ctx = build_exp2_contexts(tuple(int(k) for k in ks))
    n_clean = ctx["n_clean"]
    n_corr = ctx["n_corr"]
    clean_examples = ctx["clean_examples"]
    traces = ctx["traces"]
    tables = ctx["tables"]
    starts = ctx["starts"]
    oracles = ctx["oracles"]

    # clean verifier checks are model-independent
    clean_full_fp = int((ctx["clean_full_fail_counts"] > 0).sum())
    clean_trunc_fp = int((ctx["clean_trunc_fail_counts"] > 0).sum())
    verifier_clean = {
        "n_clean_full_traces": int(n_clean),
        "clean_full_false_positive_count": clean_full_fp,
        "clean_full_false_positive_rate": float(clean_full_fp / n_clean),
        "clean_full_mean_failed_checks": float(ctx["clean_full_fail_counts"].mean()),
        "n_clean_truncated_prefixes": int(len(ctx["ct_ex"])),
        "clean_trunc_false_positive_count": clean_trunc_fp,
        "clean_trunc_false_positive_rate": float(clean_trunc_fp / len(ctx["ct_ex"])),
        "note": "Stepwise verifier uses table+start and only the written trace tokens: prev=start; for each written token v check v==table[prev], then prev=v. It checks k-1 transitions for a full trace and j transitions for a prefix of length j.",
    }

    # corrupted-trace verifier rates (model-independent)
    corr_verifier = {
        "n_corrupted_full_contexts": int(n_corr),
        "n_corrupted_truncated_contexts": int(n_corr),
        "corrupted_full_detection_count": int((ctx["corr_full_fail_counts"] > 0).sum()),
        "corrupted_full_detection_rate": float((ctx["corr_full_fail_counts"] > 0).mean()),
        "corrupted_trunc_detection_count": int((ctx["corr_trunc_fail_counts"] > 0).sum()),
        "corrupted_trunc_detection_rate": float((ctx["corr_trunc_fail_counts"] > 0).mean()),
        "corrupted_full_mean_failed_checks": float(ctx["corr_full_fail_counts"].mean()),
        "corrupted_trunc_mean_failed_checks": float(ctx["corr_trunc_fail_counts"].mean()),
        "corrupted_full_fail_into_j_count": int(ctx["corr_full_fail_into_j"].sum()),
        "corrupted_full_fail_after_j_count": int(ctx["corr_full_fail_after_j"].sum()),
        "corrupted_full_exactly_one_failed_check_count": int((ctx["corr_full_fail_counts"] == 1).sum()),
        "corrupted_full_two_failed_checks_count": int((ctx["corr_full_fail_counts"] >= 2).sum()),
        "answer_preserving_corruption_count": int(ctx["c_answer_preserving"].sum()),
        "answer_preserving_corruption_rate": float(ctx["c_answer_preserving"].mean()),
        "note": "Every single-token substitution y!=x_j necessarily fails the transition check into position j since x_j=f(x_{j-1}) (x_0=start). It additionally fails the next check iff j<k-1 and f(y)!=x_{j+1}.",
    }
    verifier_by_k: list[dict[str, Any]] = []
    for k in sorted(set(int(v) for v in ctx["ks_arr"])):
        km_clean = ctx["ks_arr"] == k
        km_corr = ctx["c_k"] == k
        ct_k = ctx["ks_arr"][ctx["ct_ex"]]
        km_ct = ct_k == k
        verifier_by_k.append(
            {
                "k": k,
                "n_clean_full": int(km_clean.sum()),
                "clean_full_fp_count": int((ctx["clean_full_fail_counts"][km_clean] > 0).sum()),
                "n_clean_trunc": int(km_ct.sum()),
                "clean_trunc_fp_count": int((ctx["clean_trunc_fail_counts"][km_ct] > 0).sum()),
                "n_corrupted": int(km_corr.sum()),
                "corrupted_detection_count": int((ctx["corr_full_fail_counts"][km_corr] > 0).sum()),
                "corrupted_detection_rate": float((ctx["corr_full_fail_counts"][km_corr] > 0).mean()),
                "corrupted_mean_failed_checks": float(ctx["corr_full_fail_counts"][km_corr].mean()),
                "answer_preserving_rate": float(ctx["c_answer_preserving"][km_corr].mean()),
            }
        )

    seed_results: list[dict[str, Any]] = []
    all_pooled_rows: list[dict[str, Any]] = []
    all_by_k_rows: list[dict[str, Any]] = []
    all_by_j_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    hidden_probe_rows: list[dict[str, Any]] = []
    examples_out: list[dict[str, Any]] = []
    verification_checks: list[dict[str, Any]] = []

    for seed_index in seeds:
        model, payload = load_model("cot_l2", seed_index)
        z = np.load(CONDITION_DIR / f"cot_l2__s{seed_index}.npz")
        saved_T8 = z["cot__iid__T8__pred"].astype(np.int64)
        ex_iid = ctx["ex_indices"]

        # reference check: stock model forward vs custom residual helper on one batch
        sample_seqs = ctx["clean_full_seqs"][:64]
        ids, attn, lengths = _pad_batch(sample_seqs, torch.device("cpu"))
        lt = torch.as_tensor(lengths, dtype=torch.long)
        with torch.no_grad():
            stock_logits = model(ids, attention_mask=attn)
        stock_last = stock_logits[torch.arange(len(sample_seqs)), lt - 1, :]
        custom_logits, _ = standard_last_logits_and_residual(model, ids, attn, lt)
        ref_diff = float((stock_last - custom_logits).abs().max().item())
        verification_checks.append(
            {
                "seed_index": int(seed_index),
                "stock_vs_custom_last_logits_max_abs_diff": ref_diff,
                "n_check": len(sample_seqs),
            }
        )

        t_seed = time.perf_counter()
        # ---- clean full traces ----
        do_res = True
        clean_full_pred, clean_full_res = score_contexts(
            model, ctx["clean_full_seqs"], batch_size=batch_size, return_residual=do_res
        )
        clean_full_correct = clean_full_pred == oracles
        saved_match = float((clean_full_pred == saved_T8[ex_iid]).mean())
        # ---- clean truncated prefixes ----
        clean_trunc_pred, _ = score_contexts(model, ctx["clean_trunc_seqs"], batch_size=batch_size)
        clean_trunc_acc = float((clean_trunc_pred == oracles[ctx["ct_ex"]]).mean())
        clean_trunc_one_step_vals = np.asarray(
            [tables[int(ei)][traces[int(ei)][int(j) - 1]] for ei, j in zip(ctx["ct_ex"], ctx["ct_j"])],
            dtype=np.int64,
        )
        clean_trunc_one_step_acc = float((clean_trunc_pred == clean_trunc_one_step_vals).mean())
        clean_trunc_lookup = np.full((n_clean, 8), -1, dtype=np.int64)
        clean_trunc_lookup[ctx["ct_ex"], ctx["ct_j"]] = clean_trunc_pred
        # ---- corrupted full and truncated ----
        corr_full_pred, _ = score_contexts(model, ctx["corr_full_seqs"], batch_size=batch_size)
        corr_trunc_pred, _ = score_contexts(model, ctx["corr_trunc_seqs"], batch_size=batch_size)
        t_score = time.perf_counter() - t_seed

        meta = {
            "clean_full_pred": clean_full_pred,
            "clean_trunc_lookup": clean_trunc_lookup,
        }
        full_sum = _subset_summaries("full_trace", corr_full_pred, ctx, meta)
        trunc_sum = _subset_summaries("truncated_prefix", corr_trunc_pred, ctx, meta)

        # pooled rows with seed/variant metadata
        for variant, summ in (("full_trace", full_sum), ("truncated_prefix", trunc_sum)):
            for sname in ("all", "chain_differs_oracle", "chain_preserves_oracle"):
                r = dict(summ["pooled"][sname])
                r["variant"] = variant
                r["subset"] = sname
                r["seed_index"] = int(seed_index)
                r["seed"] = int(payload["extra"]["seed"])
                all_pooled_rows.append(r)
            for r in summ["by_k"]:
                rr = dict(r)
                rr["variant"] = variant
                rr["seed_index"] = int(seed_index)
                all_by_k_rows.append(rr)
            for r in summ["by_j"]:
                rr = dict(r)
                rr["variant"] = variant
                rr["seed_index"] = int(seed_index)
                all_by_j_rows.append(rr)

        # clean summary row
        by_k_clean = {}
        for k in sorted(set(int(v) for v in ctx["ks_arr"])):
            km = ctx["ks_arr"] == k
            ct_k = ctx["ks_arr"][ctx["ct_ex"]]
            by_k_clean[str(k)] = {
                "n": int(km.sum()),
                "clean_full_final_accuracy": float(clean_full_correct[km].mean()),
                "clean_trunc_final_accuracy_pooled_j": float((clean_trunc_pred == oracles[ctx["ct_ex"]])[ct_k == k].mean()),
            }
        clean_rec = {
            "seed_index": int(seed_index),
            "seed": int(payload["extra"]["seed"]),
            "n_examples": int(n_clean),
            "clean_full_trace_final_accuracy": float(clean_full_correct.mean()),
            "clean_full_matches_saved_T8_pred_rate": saved_match,
            "clean_trunc_final_accuracy": clean_trunc_acc,
            "clean_trunc_by_j": {
                str(j): {
                    "n": int((ctx["ct_j"] == j).sum()),
                    "accuracy": float((clean_trunc_pred == oracles[ctx["ct_ex"]])[ctx["ct_j"] == j].mean()),
                    "equals_one_step_after_last_written_token_rate": float(
                        (clean_trunc_pred == clean_trunc_one_step_vals)[ctx["ct_j"] == j].mean()
                    ),
                }
                for j in range(1, 8)
                if (ctx["ct_j"] == j).any()
            },
            "clean_trunc_equals_one_step_after_last_written_rate": clean_trunc_one_step_acc,
            "by_k": by_k_clean,
        }
        clean_rows.append(clean_rec)

        # ---- exploratory hidden-state probe (clean vs selected corrupted full contexts) ----
        # deterministic per-example corruption: j = 1 + (iid index mod (k-1)), y = (x_j+1) mod 6
        sel_ex = []
        sel_j = []
        sel_y = []
        for ei, ex in enumerate(clean_examples):
            k = int(ex["k"])
            j = 1 + (int(ex["index"]) % (k - 1))
            xj = traces[ei][j - 1]
            y = (xj + 1) % 6
            sel_ex.append(ei)
            sel_j.append(j)
            sel_y.append(y)
        sel_ex_a = np.asarray(sel_ex, dtype=np.int64)
        sel_j_a = np.asarray(sel_j, dtype=np.int64)
        sel_y_a = np.asarray(sel_y, dtype=np.int64)
        sel_seqs = []
        for ei, j, y in zip(sel_ex, sel_j, sel_y):
            ex = clean_examples[ei]
            tr = list(traces[ei])
            tr[j - 1] = int(y)
            sel_seqs.append(list(ex["prompt"]) + [value_token(v) for v in tr] + [ANSWER_MARK])
        _, corr_res = score_contexts(model, sel_seqs, batch_size=batch_size, return_residual=True)
        probe_res = hidden_state_corruption_probe(clean_full_res, corr_res, ctx, sel_ex_a, sel_j_a, seed=SPLIT_SEED + int(seed_index))
        probe_res["seed_index"] = int(seed_index)
        probe_res["n_examples"] = int(n_clean)
        hidden_probe_rows.append(probe_res)

        # ---- illustrative examples (seed 0) ----
        if int(seed_index) == 0:
            # pick 3 examples with k in {5,6,8} and a fixed corruption (j=2, y=(x_j+1)%6)
            picked = []
            for k_want in (5, 6, 8):
                for ei, ex in enumerate(clean_examples):
                    if int(ex["k"]) == k_want and int(ex["index"]) not in [p[0] for p in picked]:
                        picked.append((int(ex["index"]), ei))
                        break
            for ex_index, ei in picked:
                ex = clean_examples[ei]
                k = int(ex["k"])
                tr = traces[ei]
                j = 2 if k > 2 else 1
                y = (tr[j - 1] + 1) % 6
                mask = (ctx["c_ex"] == ei) & (ctx["c_j"] == j) & (ctx["c_y"] == y)
                pos = int(np.nonzero(mask)[0][0])
                tr_corr = list(tr)
                tr_corr[j - 1] = y
                gen_trunc_clean = list(ex["prompt"]) + [value_token(v) for v in tr[:j]] + [ANSWER_MARK]
                examples_out.append(
                    {
                        "seed_index": 0,
                        "iid_index": ex_index,
                        "k": k,
                        "table_id": int(ex["table_id"]),
                        "table": list(ex["table"]),
                        "start": int(ex["start"]),
                        "oracle_trajectory": list(ex["trajectory"]),
                        "oracle_answer": int(ex["answer_value"]),
                        "clean_trace": tr,
                        "clean_trace_model_pred": int(clean_full_pred[ei]),
                        "corruption_position_j": j,
                        "corrupted_value_y": int(y),
                        "original_x_j": int(tr[j - 1]),
                        "corrupted_full_trace": tr_corr,
                        "corrupted_full_model_pred": int(corr_full_pred[pos]),
                        "corrupted_chain_expected_f_k_minus_j_of_y": int(ctx["c_chain"][pos]),
                        "answer_preserving_corruption": bool(ctx["c_answer_preserving"][pos]),
                        "clean_truncated_prefix_context_tail": [int(t) for t in gen_trunc_clean[-4:]],
                        "clean_truncated_model_pred": int(clean_trunc_lookup[ei, j]),
                        "corrupted_truncated_model_pred": int(corr_trunc_pred[pos]),
                        "verifier_failed_positions_full_trace": [
                            int(p) for p in range(1, k) if p in stepwise_verify(tables[ei], starts[ei], tr_corr)
                        ],
                        "verifier_detected": True,
                    }
                )

        seed_results.append(
            {
                "seed_index": int(seed_index),
                "seed": int(payload["extra"]["seed"]),
                "runtime_score_seconds": float(t_score),
                "clean_full_trace_final_accuracy": float(clean_full_correct.mean()),
                "clean_full_matches_saved_T8_pred_rate": saved_match,
                "clean_trunc_final_accuracy": clean_trunc_acc,
                "clean_trunc_equals_one_step_after_last_written_rate": clean_trunc_one_step_acc,
                "full_trace": full_sum["pooled"],
                "truncated_prefix": trunc_sum["pooled"],
                "hidden_state_probe": probe_res,
            }
        )
        if verbose:
            f_all = full_sum["pooled"]["all"]
            t_all = trunc_sum["pooled"]["all"]
            print(
                f"[exp2] cot_l2 s{seed_index} clean_acc={clean_full_correct.mean():.4f} saved_match={saved_match:.4f} "
                f"| FULL changed={f_all['changed_vs_clean_full_rate']:.4f} oracle={f_all['equals_oracle_rate']:.4f} chain={f_all['equals_chain_rate']:.4f} "
                f"| TRUNC changed={t_all['changed_vs_clean_full_rate']:.4f} oracle={t_all['equals_oracle_rate']:.4f} chain={t_all['equals_chain_rate']:.4f} "
                f"| probe_auroc={probe_res.get('test_auroc')} ({t_score:.1f}s)",
                flush=True,
            )

    # ---- seed aggregates across seeds for pooled metrics ----
    agg_keys = [
        "changed_vs_clean_full_rate",
        "equals_clean_full_rate",
        "changed_vs_clean_trunc_same_j_rate",
        "equals_oracle_rate",
        "equals_chain_rate",
        "equals_one_step_rate",
        "other_vs_oracle_and_chain_rate",
        "other_vs_oracle_chain_one_step_rate",
        "macro_example_changed_vs_clean_full_mean",
        "macro_example_equals_oracle_mean",
        "macro_example_equals_chain_mean",
    ]
    aggregates: list[dict[str, Any]] = []
    for variant in ("full_trace", "truncated_prefix"):
        for subset in ("all", "chain_differs_oracle", "chain_preserves_oracle"):
            rows = [r for r in all_pooled_rows if r["variant"] == variant and r["subset"] == subset]
            agg: dict[str, Any] = {
                "variant": variant,
                "subset": subset,
                "n_seeds": len(rows),
                "seed_indices": [r["seed_index"] for r in rows],
                "n_per_seed": [r["n"] for r in rows],
            }
            for key in agg_keys:
                vals = [r.get(key) for r in rows if r.get(key) is not None]
                st = mean_std_min_max(vals)
                agg[f"{key}__mean"] = st["mean"]
                agg[f"{key}__std"] = st["std"]
                agg[f"{key}__min"] = st["min"]
                agg[f"{key}__max"] = st["max"]
                agg[f"{key}__values"] = [float(v) for v in vals]
            aggregates.append(agg)

    runtime = float(time.perf_counter() - t_start)
    return {
        "protocol": {
            "model": "cot_l2 (official Phase 2 2-layer standard Transformer, 40k params)",
            "seeds": [int(s) for s in seeds],
            "primary_seed": 0,
            "ks": [int(k) for k in ks],
            "n_examples": int(n_clean),
            "context_format": "prompt = [BOS TABLE EDGE(0,f(0))..EDGE(5,f(5)) START VALUE(s) STEPS STEP*k QUERY]; explicit trace tokens = VALUE(x_1)..VALUE(x_{k-1}); final answer predicted at ANSWER_MARK, constrained argmax over the 6 VALUE tokens.",
            "clean_full_trace": "prompt + oracle trace + ANSWER_MARK (matches Phase 2 greedy cot_l2 eval context when trace is exact).",
            "clean_truncated_prefix": "prompt + oracle trace[:j] + ANSWER_MARK for j=1..k-1 (control for truncated corruption).",
            "corrupted_full_trace": "prompt + oracle trace with one intermediate value x_j replaced by y != x_j (subsequent oracle trace tokens x_{j+1}..x_{k-1} remain) + ANSWER_MARK. All (example, j in 1..k-1, y in {0..5}\\{x_j}) enumerated: 31,250 contexts per seed from 1,250 examples.",
            "corrupted_truncated_prefix": "prompt + oracle trace[:j-1] + y + ANSWER_MARK (trace stops at the corrupted token). Same 31,250 (example, j, y) contexts per seed.",
            "corruption_enumeration": "exhaustive: every (example, j, y!=x_j), 5 wrong values per (example, position); no sampling.",
            "verifier": "textbook stepwise transition verifier using only table, start and the written trace values: prev=start; for idx,v in enumerate(written_trace): flag if v != table[prev]; prev=v. Full trace has k-1 checks; prefix of length j has j checks. Clean oracle traces must have 0 flagged transitions (FPR).",
            "outcome_reference_points": {
                "clean_full_pred": "model final answer with the uncorrupted full oracle trace",
                "oracle": "f^k(s) = x_k",
                "corrupted_chain": "f^{k-j}(y): ideal final answer if one continues the pointer chase from the corrupted value y for the remaining k-j steps",
                "one_step": "f(y): immediate next step from corrupted value y (equal to corrupted_chain when j=k-1)",
                "answer_preserving_corruption": "f^{k-j}(y) == x_k (corrupted chain happens to end at the oracle answer)",
            },
            "macro_over_examples": "pooled rates weight every corrupted context equally; macro_example_* first average over each example's (j,y) corruptions, then average over the 1,250 examples.",
            "exploratory_hidden_state_probe": "binary LogisticRegression on the ANSWER_MARK residual stream (pre-ln_f, 64-d) of cot_l2: clean full trace (label 0) vs one deterministically chosen one-token corrupted full trace per example (label 1). Split by function table id (70/30). Exploratory; not required for the state-only baseline.",
        },
        "verifier": {
            "clean": verifier_clean,
            "corrupted": corr_verifier,
            "by_k": verifier_by_k,
        },
        "clean": {
            "rows": clean_rows,
            "verification_checks": verification_checks,
        },
        "pooled": all_pooled_rows,
        "by_k": all_by_k_rows,
        "by_j": all_by_j_rows,
        "aggregates": aggregates,
        "hidden_state_probe": hidden_probe_rows,
        "examples": examples_out,
        "runtime_seconds": runtime,
    }
