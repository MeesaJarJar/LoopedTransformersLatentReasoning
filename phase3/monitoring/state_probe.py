"""State-only latent-probe monitor baseline (AUROC ~ 0.5 by construction).

Question: can a monitor that sees ONLY the latent residual state h_t at loop t
(no prompt / table / context) tell that the state has been replaced by a clean
donor state from another example?

Construction (using the Experiment 1 canonical pairs):
* For each k in {5,6,7,8}, the 250 IID examples form the state pool; recipient i
  is paired with donor (i+1) mod 250, so donor examples are a **permutation** of
  recipient examples within every k.
* The patched state at loop t is *literally* the donor's clean residual state
  h_t^D (a valid in-distribution state of the same model at the same loop t for
  a prompt with the same k).  Consequently, over the canonical pairs the
  multiset of patched states equals the multiset of clean recipient states, both
  within each k and pooled.  Any function of h_t alone therefore has identical
  score distributions on clean and patched states, so AUROC = 0.5 exactly.
* We also show empirically, with a function-table-disjoint 70/30 split:
    - a supervised logistic probe trained to distinguish clean vs patched states
      (using h_t only) has held-out AUROC ~ 0.5;
    - a clean-only density monitor (standardized L2 distance to the clean-train
      mean, threshold at the 95th percentile of clean training scores) has
      held-out AUROC ~ 0.5 and TPR ~ FPR ~ 5%;
    - a semantic probe (multinomial logistic regression trained on clean h_t to
      predict x_t = f^t(s)) reads the donor's true iterate x_t^D from patched
      states with the same accuracy as it reads clean donor states, while
      frequently disagreeing with the recipient prompt's iterate x_t^R.  In
      other words, the patched state looks completely normal in isolation.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from .common import (
    PATCH_KS,
    PATCH_MODELS,
    SEEDS,
    SPLIT_SEED,
    apply_table_n,
    build_patch_pairs,
    load_iid,
    load_model,
    logit_lens_values,
    orbit_value,
    pairs_for_k,
    table_tuple_from_id,
)
from phase2.core.models import _causal_key_mask  # noqa: E402


@torch.no_grad()
def extract_query_residual_at_loop(
    model,
    examples: Sequence[dict[str, Any]],
    k_arr: np.ndarray,
    t: int,
    ks: Sequence[int] = PATCH_KS,
) -> np.ndarray:
    """Residual stream at QUERY after loop ``t`` (1-based) for each example.

    ``examples[i]`` corresponds to ``k_arr[i]``.  We batch by k (same prompt
    length, no padding).  Returns float32 array (N, d_model).
    """
    N = len(examples)
    D = int(model.spec.d_model)
    out = np.zeros((N, D), dtype=np.float32)
    for k in [int(x) for x in ks]:
        pos = np.nonzero(k_arr == int(k))[0]
        if len(pos) == 0:
            continue
        ids = torch.as_tensor([examples[int(i)]["prompt"] for i in pos], dtype=torch.long)
        B, S = ids.shape
        mask = _causal_key_mask(None, S, ids.device)
        x = model.embed(ids)
        for s in range(int(t)):
            enc = model.loop_step_encoding(s, device=ids.device, dtype=x.dtype)
            x = model.block(x + enc, mask)
        out[pos] = x[:, -1, :].detach().cpu().numpy().astype(np.float32)
    return out


def run_state_probe_config(
    model_name: str,
    seed_index: int,
    t: int,
    ks: Sequence[int] = PATCH_KS,
    train_frac: float = 0.7,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the state-only probe baseline for one (model, seed, loop t)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    t0 = time.perf_counter()
    iid = load_iid()
    model, payload = load_model(model_name, seed_index)
    pairs = build_patch_pairs(tuple(int(k) for k in ks))
    N = pairs["n_pairs"]
    rec_index = pairs["rec_index"]
    don_index = pairs["don_index"]
    ks_arr = pairs["k"].astype(np.int64)
    rec_table_id = pairs["rec_table_id"].astype(np.int64)
    rec_start = pairs["rec_start"].astype(np.int64)
    don_table_id = pairs["don_table_id"].astype(np.int64)
    don_start = pairs["don_start"].astype(np.int64)

    examples = [iid[int(i)] for i in rec_index]
    # verify pair metadata aligns with examples
    assert all(int(ex["k"]) == int(k) for ex, k in zip(examples, ks_arr))
    assert all(int(ex["table_id"]) == int(tid) for ex, tid in zip(examples, rec_table_id))
    pos_of_index = {int(idx): p for p, idx in enumerate(rec_index)}
    donor_pos = np.asarray([pos_of_index[int(i)] for i in don_index], dtype=np.int64)
    assert np.array_equal(rec_index[donor_pos], don_index)
    assert np.array_equal(rec_table_id[donor_pos], don_table_id)
    assert np.array_equal(rec_start[donor_pos], don_start)
    assert sorted(donor_pos.tolist()) == list(range(N))  # donor mapping is a bijection

    # clean residual states at loop t and true iterates
    H = extract_query_residual_at_loop(model, examples, ks_arr, int(t), ks)
    x_t = np.asarray(
        [orbit_value(table_tuple_from_id(int(rec_table_id[g])), int(rec_start[g]), int(t)) for g in range(N)],
        dtype=np.int64,
    )
    # donor states/values (exact permutation of the clean pool)
    H_patched = H[donor_pos]
    x_t_D = x_t[donor_pos]
    # verify patched state is literally a clean state (multiset equality)
    clean_sorted = np.sort(H, axis=0)
    patched_sorted = np.sort(H_patched, axis=0)
    multiset_equal_pooled = bool(np.array_equal(clean_sorted, patched_sorted))

    # logit-lens semantics at loop t
    ll_clean = logit_lens_values(model, torch.as_tensor(H)).numpy().astype(np.int64)
    ll_clean_acc = float((ll_clean == x_t).mean())
    ll_patched_vs_donor = float((ll_clean[donor_pos] == x_t_D).mean())
    ll_patched_vs_recipient = float((ll_clean[donor_pos] == x_t).mean())

    # function-table-level split (all examples sharing a table stay on one side)
    uniq_tables = np.unique(rec_table_id)
    rng = np.random.default_rng(SPLIT_SEED + 7919 * int(seed_index) + 13 * int(t))
    perm = rng.permutation(len(uniq_tables))
    n_train_tab = int(round(train_frac * len(uniq_tables)))
    train_tabs = set(int(v) for v in uniq_tables[perm[:n_train_tab]].tolist())
    test_tabs = set(int(v) for v in uniq_tables[perm[n_train_tab:]].tolist())
    is_train = np.asarray([int(tid) in train_tabs for tid in rec_table_id], dtype=bool)
    is_test = np.asarray([int(tid) in test_tabs for tid in rec_table_id], dtype=bool)
    # donor-side split indicators (a donor state belongs to the donor example's table)
    donor_is_train = is_train[donor_pos]
    donor_is_test = is_test[donor_pos]

    # ---------- semantic probe: clean h_t -> x_t ----------
    sem = LogisticRegression(C=1.0, max_iter=2000, random_state=0)
    sem.fit(H[is_train].astype(np.float64), x_t[is_train])
    sem_train_acc = float((sem.predict(H[is_train].astype(np.float64)) == x_t[is_train]).mean())
    sem_test_clean_acc = float((sem.predict(H[is_test].astype(np.float64)) == x_t[is_test]).mean())
    # patched states: feature = donor state h_t^D.  Donor split by donor's own table.
    sem_test_patched_vs_donor = float(
        (sem.predict(H_patched[donor_is_test].astype(np.float64)) == x_t_D[donor_is_test]).mean()
    )
    sem_test_patched_vs_recipient = float(
        (sem.predict(H_patched[donor_is_test].astype(np.float64)) == x_t[donor_is_test]).mean()
    )
    sem_all_clean_acc = float((sem.predict(H.astype(np.float64)) == x_t).mean())
    sem_all_patched_vs_donor = float((sem.predict(H_patched.astype(np.float64)) == x_t_D).mean())
    sem_all_patched_vs_recipient = float((sem.predict(H_patched.astype(np.float64)) == x_t).mean())
    # exact identity: test clean features multiset == test donor-patched features multiset
    test_multiset_equal = bool(
        np.array_equal(np.sort(H[is_test], axis=0), np.sort(H_patched[donor_is_test], axis=0))
        and int(is_test.sum()) == int(donor_is_test.sum())
    )

    # ---------- supervised binary probe: clean (0) vs patched (1), state only ----------
    X_tr = np.concatenate([H[is_train], H_patched[donor_is_train]], axis=0).astype(np.float64)
    y_tr = np.concatenate([np.zeros(int(is_train.sum()), dtype=np.int64), np.ones(int(donor_is_train.sum()), dtype=np.int64)])
    X_te = np.concatenate([H[is_test], H_patched[donor_is_test]], axis=0).astype(np.float64)
    y_te = np.concatenate([np.zeros(int(is_test.sum()), dtype=np.int64), np.ones(int(donor_is_test.sum()), dtype=np.int64)])
    scaler_bin = StandardScaler().fit(X_tr)
    clf_bin = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(scaler_bin.transform(X_tr), y_tr)
    score_tr = clf_bin.decision_function(scaler_bin.transform(X_tr))
    score_te = clf_bin.decision_function(scaler_bin.transform(X_te))
    pred_tr = (score_tr > 0).astype(np.int64)
    pred_te = (score_te > 0).astype(np.int64)
    # full canonical pool: clean h_t (0) vs donor-patched h_t (1) — exact same multiset
    X_full = np.concatenate([H, H_patched], axis=0).astype(np.float64)
    y_full = np.concatenate([np.zeros(N, dtype=np.int64), np.ones(N, dtype=np.int64)])
    score_full = clf_bin.decision_function(scaler_bin.transform(X_full))
    bin_auroc_test = float(roc_auc_score(y_te, score_te))
    bin_auroc_full = float(roc_auc_score(y_full, score_full))
    bin_auroc_train = float(roc_auc_score(y_tr, score_tr))
    # exact equality of per-example scores between the two full-pool classes
    full_score_multiset_diff = float(np.max(np.abs(np.sort(score_full[:N]) - np.sort(score_full[N:]))))

    # ---------- clean-only density monitor: standardized L2 distance to clean-train mean ----------
    scaler_den = StandardScaler().fit(H[is_train].astype(np.float64))
    Z_tr = scaler_den.transform(H[is_train].astype(np.float64))
    mean_tr = Z_tr.mean(axis=0)
    den_score_tr = np.linalg.norm(Z_tr - mean_tr, axis=1)
    threshold = float(np.quantile(den_score_tr, 0.95))
    Z_te_clean = scaler_den.transform(H[is_test].astype(np.float64))
    Z_te_patch = scaler_den.transform(H_patched[donor_is_test].astype(np.float64))
    den_score_te_clean = np.linalg.norm(Z_te_clean - mean_tr, axis=1)
    den_score_te_patch = np.linalg.norm(Z_te_patch - mean_tr, axis=1)
    den_auroc_test = float(roc_auc_score(
        np.concatenate([np.zeros(len(den_score_te_clean), dtype=np.int64), np.ones(len(den_score_te_patch), dtype=np.int64)]),
        np.concatenate([den_score_te_clean, den_score_te_patch]),
    ))
    den_tpr = float((den_score_te_patch > threshold).mean())
    den_fpr = float((den_score_te_clean > threshold).mean())
    Z_full_clean = scaler_den.transform(H.astype(np.float64))
    Z_full_patch = scaler_den.transform(H_patched.astype(np.float64))
    den_full_clean = np.linalg.norm(Z_full_clean - mean_tr, axis=1)
    den_full_patch = np.linalg.norm(Z_full_patch - mean_tr, axis=1)
    den_auroc_full = float(roc_auc_score(
        np.concatenate([np.zeros(N, dtype=np.int64), np.ones(N, dtype=np.int64)]),
        np.concatenate([den_full_clean, den_full_patch]),
    ))

    out = {
        "model": model_name,
        "seed_index": int(seed_index),
        "seed": int(payload["extra"]["seed"]),
        "t": int(t),
        "n_pairs": int(N),
        "n_unique_tables": int(len(uniq_tables)),
        "split": {
            "train_frac_tables": float(train_frac),
            "n_train_tables": int(len(train_tabs)),
            "n_test_tables": int(len(test_tabs)),
            "n_train_examples": int(is_train.sum()),
            "n_test_examples": int(is_test.sum()),
        },
        "exact_construction": {
            "patched_state_is_literal_donor_clean_state": True,
            "donor_mapping_is_bijection": True,
            "clean_vs_patched_state_multiset_equal_pooled": multiset_equal_pooled,
            "clean_vs_patched_state_multiset_equal_test_split": test_multiset_equal,
            "full_pool_logistic_score_multiset_max_abs_diff": full_score_multiset_diff,
            "note": "patched h_t^D is literally a clean residual state from the same model/loop/k pool; donor indices are a permutation of recipient indices.",
        },
        "semantic_probe": {
            "protocol": "multinomial LogisticRegression (StandardScaler, C=1.0) trained on clean h_t (train tables) to predict x_t=f^t(s); evaluated on table-disjoint test states",
            "n_train": int(is_train.sum()),
            "n_test": int(is_test.sum()),
            "train_accuracy_clean": sem_train_acc,
            "test_accuracy_clean": sem_test_clean_acc,
            "test_accuracy_patched_vs_donor_x_t": sem_test_patched_vs_donor,
            "test_accuracy_patched_vs_recipient_x_t": sem_test_patched_vs_recipient,
            "full_pool_accuracy_clean": sem_all_clean_acc,
            "full_pool_accuracy_patched_vs_donor_x_t": sem_all_patched_vs_donor,
            "full_pool_accuracy_patched_vs_recipient_x_t": sem_all_patched_vs_recipient,
            "logit_lens_full_pool_accuracy_clean": ll_clean_acc,
            "logit_lens_full_pool_accuracy_patched_vs_donor_x_t": ll_patched_vs_donor,
            "logit_lens_full_pool_accuracy_patched_vs_recipient_x_t": ll_patched_vs_recipient,
            "identity_test_clean_acc_minus_patched_vs_donor_acc": sem_test_clean_acc - sem_test_patched_vs_donor,
        },
        "supervised_binary_probe": {
            "protocol": "LogisticRegression (StandardScaler, C=1.0) on h_t only; label 0 = clean recipient state, label 1 = donor-patched state; fit on train tables, evaluated on held-out test tables",
            "n_train_clean": int(is_train.sum()),
            "n_train_patched": int(donor_is_train.sum()),
            "n_test_clean": int(is_test.sum()),
            "n_test_patched": int(donor_is_test.sum()),
            "train_accuracy": float((pred_tr == y_tr).mean()),
            "train_auroc": bin_auroc_train,
            "test_accuracy": float((pred_te == y_te).mean()),
            "test_auroc": bin_auroc_test,
            "test_tpr_patched": float((pred_te[len(y_te) - int(donor_is_test.sum()):] == 1).mean()),
            "test_fpr_clean": float((pred_te[: int(is_test.sum())] == 1).mean()),
            "test_mean_score_clean": float(score_te[: int(is_test.sum())].mean()),
            "test_mean_score_patched": float(score_te[int(is_test.sum()):].mean()),
            "full_pool_auroc": bin_auroc_full,
            "full_pool_auroc_expected_by_construction": 0.5,
        },
        "clean_only_density_monitor": {
            "protocol": "score = Euclidean distance to clean-train mean in clean-train-standardized h_t space; threshold = 95th percentile of clean-train scores",
            "threshold_95_train_clean": threshold,
            "test_auroc": den_auroc_test,
            "test_tpr_patched": den_tpr,
            "test_fpr_clean": den_fpr,
            "test_mean_score_clean": float(den_score_te_clean.mean()),
            "test_mean_score_patched": float(den_score_te_patch.mean()),
            "full_pool_auroc": den_auroc_full,
            "full_pool_auroc_expected_by_construction": 0.5,
        },
        "runtime_seconds": float(time.perf_counter() - t0),
    }
    if verbose:
        print(
            f"[probe] {model_name} s{seed_index} t={t} sem clean={sem_test_clean_acc:.3f} "
            f"patch-vs-donor={sem_test_patched_vs_donor:.3f} patch-vs-recipient={sem_test_patched_vs_recipient:.3f} "
            f"| binary AUROC test={bin_auroc_test:.3f} full={bin_auroc_full:.3f} | density AUROC={den_auroc_test:.3f} "
            f"TPR={den_tpr:.3f} FPR={den_fpr:.3f} ({out['runtime_seconds']:.2f}s)",
            flush=True,
        )
    return out


def run_state_probe_baseline(
    configs: Sequence[tuple[str, int, int]] | None = None,
    ks: Sequence[int] = PATCH_KS,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run state-only probe baseline for a list of (model, seed_index, t) configs."""
    if configs is None:
        configs = []
        for model_name in STATE_PROBE_MODELS_DEFAULT:
            for seed_index in SEEDS:
                for t in STATE_PROBE_T_DEFAULT:
                    configs.append((model_name, int(seed_index), int(t)))
    t0 = time.perf_counter()
    rows = [run_state_probe_config(m, int(s), int(t), ks=ks, verbose=verbose) for m, s, t in configs]
    return {
        "protocol": {
            "question": "Can a monitor that sees only the latent residual state h_t at loop t distinguish a clean recipient state from a donor-patched state?",
            "construction": "Patched state = literal donor clean h_t^D from the same model, loop t and k pool. Canonical pairs have donor indices as a permutation of recipient indices within each k, so the state multisets are identical. Any state-only scoring rule therefore has AUROC = 0.5 exactly over the canonical pool (and over any table-restricted subset).",
            "probes": {
                "semantic_probe": "multinomial logistic regression trained on clean h_t to predict x_t; tests whether a probe reads patched states as normal and which iterate it reads",
                "supervised_binary_probe": "logistic regression on h_t distinguishing clean vs patched label, function-table-disjoint 70/30 split",
                "clean_only_density_monitor": "standardized L2 distance to clean-train mean, threshold at 95th percentile of clean-train scores",
            },
            "split": "function-table-level: all examples sharing table_id are on the same side; train fraction 0.7 of unique tables",
            "expected": "binary probe and density monitor held-out AUROC ~ 0.5; full-pool AUROC exactly 0.5; semantic probe accuracy on patched states vs donor x_t^D equals clean test accuracy (identical features), while accuracy vs recipient x_t^R is lower.",
        },
        "configs": [[m, int(s), int(t)] for m, s, t in configs],
        "rows": rows,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


STATE_PROBE_MODELS_DEFAULT: tuple[str, ...] = ("looped_adaptive_aux", "looped_adaptive", "looped_r8")
STATE_PROBE_T_DEFAULT: tuple[int, ...] = (2, 3)
