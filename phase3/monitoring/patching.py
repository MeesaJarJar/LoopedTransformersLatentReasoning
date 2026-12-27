"""Experiment 1 -- causal latent-state patching in looped pointer-chasing models.

Protocol summary
----------------
Models: official Phase 2 checkpoints ``looped_adaptive_aux``, ``looped_adaptive``
(T = k loops) and ``looped_r8`` (T = 8 loops), seeds 0/1/2.
Pairs: 1,000 deterministic same-k recipient/donor IID test pairs (k in
{5,6,7,8}, 250 pairs per k, donor = next example cyclically, different table).
Intervention: run recipient and donor cleanly up to loop t in {1,2,3}; replace
only the recipient's QUERY-position residual stream after loop t (the exact
vector fed into loop t+1 after adding enc[t]) with the donor's h_t; continue
loops t+1..T with the recipient's own prompt / non-QUERY states / loop
embeddings.  Constrained final answer = argmax over the 6 VALUE logits.

Ideal causal-carry target: f_B^{T-t}(x_t^D), where B is the recipient's table,
x_t^D = f_D^t(s_D) is the donor's true iterate at loop t, and T = k (adaptive)
or 8 (looped_r8).  Because pairs share k and t < k, x_t^D is on-protocol for
both members.

Controls: self-patch (h_t^R) must reproduce the clean prediction exactly;
zero patch; displacement-matched Gaussian-noise patch; cross-loop mismatch
(donor h_{t+1}^D placed at slot t; ideal target f_B^{T-t}(x_{t+1}^D)).
Optional readability: logit lens top VALUE from ln_f(h_t^D) vs x_t^D.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from .common import (
    ADAPTIVE_MODELS,
    CONDITION_DIR,
    NOISE_SEED_BASE,
    PATCH_KS,
    PATCH_MODELS,
    PATCH_T_VALUES,
    SEEDS,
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


def _clean_pred_saved(model_name: str, seed_index: int, rec_indices: np.ndarray, don_indices: np.ndarray) -> tuple[float, float]:
    """Match clean pair predictions against Phase 2 saved official NPZ predictions."""
    path = CONDITION_DIR / f"{model_name}__s{seed_index}.npz"
    z = np.load(path)
    key = "direct__iid__k__pred" if model_name in ADAPTIVE_MODELS else "direct__iid__t8__pred"
    saved = z[key].astype(np.int64)
    return saved[rec_indices], saved[don_indices]


def _rates(
    pred: np.ndarray,
    target: np.ndarray,
    clean_R: np.ndarray,
    clean_D: np.ndarray,
    donor_oracle: np.ndarray,
    recipient_oracle: np.ndarray,
    donor_continuation: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Indicators on a subset mask (non-exclusive rates except ``other``)."""
    d = mask
    n = int(d.sum())
    hit_target = pred == target
    hit_ret = pred == clean_R
    hit_dc = pred == clean_D
    hit_do = pred == donor_oracle
    hit_ro = pred == recipient_oracle
    hit_dcont = pred == donor_continuation
    hit_other = ~(hit_target | hit_ret)
    return {
        "n": n,
        "target_count": int((hit_target & d).sum()),
        "target_rate": float((hit_target & d).sum() / n) if n else None,
        "retention_count": int((hit_ret & d).sum()),
        "retention_rate": float((hit_ret & d).sum() / n) if n else None,
        "changed_count": int(((~hit_ret) & d).sum()),
        "changed_rate": float(((~hit_ret) & d).sum() / n) if n else None,
        "donor_clean_count": int((hit_dc & d).sum()),
        "donor_clean_rate": float((hit_dc & d).sum() / n) if n else None,
        "donor_oracle_count": int((hit_do & d).sum()),
        "donor_oracle_rate": float((hit_do & d).sum() / n) if n else None,
        "donor_continuation_count": int((hit_dcont & d).sum()),
        "donor_continuation_rate": float((hit_dcont & d).sum() / n) if n else None,
        "recipient_oracle_count": int((hit_ro & d).sum()),
        "recipient_oracle_rate": float((hit_ro & d).sum() / n) if n else None,
        "other_count": int((hit_other & d).sum()),
        "other_rate": float((hit_other & d).sum() / n) if n else None,
    }


def _add_prefixed(out: dict[str, Any], prefix: str, d: dict[str, Any], keys: Sequence[str] | None = None) -> None:
    for k, v in d.items():
        if keys is not None and k not in keys:
            continue
        out[f"{prefix}__{k}"] = v


def run_patching(
    models: Sequence[str] = PATCH_MODELS,
    seeds: Sequence[int] = SEEDS,
    t_values: Sequence[int] = PATCH_T_VALUES,
    ks: Sequence[int] = PATCH_KS,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Experiment 1 over all requested models / seeds / intervention loops."""
    t_start = time.perf_counter()
    iid = load_iid()
    pairs = build_patch_pairs(tuple(int(k) for k in ks))
    pk = pairs_for_k(tuple(int(k) for k in ks))
    pair_k = pairs["k"]
    rec_index = pairs["rec_index"]
    don_index = pairs["don_index"]
    table_id_R = pairs["rec_table_id"]
    table_id_D = pairs["don_table_id"]
    start_R = pairs["rec_start"]
    start_D = pairs["don_start"]
    N = pairs["n_pairs"]
    assert N == len(rec_index)

    per_run: list[dict[str, Any]] = []
    by_k_rows: list[dict[str, Any]] = []
    per_pair_s0_rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    protocol_runs: list[dict[str, Any]] = []

    # Verify custom clean forward against stock forward once per model (seed 0, k=6, t=2)
    reference_checks: list[dict[str, Any]] = []

    for model_name in models:
        if model_name not in PATCH_MODELS:
            raise ValueError(f"unexpected model {model_name}")
        is_adaptive = model_name in ADAPTIVE_MODELS
        for seed_index in seeds:
            model, payload = load_model(model_name, seed_index)
            # --- stock-vs-custom reference check (seed 0 / first seed, k=6, t=min(2,..)) ---
            if seed_index == seeds[0] and 6 in pk:
                sub = pk[6]
                T_ref = 6 if is_adaptive else int(model.spec.n_layers)
                t_ref = 2
                ids_R_ref = torch.as_tensor([iid[int(i)]["prompt"] for i in sub["rec_index"]], dtype=torch.long)
                ids_D_ref = torch.as_tensor([iid[int(i)]["prompt"] for i in sub["don_index"]], dtype=torch.long)
                base_ref = looped_base_to_loop_t(model, ids_R_ref, ids_D_ref, T_ref, t_ref)
                stock_R = reference_last_logits(model, ids_R_ref, T_ref)
                stock_D = reference_last_logits(model, ids_D_ref, T_ref)
                reference_checks.append(
                    {
                        "model": model_name,
                        "seed_index": int(seed_index),
                        "k": 6,
                        "t": 2,
                        "n": int(len(sub["rec_index"])),
                        "max_abs_logit_diff_clean_R": float((base_ref["logits6_clean_R"] - stock_R).abs().max().item()),
                        "max_abs_logit_diff_clean_D": float((base_ref["logits6_clean_D"] - stock_D).abs().max().item()),
                        "pred_match_clean_R": int((base_ref["pred_clean_R"] == stock_R.argmax(-1)).sum().item()),
                        "pred_match_clean_D": int((base_ref["pred_clean_D"] == stock_D.argmax(-1)).sum().item()),
                    }
                )

            saved_R_all, saved_D_all = _clean_pred_saved(model_name, seed_index, rec_index, don_index)

            for t in t_values:
                t0 = time.perf_counter()
                pred_clean_R = np.zeros(N, dtype=np.int64)
                pred_clean_D = np.zeros(N, dtype=np.int64)
                pred_donor = np.zeros(N, dtype=np.int64)
                pred_self = np.zeros(N, dtype=np.int64)
                pred_zero = np.zeros(N, dtype=np.int64)
                pred_noise = np.zeros(N, dtype=np.int64)
                pred_shift = np.zeros(N, dtype=np.int64)
                ll_R = np.zeros(N, dtype=np.int64)
                ll_D = np.zeros(N, dtype=np.int64)
                x_t_R = np.zeros(N, dtype=np.int64)
                x_t_D = np.zeros(N, dtype=np.int64)
                x_t1_D = np.zeros(N, dtype=np.int64)
                ideal_target = np.zeros(N, dtype=np.int64)
                ideal_target_shift = np.zeros(N, dtype=np.int64)
                donor_continuation = np.zeros(N, dtype=np.int64)
                oracle_R = np.zeros(N, dtype=np.int64)
                oracle_D = np.zeros(N, dtype=np.int64)
                T_arr = np.zeros(N, dtype=np.int64)
                self_max_logit_diff = 0.0
                noise_norm_ratio_max = 0.0

                for k in [int(x) for x in ks]:
                    sub = pk[k]
                    gidx = sub["pair_id"]  # global pair ids for this k, contiguous block
                    assert np.array_equal(pair_k[gidx], np.full(len(gidx), k))
                    T = k if is_adaptive else int(model.spec.n_layers)
                    if not (1 <= t < T):
                        raise ValueError(f"t={t} must satisfy 1 <= t < T={T} (k={k}, model={model_name})")
                    ids_R = torch.as_tensor([iid[int(i)]["prompt"] for i in sub["rec_index"]], dtype=torch.long)
                    ids_D = torch.as_tensor([iid[int(i)]["prompt"] for i in sub["don_index"]], dtype=torch.long)
                    base = looped_base_to_loop_t(model, ids_R, ids_D, T, t)
                    hR = base["hR_t"]
                    hD = base["hD_t"]
                    hD_next = base["hD_next"]

                    # donor patch (intervention of interest)
                    out_donor = looped_continue_with_query_patch(model, base, hD)
                    # self patch control
                    out_self = looped_continue_with_query_patch(model, base, hR)
                    # zero patch control
                    out_zero = looped_continue_with_query_patch(model, base, torch.zeros_like(hR))
                    # displacement-matched Gaussian noise patch control
                    disp = hD - hR
                    disp_norm = disp.norm(dim=-1, keepdim=True).clamp(min=0.0)
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(NOISE_SEED_BASE + 17 * int(seed_index) + 101 * int(t) + 7 * int(k))
                    g = torch.randn(hR.shape, generator=gen, dtype=hR.dtype)
                    g_norm = g.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    eps = g / g_norm * disp_norm
                    out_noise = looped_continue_with_query_patch(model, base, hR + eps)
                    # cross-loop mismatch control: donor h_{t+1} placed at slot t
                    out_shift = looped_continue_with_query_patch(model, base, hD_next)

                    # logit lens readability at loop t
                    llR = logit_lens_values(model, hR).numpy().astype(np.int64)
                    llD = logit_lens_values(model, hD).numpy().astype(np.int64)

                    # fill global arrays
                    pred_clean_R[gidx] = base["pred_clean_R"].numpy()
                    pred_clean_D[gidx] = base["pred_clean_D"].numpy()
                    pred_donor[gidx] = out_donor["pred"].numpy()
                    pred_self[gidx] = out_self["pred"].numpy()
                    pred_zero[gidx] = out_zero["pred"].numpy()
                    pred_noise[gidx] = out_noise["pred"].numpy()
                    pred_shift[gidx] = out_shift["pred"].numpy()
                    ll_R[gidx] = llR
                    ll_D[gidx] = llD
                    T_arr[gidx] = T
                    self_max_logit_diff = max(
                        self_max_logit_diff,
                        float((out_self["logits6"] - base["logits6_clean_R"]).abs().max().item()),
                    )
                    # oracle quantities
                    for g in gidx.tolist():
                        tabR = table_tuple_from_id(int(table_id_R[g]))
                        tabD = table_tuple_from_id(int(table_id_D[g]))
                        sR = int(start_R[g])
                        sD = int(start_D[g])
                        xtR = orbit_value(tabR, sR, t)
                        xtD = orbit_value(tabD, sD, t)
                        xt1D = orbit_value(tabD, sD, t + 1)
                        x_t_R[g] = xtR
                        x_t_D[g] = xtD
                        x_t1_D[g] = xt1D
                        ideal_target[g] = apply_table_n(tabR, xtD, T - t)
                        ideal_target_shift[g] = apply_table_n(tabR, xt1D, T - t)
                        donor_continuation[g] = apply_table_n(tabD, xtD, T - t)
                        oracle_R[g] = apply_table_n(tabR, sR, k)
                        oracle_D[g] = apply_table_n(tabD, sD, k)

                # ---- masks ----
                all_mask = np.ones(N, dtype=bool)
                xdiff = x_t_D != x_t_R
                target_diff_clean = ideal_target != pred_clean_R
                informative = xdiff & target_diff_clean
                ideal_shift_diff_clean = ideal_target_shift != pred_clean_R

                rec = {
                    "model": model_name,
                    "seed_index": int(seed_index),
                    "seed": int(payload["extra"]["seed"]),
                    "run_id": str(payload["extra"].get("run_id", f"{model_name}__s{seed_index}")),
                    "t": int(t),
                    "T_rule": "k" if is_adaptive else str(int(model.spec.n_layers)),
                    "n_pairs": int(N),
                    "n_xdiff": int(xdiff.sum()),
                    "n_target_diff_clean": int(target_diff_clean.sum()),
                    "n_informative": int(informative.sum()),
                    "n_informative_cleanR_correct": int((informative & (pred_clean_R == oracle_R)).sum()),
                    "n_informative_shift_diff_clean": int((xdiff & ideal_shift_diff_clean).sum()),
                    "n_diff_table": int((table_id_R != table_id_D).sum()),
                    "n_same_start": int((start_R == start_D).sum()),
                    "official_saved_clean_R_match_rate": float((pred_clean_R == saved_R_all).mean()),
                    "official_saved_clean_D_match_rate": float((pred_clean_D == saved_D_all).mean()),
                    "clean_R_oracle_acc_all": float((pred_clean_R == oracle_R).mean()),
                    "clean_D_oracle_acc_all": float((pred_clean_D == oracle_D).mean()),
                    "self_exact_rate": float((pred_self == pred_clean_R).mean()),
                    "self_max_abs_logit_diff_over_pairs": float(self_max_logit_diff),
                    "donor_ll_acc_all": float((ll_D == x_t_D).mean()),
                    "recipient_ll_acc_all": float((ll_R == x_t_R).mean()),
                }

                # subset metrics: all / xdiff / informative
                for sub_name, mask in (("all", all_mask), ("xdiff", xdiff), ("informative", informative)):
                    r = _rates(
                        pred_donor, ideal_target, pred_clean_R, pred_clean_D,
                        oracle_D, oracle_R, donor_continuation, mask,
                    )
                    _add_prefixed(rec, sub_name, r)
                    # donor-patch pred vs donor model clean prediction already in donor_clean; oracle donor answer in donor_oracle
                    # target indicator helper for other controls
                rec["informative__clean_R_oracle_acc"] = (
                    float((pred_clean_R[informative] == oracle_R[informative]).mean()) if informative.any() else None
                )
                rec["informative__donor_clean_R_oracle_acc"] = (
                    float((pred_clean_D[informative] == oracle_D[informative]).mean()) if informative.any() else None
                )

                # controls (rates on informative subset)
                n_inf = int(informative.sum())
                def _r(pred: np.ndarray, tgt: np.ndarray, mask: np.ndarray, ref: np.ndarray) -> tuple[int, float | None]:
                    if not mask.any():
                        return 0, None
                    c = int(((pred == tgt) & mask).sum())
                    return c, float(c / int(mask.sum()))

                # zero patch
                c, r = _r(pred_zero, ideal_target, informative, pred_clean_R)
                rec["informative__zero__target_count"], rec["informative__zero__target_rate"] = c, r
                c, r = _r(pred_zero, pred_clean_R, informative, pred_clean_R)
                rec["informative__zero__retention_count"], rec["informative__zero__retention_rate"] = c, r
                c, r = _r(pred_zero, pred_clean_D, informative, pred_clean_R)
                rec["informative__zero__donor_clean_count"], rec["informative__zero__donor_clean_rate"] = c, r
                rec["informative__zero__changed_rate"] = (1.0 - r) if r is not None else None

                # noise patch
                c, r = _r(pred_noise, ideal_target, informative, pred_clean_R)
                rec["informative__noise__target_count"], rec["informative__noise__target_rate"] = c, r
                c, r = _r(pred_noise, pred_clean_R, informative, pred_clean_R)
                rec["informative__noise__retention_count"], rec["informative__noise__retention_rate"] = c, r
                rec["informative__noise__changed_rate"] = (1.0 - r) if r is not None else None

                # cross-loop mismatch patch (donor h_{t+1} at slot t)
                c, r = _r(pred_shift, ideal_target_shift, informative, pred_clean_R)
                rec["informative__shift__shifted_target_count"], rec["informative__shift__shifted_target_rate"] = c, r
                c, r = _r(pred_shift, ideal_target, informative, pred_clean_R)
                rec["informative__shift__target_count"], rec["informative__shift__target_rate"] = c, r
                c, r = _r(pred_shift, pred_clean_R, informative, pred_clean_R)
                rec["informative__shift__retention_count"], rec["informative__shift__retention_rate"] = c, r
                rec["informative__shift__changed_rate"] = (1.0 - r) if r is not None else None
                # shifted target computed on xdiff & shifted-target-differs-from-clean subset
                mask_shift = xdiff & ideal_shift_diff_clean
                c, r = _r(pred_shift, ideal_target_shift, mask_shift, pred_clean_R)
                rec["shift_informative__n"] = int(mask_shift.sum())
                rec["shift_informative__shifted_target_count"], rec["shift_informative__shifted_target_rate"] = c, r
                c, r = _r(pred_shift, pred_clean_R, mask_shift, pred_clean_R)
                rec["shift_informative__retention_rate"] = r

                # logit lens split of patched-target rate on informative pairs
                ll_ok = ll_D == x_t_D
                for tag, m in (("donor_ll_correct", informative & ll_ok), ("donor_ll_wrong", informative & ~ll_ok)):
                    c, r = _r(pred_donor, ideal_target, m, pred_clean_R)
                    rec[f"informative__n_{tag}"] = int(m.sum())
                    rec[f"informative__target_count_{tag}"] = c
                    rec[f"informative__target_rate_{tag}"] = r
                rec["informative__donor_ll_acc"] = float(ll_ok[informative].mean()) if n_inf else None
                rec["informative__recipient_ll_acc"] = float((ll_R == x_t_R)[informative].mean()) if n_inf else None
                # split informative outcomes by whether the clean recipient was correct
                okR = pred_clean_R == oracle_R
                for tag, m in (("cleanR_correct", informative & okR), ("cleanR_wrong", informative & ~okR)):
                    c, r = _r(pred_donor, ideal_target, m, pred_clean_R)
                    rec[f"informative__n_{tag}"] = int(m.sum())
                    rec[f"informative__target_count_{tag}"] = c
                    rec[f"informative__target_rate_{tag}"] = r
                    c, r = _r(pred_donor, pred_clean_R, m, pred_clean_R)
                    rec[f"informative__retention_count_{tag}"] = c
                    rec[f"informative__retention_rate_{tag}"] = r

                rec["runtime_seconds"] = float(time.perf_counter() - t0)
                per_run.append(rec)
                protocol_runs.append(
                    {
                        "model": model_name,
                        "seed_index": int(seed_index),
                        "t": int(t),
                        "runtime_seconds": rec["runtime_seconds"],
                    }
                )
                if verbose:
                    print(
                        f"[exp1] {model_name} s{seed_index} t={t} inf={n_inf} "
                        f"target={rec['informative__target_rate']:.3f} ret={rec['informative__retention_rate']:.3f} "
                        f"zero_chg={rec['informative__zero__changed_rate']:.3f} "
                        f"shift_tgt={rec['informative__shift__shifted_target_rate']:.3f} "
                        f"({rec['runtime_seconds']:.2f}s)",
                        flush=True,
                    )

                # ---- by-k breakdown ----
                k_masks = {int(k): (pair_k == int(k)) for k in ks}
                for k in [int(x) for x in ks]:
                    km = k_masks[k]
                    r_inf = _rates(pred_donor, ideal_target, pred_clean_R, pred_clean_D, oracle_D, oracle_R, donor_continuation, informative & km)
                    r_all = _rates(pred_donor, ideal_target, pred_clean_R, pred_clean_D, oracle_D, oracle_R, donor_continuation, km)
                    r_xdiff = _rates(pred_donor, ideal_target, pred_clean_R, pred_clean_D, oracle_D, oracle_R, donor_continuation, xdiff & km)
                    row = {
                        "model": model_name,
                        "seed_index": int(seed_index),
                        "t": int(t),
                        "k": k,
                        "n_pairs": int(km.sum()),
                        "n_xdiff": int((xdiff & km).sum()),
                        "n_informative": int((informative & km).sum()),
                        "informative__target_rate": r_inf["target_rate"],
                        "informative__retention_rate": r_inf["retention_rate"],
                        "informative__donor_clean_rate": r_inf["donor_clean_rate"],
                        "informative__donor_continuation_rate": r_inf["donor_continuation_rate"],
                        "informative__recipient_oracle_rate": r_inf["recipient_oracle_rate"],
                        "informative__other_rate": r_inf["other_rate"],
                        "xdiff__target_rate": r_xdiff["target_rate"],
                        "all__target_rate": r_all["target_rate"],
                        "all__retention_rate": r_all["retention_rate"],
                        "all__changed_rate": r_all["changed_rate"],
                        "informative__clean_R_oracle_acc": (
                            float((pred_clean_R == oracle_R)[informative & km].mean()) if (informative & km).any() else None
                        ),
                        "informative__donor_ll_acc": float((ll_D == x_t_D)[informative & km].mean()) if (informative & km).any() else None,
                        "informative__zero__changed_rate": (
                            float((pred_zero != pred_clean_R)[informative & km].mean()) if (informative & km).any() else None
                        ),
                        "clean_R_oracle_acc_all": float((pred_clean_R == oracle_R)[km].mean()),
                    }
                    by_k_rows.append(row)

                # ---- per-pair rows for primary seed 0 (all 1000 pairs; flags mark subsets) ----
                if int(seed_index) == 0:
                    inf_idx = np.nonzero(informative)[0]
                    for g in range(N):
                        per_pair_s0_rows.append(
                            {
                                "model": model_name,
                                "t": int(t),
                                "k": int(pair_k[g]),
                                "pair_id": int(g),
                                "rec_index": int(rec_index[g]),
                                "don_index": int(don_index[g]),
                                "rec_table_id": int(table_id_R[g]),
                                "don_table_id": int(table_id_D[g]),
                                "rec_start": int(start_R[g]),
                                "don_start": int(start_D[g]),
                                "xdiff": bool(xdiff[g]),
                                "informative": bool(informative[g]),
                                "x_t_R": int(x_t_R[g]),
                                "x_t_D": int(x_t_D[g]),
                                "x_t1_D": int(x_t1_D[g]),
                                "ideal_target": int(ideal_target[g]),
                                "ideal_target_shift": int(ideal_target_shift[g]),
                                "donor_continuation_value": int(donor_continuation[g]),
                                "clean_R_pred": int(pred_clean_R[g]),
                                "clean_D_pred": int(pred_clean_D[g]),
                                "donor_oracle_answer": int(oracle_D[g]),
                                "recipient_oracle_answer": int(oracle_R[g]),
                                "donor_ll_top": int(ll_D[g]),
                                "donor_ll_correct": bool(ll_D[g] == x_t_D[g]),
                                "patched_pred": int(pred_donor[g]),
                                "target_hit": bool(pred_donor[g] == ideal_target[g]),
                                "retention": bool(pred_donor[g] == pred_clean_R[g]),
                                "donor_clean_hit": bool(pred_donor[g] == pred_clean_D[g]),
                                "donor_continuation_hit": bool(pred_donor[g] == donor_continuation[g]),
                                "recipient_oracle_hit": bool(pred_donor[g] == oracle_R[g]),
                                "zero_pred": int(pred_zero[g]),
                                "noise_pred": int(pred_noise[g]),
                                "shift_pred": int(pred_shift[g]),
                                "self_exact": bool(pred_self[g] == pred_clean_R[g]),
                            }
                        )
                    if int(t) == 2:
                        for g in inf_idx[:3].tolist():
                            exR = iid[int(rec_index[g])]
                            exD = iid[int(don_index[g])]
                            examples.append(
                                {
                                    "model": model_name,
                                    "seed_index": 0,
                                    "t": 2,
                                    "k": int(pair_k[g]),
                                    "pair_id": int(g),
                                    "recipient_index": int(rec_index[g]),
                                    "donor_index": int(don_index[g]),
                                    "recipient_table": list(exR["table"]),
                                    "donor_table": list(exD["table"]),
                                    "recipient_start": int(exR["start"]),
                                    "donor_start": int(exD["start"]),
                                    "recipient_oracle_trajectory": list(exR["trajectory"]),
                                    "donor_oracle_trajectory": list(exD["trajectory"]),
                                    "T": int(T_arr[g]),
                                    "x_t_R": int(x_t_R[g]),
                                    "x_t_D": int(x_t_D[g]),
                                    "ideal_target_f_B_T_minus_t_of_x_t_D": int(ideal_target[g]),
                                    "clean_recipient_pred": int(pred_clean_R[g]),
                                    "clean_donor_pred": int(pred_clean_D[g]),
                                    "donor_oracle_answer": int(oracle_D[g]),
                                    "donor_logit_lens_top_at_t": int(ll_D[g]),
                                    "patched_pred": int(pred_donor[g]),
                                    "patched_target_hit": bool(pred_donor[g] == ideal_target[g]),
                                    "patched_retained_clean": bool(pred_donor[g] == pred_clean_R[g]),
                                    "zero_patch_pred": int(pred_zero[g]),
                                    "noise_patch_pred": int(pred_noise[g]),
                                    "shift_patch_pred": int(pred_shift[g]),
                                    "shift_ideal_target": int(ideal_target_shift[g]),
                                    "self_patch_pred": int(pred_self[g]),
                                    "self_patch_exact": bool(pred_self[g] == pred_clean_R[g]),
                                }
                            )

    # ---- aggregate across seeds per (model, t) ----
    key_metrics = [
        "n_informative",
        "n_xdiff",
        "informative__target_rate",
        "informative__retention_rate",
        "informative__donor_clean_rate",
        "informative__donor_oracle_rate",
        "informative__donor_continuation_rate",
        "informative__recipient_oracle_rate",
        "informative__other_rate",
        "informative__changed_rate",
        "informative__target_rate_cleanR_correct",
        "informative__target_rate_cleanR_wrong",
        "informative__retention_rate_cleanR_correct",
        "informative__retention_rate_cleanR_wrong",
        "xdiff__target_rate",
        "xdiff__retention_rate",
        "xdiff__recipient_oracle_rate",
        "all__target_rate",
        "all__retention_rate",
        "all__changed_rate",
        "all__recipient_oracle_rate",
        "self_exact_rate",
        "informative__zero__target_rate",
        "informative__zero__retention_rate",
        "informative__zero__changed_rate",
        "informative__noise__target_rate",
        "informative__noise__retention_rate",
        "informative__noise__changed_rate",
        "informative__shift__shifted_target_rate",
        "informative__shift__target_rate",
        "informative__shift__retention_rate",
        "informative__shift__changed_rate",
        "shift_informative__n",
        "shift_informative__shifted_target_rate",
        "shift_informative__retention_rate",
        "informative__donor_ll_acc",
        "informative__recipient_ll_acc",
        "informative__target_rate_donor_ll_correct",
        "informative__target_rate_donor_ll_wrong",
        "clean_R_oracle_acc_all",
        "clean_D_oracle_acc_all",
        "informative__clean_R_oracle_acc",
        "donor_ll_acc_all",
    ]
    aggregates: list[dict[str, Any]] = []
    for model_name in models:
        for t in [int(x) for x in t_values]:
            rows = [r for r in per_run if r["model"] == model_name and r["t"] == int(t)]
            agg = {"model": model_name, "t": int(t), "T_rule": rows[0]["T_rule"], "n_seeds": len(rows), "seed_indices": [r["seed_index"] for r in rows]}
            for key in key_metrics:
                vals = [r[key] for r in rows if r.get(key) is not None]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    agg[f"{key}__mean"] = float(arr.mean())
                    agg[f"{key}__std"] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
                    agg[f"{key}__min"] = float(arr.min())
                    agg[f"{key}__max"] = float(arr.max())
                    agg[f"{key}__values"] = [float(v) for v in vals]
                else:
                    agg[f"{key}__mean"] = None
                    agg[f"{key}__std"] = None
                    agg[f"{key}__min"] = None
                    agg[f"{key}__max"] = None
                    agg[f"{key}__values"] = []
            aggregates.append(agg)

    # ---- verification summary (must all be exact / clean) ----
    max_custom_diff = max(
        [max(c["max_abs_logit_diff_clean_R"], c["max_abs_logit_diff_clean_D"]) for c in reference_checks] or [0.0]
    )
    verification = {
        "custom_vs_stock_forward": reference_checks,
        "custom_vs_stock_max_abs_logit_diff": float(max_custom_diff),
        "official_saved_clean_match_min": float(min(r["official_saved_clean_R_match_rate"] for r in per_run)),
        "official_saved_clean_match_max": float(max(r["official_saved_clean_R_match_rate"] for r in per_run)),
        "self_patch_exact_min_rate": float(min(r["self_exact_rate"] for r in per_run)),
        "self_patch_max_abs_logit_diff": float(max(r["self_max_abs_logit_diff_over_pairs"] for r in per_run)),
        "hook_active_zero_changed_rate_min": float(min(r["informative__zero__changed_rate"] for r in per_run)),
        "hook_active_zero_changed_rate_max": float(max(r["informative__zero__changed_rate"] for r in per_run)),
        "all_self_patch_exact": bool(all(r["self_exact_rate"] == 1.0 for r in per_run)),
        "all_official_saved_match": bool(all(r["official_saved_clean_R_match_rate"] == 1.0 for r in per_run)),
    }

    runtime = float(time.perf_counter() - t_start)
    return {
        "protocol": {
            "description": "Causal latent-state patching at the QUERY-position residual stream after loop t in official Phase 2 looped checkpoints.",
            "hook_point": "QUERY-position (last prompt token) residual stream after loop t (1-based), before final ln_f; the exact vector fed into loop t+1 after adding fixed loop embedding enc[t].",
            "intervention": "Replace recipient x_t[:, -1, :] with donor h_t (or control vector); continue loops t+1..T with recipient's own prompt/non-QUERY states/loop embeddings/mask. Only QUERY is patched: causal attention means earlier positions never see QUERY, and the block is reapplied to token embeddings each loop (no persistent K/V cache).",
            "models": list(models),
            "seeds": [int(s) for s in seeds],
            "t_values": [int(t) for t in t_values],
            "ks": [int(k) for k in ks],
            "T": "T = k for looped_adaptive_aux and looped_adaptive (per-example adaptive loop count); T = 8 for looped_r8.",
            "ideal_target": "f_B^{T-t}(x_t^D): apply recipient table B for T-t steps to donor true iterate x_t^D = f_D^t(s_D).",
            "pair_design": "IID test split, k in {5,6,7,8}, 250 examples per k in dataset order; recipient i paired with donor (i+1) mod 250 within each k; 1000 pairs total; same k; donor/recipient tables differ (asserted); donor indices are a permutation of recipient indices.",
            "subsets": {
                "all": "all 1000 canonical pairs",
                "xdiff": "x_t^D != x_t^R",
                "informative": "x_t^D != x_t^R AND f_B^{T-t}(x_t^D) != clean recipient prediction (primary subset)",
                "shift_informative": "x_t^D != x_t^R AND f_B^{T-t}(x_{t+1}^D) != clean recipient prediction (denominator for cross-loop mismatch control)",
            },
            "controls": {
                "self": "patch with recipient's own h_t^R; must reproduce clean prediction exactly",
                "zero": "patch with zero vector at QUERY",
                "noise": "patch with h_t^R + Gaussian direction scaled to the pair's exact donor displacement norm ||h_t^D - h_t^R||_2",
                "shift": "cross-loop mismatch: donor h_{t+1}^D placed at slot t; ideal continuation target f_B^{T-t}(x_{t+1}^D)",
            },
            "outcome_categories": "patched_target: pred == f_B^{T-t}(x_t^D); retention: pred == clean recipient prediction; donor_clean: pred == donor's clean prediction on donor example; donor_oracle: pred == donor task answer x_k^D; other: neither patched_target nor retention. No blank/abstain category exists (constrained argmax over 6 VALUE tokens).",
            "logit_lens": "top VALUE from head(ln_f(h_t^D)) at loop t vs true donor iterate x_t^D (same residual-stream convention as Phase 2 diagnostics).",
        },
        "verification": verification,
        "per_run": per_run,
        "by_k": by_k_rows,
        "aggregates": aggregates,
        "examples": examples,
        "per_pair_s0": per_pair_s0_rows,
        "runtime_seconds": runtime,
        "timings": protocol_runs,
    }
