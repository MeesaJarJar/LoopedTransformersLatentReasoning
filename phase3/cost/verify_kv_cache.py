"""Verify real KV-cached CoT decoding against Phase 2's no-cache generator.

Checks, for selected seeds / splits / budgets:
  * cached vs no-cache greedy outputs (final answer, trace tokens, trace length,
    marker emitted/forced) and cost arrays;
  * cached vs saved official per-example outputs in
    ``results/phase2/official/conditions/cot_l2__s*.npz`` for budgets with saved
    official results (0, 8, 16 for the default verification budgets);
  * cached vs no-cache decision logits (max abs diff, allclose, argmax) on a
    sample of prompts;
  * T=32/64 use the dynamic context check (the Phase 2 preflight guard rejects
    every full split for those budgets because max_prompt + T + 1 > 48).  The
    no-cache reference is a per-example mirror of ``generate_cot`` with only the
    preflight guard relaxed; the mirror is separately checked equal to Phase 2's
    generator on strict budgets.  Completed T=32/64 examples are also compared
    against saved official T=16 outputs for examples whose T=16 marker was
    voluntary (same stopping path).

Usage (from repository root):
    python -m phase3.cost.verify_kv_cache --output-dir results/phase3/cost
    python -m phase3.cost.verify_kv_cache --n-examples 500 --output-dir results/phase3/cost
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase2.core.generate import generate_cot
from phase2.core.tasks import ANSWER_MARK
from phase2.core.train import load_checkpoint
from phase3.cost.common import (
    DEFAULT_OFFICIAL_DIR,
    DEFAULT_OUTPUT_DIR,
    SPLITS,
    collect_env,
    configure_torch_threads,
    cpu_load_snapshot,
    ensure_dir,
    load_eval_splits,
    load_official_summary,
    parse_int_list,
    parse_str_list,
    print_progress,
    save_json,
    stratified_subset_indices,
    to_jsonable,
    utc_now_iso,
    write_csv,
)
from phase3.cost.kv_cache import (
    ContextLimitExceeded,
    compare_cot_outputs,
    compare_logits_cached_vs_nocache,
    generate_cot_cached,
    generate_cot_nocache_relaxed,
)

STRICT_CONTEXT_BUDGET_MAX = 16
OFFICIAL_NPZ_BUDGETS = {0, 1, 2, 4, 8, 12, 16}


def _official_crosscheck_arrays(npz: Any, split: str, budget: int) -> dict[str, np.ndarray] | None:
    prefix = f"cot__{split}__T{budget}__"
    keys = {
        "pred": prefix + "pred",
        "trace_len": prefix + "trace_len",
        "marker_emitted": prefix + "marker_emitted",
        "forced_marker": prefix + "forced_marker",
    }
    if not all(k in npz.files for k in keys.values()):
        return None
    return {short: npz[key] for short, key in keys.items()}


def _compare_to_official(
    out: dict[str, Any],
    official: dict[str, np.ndarray],
    global_indices: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    global_indices = np.asarray(global_indices, dtype=np.int64)
    if mask is None:
        mask = np.ones(global_indices.size, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    checked = 0
    matched = 0
    first_bad: int | None = None
    field_counts = {"pred": 0, "trace_len": 0, "marker_emitted": 0, "forced_marker": 0}
    for local_i, gi in enumerate(global_indices.tolist()):
        if not bool(mask[local_i]):
            continue
        checked += 1
        checks = {
            "pred": int(out["predictions"][local_i]) == int(official["pred"][gi]),
            "trace_len": int(out["trace_len"][local_i]) == int(official["trace_len"][gi]),
            "marker_emitted": bool(out["marker_emitted"][local_i]) == bool(official["marker_emitted"][gi]),
            "forced_marker": bool(out["forced_marker"][local_i]) == bool(official["forced_marker"][gi]),
        }
        for k, ok in checks.items():
            field_counts[k] += int(ok)
        if all(checks.values()):
            matched += 1
        elif first_bad is None:
            first_bad = int(gi)
    return {
        "n_checked": int(checked),
        "n_match": int(matched),
        "all_match": bool(checked == matched),
        "match_rate": float(matched / checked) if checked else None,
        "first_mismatch_index": first_bad,
        "field_match_counts": field_counts,
    }


def _aggregate_verification(rows: list[dict[str, Any]], logit_rows: list[dict[str, Any]], mirror_rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n_rows = len(rows)
    n_requested = int(sum(int(r["n_requested"]) for r in rows))
    n_completed = int(sum(int(r["n_completed"]) for r in rows))
    n_overflow = int(sum(int(r["n_overflow"]) for r in rows))
    n_matched = int(sum(int(r["all_match"]) for r in rows))
    status_all = all(bool(r["completion_status_match"]) for r in rows)
    first_mismatch = None
    for r in rows:
        if int(r["n_mismatch"]) > 0:
            first_mismatch = {
                "seed": int(r["seed"]),
                "split": r["split"],
                "budget": int(r["budget"]),
                "example_index": r.get("first_mismatch_index"),
                "n_mismatch": int(r["n_mismatch"]),
            }
            break
    # Official cross-check aggregation, overall and by budget.
    off_checked = int(sum(int(r.get("official_n_checked", 0)) for r in rows))
    off_match = int(sum(int(r.get("official_n_match", 0)) for r in rows))
    off_first = None
    by_budget: dict[str, Any] = {}
    for r in rows:
        b = str(int(r["budget"]))
        e = by_budget.setdefault(
            b,
            {
                "budget": int(r["budget"]),
                "n_runs": 0,
                "n_requested": 0,
                "n_completed": 0,
                "n_overflow": 0,
                "n_matched": 0,
                "official_n_checked": 0,
                "official_n_match": 0,
            },
        )
        e["n_runs"] += 1
        e["n_requested"] += int(r["n_requested"])
        e["n_completed"] += int(r["n_completed"])
        e["n_overflow"] += int(r["n_overflow"])
        e["n_matched"] += int(r["all_match"])
        e["official_n_checked"] += int(r.get("official_n_checked", 0))
        e["official_n_match"] += int(r.get("official_n_match", 0))
        if off_first is None and int(r.get("official_n_mismatch", 0)) > 0:
            off_first = {
                "seed": int(r["seed"]),
                "split": r["split"],
                "budget": int(r["budget"]),
                "example_index": r.get("official_first_mismatch_index"),
            }
    for e in by_budget.values():
        e["match_rate"] = float(e["n_matched"] / e["n_completed"]) if e["n_completed"] else None
        e["official_match_rate"] = (
            float(e["official_n_match"] / e["official_n_checked"]) if e["official_n_checked"] else None
        )
    # Logit checks.
    n_logit = len(logit_rows)
    logit_allclose = sum(1 for r in logit_rows if bool(r["allclose"]))
    logit_argmax = sum(1 for r in logit_rows if bool(r["argmax_equal"]))
    logit_out = sum(1 for r in logit_rows if bool(r["outputs_match"]))
    logit_first = None
    for r in logit_rows:
        if not (bool(r["allclose"]) and bool(r["argmax_equal"]) and bool(r["outputs_match"])):
            logit_first = {
                "seed": int(r["seed"]),
                "split": r["split"],
                "example_index": r.get("example_index"),
                "budget": int(r["budget"]),
                "max_abs_diff": r["max_abs_diff"],
                "allclose": bool(r["allclose"]),
                "argmax_equal": bool(r["argmax_equal"]),
                "outputs_match": bool(r["outputs_match"]),
            }
            break
    mirror_examples = int(sum(int(r["n"]) for r in mirror_rows))
    mirror_matched = int(sum(int(r["all_match"]) for r in mirror_rows))
    mirror_first = None
    for r in mirror_rows:
        if int(r["all_match"]) != int(r["n"]):
            mirror_first = {"seed": r["seed"], "split": r["split"], "budget": r["budget"], "example_index": r["first_mismatch_index"]}
            break
    return {
        "n_runs": n_rows,
        "n_examples_requested": n_requested,
        "n_examples_completed": n_completed,
        "n_examples_overflow_excluded": n_overflow,
        "overflow_rate_requested": float(n_overflow / n_requested) if n_requested else None,
        "n_examples_compared": n_completed,
        "n_matched": n_matched,
        "n_mismatch": int(n_completed - n_matched),
        "match_rate": float(n_matched / n_completed) if n_completed else None,
        "first_mismatch": first_mismatch,
        "completion_status_match_all": bool(status_all),
        "cached_vs_nocache": {
            "by_budget": {k: by_budget[k] for k in sorted(by_budget, key=lambda x: int(x))},
        },
        "official_crosscheck": {
            "n_checked": off_checked,
            "n_match": off_match,
            "n_mismatch": int(off_checked - off_match),
            "match_rate": float(off_match / off_checked) if off_checked else None,
            "first_mismatch": off_first,
            "note": (
                "Budgets with saved official per-example arrays (0,8,16) are checked on all selected examples; "
                "completed T=32/64 examples are checked against saved official T=16 outputs only for examples whose "
                "T=16 marker was voluntary (same stopping path)."
            ),
        },
        "logits": {
            "n_checks": n_logit,
            "atol": logit_rows[0]["atol"] if logit_rows else None,
            "rtol": logit_rows[0]["rtol"] if logit_rows else None,
            "allclose_count": int(logit_allclose),
            "allclose_rate": float(logit_allclose / n_logit) if n_logit else None,
            "argmax_equal_count": int(logit_argmax),
            "argmax_equal_rate": float(logit_argmax / n_logit) if n_logit else None,
            "outputs_match_count": int(logit_out),
            "outputs_match_rate": float(logit_out / n_logit) if n_logit else None,
            "max_abs_diff": max((float(r["max_abs_diff"]) for r in logit_rows), default=None),
            "mean_abs_diff": float(np.mean([float(r["mean_abs_diff"]) for r in logit_rows])) if logit_rows else None,
            "max_prefill_abs_diff": max((float(r["prefill_max_abs_diff"]) for r in logit_rows), default=None),
            "first_mismatch": logit_first,
        },
        "mirror_equivalence": {
            "n_checks": len(mirror_rows),
            "n_examples": mirror_examples,
            "n_matched": mirror_matched,
            "all_match": bool(mirror_rows) and mirror_matched == mirror_examples,
            "first_mismatch": mirror_first,
            "note": "phase3 per-example no-cache mirror with dynamic context guard vs Phase 2 generate_cot on strict budgets (0,8,16).",
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verify KV-cached CoT decoding against Phase 2 no-cache generation.")
    p.add_argument("--official-dir", default=str(DEFAULT_OFFICIAL_DIR), help="Phase 2 official results dir")
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output dir for verification.json/csv")
    p.add_argument("--seeds", default="0,1,2", help="Comma-separated seed indices")
    p.add_argument("--splits", default=",".join(SPLITS), help="Comma-separated splits")
    p.add_argument("--budgets", default="0,8,16,32,64", help="Comma-separated CoT budgets")
    p.add_argument("--n-examples", type=int, default=0, help="Examples per split/budget (0 = all)")
    p.add_argument("--subset-seed", type=int, default=0, help="Seed for stratified subsampling")
    p.add_argument("--max-logit-prompts-per-split", type=int, default=2, help="Logit checks per split/budget/seed")
    p.add_argument("--logit-atol", type=float, default=1e-5)
    p.add_argument("--logit-rtol", type=float, default=1e-5)
    p.add_argument("--mirror-n", type=int, default=5, help="Examples per split/budget for mirror-equivalence check")
    p.add_argument("--device", default="cpu")
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--skip-logits", action="store_true")
    p.add_argument("--skip-mirror-equiv", action="store_true")
    p.add_argument("--skip-official", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.perf_counter()
    official_dir = Path(args.official_dir)
    out_dir = ensure_dir(Path(args.output_dir))
    threads = configure_torch_threads(args.num_threads)
    device = torch.device(args.device)
    seeds = parse_int_list(args.seeds)
    splits = parse_str_list(args.splits)
    budgets = parse_int_list(args.budgets)
    n_examples = int(args.n_examples)
    env = collect_env(str(device), args.num_threads)
    env.update(threads)
    load0 = cpu_load_snapshot("verification start")
    print_progress(
        f"verify start seeds={seeds} splits={splits} budgets={budgets} n_examples={n_examples or 'all'} "
        f"threads={threads} device={device}"
    )

    data_splits = load_eval_splits(official_dir, splits)
    summary = load_official_summary(official_dir)

    rows: list[dict[str, Any]] = []
    logit_rows: list[dict[str, Any]] = []
    mirror_rows: list[dict[str, Any]] = []
    logit_skipped_overflow = 0
    meta: dict[str, Any] = {
        "schema": "phase3-cost-verification-v1",
        "script": "phase3/cost/verify_kv_cache.py",
        "started_at": env["timestamp"],
        "finished_at": None,
        "complete": False,
        "official_dir": str(official_dir),
        "checkpoint_condition": "cot_l2",
        "seeds": seeds,
        "splits": splits,
        "budgets": budgets,
        "n_examples_per_split_budget": n_examples,
        "n_examples_mode": "all" if n_examples == 0 else "stratified_subset",
        "subset_seed": int(args.subset_seed),
        "strict_context_budget_max": STRICT_CONTEXT_BUDGET_MAX,
        "relaxed_context_note": (
            "Budgets >16 use a dynamic context check because Phase 2's preflight guard "
            "max_prompt+T+1 <= max_seq_len=48 rejects every full split for T=32/64. "
            "Actual decoded contexts must fit in 48 tokens; overflow examples are flagged and excluded. "
            "For budgets <=16 the strict Phase 2 guard and existing generate_cot are used."
        ),
        "env": env,
        "cpu_load": [load0],
        "logit_tolerance": {"atol": float(args.logit_atol), "rtol": float(args.logit_rtol)},
    }
    out_json = out_dir / "verification.json"

    # Pre-select indices per (split, budget) once so budgets share the same subset
    # for the same split (unless n_examples==0 -> all).
    selected_indices: dict[tuple[str, int], list[int]] = {}
    for split in splits:
        exs = data_splits[split]
        for budget in budgets:
            selected_indices[(split, budget)] = stratified_subset_indices(exs, n_examples if n_examples > 0 else len(exs), args.subset_seed)

    for seed in seeds:
        ckpt_path = official_dir / "checkpoints" / f"cot_l2__s{seed}.pt"
        model, payload = load_checkpoint(ckpt_path, device=device)
        model.eval()
        print_progress(f"seed {seed}: loaded cot_l2 checkpoint ({payload.get('model_spec', {}).get('n_layers')} layers)")
        npz_path = official_dir / "conditions" / f"cot_l2__s{seed}.npz"
        official_npz = np.load(npz_path) if (npz_path.exists() and not args.skip_official) else None

        for split in splits:
            full_exs = data_splits[split]
            for budget in budgets:
                t0 = time.perf_counter()
                sel = selected_indices[(split, budget)]
                exs = [full_exs[i] for i in sel]
                global_idx = np.asarray(sel, dtype=np.int64)
                relaxed = budget > STRICT_CONTEXT_BUDGET_MAX
                reference_kind = "phase3_nocache_relaxed_mirror_dynamic_context" if relaxed else "phase2_generate_cot"
                if relaxed:
                    ref = generate_cot_nocache_relaxed(
                        model, exs, budget, device=device, allow_overflow_skip=True, record_logits=False
                    )
                else:
                    ref = generate_cot(model, exs, budget, batch_size=256, device=device)
                t_after_ref = time.perf_counter()
                if relaxed:
                    cached = generate_cot_cached(
                        model, exs, budget, device=device, strict_context_guard=False, allow_overflow_skip=True
                    )
                else:
                    cached = generate_cot_cached(model, exs, budget, device=device, strict_context_guard=True)
                t_ref_done = time.perf_counter()
                ref_completed = np.asarray(ref.get("completed", np.ones(len(exs), dtype=bool)), dtype=bool)
                cached_completed = np.asarray(cached.get("completed", np.ones(len(exs), dtype=bool)), dtype=bool)
                status_match = bool(np.array_equal(ref_completed, cached_completed))
                both = np.where(ref_completed & cached_completed)[0]
                cmp = compare_cot_outputs(ref, cached, both)
                # Count mismatches over all requested examples, including any
                # completion-status disagreement (if present).
                union_completed = np.where(ref_completed | cached_completed)[0]
                first_bad = cmp["first_mismatch_index"]
                if not status_match:
                    bad_status = np.where(ref_completed != cached_completed)[0]
                    if bad_status.size:
                        first_bad = int(bad_status[0]) if first_bad is None else min(int(first_bad), int(bad_status[0]))
                n_matched = int(cmp["all_match"])
                n_mismatch = int(len(both) - n_matched) + int(len(union_completed) - len(both))
                if not relaxed:
                    # strict rows: no overflow expected; n_completed = n_requested
                    n_completed = len(union_completed) if status_match else len(both)
                else:
                    n_completed = int(np.sum(cached_completed))
                n_overflow = int(np.sum(np.asarray(cached.get("overflow", np.zeros(len(exs), dtype=bool)))))
                # Cost arrays must match elementwise on completed examples.
                cost_arrays_match = bool(
                    np.array_equal(np.asarray(ref["no_cache_flops"])[both], np.asarray(cached["no_cache_flops"])[both])
                    and np.array_equal(np.asarray(ref["kv_cache_flops"])[both], np.asarray(cached["kv_cache_flops"])[both])
                )
                # Official saved cross-check.
                official_res: dict[str, Any] = {
                    "official_crosscheck_kind": "none",
                    "official_n_checked": 0,
                    "official_n_match": 0,
                    "official_n_mismatch": 0,
                    "official_all_match": None,
                    "official_match_rate": None,
                    "official_first_mismatch_index": None,
                }
                if official_npz is not None:
                    if budget in OFFICIAL_NPZ_BUDGETS:
                        off_arr = _official_crosscheck_arrays(official_npz, split, budget)
                        if off_arr is not None:
                            oc = _compare_to_official(cached, off_arr, global_idx)
                            official_res.update(
                                {
                                    "official_crosscheck_kind": f"official_saved_T{budget}",
                                    "official_n_checked": int(oc["n_checked"]),
                                    "official_n_match": int(oc["n_match"]),
                                    "official_n_mismatch": int(oc["n_checked"] - oc["n_match"]),
                                    "official_all_match": bool(oc["all_match"]),
                                    "official_match_rate": oc["match_rate"],
                                    "official_first_mismatch_index": oc["first_mismatch_index"],
                                }
                            )
                    elif relaxed and 16 in OFFICIAL_NPZ_BUDGETS:
                        off_arr = _official_crosscheck_arrays(official_npz, split, 16)
                        if off_arr is not None:
                            comp_mask = np.asarray(cached["completed"], dtype=bool)
                            if comp_mask.any():
                                t16_marker = np.asarray(off_arr["marker_emitted"])[global_idx].astype(bool)
                                mask = comp_mask & t16_marker
                            else:
                                mask = comp_mask.copy()
                            oc = _compare_to_official(cached, off_arr, global_idx, mask=mask)
                            official_res.update(
                                {
                                    "official_crosscheck_kind": "official_saved_T16_voluntary_subset",
                                    "official_n_checked": int(oc["n_checked"]),
                                    "official_n_match": int(oc["n_match"]),
                                    "official_n_mismatch": int(oc["n_checked"] - oc["n_match"]),
                                    "official_all_match": bool(oc["all_match"]),
                                    "official_match_rate": oc["match_rate"],
                                    "official_first_mismatch_index": oc["first_mismatch_index"],
                                }
                            )
                row = {
                    "seed": int(seed),
                    "split": split,
                    "budget": int(budget),
                    "n_requested": int(len(exs)),
                    "n_completed": int(n_completed),
                    "n_overflow": int(n_overflow),
                    "overflow_rate": float(n_overflow / len(exs)) if exs else None,
                    "reference_kind": reference_kind,
                    "strict_context_guard": bool(not relaxed),
                    "completion_status_match": bool(status_match),
                    "n_compared": int(cmp["n"]),
                    "answers_match": int(cmp["answers_match"]),
                    "trace_tokens_match": int(cmp["trace_tokens_match"]),
                    "trace_len_match": int(cmp["trace_len_match"]),
                    "markers_match": int(cmp["markers_match"]),
                    "all_match": int(n_matched),
                    "n_mismatch": int(n_mismatch),
                    "match_rate": float(n_matched / cmp["n"]) if cmp["n"] else None,
                    "first_mismatch_index": first_bad,
                    "cost_arrays_match": bool(cost_arrays_match),
                    "reference_seconds": float(t_after_ref - t0),
                    "cached_seconds": float(t_ref_done - t_after_ref),
                    "total_seconds": float(time.perf_counter() - t0),
                }
                row.update(official_res)
                rows.append(row)
                print_progress(
                    f"verify seed={seed} {split} T={budget}: n={len(exs)} completed={n_completed} "
                    f"overflow={n_overflow} match={n_matched}/{cmp['n']} first_bad={first_bad} "
                    f"official={official_res['official_n_match']}/{official_res['official_n_checked']}"
                )

                # Mirror equivalence check on a few strict-budget examples.
                if (not args.skip_mirror_equiv) and (not relaxed) and args.mirror_n > 0:
                    m_idx = stratified_subset_indices(full_exs, min(int(args.mirror_n), len(full_exs)), args.subset_seed + 101)
                    m_exs = [full_exs[i] for i in m_idx]
                    m_ref = generate_cot_nocache_relaxed(model, m_exs, budget, device=device, allow_overflow_skip=False)
                    m_off = generate_cot(model, m_exs, budget, batch_size=1, device=device)
                    m_cmp = compare_cot_outputs(m_off, m_ref)
                    mirror_rows.append(
                        {
                            "seed": int(seed),
                            "split": split,
                            "budget": int(budget),
                            **m_cmp,
                        }
                    )

                # Incremental save of partial results (in case of interruption).
                meta["cpu_load"].append(cpu_load_snapshot(f"after seed={seed} {split} T={budget}"))
                partial = _aggregate_verification(rows, logit_rows, mirror_rows, meta)
                save_json(
                    out_json,
                    {
                        "meta": {**meta, "elapsed_seconds": float(time.perf_counter() - t_start)},
                        "overall": partial,
                        "rows": rows,
                        "logit_checks": logit_rows,
                        "mirror_equivalence_checks": mirror_rows,
                    },
                )

        # Logit checks for this seed (after rows so prompts known).
        if not args.skip_logits and int(args.max_logit_prompts_per_split) > 0:
            for split in splits:
                full_exs = data_splits[split]
                # Candidate prompts drawn from the selected examples for the
                # largest strict budget (or all selected examples if none).
                cand_sel = selected_indices.get((split, budgets[0] if budgets else 0), list(range(len(full_exs))))
                # Prefer a spread of k values for logit checks.
                probe_idx = stratified_subset_indices(
                    [full_exs[i] for i in cand_sel], min(8, len(cand_sel)), args.subset_seed + 7
                )
                candidates = [full_exs[cand_sel[j]] for j in probe_idx]
                for budget in budgets:
                    done = 0
                    for ex in candidates:
                        try:
                            res = compare_logits_cached_vs_nocache(
                                model,
                                ex["prompt"],
                                budget,
                                device=device,
                                atol=float(args.logit_atol),
                                rtol=float(args.logit_rtol),
                            )
                        except ContextLimitExceeded:
                            logit_skipped_overflow += 1
                            continue
                        res = {
                            "seed": int(seed),
                            "split": split,
                            "example_index": int(ex.get("index", -1)),
                            "k": int(ex["k"]),
                            **res,
                        }
                        logit_rows.append(res)
                        done += 1
                        if done >= int(args.max_logit_prompts_per_split):
                            break
            print_progress(f"verify seed={seed}: logit checks={len(logit_rows)} total (skipped overflow={logit_skipped_overflow})")

    load_end = cpu_load_snapshot("verification end")
    meta["cpu_load"].append(load_end)
    meta["finished_at"] = utc_now_iso()
    meta["total_seconds"] = float(time.perf_counter() - t_start)
    meta["complete"] = True
    meta["logit_checks_skipped_overflow"] = int(logit_skipped_overflow)
    overall = _aggregate_verification(rows, logit_rows, mirror_rows, meta)
    payload_out = {
        "meta": meta,
        "overall": overall,
        "rows": rows,
        "logit_checks": logit_rows,
        "mirror_equivalence_checks": mirror_rows,
    }
    save_json(out_json, payload_out)
    csv_fields = [
        "seed", "split", "budget", "n_requested", "n_completed", "n_overflow", "overflow_rate",
        "reference_kind", "strict_context_guard", "completion_status_match", "n_compared",
        "answers_match", "trace_tokens_match", "trace_len_match", "markers_match", "all_match",
        "n_mismatch", "match_rate", "first_mismatch_index", "cost_arrays_match",
        "official_crosscheck_kind", "official_n_checked", "official_n_match",
        "official_n_mismatch", "official_match_rate", "official_first_mismatch_index",
        "cached_seconds", "total_seconds",
    ]
    write_csv(out_dir / "verification.csv", rows, fieldnames=csv_fields)
    logit_fields = [
        "seed", "split", "example_index", "k", "budget", "n_decisions", "max_abs_diff",
        "mean_abs_diff", "allclose", "argmax_equal", "prefill_max_abs_diff", "prefill_allclose",
        "outputs_match", "cached_trace_len", "nocache_trace_len", "cached_marker_emitted",
        "nocache_marker_emitted",
    ]
    write_csv(out_dir / "verification_logit_checks.csv", logit_rows, fieldnames=logit_fields)
    om = overall
    print_progress(
        f"verify DONE in {meta['total_seconds']:.1f}s: compared={om['n_examples_compared']} "
        f"matched={om['n_matched']} match_rate={om['match_rate']} overflow={om['n_examples_overflow_excluded']} "
        f"first_mismatch={om['first_mismatch']} official={om['official_crosscheck']['n_match']}/{om['official_crosscheck']['n_checked']} "
        f"logits allclose={om['logits']['allclose_count']}/{om['logits']['n_checks']} "
        f"max_abs={om['logits']['max_abs_diff']} first_logit_mismatch={om['logits']['first_mismatch']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
