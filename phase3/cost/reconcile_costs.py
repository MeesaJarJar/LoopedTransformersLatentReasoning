"""Build Phase 3 cost summary artifacts from a primary benchmark raw JSON + verification + official summary.

The quiet rerun can be adopted as primary without overwriting old raw artifacts::

    python -m phase3.cost.reconcile_costs --output-dir results/phase3/cost \
        --primary-run results/phase3/cost/benchmark_raw_quiet.json

Old `benchmark_raw_run1.json` / `benchmark_raw_run2.json` (and other distinct
`benchmark_raw_*.json` files in --output-dir) are picked up as robustness runs;
matched-validity ratios include a cross-run min/max/range column.

Outputs (in --output-dir, default results/phase3/cost):
  latency_summary.json, latency_summary.md,
  cot_latency.csv, cot_latency_by_timed_seed.csv, analytic_vs_measured.csv,
  direct_latency.csv, direct_headline_latency.csv, direct_sweep_latency.csv,
  direct_reference_cot.csv, matched_validity.csv

Note: `cot_latency_by_timed_seed.csv` contains every timing seed actually present
in the primary benchmark raw file (seed column shows which); with the default
`--seeds 0` benchmark it is seed-0 only. It replaces the misleading earlier name
`cot_latency_all_seeds.csv`.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase3.cost.common import (
    DEFAULT_OFFICIAL_DIR,
    DEFAULT_OUTPUT_DIR,
    SPLITS,
    TARGET_SPLIT_LABELS,
    ensure_dir,
    load_json,
    save_json,
    utc_now_iso,
    write_csv,
)

SWEEP_CONDITIONS: tuple[str, ...] = ("looped_r8", "looped_adaptive", "looped_adaptive_aux")
OFFICIAL_COT_BUDGETS: tuple[int, ...] = (0, 1, 2, 4, 8, 12, 16)
MATCHED_THRESHOLDS: tuple[float, ...] = (0.50, 0.80)
COST_BASES: tuple[str, ...] = (
    "analytic_no_cache_flops",
    "analytic_optimistic_kv_flops",
    "measured_no_cache_ms",
    "measured_implemented_ms",
)
BASIS_UNITS = {
    "analytic_no_cache_flops": "FLOPs/example",
    "analytic_optimistic_kv_flops": "FLOPs/example",
    "measured_no_cache_ms": "ms/example",
    "measured_implemented_ms": "ms/example",
}
BASIS_LABELS = {
    "analytic_no_cache_flops": "analytic no-cache FLOPs",
    "analytic_optimistic_kv_flops": "analytic optimistic-KV FLOPs (hypothetical)",
    "measured_no_cache_ms": "measured no-cache ms (end-to-end CoT decode vs forward-only direct forward)",
    "measured_implemented_ms": "measured implemented ms (end-to-end CoT KV-cache decode vs forward-only direct forward; not apples-to-apples)",
}

CAVEATS: list[str] = [
    "Single-stream CPU microbenchmark at batch size 1; not production throughput, batched serving, GPU latency, or energy.",
    "Shared machine: other CPU-heavy training jobs may run concurrently; timestamps, psutil CPU load snapshots, torch thread settings, and per-repeat SDs are recorded. The quiet rerun is primary (336.0 s; residual load snapshots 29.1% → 41.5% → 16.2% → 17.0%) and old shared-load run1/run2 (sweep n=50/3 repeats) are retained as robustness provenance; matched-validity ratio ranges include all three runs (which differ in sweep subset size/repeats, e.g. old n=50/3 vs quiet n=200/5). Rerun benchmark_latency.py on a quieter machine if still cleaner absolute values are needed.",
    "torch.set_num_threads(1) is used by default to avoid tiny-op thread-synchronization overhead and reduce interference; different thread settings will change absolute latencies (and may change cached/no-cache ratios).",
    "Timing scope contrast (not apples-to-apples): CoT no-cache and real KV-cached timing is the end-to-end decode loop + token selection + output/cost bookkeeping; direct timing is forward-only on prebuilt prompt tensors and excludes LM-head argmax, accuracy pass, tensor construction, and bookkeeping. Matched-validity measured ratios compare end-to-end CoT decode vs forward-only direct forward.",
    "Within-CoT KV speedup (same model, no-cache vs real KV-cached) is a separate quantity from matched-validity CoT/direct cost ratios. Quiet primary: analytic optimistic-KV predicts 2.80–7.98× within-CoT speedup for T≥2 (T=0 ~1.05×); measured single-stream CPU within-CoT speedup is 1.07–1.52× for T≥2, and T=0 cached is slower (0.69–0.72×). Old shared-load run1/run2 robustness runs gave lower measured values (~1.05–1.48× for T≥2; ~0.62–0.66× at T=0). At matched 50% validity, analytic optimistic-KV predicts CoT near parity/cheaper, whereas quiet-primary measured CPU timings show CoT more expensive under the implemented real KV cache (quiet primary 1.33–2.40×; no-cache 0.96–2.05×, only looped_r8 IID no-cache 0.96× slightly <1). Old shared-load run1/run2 robustness gave 1.52–2.91× implemented (run1 alone 1.86–2.91×; run2 alone 1.52–2.54×) and 1.02–2.14× no-cache; combined quiet+old per-cell cross-run ranges are 1.33–2.91× implemented and 0.96–2.14× no-cache. These are different comparisons (matched-validity measured ratios compare end-to-end CoT decode vs forward-only direct forward).",
    "Analytic FLOPs count matmuls only (1 MAC = 2 FLOPs); they exclude embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout, bias adds, cache writes/allocations, Python overhead, and sampling. Measured wall-clock speedups are therefore much smaller than analytic FLOPs ratios for this tiny model, and at T=0 real KV caching is slower than a single no-cache forward.",
    "Phase 2's strict context preflight guard max_prompt + budget + 1 <= max_seq_len=48 rejects every full split for T=32/64; T=64 is impossible under the strict guard even for the shortest prompt (13+64+1=78>48). Those budgets use a documented dynamic context check: decoding completes only if the actual context fits in 48 tokens (voluntary marker before overflow); overflow examples are excluded/counted (14/90,000 requested verification examples; 7 at T=32, 7 at T=64) and T=32/64 latency/validity are conditional on completion. In verification, each of T=32 and T=64 compared 17,993 completed budget-rows: 17,110/17,993 were official-crosschecked against saved T=16 voluntary-marker outputs and the remaining 883 per budget rely on the relaxed no-cache mirror. Benchmark T=32/64 subsets are completion-feasibility filtered and differ from T≤16; T≤16 uses the strict Phase 2 generator unchanged.",
    "Direct models emit a single token from one forward call, so incremental KV caching does not apply; analytic optimistic-KV FLOPs for direct only save LM-head evaluations on non-last positions and are shown for convention consistency only, not as a runtime speedup.",
    "Phase 2 official has no separate looped_r2 or std_c_r2 checkpoints: looped_r2 is the 40,000-param looped_r8 checkpoint evaluated at t=2; std_c_r2 is the std_c_r8 checkpoint (8 blocks / 274,304 params) with early exit after 2 blocks (t=2) — it is still an 8-block parameter-matched/capacity baseline, only 2 blocks execute. looped_r8_aux is included as an extra headline direct condition. Adaptive-k rows (looped_adaptive, looped_adaptive_aux) run each example's oracle prompt horizon k (mean 4.5/10.5/14.5 loops on IID/OOD_MID/OOD_LONG), NOT learned halting or adaptive judging.",
    "Accuracy provenance is mixed by design: official full-split 3-seed mean accuracy (2,000 examples/split/seed) is paired with seed-0 subset latency measurements (n_examples k-stratified; quiet primary uses n=200 for CoT, direct headline, and direct sweep). Measured subset accuracy is a sanity check only and is never used as an accuracy headline or in matched-validity interpolation.",
    "Matched-validity interpolation uses official 3-seed mean RAW final-answer accuracy curves (direct loop sweep t grid; CoT official budgets 0,1,2,4,8,12,16) and piecewise-linear interpolation on accuracy-vs-cost points sorted by cost (first threshold crossing). T=32/64 are excluded from official curve interpolation. Raw final-answer accuracy includes cycle coincidence for t<k and lucky guesses: direct curves cross 50% at very low t (looped_r8 t=2→3; adaptive variants t=1→2) and CoT T=0 is already >50% on IID/OOD_MID while OOD_LONG interpolates T=0→T=1. The 50% matched-validity crossing is therefore a raw-accuracy artifact, NOT evidence of genuine long-horizon solving; all 9 pair×split cells at 80% are n/r (IID direct curves never reach 80%; on OOD_MID/OOD_LONG neither curve reaches 80%).",
    "Cached vs no-cache float32 parity: verified 89,985/89,986 exact greedy output matches (exact match rate 0.9999889; tie-aware 100% counting the single diagnosed float32 near-tie; decision-logit max abs diff order 1e-6–1e-5; logit checks allclose at 1e-5). One exact mismatch (seed 2 IID T=0 example 184) is a diagnosed float32 near-tie flip (top-2 margins 2.38e-6 / 1.43e-6, max logit diff 2.38e-6; official prediction matches no-cache); see verification_mismatch_analysis.json. Exact parity is not claimed at that near-tie.",
    "Latency is measured for the official checkpoints (timing seed 0 by default; verification covers seeds 0,1,2). Weight values do not change op shapes, but absolute timings drift with CPU frequency/load/turbo. `cot_latency.csv` is timing seed 0; `cot_latency_by_timed_seed.csv` contains only the timing seeds actually benchmarked (seed 0 in default/quiet runs), NOT all three verification seeds.",
]


def _fmt(val: Any, digits: int = 3, pct: bool = False) -> str:
    if val is None:
        return "n/r"
    try:
        v = float(val)
    except Exception:
        return str(val)
    if not math.isfinite(v):
        return "n/r"
    if pct:
        return f"{100.0 * v:.{max(1, digits - 1)}f}%"
    return f"{v:.{digits}f}"


def _fmt_sci(val: Any, digits: int = 3) -> str:
    if val is None:
        return "n/r"
    try:
        v = float(val)
    except Exception:
        return str(val)
    if not math.isfinite(v):
        return "n/r"
    return f"{v:.{digits}e}"


def _fmt_signed(val: Any, digits: int = 2) -> str:
    if val is None:
        return "n/r"
    v = float(val)
    if not math.isfinite(v):
        return "n/r"
    return f"{v:+.{digits}f}"


def _lookup_sweep(summary: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in summary.get("aggregates", {}).get("direct_loop_sweep", []):
        t = row.get("t")
        if isinstance(t, (int, np.integer)):
            out[(str(row["split"]), str(row["condition_id"]), int(t))] = row
    return out


def _lookup_cot_agg(summary: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in summary.get("aggregates", {}).get("cot", []):
        out[(str(row["split"]), str(row["condition_id"]), int(row["budget"]))] = row
    return out


def _lookup_headline(summary: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in summary.get("aggregates", {}).get("direct_headline", []):
        out[(str(row["split"]), str(row["condition_id"]))] = row
    return out


def _lookup_direct_seed0(summary: dict[str, Any]) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for row in summary.get("direct_rows", []):
        if int(row.get("seed_index", 0)) != 0:
            continue
        out[(str(row["split"]), str(row["condition_id"]), str(row["t"]))] = float(row["accuracy"])
    return out


def _lookup_cot_seed0(summary: dict[str, Any]) -> dict[tuple[str, str, int], float]:
    out: dict[tuple[str, str, int], float] = {}
    for row in summary.get("cot_rows", []):
        if str(row.get("condition_id")) == "cot_l2" and int(row.get("seed_index", 0)) == 0:
            out[(str(row["split"]), "cot_l2", int(row["budget"]))] = float(row["final_accuracy"])
    return out


def _enrich_cot_row(
    r: dict[str, Any],
    *,
    cot_agg: dict[tuple[str, str, int], dict[str, Any]],
    cot_seed0: dict[tuple[str, str, int], float],
    ver_overflow: dict[tuple[str, int], tuple[int, int]],
) -> dict[str, Any]:
    split = str(r["split"])
    budget = int(r["budget"])
    agg = cot_agg.get((split, "cot_l2", budget))
    seed0_acc = cot_seed0.get((split, "cot_l2", budget))
    vn, vo = ver_overflow.get((split, budget), (0, 0))
    nc_mean = float(r["ms_per_example_no_cache_mean"])
    c_mean = float(r["ms_per_example_cached_mean"])
    nc_med = float(r["ms_per_example_no_cache_median"])
    c_med = float(r["ms_per_example_cached_median"])
    ncf = float(r["mean_no_cache_flops"])
    kvf = float(r["mean_kv_cache_flops"])
    analytic_speedup = float(ncf / kvf) if kvf > 0 else None
    analytic_time_ratio = float(kvf / ncf) if ncf > 0 else None
    measured_speedup = float(nc_mean / c_mean) if c_mean > 0 else None
    measured_time_ratio = float(c_mean / nc_mean) if nc_mean > 0 else None
    row = {
        "seed": int(r["seed"]),
        "split": split,
        "split_label": TARGET_SPLIT_LABELS.get(split, split),
        "budget": budget,
        "n_examples": int(r["n_examples"]),
        "n_requested_target": int(r.get("n_requested_target", r["n_examples"])),
        "n_completed": int(r.get("n_completed", r["n_examples"])),
        "n_overflow_excluded_from_selection": int(r.get("n_overflow_excluded_from_selection", 0)),
        "relaxed_context": bool(r.get("relaxed_context", False)),
        "strict_context_guard": bool(r.get("strict_context_guard", not r.get("relaxed_context", False))),
        "reference_kind": r.get("reference_kind"),
        "repeats": int(r.get("repeats", 0)),
        "warmup_examples": int(r.get("warmup_examples", 0)),
        "ms_no_cache_mean": nc_mean,
        "ms_no_cache_median": nc_med,
        "ms_no_cache_std": float(r["ms_per_example_no_cache_std"]),
        "ms_no_cache_min": float(r["ms_per_example_no_cache_min"]),
        "ms_no_cache_max": float(r["ms_per_example_no_cache_max"]),
        "ms_cached_mean": c_mean,
        "ms_cached_median": c_med,
        "ms_cached_std": float(r["ms_per_example_cached_std"]),
        "ms_cached_min": float(r["ms_per_example_cached_min"]),
        "ms_cached_max": float(r["ms_per_example_cached_max"]),
        "ms_no_cache_repeats": r.get("ms_per_example_no_cache_repeats"),
        "ms_cached_repeats": r.get("ms_per_example_cached_repeats"),
        "measured_speedup_mean": measured_speedup,
        "measured_speedup_median": float(r["speedup_median"]) if r.get("speedup_median") is not None else None,
        "paired_speedup_mean": r.get("paired_speedup_mean"),
        "paired_speedup_std": r.get("paired_speedup_std"),
        "measured_time_ratio_cached_over_nocache_mean": measured_time_ratio,
        "measured_time_ratio_cached_over_nocache_median": float(r["ratio_cached_over_no_cache_median"])
        if r.get("ratio_cached_over_no_cache_median") is not None
        else None,
        "wall_ms_saved_per_example_mean": float(nc_mean - c_mean),
        "analytic_no_cache_flops": ncf,
        "analytic_kv_cache_flops": kvf,
        "analytic_speedup_flops": analytic_speedup,
        "analytic_time_ratio_kv_over_nocache": analytic_time_ratio,
        "measured_speedup_over_analytic_speedup": float(measured_speedup / analytic_speedup)
        if (measured_speedup is not None and analytic_speedup)
        else None,
        "measured_time_ratio_over_analytic_time_ratio": float(measured_time_ratio / analytic_time_ratio)
        if (measured_time_ratio is not None and analytic_time_ratio)
        else None,
        "subset_final_accuracy": r.get("final_accuracy"),
        "subset_mean_trace_len": r.get("mean_trace_len"),
        "subset_marker_emitted_rate": r.get("marker_emitted_rate"),
        "subset_forced_marker_rate": r.get("forced_marker_rate"),
        "subset_trace_prefix_exact_rate": r.get("trace_prefix_exact_rate"),
        "subset_trace_prefix_exact_nonempty_rate": r.get("trace_prefix_exact_nonempty_rate"),
        "subset_trace_full_exact_rate": r.get("trace_full_exact_rate"),
        "subset_trace_step_accuracy_micro": r.get("trace_step_accuracy_micro"),
        "subset_trace_step_fraction_mean_nonempty": r.get("trace_step_fraction_mean_nonempty"),
        "official_seed0_final_accuracy": r.get("official_seed0_final_accuracy", seed0_acc),
        "official_3seed_mean_final_accuracy": r.get("official_3seed_mean_final_accuracy", agg.get("final_accuracy_mean") if agg else None),
        "official_3seed_std_final_accuracy": r.get("official_3seed_std_final_accuracy", agg.get("final_accuracy_std") if agg else None),
        "measured_prediction_match_n": r.get("measured_prediction_match", {}).get("n"),
        "measured_prediction_match_all": r.get("measured_prediction_match", {}).get("all_match"),
        "measured_prediction_match_rate": r.get("measured_prediction_match", {}).get("match_rate"),
        "measured_prediction_first_mismatch": r.get("measured_prediction_match", {}).get("first_mismatch_index"),
        "cost_arrays_match": r.get("cost_arrays_match"),
        "no_cache_repeat_consistent": r.get("no_cache_repeat_consistent"),
        "cached_repeat_consistent": r.get("cached_repeat_consistent"),
        "mean_incremental_steps": r.get("mean_incremental_steps"),
        "mean_prefill_calls": r.get("mean_prefill_calls"),
        "mean_head_calls": r.get("mean_head_calls"),
        "cache_bytes_per_stream": r.get("cache_bytes_per_stream"),
        "repeat_orders": r.get("repeat_orders"),
        "selection_note": r.get("selection", {}).get("note") if isinstance(r.get("selection"), dict) else None,
        "full_split_verification_n_requested": int(vn),
        "full_split_verification_n_overflow": int(vo),
        "full_split_verification_overflow_rate": float(vo / vn) if vn else None,
        "timing_scope": "end-to-end CoT decode loop incl. token selection + output/cost bookkeeping",
        "subset_accuracy_note": "sanity-only on timed subset; official 3-seed full-split accuracy is used for validity/matching",
        "accuracy_headline_provenance": "official 3-seed full-split mean final-answer accuracy",
    }
    return row


def _interpolate_cost_at_threshold(points: Sequence[dict[str, Any]], threshold: float) -> tuple[float | None, dict[str, Any]]:
    """Piecewise-linear accuracy-vs-cost interpolation, first crossing.

    ``points`` each have ``cost``, ``accuracy``, ``label``.  Sorted by cost
    ascending (stable).  If the first evaluated point already meets the
    threshold its cost is returned.  Otherwise the first adjacent segment whose
    accuracy rises from below to >= threshold is interpolated linearly in cost.
    """
    pts = sorted([p for p in points if p.get("cost") is not None and p.get("accuracy") is not None and math.isfinite(float(p["cost"])) and math.isfinite(float(p["accuracy"]))], key=lambda p: float(p["cost"]))
    if not pts:
        return None, {"status": "no_points"}
    max_acc = max(float(p["accuracy"]) for p in pts)
    if float(pts[0]["accuracy"]) >= float(threshold):
        return float(pts[0]["cost"]), {
            "status": "first_evaluated_point",
            "lower_label": None,
            "upper_label": pts[0]["label"],
            "lower_cost": None,
            "upper_cost": float(pts[0]["cost"]),
            "lower_accuracy": None,
            "upper_accuracy": float(pts[0]["accuracy"]),
            "fraction": 0.0,
            "max_accuracy": max_acc,
        }
    for i in range(1, len(pts)):
        a0 = float(pts[i - 1]["accuracy"])
        a1 = float(pts[i]["accuracy"])
        if a1 >= float(threshold) and a0 < float(threshold):
            c0 = float(pts[i - 1]["cost"])
            c1 = float(pts[i]["cost"])
            frac = (float(threshold) - a0) / (a1 - a0) if a1 != a0 else 0.0
            cost = c0 + frac * (c1 - c0)
            return float(cost), {
                "status": "interpolated",
                "lower_label": pts[i - 1]["label"],
                "upper_label": pts[i]["label"],
                "lower_cost": c0,
                "upper_cost": c1,
                "lower_accuracy": a0,
                "upper_accuracy": a1,
                "fraction": float(frac),
                "max_accuracy": max_acc,
            }
    return None, {
        "status": "not_reached",
        "lower_label": None,
        "upper_label": None,
        "lower_cost": None,
        "upper_cost": None,
        "lower_accuracy": None,
        "upper_accuracy": None,
        "fraction": None,
        "max_accuracy": max_acc,
    }


def _build_matched_validity_rows(
    *,
    summary: dict[str, Any],
    cot_enriched_primary: list[dict[str, Any]],
    direct_primary: list[dict[str, Any]],
    splits: Sequence[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    direct_sweep = _lookup_sweep(summary)
    cot_agg = _lookup_cot_agg(summary)
    warnings: list[str] = []
    direct_ms: dict[tuple[str, str, int], float] = {}
    for r in direct_primary:
        if r.get("mode") == "fixed_t" and isinstance(r.get("t"), int):
            direct_ms[(str(r["split"]), str(r["condition_id"]), int(r["t"]))] = float(r["ms_per_example_mean"])
    cot_ms_nc: dict[tuple[str, int], float] = {}
    cot_ms_c: dict[tuple[str, int], float] = {}
    for r in cot_enriched_primary:
        cot_ms_nc[(str(r["split"]), int(r["budget"]))] = float(r["ms_no_cache_mean"])
        cot_ms_c[(str(r["split"]), int(r["budget"]))] = float(r["ms_cached_mean"])

    rows: list[dict[str, Any]] = []
    for split in splits:
        # CoT curve points for official budgets.
        cot_points: dict[str, list[dict[str, Any]]] = {b: [] for b in COST_BASES}
        for budget in OFFICIAL_COT_BUDGETS:
            agg = cot_agg.get((split, "cot_l2", budget))
            if agg is None:
                warnings.append(f"missing official cot aggregate split={split} budget={budget}")
                continue
            acc = float(agg["final_accuracy_mean"])
            label = f"T={budget}"
            cot_points["analytic_no_cache_flops"].append(
                {"cost": float(agg["mean_no_cache_flops_mean"]), "accuracy": acc, "label": label}
            )
            cot_points["analytic_optimistic_kv_flops"].append(
                {"cost": float(agg["mean_kv_cache_flops_mean"]), "accuracy": acc, "label": label}
            )
            if (split, budget) in cot_ms_nc:
                cot_points["measured_no_cache_ms"].append(
                    {"cost": cot_ms_nc[(split, budget)], "accuracy": acc, "label": label}
                )
            else:
                warnings.append(f"missing measured CoT no-cache ms split={split} budget={budget}")
            if (split, budget) in cot_ms_c:
                cot_points["measured_implemented_ms"].append(
                    {"cost": cot_ms_c[(split, budget)], "accuracy": acc, "label": label}
                )
            else:
                warnings.append(f"missing measured CoT cached ms split={split} budget={budget}")
        # Direct curves per condition.
        for cid in SWEEP_CONDITIONS:
            direct_points: dict[str, list[dict[str, Any]]] = {b: [] for b in COST_BASES}
            for (s, c, t), agg in sorted(direct_sweep.items()):
                if s != split or c != cid:
                    continue
                acc = float(agg["accuracy_mean"])
                label = f"t={t}"
                direct_points["analytic_no_cache_flops"].append(
                    {"cost": float(agg["no_cache_flops_mean"]), "accuracy": acc, "label": label}
                )
                direct_points["analytic_optimistic_kv_flops"].append(
                    {"cost": float(agg["kv_cache_flops_mean"]), "accuracy": acc, "label": label}
                )
                ms = direct_ms.get((split, cid, int(t)))
                if ms is None:
                    warnings.append(f"missing measured direct ms split={split} condition={cid} t={t}")
                else:
                    direct_points["measured_no_cache_ms"].append({"cost": ms, "accuracy": acc, "label": label})
                    direct_points["measured_implemented_ms"].append({"cost": ms, "accuracy": acc, "label": label})
            if not direct_points["analytic_no_cache_flops"]:
                warnings.append(f"missing official direct sweep curve split={split} condition={cid}")
                continue
            for threshold in MATCHED_THRESHOLDS:
                for basis in COST_BASES:
                    d_cost, d_seg = _interpolate_cost_at_threshold(direct_points[basis], threshold)
                    c_cost, c_seg = _interpolate_cost_at_threshold(cot_points[basis], threshold)
                    d_reached = d_cost is not None
                    c_reached = c_cost is not None
                    if d_reached and c_reached:
                        status = "ok"
                        ratio = float(c_cost / d_cost) if d_cost and d_cost > 0 else None
                    elif not d_reached and not c_reached:
                        status = "neither_reached"
                        ratio = None
                    elif not d_reached:
                        status = "direct_not_reached"
                        ratio = None
                    else:
                        status = "cot_not_reached"
                        ratio = None
                    rows.append(
                        {
                            "pair_id": f"{cid}_vs_cot_l2",
                            "direct_condition_id": cid,
                            "cot_condition_id": "cot_l2",
                            "split": split,
                            "split_label": TARGET_SPLIT_LABELS.get(split, split),
                            "threshold": float(threshold),
                            "validity_metric": "final_answer_accuracy_official_3seed_mean",
                            "cost_basis": basis,
                            "units": BASIS_UNITS[basis],
                            "basis_label": BASIS_LABELS[basis],
                            "status": status,
                            "direct_cost_at_threshold": d_cost,
                            "cot_cost_at_threshold": c_cost,
                            "ratio_cot_over_direct": ratio,
                            "cot_cheaper_than_direct": bool(ratio < 1.0) if ratio is not None else None,
                            "direct_reached": bool(d_reached),
                            "cot_reached": bool(c_reached),
                            "direct_max_accuracy": d_seg.get("max_accuracy"),
                            "cot_max_accuracy": c_seg.get("max_accuracy"),
                            "direct_interp": d_seg,
                            "cot_interp": c_seg,
                            "accuracy_provenance": "official 3-seed full-split mean raw final-answer accuracy paired with seed-0 subset latency (n=200 k-stratified; direct sweep same subset in quiet primary)",
                            "raw_accuracy_artifact_note": "raw final-answer accuracy includes cycle coincidence for t<k; 50% crossings occur at low t / T=0 and are accuracy-matched cost comparisons, not genuine long-horizon solve claims",
                            "timing_scope_contrast": "CoT cost is end-to-end decode loop + selection/bookkeeping; direct cost is forward-only on prebuilt tensors (excludes argmax/accuracy pass); not apples-to-apples",
                            "note": (
                                "Direct measured basis is forward-only single forward (one output token; incremental KV cache not applicable); "
                                "CoT measured_implemented_ms is end-to-end real KV-cached decode + selection/bookkeeping. Not apples-to-apples."
                                if basis == "measured_implemented_ms"
                                else (
                                    "Direct measured basis is forward-only single forward; CoT no-cache measured basis is end-to-end no-cache decode. Not apples-to-apples."
                                    if basis == "measured_no_cache_ms"
                                    else None
                                )
                            ),
                        }
                    )
    return rows, warnings


def _display_path(path: str | Path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except Exception:
        return str(p)


def _crossing_label(seg: dict[str, Any] | None) -> str:
    if not seg:
        return "n/a"
    status = seg.get("status")
    if status == "first_evaluated_point":
        return f"{seg.get('upper_label')} (first point)"
    if status == "interpolated":
        return f"{seg.get('lower_label')}→{seg.get('upper_label')}"
    return "not reached"


def _fmt_run_ratio_range(row: dict[str, Any], digits: int = 2) -> str:
    lo, hi = row.get("ratio_runs_min"), row.get("ratio_runs_max")
    if lo is None or hi is None:
        return "n/r"
    n = row.get("n_runs_with_ratio")
    suffix = f" ({n} runs)" if n else ""
    if abs(float(hi) - float(lo)) < 1e-12:
        return f"{_fmt(lo, digits)}×{suffix}"
    return f"{_fmt(lo, digits)}–{_fmt(hi, digits)}×{suffix}"


def _verification_budget_stats(ver: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Aggregate verification rows by budget (counts from verification.json rows)."""
    by: dict[str, dict[str, Any]] = {}
    for r in ver.get("rows", []):
        b = int(r["budget"])
        e = by.setdefault(
            str(b),
            {
                "budget": b,
                "n_runs": 0,
                "requested": 0,
                "compared": 0,
                "matched": 0,
                "overflow": 0,
                "official_checked": 0,
                "official_match": 0,
                "official_unchecked": 0,
            },
        )
        e["n_runs"] += 1
        e["requested"] += int(r.get("n_requested", 0))
        e["compared"] += int(r.get("n_compared", r.get("n_completed", 0)))
        e["matched"] += int(r.get("all_match", 0))
        e["overflow"] += int(r.get("n_overflow", 0))
        e["official_checked"] += int(r.get("official_n_checked", 0))
        e["official_match"] += int(r.get("official_n_match", 0))
    for e in by.values():
        e["official_unchecked"] = int(max(0, e["compared"] - e["official_checked"]))
        e["exact_match_rate"] = float(e["matched"] / e["compared"]) if e["compared"] else None
        e["overflow_rate_requested"] = float(e["overflow"] / e["requested"]) if e["requested"] else None
    return {k: by[k] for k in sorted(by, key=lambda x: int(x))}


def _build_run_views(
    raw: dict[str, Any],
    *,
    summary: dict[str, Any],
    timing_seed: int,
    ver_overflow: dict[tuple[str, int], tuple[int, int]],
) -> dict[str, Any]:
    """Prepare all primary tables/views for one benchmark raw run."""
    bench_meta = raw["meta"]
    splits = [str(s) for s in bench_meta.get("splits", SPLITS)]
    cot_agg = _lookup_cot_agg(summary)
    cot_seed0 = _lookup_cot_seed0(summary)
    direct_sweep = _lookup_sweep(summary)
    direct_headline_agg = _lookup_headline(summary)
    direct_seed0 = _lookup_direct_seed0(summary)

    cot_enriched_all: list[dict[str, Any]] = []
    for r in raw.get("cot", []):
        cot_enriched_all.append(_enrich_cot_row(r, cot_agg=cot_agg, cot_seed0=cot_seed0, ver_overflow=ver_overflow))
    cot_enriched_primary = sorted(
        [r for r in cot_enriched_all if int(r["seed"]) == int(timing_seed)],
        key=lambda r: (SPLITS.index(r["split"]) if r["split"] in SPLITS else 99, int(r["budget"])),
    )
    if not cot_enriched_primary:
        raise RuntimeError(f"no CoT benchmark rows for timing seed {timing_seed}")

    direct_primary = sorted(
        [r for r in raw.get("direct", []) if int(r["seed"]) == int(timing_seed)],
        key=lambda r: (
            SPLITS.index(r["split"]) if r["split"] in SPLITS else 99,
            str(r["condition_id"]),
            str(r["mode"]),
            (0, int(r["t"])) if isinstance(r.get("t"), int) else (1, 0),
        ),
    )
    if not direct_primary:
        raise RuntimeError(f"no direct benchmark rows for timing seed {timing_seed}")

    labels = bench_meta.get("direct_headline_labels", [])
    direct_headline_rows: list[dict[str, Any]] = []
    for lab in labels:
        label = str(lab["label"])
        cid = str(lab["condition_id"])
        mode = str(lab["mode"])
        t_val = lab["t"]
        for split in splits:
            matches = [
                r
                for r in direct_primary
                if str(r["split"]) == split
                and str(r["condition_id"]) == cid
                and str(r["mode"]) == mode
                and str(r["t"]) == str(t_val)
                and label in (r.get("headline_labels") or [])
            ]
            if not matches:
                matches = [
                    r
                    for r in direct_primary
                    if str(r["split"]) == split
                    and str(r["condition_id"]) == cid
                    and str(r["mode"]) == mode
                    and str(r["t"]) == str(t_val)
                ]
            if not matches:
                continue
            r = matches[0]
            note_parts = []
            if lab.get("note"):
                note_parts.append(str(lab["note"]))
            for n in r.get("headline_notes") or []:
                if n and n not in note_parts:
                    note_parts.append(str(n))
            direct_headline_rows.append(
                {
                    "requested_label": label,
                    "source_condition_id": cid,
                    "source_checkpoint": f"{cid}__s{int(r['seed'])}.pt",
                    "mode": mode,
                    "t_label": r["t"],
                    "t_kind": "adaptive_k" if mode == "adaptive_k" else "fixed_t",
                    "split": split,
                    "split_label": TARGET_SPLIT_LABELS.get(split, split),
                    "seed": int(r["seed"]),
                    "n_examples": int(r["n_examples"]),
                    "repeats": int(r["repeats"]),
                    "subset_kind": r.get("subset_kind", "headline"),
                    "steps_actual_mean": r.get("steps_actual_mean"),
                    "steps_actual_min": r.get("steps_actual_min"),
                    "steps_actual_max": r.get("steps_actual_max"),
                    "ms_per_example_mean": r["ms_per_example_mean"],
                    "ms_per_example_median": r["ms_per_example_median"],
                    "ms_per_example_std": r["ms_per_example_std"],
                    "ms_per_example_min": r.get("ms_per_example_min"),
                    "ms_per_example_max": r.get("ms_per_example_max"),
                    "measured_accuracy": r.get("measured_accuracy"),
                    "measured_n_correct": r.get("measured_n_correct"),
                    "measured_n": r.get("measured_n"),
                    "official_seed0_accuracy": r.get("official_seed0_accuracy"),
                    "official_3seed_mean_accuracy": r.get("official_3seed_mean_accuracy"),
                    "official_3seed_std_accuracy": r.get("official_3seed_std_accuracy"),
                    "mean_no_cache_flops": r.get("mean_no_cache_flops"),
                    "mean_kv_cache_flops": r.get("mean_kv_cache_flops"),
                    "analytic_kv_over_no_cache_flops_ratio": r.get("analytic_kv_over_no_cache_flops_ratio"),
                    "analytic_kv_saving_fraction": r.get("analytic_kv_saving_fraction"),
                    "params": r.get("params"),
                    "n_layers": r.get("n_layers"),
                    "variant": r.get("variant"),
                    "note": "; ".join(note_parts) if note_parts else None,
                    "is_sweep_point": bool(r.get("is_sweep_point")),
                    "accuracy_headline": "official_3seed_mean_accuracy (full-split, 2,000 examples/split/seed)",
                    "subset_accuracy_note": "measured_accuracy is sanity-only on the timed subset and is never used as the accuracy headline or in matched validity",
                    "timing_scope": "direct forward-only on prebuilt prompt tensor (excludes LM-head argmax, accuracy pass, tensor construction, bookkeeping)",
                }
            )

    direct_sweep_rows: list[dict[str, Any]] = []
    for r in direct_primary:
        if r.get("mode") != "fixed_t" or not isinstance(r.get("t"), int):
            continue
        cid = str(r["condition_id"])
        t = int(r["t"])
        if not bool(r.get("is_sweep_point")) and (str(r["split"]), cid, t) not in direct_sweep:
            continue
        if cid not in SWEEP_CONDITIONS:
            continue
        direct_sweep_rows.append(
            {
                "condition_id": cid,
                "t": t,
                "split": r["split"],
                "split_label": TARGET_SPLIT_LABELS.get(r["split"], r["split"]),
                "seed": int(r["seed"]),
                "n_examples": int(r["n_examples"]),
                "repeats": int(r["repeats"]),
                "subset_kind": r.get("subset_kind", "headline" if r.get("headline_labels") else "sweep_only"),
                "ms_per_example_mean": r["ms_per_example_mean"],
                "ms_per_example_median": r["ms_per_example_median"],
                "ms_per_example_std": r["ms_per_example_std"],
                "mean_no_cache_flops": r.get("mean_no_cache_flops"),
                "mean_kv_cache_flops": r.get("mean_kv_cache_flops"),
                "official_seed0_accuracy": r.get("official_seed0_accuracy"),
                "official_3seed_mean_accuracy": r.get("official_3seed_mean_accuracy"),
                "official_3seed_std_accuracy": r.get("official_3seed_std_accuracy"),
                "is_sweep_point": bool(r.get("is_sweep_point")),
                "timing_scope": "direct forward-only on prebuilt prompt tensor",
            }
        )

    reference_budgets = [b for b in (0, 2, 8, 16, 32, 64) if any(r["budget"] == b for r in cot_enriched_primary)]
    direct_reference = [r for r in cot_enriched_primary if int(r["budget"]) in set(reference_budgets)]

    matched_rows, matched_warnings = _build_matched_validity_rows(
        summary=summary,
        cot_enriched_primary=cot_enriched_primary,
        direct_primary=direct_primary,
        splits=splits,
    )

    analytic_rows: list[dict[str, Any]] = []
    for r in cot_enriched_primary:
        analytic_rows.append(
            {
                "split": r["split"],
                "split_label": r["split_label"],
                "budget": r["budget"],
                "seed": r["seed"],
                "n_examples": r["n_examples"],
                "ms_no_cache_mean": r["ms_no_cache_mean"],
                "ms_cached_mean": r["ms_cached_mean"],
                "measured_speedup_mean": r["measured_speedup_mean"],
                "measured_speedup_median": r["measured_speedup_median"],
                "measured_time_ratio_cached_over_nocache_mean": r["measured_time_ratio_cached_over_nocache_mean"],
                "analytic_no_cache_flops": r["analytic_no_cache_flops"],
                "analytic_kv_cache_flops": r["analytic_kv_cache_flops"],
                "analytic_speedup_flops": r["analytic_speedup_flops"],
                "analytic_time_ratio_kv_over_nocache": r["analytic_time_ratio_kv_over_nocache"],
                "measured_speedup_over_analytic_speedup": r["measured_speedup_over_analytic_speedup"],
                "measured_time_ratio_over_analytic_time_ratio": r["measured_time_ratio_over_analytic_time_ratio"],
                "wall_ms_saved_per_example_mean": r["wall_ms_saved_per_example_mean"],
                "subset_final_accuracy": r["subset_final_accuracy"],
                "measured_prediction_match_all": r["measured_prediction_match_all"],
                "measured_prediction_match_n": r["measured_prediction_match_n"],
                "timing_scope": "end-to-end CoT decode loop incl. token selection + output/cost bookkeeping",
            }
        )

    return {
        "bench_meta": bench_meta,
        "splits": splits,
        "cot_enriched_all": cot_enriched_all,
        "cot_primary": cot_enriched_primary,
        "direct_primary": direct_primary,
        "direct_headline": direct_headline_rows,
        "direct_sweep": direct_sweep_rows,
        "direct_reference": direct_reference,
        "matched_rows": matched_rows,
        "analytic_rows": analytic_rows,
        "warnings": list(matched_warnings),
    }


def _annotate_matched_ranges(
    primary_rows: list[dict[str, Any]],
    run_matched_by_label: dict[str, dict[tuple[Any, ...], dict[str, Any]]],
    run_labels: Sequence[str],
) -> list[dict[str, Any]]:
    """Add per-run ratio dict + cross-run min/max/span/range columns to primary rows."""
    out: list[dict[str, Any]] = []
    for row in primary_rows:
        key = (row["pair_id"], row["split"], float(row["threshold"]), row["cost_basis"])
        by_run: dict[str, float | None] = {}
        for lab in run_labels:
            rr = run_matched_by_label.get(lab, {}).get(key)
            by_run[lab] = (
                float(rr["ratio_cot_over_direct"])
                if rr is not None and rr.get("status") == "ok" and rr.get("ratio_cot_over_direct") is not None
                else None
            )
        vals = [v for v in by_run.values() if v is not None]
        new_row = dict(row)
        new_row["ratio_primary"] = row.get("ratio_cot_over_direct")
        new_row["ratio_by_run"] = by_run
        new_row["ratio_runs_min"] = float(min(vals)) if vals else None
        new_row["ratio_runs_max"] = float(max(vals)) if vals else None
        new_row["ratio_runs_span"] = float(max(vals) - min(vals)) if vals else None
        new_row["ratio_runs_range"] = f"{min(vals):.4f}–{max(vals):.4f}" if vals else None
        new_row["n_runs_with_ratio"] = int(len(vals))
        new_row["n_runs_available"] = int(len(run_labels))
        out.append(new_row)
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_raw_runs(out_dir: Path, primary_path: Path) -> list[dict[str, Any]]:
    """Primary raw run + distinct complete benchmark_raw_*.json robustness runs in out_dir.

    Byte-identical duplicates (e.g. legacy benchmark_raw.json copied from run1) are
    skipped.  Explicitly named benchmark_raw_run*.json files are preferred over the
    legacy benchmark_raw.json duplicate so run1 and run2 both remain visible when
    the quiet run is primary.
    """
    primary_path = Path(primary_path)
    pstem = primary_path.stem.lower()
    if "quiet" in pstem:
        label, role = "quiet", "primary (quiet CPU rerun)"
    elif pstem.endswith("_run1"):
        label, role = "run1", "primary"
    else:
        label, role = "primary", "primary"
    entries: list[dict[str, Any]] = [{"label": label, "role": role, "path": primary_path, "is_primary": True}]
    seen_hashes: set[str] = set()
    try:
        seen_hashes.add(_sha256_file(primary_path))
    except Exception:
        pass
    seen_paths = {primary_path.resolve()}
    seen_labels = {label}
    candidates: list[Path] = sorted(Path(out_dir).glob("benchmark_raw_*.json"))
    legacy = Path(out_dir) / "benchmark_raw.json"
    if legacy.exists():
        candidates.append(legacy)
    for p in candidates:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        if rp in seen_paths or not p.exists():
            continue
        try:
            rr = load_json(p)
        except Exception:
            continue
        if not isinstance(rr, dict) or not rr.get("meta", {}).get("complete"):
            continue
        try:
            h = _sha256_file(p)
        except Exception:
            continue
        if h in seen_hashes:
            continue
        if p.stem == "benchmark_raw":
            base_label = "legacy_primary"
        else:
            base_label = p.stem.replace("benchmark_raw_", "")
        lab = base_label
        n = 2
        while lab in seen_labels:
            lab = f"{base_label}_{n}"
            n += 1
        seen_hashes.add(h)
        seen_paths.add(rp)
        seen_labels.add(lab)
        entries.append(
            {
                "label": lab,
                "role": "robustness run (retained; shared-load / prior design)",
                "path": p,
                "is_primary": False,
            }
        )
    return entries


def _build_markdown(
    *,
    summary_obj: dict[str, Any],
    verification_obj: dict[str, Any],
    mismatch_analysis: dict[str, Any] | None,
    cot_rows: list[dict[str, Any]],
    analytic_rows: list[dict[str, Any]],
    direct_headline: list[dict[str, Any]],
    direct_reference: list[dict[str, Any]],
    matched_rows: list[dict[str, Any]],
    warnings: list[str],
    verification_budget_stats: dict[str, dict[str, Any]],
    run_labels: Sequence[str],
) -> str:
    meta = summary_obj["meta"]
    bmeta = meta.get("benchmark", {})
    lines: list[str] = []
    lines.append("# Phase 3 cost summary — real KV-cached CoT decoding and CPU latency reconciliation")
    lines.append("")
    lines.append(f"- Generated: {meta['generated_at']}")
    lines.append(f"- Official Phase 2 dir: `{meta['official_dir']}`")
    lines.append(f"- Primary benchmark raw: `{meta['source_files']['benchmark_raw']}` (label `{meta.get('primary_run_label')}`)")
    lines.append(f"- Verification: `{meta['source_files']['verification']}`")
    env = meta.get("env", {})
    lines.append(
        f"- Environment: CPU device, batch size 1, torch {env.get('torch')}, Python {env.get('python')}, "
        f"torch threads={env.get('torch_num_threads')} (interop={env.get('torch_num_interop_threads')}), "
        f"logical CPUs={env.get('cpu_count')}, platform={env.get('platform')}"
    )
    lines.append(
        f"- Timing seed: {meta['timing_seed']} (latency tables); verification seeds: {meta['verification_seeds']}"
    )
    lines.append(
        f"- Primary benchmark settings: CoT n_examples={bmeta.get('n_examples')}, repeats={bmeta.get('repeats')}, "
        f"warmup_examples={bmeta.get('warmup_examples')}; direct headline n_examples={bmeta.get('direct_n_examples')}, "
        f"repeats={bmeta.get('direct_repeats')}; direct sweep-only n_examples={bmeta.get('direct_sweep_n_examples')}, "
        f"repeats={bmeta.get('direct_sweep_repeats')}; sweep same subset as headline="
        f"{bmeta.get('direct_sweep_same_subset_as_headline')}"
    )
    for rr in meta.get("benchmark_runs", []):
        lines.append(
            f"- Benchmark run `{rr.get('label')}` ({rr.get('role')}; "
            f"{'PRIMARY' if rr.get('is_primary') else 'robustness/provenance'}; `{rr.get('path')}`; "
            f"total {_fmt(rr.get('total_seconds'), 1)} s; n_examples={rr.get('n_examples')}, repeats={rr.get('repeats')}; "
            f"direct headline n={rr.get('direct_n_examples')}, repeats={rr.get('direct_repeats')}; "
            f"direct sweep n={rr.get('direct_sweep_n_examples')}, repeats={rr.get('direct_sweep_repeats')}; "
            f"load snapshots: "
            + ", ".join(f"{x.get('note')}={_fmt(x.get('cpu_percent'), 1)}%" for x in (rr.get("cpu_load") or []))
            + ")."
        )
    if meta.get("run_selection_note"):
        lines.append(f"- Run selection note: {meta['run_selection_note']}")
    lines.append(
        "- **Accuracy provenance (mixed by design):** accuracy headlines and matched-validity curves use official "
        "3-seed full-split mean raw final-answer accuracy (2,000 examples/split/seed). Latencies use seed-0 timed "
        f"subsets (n={bmeta.get('n_examples')} k-stratified CoT per split/budget; n={bmeta.get('direct_n_examples')} direct "
        f"headline; direct sweep n={bmeta.get('direct_sweep_n_examples')} in primary). Measured subset accuracies are sanity "
        "checks only and are never used as accuracy headlines or in matched-validity interpolation."
    )
    lines.append(
        "- **Timing-scope contrast (not apples-to-apples):** CoT no-cache and KV-cached ms are **end-to-end decode "
        "loop + token selection + output/cost bookkeeping**; direct ms are **forward-only on prebuilt prompt tensors** "
        "(excludes LM-head argmax, accuracy pass, tensor construction, and bookkeeping). Matched-validity measured "
        "ratios therefore compare end-to-end CoT decode vs forward-only direct forward."
    )
    lines.append(
        "- **Scope warning:** single-stream CPU microbenchmark on a shared machine (batch=1); not production throughput, "
        "GPU latency, batched serving, or energy. See caveats at the end and `phase3/cost/README.md`."
    )
    lines.append("")

    # ------------------------------------------------------------------ Verification
    vo = verification_obj["overall"]
    ma_summary = (mismatch_analysis or {}).get("summary") if mismatch_analysis else None
    n_exact_match = int(vo["n_matched"])
    n_compared = int(vo["n_examples_compared"])
    n_exact_mismatch = int(n_compared - n_exact_match)
    lines.append("## 1. KV-cache verification (cached vs Phase 2 no-cache)")
    lines.append("")
    if n_exact_mismatch == 0:
        lines.append(
            f"- Cached vs no-cache greedy outputs: **{n_exact_match:,}/{n_compared:,} exact (100%)**; "
            f"requested examples={vo['n_examples_requested']:,}; overflow-excluded={vo['n_examples_overflow_excluded']:,}; "
            f"completion status match all={vo['completion_status_match_all']}; first mismatch: none."
        )
    elif ma_summary:
        n_near = int(ma_summary.get("n_near_tie_float_rounding", 0))
        n_other = int(ma_summary.get("n_no_near_tie_explanation", 0))
        lines.append(
            f"- Cached vs no-cache greedy outputs: **{n_exact_match:,}/{n_compared:,} exact** "
            f"(exact match rate **{_fmt(vo['match_rate'], 6)}**; **tie-aware 100%** counting the {n_near} single diagnosed "
            f"float32 near-tie; max logit diff order 1e-6–1e-5; single float32 near-tie diagnosed). Requested examples="
            f"{vo['n_examples_requested']:,}; overflow-excluded={vo['n_examples_overflow_excluded']:,}; completion status "
            f"match all={vo['completion_status_match_all']}; exact mismatch count={n_exact_mismatch}; first exact mismatch: "
            f"**{vo['first_mismatch'] if vo['first_mismatch'] is not None else 'none'}**."
        )
        for m in (mismatch_analysis or {}).get("mismatches", [])[:5]:
            d = m.get("divergence", {})
            lines.append(
                f"  - seed={m.get('seed')} {m.get('split')} T={m.get('budget')} example_index={m.get('example_index')} "
                f"({d.get('stage')}, decision {d.get('decision_index')}): cached token {d.get('cached_choice')} vs no-cache token "
                f"{d.get('nocache_choice')}; top-2 margins cached={_fmt_sci(d.get('cached_margin'))} / no-cache="
                f"{_fmt_sci(d.get('nocache_margin'))}; max abs logit diff={_fmt_sci(d.get('max_abs_logit_diff'))}, "
                f"allclose full/allowed={d.get('allclose_full_vocab')}/{d.get('allclose_allowed')}; predictions cached/no-cache="
                f"{m.get('cached', {}).get('prediction')}/{m.get('nocache', {}).get('prediction')}, official pred="
                f"{m.get('official_pred')}; classification `{d.get('classification')}`."
            )
        lines.append(
            f"- Mismatch diagnosis: near-tie float rounding={n_near}, unexplained={n_other}; all exact mismatches explained by "
            f"float32 near-tie={ma_summary.get('all_exact_mismatches_explained_by_float_near_tie')}; tie-aware match="
            f"{ma_summary.get('tie_aware_match_count')}/{n_compared} ({_fmt(ma_summary.get('tie_aware_match_rate'), 6)}). "
            "Exact greedy parity is **not** claimed at the near-tie; no unexplained mismatches were found."
        )
    else:
        lines.append(
            f"- Cached vs no-cache greedy outputs: **{n_exact_match:,}/{n_compared:,} exact** (match rate "
            f"**{_fmt(vo['match_rate'], 6)}**; first exact mismatch: {vo['first_mismatch'] if vo['first_mismatch'] is not None else 'none'}). "
            "Exact mismatch analysis file not found; run `python -m phase3.cost.analyze_mismatches --output-dir results/phase3/cost`."
        )
    oc = vo["official_crosscheck"]
    lines.append(
        f"- Cross-check against saved official Phase 2 outputs: {oc['n_match']:,}/{oc['n_checked']:,} matched "
        f"(first mismatch: {oc['first_mismatch'] if oc['first_mismatch'] is not None else 'none'})."
    )
    lg = vo["logits"]
    lines.append(
        f"- Decision logits (cached vs no-cache): {lg['n_checks']} prompt/budget checks, allclose(atol={lg['atol']}, rtol={lg['rtol']}) "
        f"{lg['allclose_count']}/{lg['n_checks']}, argmax equal {lg['argmax_equal_count']}/{lg['n_checks']}, "
        f"outputs match {lg['outputs_match_count']}/{lg['n_checks']}, max abs logit diff={_fmt_sci(lg['max_abs_diff'])} "
        f"(order 1e-6–1e-5; prefill max={_fmt_sci(lg['max_prefill_abs_diff'])}), first logit mismatch: "
        f"{lg['first_mismatch'] if lg['first_mismatch'] is not None else 'none'}."
    )
    me = vo["mirror_equivalence"]
    lines.append(
        f"- Relaxed no-cache mirror vs Phase 2 `generate_cot` on strict budgets: {me['n_matched']}/{me['n_examples']} examples "
        f"matched across {me['n_checks']} checks (first mismatch: {me['first_mismatch'] if me['first_mismatch'] is not None else 'none'})."
    )
    lines.append("")
    lines.append("| Budget T | Runs | Requested | Compared/completed | Exact matched | Exact rate | Overflow excluded | Official checked/matched | Relaxed-mirror-only |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b, e in verification_budget_stats.items():
        lines.append(
            f"| {b} | {e['n_runs']} | {e['requested']:,} | {e['compared']:,} | {e['matched']:,} | "
            f"{_fmt(e['exact_match_rate'], 6)} | {e['overflow']:,} | {e['official_match']:,}/{e['official_checked']:,} | "
            f"{e['official_unchecked']:,} |"
        )
    lines.append("")
    if n_exact_mismatch == 0:
        lines.append(
            f"**Parity summary:** cached vs no-cache greedy outputs matched {n_exact_match:,}/{n_compared:,} exactly (100%); "
            f"decision-logit max abs diff {_fmt_sci(lg['max_abs_diff'])} (order 1e-6–1e-5)."
        )
    else:
        lines.append(
            f"**Parity summary:** **{n_exact_match:,}/{n_compared:,} exact** greedy output matches (exact match rate "
            f"{_fmt(vo['match_rate'], 6)}); **tie-aware 100%** counting the single diagnosed float32 near-tie; max decision-logit "
            f"diff {_fmt_sci(lg['max_abs_diff'])} (order 1e-6–1e-5). The single exact mismatch is a float32 near-tie argmax flip "
            f"(top-2 margins {_fmt_sci(ma_summary.get('max_top2_margin_among_mismatches')) if ma_summary else 'n/a'}; logits "
            f"allclose at 1e-5; official prediction matches no-cache). Exact parity is not claimed at that near-tie; no "
            "unexplained mismatches."
        )
    lines.append("")
    v32 = verification_budget_stats.get("32", {})
    v64 = verification_budget_stats.get("64", {})
    total_overflow_32_64 = int(v32.get("overflow", 0)) + int(v64.get("overflow", 0))
    total_req = int(vo.get("n_examples_requested", 0))
    sweep_same = bool(bmeta.get("direct_sweep_same_subset_as_headline"))
    same_sweep_n = bmeta.get("direct_sweep_n_examples") == bmeta.get("direct_n_examples")
    subset_sentence = (
        f"In the primary benchmark, T<=16 strict budgets, direct headline, and direct sweep-only configs share the same "
        f"{bmeta.get('direct_n_examples')}-example k-stratified subset (seed {bmeta.get('subset_seed', 0)}), so the n-imbalance "
        "critique is fixed."
        if (sweep_same and same_sweep_n)
        else (
            f"Primary benchmark direct sweep-only configs use n={bmeta.get('direct_sweep_n_examples')} vs headline/CoT "
            f"n={bmeta.get('direct_n_examples')} (legacy shared-load design); the quiet rerun should use "
            f"`--direct-sweep-n-examples {bmeta.get('direct_n_examples')}` (same subset) and `--direct-sweep-repeats 5`."
        )
    )
    lines.append(
        "Protocol note: T<=16 (including 0,8,16) uses the strict Phase 2 preflight guard and existing `generate_cot` unchanged. "
        "For T=32/64 the Phase 2 guard `max_prompt + T + 1 <= max_seq_len=48` rejects every full split, and T=64 is impossible "
        "under the strict guard even for the shortest prompt (13+64+1=78>48). Documented dynamic context guard is used: decoding "
        f"completes only if the actual context fits in 48 tokens; {total_overflow_32_64}/{total_req:,} requested verification examples "
        f"were overflow-excluded ({v32.get('overflow', 0)} at T=32, {v64.get('overflow', 0)} at T=64). In verification, T=32 compared "
        f"{v32.get('compared', 0):,} completed budget-rows with {v32.get('official_checked', 0):,}/{v32.get('compared', 0):,} "
        f"official-crosschecked against saved T=16 voluntary-marker outputs and {v32.get('official_unchecked', 0)} validated only via "
        f"the relaxed no-cache mirror; T=64 likewise {v64.get('compared', 0):,} completed, {v64.get('official_checked', 0):,}/"
        f"{v64.get('compared', 0):,} official-crosschecked, {v64.get('official_unchecked', 0)} via relaxed mirror. T=32/64 "
        "latency/validity are conditional on completion; their benchmark subsets are completion-feasibility filtered and differ from "
        "T<=16 (T=32/64 can continue tracing past T=16 on examples forced at 16). "
        + subset_sentence
    )
    lines.append("")

    # ------------------------------------------------------------------ CoT latency
    lines.append("## 2. CoT (`cot_l2`) within-model latency, analytic costs, and subset validity (single-stream CPU, batch=1)")
    lines.append("")
    lines.append(
        "Timing scope: **end-to-end CoT decode loop + token selection + output/cost bookkeeping** (not forward-only). "
        "Seed 0, k-stratified subset, alternating no-cache/cached repeat order, mean over repeat per-example means (SD over repeats "
        "in parentheses). Speedup = no-cache ms / real KV-cached ms (>1 cached faster; <1 cached slower). Analytic FLOPs follow Phase 2 "
        "matmul-only conventions. Subset accuracy and trace stats are on the timed subset and are **sanity/trace diagnostics only**; "
        "accuracy headlines and matched-validity curves use official 3-seed full-split accuracy below/CSV."
    )
    lines.append("")
    for split in SPLITS:
        srows = sorted([r for r in cot_rows if r["split"] == split], key=lambda r: r["budget"])
        if not srows:
            continue
        lines.append(f"### {TARGET_SPLIT_LABELS.get(split, split)}")
        lines.append("")
        lines.append(
            "| T | n | No-cache ms (end-to-end decode, mean ± SD) | KV-cached ms (end-to-end decode, mean ± SD) | "
            "Within-CoT measured speedup | Analytic no-cache FLOPs | Analytic KV FLOPs | Analytic speedup | Subset acc (sanity only) | "
            "Mean trace len | Marker / forced | Prefix exact |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in srows:
            marker = f"{_fmt(r['subset_marker_emitted_rate'], 3, pct=True)} / {_fmt(r['subset_forced_marker_rate'], 3, pct=True)}"
            t_label = str(r["budget"]) + ("*" if r["relaxed_context"] else "")
            lines.append(
                f"| {t_label} | {r['n_examples']} | {_fmt(r['ms_no_cache_mean'])} ± {_fmt(r['ms_no_cache_std'])} | "
                f"{_fmt(r['ms_cached_mean'])} ± {_fmt(r['ms_cached_std'])} | {_fmt(r['measured_speedup_mean'])}× | "
                f"{_fmt_sci(r['analytic_no_cache_flops'])} | {_fmt_sci(r['analytic_kv_cache_flops'])} | "
                f"{_fmt(r['analytic_speedup_flops'])}× | {_fmt(r['subset_final_accuracy'], 4, pct=True)} | "
                f"{_fmt(r['subset_mean_trace_len'], 2)} | {marker} | {_fmt(r['subset_trace_prefix_exact_rate'], 4, pct=True)} |"
            )
        lines.append("")
    lines.append(
        "\\* T=32/64 use the documented dynamic context guard (see protocol note); timing/validity are conditional on examples "
        "completing within max_seq_len=48, and overflow candidates during subset selection are excluded. Their benchmark subset "
        "is completion-feasibility filtered and may differ from T<=16; T=32/64 paths are identical to T=16 only for examples whose "
        "marker is emitted voluntarily before 16 (forced-at-16 examples continue tracing and can change answer)."
    )
    lines.append("")
    lines.append("Official full-split accuracy reference for `cot_l2` (3-seed mean, Phase 2 summary) at measured budgets:")
    lines.append("")
    lines.append("| Split | T | Official seed-0 acc | Official 3-seed mean acc | Subset acc (sanity only) | Mean no-cache FLOPs (subset) | Mean KV FLOPs (subset) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in cot_rows:
        if r["official_3seed_mean_final_accuracy"] is not None:
            lines.append(
                f"| {TARGET_SPLIT_LABELS.get(r['split'], r['split'])} | {r['budget']} | {_fmt(r['official_seed0_final_accuracy'], 4, pct=True)} | "
                f"{_fmt(r['official_3seed_mean_final_accuracy'], 4, pct=True)} | {_fmt(r['subset_final_accuracy'], 4, pct=True)} | "
                f"{_fmt_sci(r['analytic_no_cache_flops'])} | {_fmt_sci(r['analytic_kv_cache_flops'])} |"
            )
    lines.append("")

    # ------------------------------------------------------------------ Analytic vs measured (within-CoT)
    lines.append("## 3. Within-CoT KV-cache speedup: analytic vs measured (same model, no-cache vs KV-cached)")
    lines.append("")
    t0_rows = [r for r in analytic_rows if int(r["budget"]) == 0]
    ge2_rows = [r for r in analytic_rows if int(r["budget"]) >= 2]
    if t0_rows and ge2_rows:
        m_ge2 = [r["measured_speedup_mean"] for r in ge2_rows if r.get("measured_speedup_mean") is not None]
        a_ge2 = [r["analytic_speedup_flops"] for r in ge2_rows if r.get("analytic_speedup_flops") is not None]
        m_t0 = [r["measured_speedup_mean"] for r in t0_rows if r.get("measured_speedup_mean") is not None]
        a_t0 = [r["analytic_speedup_flops"] for r in t0_rows if r.get("analytic_speedup_flops") is not None]
        lines.append(
            f"**Within-CoT KV speedup** (same model, T>=2): analytic optimistic-KV predicts **{_fmt(min(a_ge2), 2)}–{_fmt(max(a_ge2), 2)}×** "
            f"FLOPs speedup, but measured single-stream CPU speedup is **{_fmt(min(m_ge2), 2)}–{_fmt(max(m_ge2), 2)}×**; at T=0 analytic "
            f"predicts {_fmt(min(a_t0), 2)}–{_fmt(max(a_t0), 2)}× while measured is {_fmt(min(m_t0), 2)}–{_fmt(max(m_t0), 2)}× "
            "(real KV caching is slower than one no-cache forward). This is a within-model decoding comparison, separate from the "
            "matched-validity CoT/direct ratios in section 5."
        )
        lines.append("")
    lines.append(
        "Time ratio = cached ms / no-cache ms (end-to-end decode loops); analytic ratio = KV FLOPs / no-cache FLOPs. The optimistic-KV "
        "analytic prediction is a matmul-only FLOPs lower bound (no LayerNorm/softmax/GELU, cache writes, Python/dispatch overhead); "
        "`measured_speedup / analytic_speedup` near 1 would mean wall-clock tracked FLOPs, while here it is far below 1, especially "
        "at small T, because this tiny model is overhead-dominated."
    )
    lines.append("")
    lines.append("| Split | T | No-cache ms (end-to-end) | Cached ms (end-to-end) | Time ratio (cached/no-cache) | Analytic ratio (KV/no-cache) | Within-CoT measured speedup | Analytic speedup (FLOPs) | Measured/analytic speedup |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in analytic_rows:
        lines.append(
            f"| {TARGET_SPLIT_LABELS.get(r['split'], r['split'])} | {r['budget']} | {_fmt(r['ms_no_cache_mean'])} | {_fmt(r['ms_cached_mean'])} | "
            f"{_fmt(r['measured_time_ratio_cached_over_nocache_mean'])} | {_fmt(r['analytic_time_ratio_kv_over_nocache'])} | "
            f"{_fmt(r['measured_speedup_mean'])}× | {_fmt(r['analytic_speedup_flops'])}× | {_fmt(r['measured_speedup_over_analytic_speedup'])} |"
        )
    lines.append("")

    # ------------------------------------------------------------------ Direct
    lines.append("## 4. Direct-model headline latency (forward-only, batch=1) and official full-split accuracy")
    lines.append("")
    lines.append(
        "Timing scope: **forward-only single call** `model(ids, n_steps=steps)` with a prebuilt prompt tensor (batch 1, torch threads=1); "
        "LM-head argmax, the accuracy pass, tensor construction, and bookkeeping are excluded. Adaptive-k rows (`looped_adaptive`, "
        "`looped_adaptive_aux`) execute each example's **oracle prompt horizon k** (mean 4.5/10.5/14.5 loops on IID/OOD_MID/OOD_LONG), "
        "not learned halting/adaptive judging. Accuracy headline = **official 3-seed full-split mean** (2,000 examples/split/seed); "
        "measured subset accuracy is sanity-only (in CSV/JSON, never shown as headline). `looped_r2` = 40,000-param `looped_r8` "
        "checkpoint evaluated at t=2; `std_c_r2` = `std_c_r8` checkpoint (**still 8 blocks / 274,304 params**) early-exiting after "
        "2 blocks; no separate checkpoints exist in Phase 2 official. `looped_r8_aux` is included as an extra headline condition."
    )
    lines.append("")
    lines.append(
        "| Requested condition | Source checkpoint | t / loops | Split | n | Direct ms/example (forward-only, mean ± SD) | "
        "Official 3-seed full-split acc | Analytic no-cache FLOPs | Analytic KV FLOPs | KV/no-cache FLOPs ratio |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in direct_headline:
        t_txt = str(r["t_label"]) if r["mode"] == "fixed_t" else f"k oracle (mean {_fmt(r['steps_actual_mean'], 2)})"
        lines.append(
            f"| {r['requested_label']} | {r['source_checkpoint']} | {t_txt} | {TARGET_SPLIT_LABELS.get(r['split'], r['split'])} | {r['n_examples']} | "
            f"{_fmt(r['ms_per_example_mean'])} ± {_fmt(r['ms_per_example_std'])} | "
            f"{_fmt(r['official_3seed_mean_accuracy'], 4, pct=True)} | {_fmt_sci(r['mean_no_cache_flops'])} | "
            f"{_fmt_sci(r['mean_kv_cache_flops'])} | {_fmt(r['analytic_kv_over_no_cache_flops_ratio'])} |"
        )
    lines.append("")
    notes = sorted({n for r in direct_headline for n in (r.get("note") or "").split("; ") if n})
    if notes:
        lines.append("Notes: " + "; ".join(notes))
        lines.append("")
    lines.append("### CoT reference rows (cot_l2; end-to-end decode loop, not forward-only)")
    lines.append("")
    lines.append(
        "| CoT budget T | Split | No-cache ms (end-to-end) | KV-cached ms (end-to-end) | Within-CoT speedup | Official 3-seed full-split acc | Analytic no-cache FLOPs | Analytic KV FLOPs |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in direct_reference:
        lines.append(
            f"| {r['budget']}{'*' if r['relaxed_context'] else ''} | {TARGET_SPLIT_LABELS.get(r['split'], r['split'])} | {_fmt(r['ms_no_cache_mean'])} | "
            f"{_fmt(r['ms_cached_mean'])} | {_fmt(r['measured_speedup_mean'])}× | "
            f"{_fmt(r['official_3seed_mean_final_accuracy'], 4, pct=True)} | {_fmt_sci(r['analytic_no_cache_flops'])} | {_fmt_sci(r['analytic_kv_cache_flops'])} |"
        )
    lines.append("")
    lines.append(
        "\\* CoT T=32/64 conditional on dynamic-context completion (see §1 protocol note). CoT timing is end-to-end decode; direct timing "
        "is forward-only. Subset sanity accuracy/trace stats for CoT reference rows are in `cot_latency.csv` / `latency_summary.json`."
    )
    lines.append("")

    # ------------------------------------------------------------------ Matched validity
    lines.append("## 5. Matched-validity CoT/direct cost ratios (end-to-end CoT decode vs forward-only direct forward; single-stream CPU estimates)")
    lines.append("")
    lines.append(
        "**Validity and provenance:** validity metric = **official 3-seed full-split mean raw final-answer accuracy** (2,000 "
        "examples/split/seed), paired with seed-0 subset latencies (n="
        f"{bmeta.get('n_examples')} k-stratified CoT; direct headline n={bmeta.get('direct_n_examples')}; direct sweep "
        f"n={bmeta.get('direct_sweep_n_examples')} in primary). Measured subset accuracy is never used for accuracy or matching. "
        "Interpolation = piecewise-linear accuracy-vs-cost points sorted by cost, first threshold crossing; same method for all "
        "cost bases and all runs. Cell = `Direct / CoT / (CoT ÷ Direct)`; ratio <1 means CoT cheaper at equal raw accuracy, >1 means "
        "direct cheaper. **Timing scope is not apples-to-apples:** measured CoT cost is the end-to-end decode loop + token "
        "selection/bookkeeping; measured direct cost is forward-only on prebuilt tensors (excludes argmax/accuracy pass)."
    )
    lines.append("")
    lines.append(
        "**Raw-accuracy artifact (50% threshold):** raw final-answer accuracy includes cycle coincidence for t<k and lucky guesses. "
        "Direct curves cross 50% at very low t (looped_r8 t=2→3; adaptive variants t=1→2 — far below the prompt horizon on OOD splits), "
        "and CoT T=0 already exceeds 50% on IID and OOD_MID while OOD_LONG interpolates T=0→T=1. The 50% matched-validity crossing is "
        "therefore a raw-accuracy artifact and cost-at-equal-raw-accuracy comparison, **not evidence of genuine long-horizon solving**; "
        "see crossing table below. **At 80% validity: all 9 pair×split cells are n/r** — on IID the direct curves never reach 80% while "
        "CoT does; on OOD_MID and OOD_LONG neither curve reaches 80%. CoT accuracy curve uses official budgets 0,1,2,4,8,12,16 "
        "(T=32/64 excluded: no official full-split accuracy and plateau-equivalent for voluntary-marker examples). **These are "
        "single-stream CPU microbenchmark ratios, not production throughput or energy.**"
    )
    lines.append("")
    lines.append(
        "| Pair (direct vs cot_l2) | Split | Target validity | Analytic no-cache FLOPs (D / CoT / ratio) | Analytic optimistic-KV FLOPs (D / CoT / ratio) | "
        "Measured no-cache ms (CoT decode vs direct forward; D / CoT / ratio) | Measured implemented ms (CoT cached decode vs direct forward; D / CoT / ratio) | "
        "Cross-run range, measured implemented ratio |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    by_key: dict[tuple[str, str, float], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in matched_rows:
        by_key[(r["pair_id"], r["split"], float(r["threshold"]))][r["cost_basis"]] = r

    def _cell(row: dict[str, Any] | None, sci: bool = False) -> str:
        if row is None or row.get("ratio_cot_over_direct") is None:
            if row is None:
                return "n/r"
            status = row.get("status")
            if status == "direct_not_reached":
                return "n/r (direct<target; CoT ok)"
            if status == "cot_not_reached":
                return "n/r (CoT<target; direct ok)"
            if status == "neither_reached":
                return "n/r (neither reaches target)"
            return "n/r"
        fmt = _fmt_sci if sci else (lambda v: _fmt(v, 3))
        return f"{fmt(row['direct_cost_at_threshold'])} / {fmt(row['cot_cost_at_threshold'])} / {_fmt(row['ratio_cot_over_direct'], 2)}×"

    pair_order = [f"{cid}_vs_cot_l2" for cid in SWEEP_CONDITIONS]
    for pair_id in pair_order:
        for split in SPLITS:
            for threshold in MATCHED_THRESHOLDS:
                cell_rows = by_key.get((pair_id, split, float(threshold)), {})
                if not cell_rows:
                    continue
                impl_row = cell_rows.get("measured_implemented_ms")
                rng_txt = _fmt_run_ratio_range(impl_row) if impl_row is not None and impl_row.get("ratio_cot_over_direct") is not None else "n/r"
                lines.append(
                    f"| {pair_id} | {TARGET_SPLIT_LABELS.get(split, split)} | {threshold:.0%} | "
                    f"{_cell(cell_rows.get('analytic_no_cache_flops'), sci=True)} | "
                    f"{_cell(cell_rows.get('analytic_optimistic_kv_flops'), sci=True)} | "
                    f"{_cell(cell_rows.get('measured_no_cache_ms'))} | "
                    f"{_cell(cell_rows.get('measured_implemented_ms'))} | {rng_txt} |"
                )
    lines.append("")
    if len(run_labels) > 1:
        lines.append(
            "Cross-run range covers all benchmark runs in provenance: "
            + ", ".join(
                f"`{rr.get('label')}` (sweep n={rr.get('direct_sweep_n_examples')}/{rr.get('direct_sweep_repeats')}r)"
                for rr in meta.get("benchmark_runs", [])
            )
            + " (primary first). Runs may differ in sweep subset size, repeat count, and shared-machine load; the range is a "
            "robustness band across conditions, not pure repeatability."
        )
        lines.append("")

    # Crossing segments table (primary measured_implemented basis at 50%).
    lines.append("### 50% crossing segments (primary run, measured implemented basis; raw accuracy)")
    lines.append("")
    lines.append("| Pair (direct vs cot_l2) | Split | Direct crossing (accuracy curve) | CoT cot_l2 crossing (accuracy curve) |")
    lines.append("|---|---|---|---|")
    for pair_id in pair_order:
        for split in SPLITS:
            row = by_key.get((pair_id, split, 0.50), {}).get("measured_implemented_ms")
            if row is None:
                continue
            lines.append(
                f"| {pair_id} | {TARGET_SPLIT_LABELS.get(split, split)} | {_crossing_label(row.get('direct_interp'))} | "
                f"{_crossing_label(row.get('cot_interp'))} |"
            )
    lines.append("")
    lines.append(
        "This table makes the raw-accuracy artifact explicit: crossing labels are evaluated t/budget points, not long-horizon "
        "solve evidence; direct OOD curves cross at t=1→2 or t=2→3 and CoT T=0/T=1 are already above 50%."
    )
    lines.append("")

    if len(run_labels) > 1:
        lines.append("### Cross-run robustness of 50% measured ratios (CoT ÷ direct; lower = CoT cheaper)")
        lines.append("")
        header = "| Pair (direct vs cot_l2) | Split | " + " | ".join(f"Impl. `{lab}`" for lab in run_labels) + " | Impl. range | No-cache range |"
        lines.append(header)
        lines.append("|---|---|" + "---:|" * len(run_labels) + "---:|---:|")
        for pair_id in pair_order:
            for split in SPLITS:
                impl = by_key.get((pair_id, split, 0.50), {}).get("measured_implemented_ms")
                nc = by_key.get((pair_id, split, 0.50), {}).get("measured_no_cache_ms")
                if impl is None:
                    continue
                per_run = []
                for lab in run_labels:
                    v = (impl.get("ratio_by_run") or {}).get(lab)
                    per_run.append(f"{_fmt(v, 2)}×" if v is not None else "n/r")
                lines.append(
                    f"| {pair_id} | {TARGET_SPLIT_LABELS.get(split, split)} | " + " | ".join(per_run)
                    + f" | {_fmt_run_ratio_range(impl)} | {_fmt_run_ratio_range(nc) if nc is not None else 'n/r'} |"
                )
        lines.append("")

    # Reading paragraph: separate within-CoT from matched-validity explicitly.
    m50 = [r for r in matched_rows if float(r["threshold"]) == 0.50 and r.get("ratio_cot_over_direct") is not None]
    def _ratio_span(basis: str) -> str:
        vals = [float(r["ratio_cot_over_direct"]) for r in m50 if r["cost_basis"] == basis and r.get("ratio_cot_over_direct") is not None]
        if not vals:
            return "n/r"
        return f"{_fmt(min(vals), 2)}–{_fmt(max(vals), 2)}×"
    def _speedup_span(rows: list[dict[str, Any]], key: str) -> str:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        if not vals:
            return "n/r"
        return f"{_fmt(min(vals), 2)}–{_fmt(max(vals), 2)}×"
    within_ge2 = [r for r in analytic_rows if int(r["budget"]) >= 2]
    within_t0 = [r for r in analytic_rows if int(r["budget"]) == 0]
    lines.append(
        "**Interpretation / separation of comparisons:** Within-CoT KV speedup (same model, no-cache vs KV-cached; §2–3) is much "
        "smaller than analytic optimistic-KV FLOPs predict (quiet primary: analytic "
        f"{_speedup_span(within_ge2, 'analytic_speedup_flops')} vs measured {_speedup_span(within_ge2, 'measured_speedup_mean')} for T>=2; "
        f"T=0 cached slower at {_speedup_span(within_t0, 'measured_speedup_mean')}; old shared-load run1/run2 robustness measured "
        "~1.05–1.48× for T>=2, ~0.62–0.66× at T=0). Separately, matched-validity CoT/direct ratios at 50% show analytic "
        "optimistic-KV predicts CoT near parity/cheaper "
        f"(analytic no-cache {_ratio_span('analytic_no_cache_flops')}; analytic optimistic-KV {_ratio_span('analytic_optimistic_kv_flops')}), "
        f"whereas quiet-primary measured CPU timings show CoT more expensive (no-cache {_ratio_span('measured_no_cache_ms')}; "
        f"implemented real KV cache {_ratio_span('measured_implemented_ms')}; old shared-load run1/run2 robustness gave 1.52–2.91× "
        "implemented and 1.02–2.14× no-cache; combined quiet+old per-cell cross-run ranges are 1.33–2.91× implemented and "
        "0.96–2.14× no-cache). The measured comparison is end-to-end CoT decode vs forward-only direct forward (not apples-to-apples). "
        "At 80% all 9 cells are n/r. See `matched_validity.csv` for units, per-run ratios, interpolation segments/statuses, and "
        "raw-accuracy provenance."
    )
    lines.append("")

    # Caveats
    lines.append("## 6. Caveats and limitations")
    lines.append("")
    for c in CAVEATS:
        lines.append(f"- {c}")
    if warnings:
        lines.append("")
        lines.append("Build warnings: " + "; ".join(warnings))
    lines.append("")
    lines.append("## Files")
    lines.append("")
    for f in meta.get("files", []):
        lines.append(f"- `{f}`")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reconcile Phase 3 latency benchmark + verification into summary artifacts.")
    p.add_argument("--official-dir", default=str(DEFAULT_OFFICIAL_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument(
        "--primary-run",
        default=None,
        help=(
            "Primary benchmark raw JSON (e.g. results/phase3/cost/benchmark_raw_quiet.json for the quiet rerun). "
            "Default: <output-dir>/benchmark_raw.json. Old run1/run2 raw files remain untouched and are used as robustness runs."
        ),
    )
    p.add_argument("--benchmark-json", default=None, help="Deprecated alias for --primary-run")
    p.add_argument("--verification-json", default=None)
    p.add_argument("--timing-seed", type=int, default=0, help="Seed rows used for primary latency tables (default 0)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    official_dir = Path(args.official_dir)
    out_dir = ensure_dir(Path(args.output_dir))
    if args.primary_run:
        bench_path = Path(args.primary_run)
    elif args.benchmark_json:
        bench_path = Path(args.benchmark_json)
    else:
        bench_path = out_dir / "benchmark_raw.json"
    ver_path = Path(args.verification_json) if args.verification_json else out_dir / "verification.json"
    mismatch_path = out_dir / "verification_mismatch_analysis.json"
    if not bench_path.exists():
        raise FileNotFoundError(f"primary benchmark raw not found: {bench_path}")
    summary = load_json(official_dir / "summary.json")
    raw = load_json(bench_path)
    ver = load_json(ver_path)
    mismatch_analysis = load_json(mismatch_path) if mismatch_path.exists() else None
    if not raw.get("meta", {}).get("complete"):
        raise RuntimeError(f"primary benchmark raw is not marked complete: {bench_path}")
    if not ver.get("meta", {}).get("complete"):
        raise RuntimeError(f"verification is not marked complete: {ver_path}")

    timing_seed = int(args.timing_seed)
    ver_overflow: dict[tuple[str, int], tuple[int, int]] = {}
    for vr in ver.get("rows", []):
        key = (str(vr["split"]), int(vr["budget"]))
        prev_n, prev_o = ver_overflow.get(key, (0, 0))
        ver_overflow[key] = (prev_n + int(vr["n_requested"]), prev_o + int(vr["n_overflow"]))

    primary_views = _build_run_views(raw, summary=summary, timing_seed=timing_seed, ver_overflow=ver_overflow)
    warnings: list[str] = list(primary_views["warnings"])
    discovered = _discover_raw_runs(out_dir, bench_path)
    run_records: list[dict[str, Any]] = []
    for idx, entry in enumerate(discovered):
        p = Path(entry["path"])
        try:
            if idx == 0:
                rr_raw = raw
            else:
                rr_raw = load_json(p)
                views = _build_run_views(rr_raw, summary=summary, timing_seed=timing_seed, ver_overflow=ver_overflow)
            if idx == 0:
                views = primary_views
        except Exception as exc:  # pragma: no cover - robustness file may be malformed
            warnings.append(f"skipped robustness benchmark run {entry['label']} ({p}): {type(exc).__name__}: {exc}")
            continue
        run_records.append({**entry, "raw": rr_raw, "views": views})
    if not run_records or run_records[0]["label"] != discovered[0]["label"]:
        run_records.insert(0, {**discovered[0], "raw": raw, "views": primary_views})
    primary_rec = run_records[0]
    run_labels = [r["label"] for r in run_records]
    primary_views = primary_rec["views"]

    # Matched validity across runs: primary rows + per-run ratios/ranges.
    run_matched_by_label: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
    for rec in run_records:
        run_matched_by_label[rec["label"]] = {
            (row["pair_id"], row["split"], float(row["threshold"]), row["cost_basis"]): row
            for row in rec["views"]["matched_rows"]
        }
        if not rec["is_primary"]:
            for w in rec["views"]["warnings"]:
                warnings.append(f"[{rec['label']}] {w}")
    matched_rows = _annotate_matched_ranges(primary_views["matched_rows"], run_matched_by_label, run_labels)

    cot_enriched_all = primary_views["cot_enriched_all"]
    cot_enriched_primary = primary_views["cot_primary"]
    direct_primary = primary_views["direct_primary"]
    direct_headline_rows = primary_views["direct_headline"]
    direct_sweep_rows = primary_views["direct_sweep"]
    direct_reference = primary_views["direct_reference"]
    analytic_rows = primary_views["analytic_rows"]
    bench_meta = primary_views["bench_meta"]

    verification_budget_stats = _verification_budget_stats(ver)
    vo = ver["overall"]
    verification_summary = {
        "source": _display_path(ver_path),
        "verification_meta": {
            "seeds": ver["meta"].get("seeds"),
            "splits": ver["meta"].get("splits"),
            "budgets": ver["meta"].get("budgets"),
            "n_examples_per_split_budget": ver["meta"].get("n_examples_per_split_budget"),
            "n_examples_mode": ver["meta"].get("n_examples_mode"),
            "strict_context_budget_max": ver["meta"].get("strict_context_budget_max"),
            "total_seconds": ver["meta"].get("total_seconds"),
            "logit_tolerance": ver["meta"].get("logit_tolerance"),
        },
        **vo,
        "by_budget_from_rows": verification_budget_stats,
    }
    if mismatch_analysis is not None:
        verification_summary["mismatch_analysis"] = {
            "source": _display_path(mismatch_path),
            "meta": mismatch_analysis.get("meta"),
            "summary": mismatch_analysis.get("summary"),
            "mismatches": mismatch_analysis.get("mismatches", []),
        }

    # Benchmark run provenance / metadata.
    benchmark_runs_meta: list[dict[str, Any]] = []
    for rec in run_records:
        m = rec["raw"].get("meta", {})
        d_n_raw = m.get("direct_n_examples", m.get("n_examples"))
        d_n = int(d_n_raw) if d_n_raw is not None else None
        d_rep = m.get("direct_repeats", m.get("args", {}).get("direct_repeats"))
        if d_rep is None:
            d_rep = m.get("repeats")
        d_rep = int(d_rep) if d_rep is not None else None
        sw_n_raw = m.get("direct_sweep_n_examples")
        sw_n = int(sw_n_raw) if sw_n_raw is not None else d_n
        sw_rep_raw = m.get("direct_sweep_repeats")
        sw_rep = int(sw_rep_raw) if sw_rep_raw is not None else d_rep
        sw_same_raw = m.get("direct_sweep_same_subset_as_headline")
        sw_same = bool(sw_same_raw) if sw_same_raw is not None else (sw_n == d_n)
        sw_same_rep_raw = m.get("direct_sweep_same_repeats_as_headline")
        sw_same_rep = bool(sw_same_rep_raw) if sw_same_rep_raw is not None else (sw_rep == d_rep)
        benchmark_runs_meta.append(
            {
                "label": rec["label"],
                "role": rec["role"],
                "is_primary": bool(rec.get("is_primary")),
                "path": _display_path(rec["path"]),
                "total_seconds": m.get("total_seconds"),
                "cpu_load": m.get("cpu_load", []),
                "n_examples": m.get("n_examples"),
                "repeats": m.get("repeats"),
                "direct_n_examples": d_n,
                "direct_repeats": d_rep,
                "direct_sweep_n_examples": sw_n,
                "direct_sweep_repeats": sw_rep,
                "direct_sweep_same_subset_as_headline": sw_same,
                "direct_sweep_same_repeats_as_headline": sw_same_rep,
                "seeds": m.get("seeds"),
                "splits": m.get("splits"),
                "cot_budgets": m.get("cot_budgets"),
                "output_file": m.get("output_file"),
            }
        )
    primary_is_quiet = "quiet" in primary_rec["label"].lower() or "quiet" in Path(bench_path).stem.lower()
    robustness_labels = [r["label"] for r in run_records if not r["is_primary"]]
    run_settings_text = "; ".join(
        f"`{r['label']}`: CoT n={r['n_examples']}/{r['repeats']}r, direct headline n={r['direct_n_examples']}/{r['direct_repeats']}r, "
        f"direct sweep n={r['direct_sweep_n_examples']}/{r['direct_sweep_repeats']}r"
        for r in benchmark_runs_meta
    )
    run_range_note = (
        "Matched-validity rows carry ratio_by_run + ratio_runs_min/max/span/range across all benchmark runs in provenance "
        f"(primary + robustness): {run_settings_text}. Range mixes run-to-run load/noise and design changes (e.g. old shared-load "
        "sweep n=50/3 repeats vs quiet primary sweep n=200/5 repeats); treat it as a robustness band, not pure repeatability."
    )
    if primary_is_quiet:
        run_selection_note = (
            f"Quiet CPU rerun (`{primary_rec['label']}`, `{_display_path(bench_path)}`) is the primary run; old shared-load "
            f"robustness runs {robustness_labels} are retained for provenance. Run settings: {run_settings_text}. Matched-validity "
            "ratios include cross-run min/max/range across all runs (mixed run conditions/load). Verification is unchanged "
            "(same verified 89,985/89,986 exact + single diagnosed float32 near-tie; tie-aware 100%)."
        )
    else:
        run_selection_note = (
            f"Primary run is `{primary_rec['label']}` (`{_display_path(bench_path)}`); robustness runs {robustness_labels} are retained. "
            f"Run settings: {run_settings_text}. To adopt the quiet rerun as primary after it finishes, run reconcile with "
            "`--primary-run results/phase3/cost/benchmark_raw_quiet.json` (old raw files remain untouched)."
        )
    primary_run_meta = benchmark_runs_meta[0]

    generated_at = utc_now_iso()
    generated_files = [
        "latency_summary.json",
        "latency_summary.md",
        "cot_latency.csv",
        "cot_latency_by_timed_seed.csv",
        "analytic_vs_measured.csv",
        "direct_latency.csv",
        "direct_headline_latency.csv",
        "direct_sweep_latency.csv",
        "direct_reference_cot.csv",
        "matched_validity.csv",
        "verification.json",
        "verification.csv",
        "verification_logit_checks.csv",
        "verification_mismatch_analysis.json",
        "verification_mismatches.csv",
        "verify_run.log",
    ]
    raw_and_log_files: list[str] = []
    for rec in run_records:
        raw_and_log_files.append(_display_path(rec["path"]))
    for lp in sorted(out_dir.glob("benchmark_run*.log")):
        raw_and_log_files.append(_display_path(lp))
    files_display: list[str] = []
    for f in generated_files:
        disp = _display_path(out_dir / f)
        if disp not in files_display:
            files_display.append(disp)
    for disp in raw_and_log_files:
        if disp not in files_display:
            files_display.append(disp)

    summary_obj: dict[str, Any] = {
        "meta": {
            "schema": "phase3-cost-latency-summary-v2",
            "generated_at": generated_at,
            "official_dir": str(official_dir),
            "source_files": {
                "benchmark_raw": _display_path(bench_path),
                "verification": _display_path(ver_path),
                "official_summary": _display_path(official_dir / "summary.json"),
            },
            "primary_run_label": primary_rec["label"],
            "benchmark_runs": benchmark_runs_meta,
            "robustness_runs": robustness_labels,
            "run_selection_note": run_selection_note,
            "run_range_note": run_range_note,
            "timing_seed": timing_seed,
            "benchmark_seeds_available": [int(s) for s in bench_meta.get("seeds", [0])],
            "verification_seeds": ver["meta"].get("seeds"),
            "env": {**bench_meta.get("env", {}), **{"threads": bench_meta.get("env", {}).get("torch_num_threads")}},
            "cpu_load": bench_meta.get("cpu_load", []),
            "verification_cpu_load": ver["meta"].get("cpu_load", []),
            "repeat_benchmark_runs": [r for r in benchmark_runs_meta if not r["is_primary"]],
            "accuracy_provenance": {
                "accuracy_headline": "official 3-seed full-split mean raw final-answer accuracy (2,000 examples/split/seed)",
                "latency": "seed-0 subset latencies (n_examples k-stratified per split/budget/condition; direct sweep same subset in quiet primary)",
                "subset_accuracy": "sanity-only; never used as accuracy headline or in matched validity",
                "mixed_provenance": True,
            },
            "timing_scope_contrast": {
                "cot": "end-to-end decode loop + token selection + output/cost bookkeeping",
                "direct": "forward-only single model call on prebuilt prompt tensors; excludes argmax, accuracy pass, tensor construction, bookkeeping",
                "matched_validity_measured_ratio": "end-to-end CoT decode vs forward-only direct forward (not apples-to-apples)",
            },
            "parity_summary": {
                "n_compared": vo.get("n_examples_compared"),
                "n_exact_matched": vo.get("n_matched"),
                "exact_match_rate": vo.get("match_rate"),
                "n_exact_mismatch": int((vo.get("n_examples_compared") or 0) - (vo.get("n_matched") or 0)),
                "tie_aware_match_rate": (mismatch_analysis or {}).get("summary", {}).get("tie_aware_match_rate") if mismatch_analysis else None,
                "max_logit_diff_order": "1e-6–1e-5",
                "mismatch_analysis": (mismatch_analysis or {}).get("summary") if mismatch_analysis else None,
            },
            "verification_by_budget": verification_budget_stats,
            "cot_latency_csv_note": (
                "cot_latency.csv = timing seed 0 (or --timing-seed); cot_latency_by_timed_seed.csv contains every timing seed "
                "actually present in the primary benchmark (seed 0 only in default/quiet runs), NOT all three verification seeds."
            ),
            "benchmark": {
                "n_examples": bench_meta.get("n_examples"),
                "repeats": bench_meta.get("repeats"),
                "direct_n_examples": primary_run_meta.get("direct_n_examples"),
                "direct_sweep_n_examples": primary_run_meta.get("direct_sweep_n_examples"),
                "direct_repeats": primary_run_meta.get("direct_repeats"),
                "direct_sweep_repeats": primary_run_meta.get("direct_sweep_repeats"),
                "direct_sweep_same_subset_as_headline": primary_run_meta.get("direct_sweep_same_subset_as_headline"),
                "direct_sweep_same_repeats_as_headline": primary_run_meta.get("direct_sweep_same_repeats_as_headline"),
                "warmup_examples": bench_meta.get("warmup_examples"),
                "subset_seed": bench_meta.get("subset_seed"),
                "strict_context_budget_max": bench_meta.get("strict_context_budget_max"),
                "relaxed_context_budgets": bench_meta.get("relaxed_context_budgets"),
                "cot_budgets": bench_meta.get("cot_budgets"),
                "splits": bench_meta.get("splits"),
                "seeds": bench_meta.get("seeds"),
                "benchmark_seconds": bench_meta.get("total_seconds"),
                "output_file": bench_meta.get("output_file"),
                "methodology": bench_meta.get("methodology"),
            },
            "matched_validity_methodology": {
                "validity_metric": "official 3-seed full-split mean RAW final-answer accuracy (direct loop sweep / cot_l2 official budgets 0,1,2,4,8,12,16)",
                "accuracy_provenance": "official full-split 3-seed accuracy paired with seed-0 subset latencies; measured subset accuracy never used",
                "raw_accuracy_artifact_note": "raw final-answer accuracy includes cycle coincidence for t<k; 50% crossings at low t / T=0 are accuracy-matched cost comparisons, not genuine long-horizon solve claims",
                "interpolation": "piecewise-linear on accuracy-vs-cost points sorted by cost ascending; first crossing of threshold; if first point already >= threshold use its cost; if never reached -> n/r",
                "thresholds": list(MATCHED_THRESHOLDS),
                "threshold_80pct_note": "all 9 pair x split cells at 80% are n/r: IID direct curves never reach 80% (CoT does); OOD_MID/OOD_LONG neither curve reaches 80%",
                "cost_bases": list(COST_BASES),
                "basis_units": BASIS_UNITS,
                "ratio_definition": "ratio_cot_over_direct = CoT cost at threshold / Direct cost at threshold; <1 means CoT cheaper",
                "direct_measured_basis_note": "direct one-token generation is forward-only on prebuilt tensors; incremental KV caching is not applicable; measured_implemented_ms CoT is end-to-end real KV-cached decode (not apples-to-apples)",
                "scope_warning": "single-stream CPU microbenchmark on shared machine (batch=1); not production throughput, GPU latency, batching, or energy",
            },
            "files": files_display,
            "caveats": CAVEATS,
        },
        "verification_summary": verification_summary,
        "cot_latency": [{k: v for k, v in r.items() if k not in ("ms_no_cache_repeats", "ms_cached_repeats")} for r in cot_enriched_primary],
        "cot_analytic_vs_measured": analytic_rows,
        "direct_timings": direct_primary,
        "direct_headline": direct_headline_rows,
        "direct_sweep_latency": direct_sweep_rows,
        "direct_reference_cot": direct_reference,
        "matched_validity": {
            "methodology": {
                "validity_metric": "official 3-seed full-split mean raw final-answer accuracy",
                "accuracy_provenance": "official 3-seed full-split accuracy paired with seed-0 subset latencies (n=200 k-stratified; direct sweep same subset in quiet primary); subset accuracy sanity-only",
                "raw_accuracy_artifact_note": "raw final-answer accuracy includes cycle coincidence for t<k; 50% crossings are accuracy-matched cost comparisons, not genuine long-horizon solve",
                "interpolation": "piecewise-linear accuracy-vs-cost, points sorted by cost, first threshold crossing",
                "thresholds": list(MATCHED_THRESHOLDS),
                "threshold_80pct_note": "all 9 pair x split cells n/r (IID direct<80%; OOD neither<80%)",
                "cost_bases": list(COST_BASES),
                "units": BASIS_UNITS,
                "direct_pairs": [f"{cid}_vs_cot_l2" for cid in SWEEP_CONDITIONS],
                "scope_contrast": "measured CoT cost = end-to-end decode loop + token selection/bookkeeping; measured direct cost = forward-only prebuilt tensors; not apples-to-apples",
                "runs": benchmark_runs_meta,
                "ratio_range_note": run_range_note,
                "scope_warning": "single-stream CPU microbenchmark (batch=1) on shared machine; not production throughput/energy/GPU",
            },
            "runs": benchmark_runs_meta,
            "rows": matched_rows,
        },
        "warnings": warnings,
    }

    # ------------------------------------------------------------------ CSVs
    cot_fields = [
        "seed", "split", "split_label", "budget", "n_examples", "n_requested_target", "n_completed",
        "n_overflow_excluded_from_selection", "relaxed_context", "strict_context_guard", "reference_kind",
        "repeats", "warmup_examples", "ms_no_cache_mean", "ms_no_cache_median", "ms_no_cache_std",
        "ms_no_cache_min", "ms_no_cache_max", "ms_cached_mean", "ms_cached_median", "ms_cached_std",
        "ms_cached_min", "ms_cached_max", "ms_no_cache_repeats", "ms_cached_repeats",
        "measured_speedup_mean", "measured_speedup_median", "paired_speedup_mean", "paired_speedup_std",
        "measured_time_ratio_cached_over_nocache_mean", "measured_time_ratio_cached_over_nocache_median",
        "wall_ms_saved_per_example_mean", "analytic_no_cache_flops", "analytic_kv_cache_flops",
        "analytic_speedup_flops", "analytic_time_ratio_kv_over_nocache",
        "measured_speedup_over_analytic_speedup", "measured_time_ratio_over_analytic_time_ratio",
        "subset_final_accuracy", "subset_mean_trace_len", "subset_marker_emitted_rate",
        "subset_forced_marker_rate", "subset_trace_prefix_exact_rate", "subset_trace_prefix_exact_nonempty_rate",
        "subset_trace_full_exact_rate", "subset_trace_step_accuracy_micro", "official_seed0_final_accuracy",
        "official_3seed_mean_final_accuracy", "official_3seed_std_final_accuracy",
        "measured_prediction_match_n", "measured_prediction_match_all", "measured_prediction_match_rate",
        "measured_prediction_first_mismatch", "cost_arrays_match", "no_cache_repeat_consistent",
        "cached_repeat_consistent", "mean_incremental_steps", "mean_prefill_calls", "mean_head_calls",
        "cache_bytes_per_stream", "full_split_verification_n_requested", "full_split_verification_n_overflow",
        "full_split_verification_overflow_rate", "selection_note", "timing_scope", "subset_accuracy_note",
        "accuracy_headline_provenance",
    ]
    write_csv(out_dir / "cot_latency.csv", cot_enriched_primary, fieldnames=cot_fields)
    write_csv(out_dir / "cot_latency_by_timed_seed.csv", cot_enriched_all, fieldnames=cot_fields)
    analytic_fields = [
        "split", "split_label", "budget", "seed", "n_examples", "ms_no_cache_mean", "ms_cached_mean",
        "measured_speedup_mean", "measured_speedup_median", "measured_time_ratio_cached_over_nocache_mean",
        "analytic_no_cache_flops", "analytic_kv_cache_flops", "analytic_speedup_flops",
        "analytic_time_ratio_kv_over_nocache", "measured_speedup_over_analytic_speedup",
        "measured_time_ratio_over_analytic_time_ratio", "wall_ms_saved_per_example_mean",
        "subset_final_accuracy", "measured_prediction_match_all", "measured_prediction_match_n", "timing_scope",
    ]
    write_csv(out_dir / "analytic_vs_measured.csv", analytic_rows, fieldnames=analytic_fields)
    direct_fields = [
        "seed", "split", "condition_id", "mode", "t", "headline_labels", "headline_notes", "subset_kind", "is_sweep_point",
        "n_examples", "repeats", "repeat_ms_per_example", "ms_per_example_mean", "ms_per_example_median",
        "ms_per_example_std", "ms_per_example_min", "ms_per_example_max", "measured_accuracy",
        "measured_n_correct", "measured_n", "official_seed0_accuracy", "official_3seed_mean_accuracy",
        "official_3seed_std_accuracy", "steps_actual_min", "steps_actual_max", "steps_actual_mean",
        "mean_no_cache_flops", "mean_kv_cache_flops", "analytic_kv_over_no_cache_flops_ratio",
        "analytic_kv_saving_fraction", "params", "n_layers", "variant", "d_model", "n_heads", "d_ff",
    ]
    write_csv(out_dir / "direct_latency.csv", direct_primary, fieldnames=direct_fields)
    head_fields = [
        "requested_label", "source_condition_id", "source_checkpoint", "mode", "t_label", "t_kind", "split",
        "split_label", "seed", "n_examples", "repeats", "subset_kind", "steps_actual_mean", "steps_actual_min",
        "steps_actual_max", "ms_per_example_mean", "ms_per_example_median", "ms_per_example_std",
        "ms_per_example_min", "ms_per_example_max", "measured_accuracy", "measured_n_correct", "measured_n",
        "official_seed0_accuracy", "official_3seed_mean_accuracy", "official_3seed_std_accuracy",
        "mean_no_cache_flops", "mean_kv_cache_flops", "analytic_kv_over_no_cache_flops_ratio",
        "analytic_kv_saving_fraction", "params", "n_layers", "variant", "note", "is_sweep_point",
        "accuracy_headline", "subset_accuracy_note", "timing_scope",
    ]
    write_csv(out_dir / "direct_headline_latency.csv", direct_headline_rows, fieldnames=head_fields)
    sweep_fields = [
        "condition_id", "t", "split", "split_label", "seed", "n_examples", "repeats", "subset_kind",
        "ms_per_example_mean", "ms_per_example_median", "ms_per_example_std", "mean_no_cache_flops",
        "mean_kv_cache_flops", "official_seed0_accuracy", "official_3seed_mean_accuracy",
        "official_3seed_std_accuracy", "is_sweep_point", "timing_scope",
    ]
    write_csv(out_dir / "direct_sweep_latency.csv", direct_sweep_rows, fieldnames=sweep_fields)
    write_csv(out_dir / "direct_reference_cot.csv", direct_reference, fieldnames=cot_fields)
    matched_fields = [
        "pair_id", "direct_condition_id", "cot_condition_id", "split", "split_label", "threshold",
        "validity_metric", "cost_basis", "units", "basis_label", "status", "direct_cost_at_threshold",
        "cot_cost_at_threshold", "ratio_cot_over_direct", "ratio_primary", "ratio_by_run",
        "ratio_runs_min", "ratio_runs_max", "ratio_runs_span", "ratio_runs_range",
        "n_runs_with_ratio", "n_runs_available", "cot_cheaper_than_direct", "direct_reached",
        "cot_reached", "direct_max_accuracy", "cot_max_accuracy", "direct_interp", "cot_interp",
        "accuracy_provenance", "raw_accuracy_artifact_note", "timing_scope_contrast", "note",
    ]
    write_csv(out_dir / "matched_validity.csv", matched_rows, fieldnames=matched_fields)

    summary_obj["meta"]["warnings"] = warnings
    md = _build_markdown(
        summary_obj=summary_obj,
        verification_obj=ver,
        mismatch_analysis=mismatch_analysis,
        cot_rows=cot_enriched_primary,
        analytic_rows=analytic_rows,
        direct_headline=direct_headline_rows,
        direct_reference=direct_reference,
        matched_rows=matched_rows,
        warnings=warnings,
        verification_budget_stats=verification_budget_stats,
        run_labels=run_labels,
    )
    (out_dir / "latency_summary.md").write_text(md, encoding="utf-8")
    save_json(out_dir / "latency_summary.json", summary_obj)
    print(f"[reconcile] primary run: {primary_rec['label']} ({_display_path(bench_path)}); runs={run_labels}")
    print(f"[reconcile] wrote {out_dir / 'latency_summary.md'} and {out_dir / 'latency_summary.json'}")
    print(
        f"[reconcile] cot rows={len(cot_enriched_primary)} direct rows={len(direct_primary)} "
        f"headline rows={len(direct_headline_rows)} matched rows={len(matched_rows)} warnings={len(warnings)}"
    )
    for w in warnings[:20]:
        print(f"[reconcile] WARNING: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
