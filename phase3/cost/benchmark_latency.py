"""Single-stream CPU latency microbenchmark: CoT no-cache vs real KV-cache, and direct models.

Methodology (also written into benchmark_raw.json meta and README):
  * Device CPU, batch size 1 (single stream per example), greedy decoding.
  * ``torch.set_num_threads(1)`` by default (``--num-threads``) so tiny models
    are not slowed by intra-op thread synchronization and so concurrent CPU
    jobs on the shared machine interfere less.
  * CoT: for each seed/split/budget, select a deterministic k-stratified subset
    of ``--n-examples`` test examples.  Warm up on ``--warmup-examples``
    examples in both modes.  Repeat ``--repeats`` times, alternating AB/BA
    order (no-cache then cached on even repeats, cached then no-cache on odd)
    to reduce drift.  No-cache calls Phase 2 ``generate_cot(batch_size=1)``;
    cached calls real ``generate_cot_cached`` with preallocated per-layer KV
    caches.  Timing covers end-to-end decoding (output/cost bookkeeping
    included for both paths) and excludes repeat-consistency/output-comparison
    work, which happens outside the timed region.
  * Budgets T=32/64: Phase 2's strict preflight guard rejects full splits
    because max_prompt + T + 1 > max_seq_len=48.  They are measured with the
    dynamic context check on examples that actually complete within 48 tokens
    (voluntary marker before the context limit); overflow candidates are
    excluded and counted.  No-cache uses the phase3 per-example mirror of
    generate_cot with only the preflight guard relaxed.  All T<=16 use the
    strict Phase 2 generator unchanged.
  * Direct: single forward call per example with prebuilt prompt tensor; timed
    region is only ``model(ids, n_steps=steps)`` under no_grad (LM-head argmax
    and accuracy pass are outside timing).  Fixed-t models pass t; adaptive-k
    models pass each example's k.  Prompt lengths vary with k, so latency is an
    average over the k-stratified subset.  By default sweep-only loop-t configs
    use the **same** n-example k-stratified subset as CoT/headline configs
    (``--direct-sweep-n-examples`` defaults to ``--direct-n-examples``) and the
    same repeats (``--direct-sweep-repeats`` defaults to ``--direct-repeats``).
    The earlier shared-load run1/run2 artifacts used 50-example / 3-repeat sweep
    points; use ``--direct-sweep-n-examples 200 --direct-sweep-repeats 5`` (and
    optionally ``--direct-repeats 5``) for the quiet rerun.
  * Latency is reported as ms/example per repeat mean; summary mean is the mean
    over repeats, median is the median over repeats, std is sample SD over
    repeats.  Machine CPU load / timestamp / environment are recorded.
  * ``--output-file`` lets a rerun write to a new raw JSON (for example
    ``results/phase3/cost/benchmark_raw_quiet.json``) without overwriting the
    existing ``benchmark_raw.json`` / run1 / run2 provenance files.

Usage (from repository root):
    python -m phase3.cost.benchmark_latency --n-examples 200 --repeats 3 --device cpu --output-dir results/phase3/cost
    # Quiet rerun (writes a separate raw file; old runs untouched):
    python -u -m phase3.cost.benchmark_latency --n-examples 200 --repeats 3 --warmup-examples 5 ^
      --direct-n-examples 200 --direct-repeats 5 --direct-sweep-n-examples 200 --direct-sweep-repeats 5 ^
      --device cpu --num-threads 1 --seeds 0 --output-dir results/phase3/cost ^
      --output-file results/phase3/cost/benchmark_raw_quiet.json
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase2.core.costs import direct_inference_costs
from phase2.core.generate import evaluate_cot_outputs, generate_cot
from phase2.core.tasks import VALUE_BASE, VALUE_IDS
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
    ms_stats,
    official_cot_lookup,
    official_direct_headline_lookup,
    official_direct_seed0_lookup,
    official_direct_sweep_lookup,
    parse_int_list,
    parse_str_list,
    print_progress,
    save_json,
    stratified_subset_indices,
    utc_now_iso,
)
from phase3.cost.kv_cache import (
    KVCachedStandardTransformer,
    choose_tokens_greedy,
    compare_cot_outputs,
    generate_cot_cached,
    generate_cot_nocache_relaxed,
)

STRICT_CONTEXT_BUDGET_MAX = 16

# Requested direct timing conditions.  Phase 2 official has no separate
# "looped_r2" or "std_c_r2" checkpoints: those names are aliases for the
# looped_r8 / std_c_r8 checkpoints evaluated at t=2 (also in the official sweep).
DIRECT_HEADLINE_LABELS: list[dict[str, Any]] = [
    {"label": "looped_r8", "condition_id": "looped_r8", "mode": "fixed_t", "t": 8},
    {
        "label": "looped_r2",
        "condition_id": "looped_r8",
        "mode": "fixed_t",
        "t": 2,
        "note": "alias: no separate looped_r2 checkpoint; looped_r8 checkpoint evaluated at t=2",
    },
    {"label": "looped_r8_aux", "condition_id": "looped_r8_aux", "mode": "fixed_t", "t": 8},
    {"label": "std_c_r8", "condition_id": "std_c_r8", "mode": "fixed_t", "t": 8},
    {
        "label": "std_c_r2",
        "condition_id": "std_c_r8",
        "mode": "fixed_t",
        "t": 2,
        "note": "alias: std_c_r8 checkpoint with early exit after 2 blocks (t=2)",
    },
    {"label": "std_p", "condition_id": "std_p", "mode": "fixed_t", "t": 1},
    {"label": "hrt", "condition_id": "hrt", "mode": "fixed_t", "t": 12},
    {"label": "looped_adaptive", "condition_id": "looped_adaptive", "mode": "adaptive_k", "t": "k"},
    {"label": "looped_adaptive_aux", "condition_id": "looped_adaptive_aux", "mode": "adaptive_k", "t": "k"},
]

SWEEP_CONDITIONS: tuple[str, ...] = ("looped_r8", "looped_adaptive", "looped_adaptive_aux")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _config_key(condition_id: str, mode: str, t: Any) -> tuple[str, str, str]:
    return (str(condition_id), str(mode), str(t))


def _direct_subset_accuracy(model: torch.nn.Module, examples: list[dict[str, Any]], steps: list[int], device: torch.device) -> tuple[float, int, int]:
    preds: list[int] = []
    with torch.no_grad():
        for ex, st in zip(examples, steps):
            ids = torch.as_tensor([ex["prompt"]], dtype=torch.long, device=device)
            logits = model(ids, n_steps=int(st))
            tok = int(choose_tokens_greedy(logits[:, -1, :], VALUE_IDS)[0].item())
            preds.append(tok - VALUE_BASE)
    targets = [int(ex["answer_value"]) for ex in examples]
    n_correct = int(sum(int(p == y) for p, y in zip(preds, targets)))
    return float(n_correct / len(examples)) if examples else 0.0, n_correct, len(examples)


def _select_relaxed_completed(
    model: torch.nn.Module,
    decoder: KVCachedStandardTransformer,
    full_exs: list[dict[str, Any]],
    budget: int,
    n_target: int,
    subset_seed: int,
    device: torch.device,
) -> tuple[list[int], dict[str, Any]]:
    """Select ``n_target`` k-stratified examples that complete within max_seq_len."""
    N = len(full_exs)
    n_target = min(int(n_target), N)
    pool_size = min(N, max(n_target + max(10, n_target // 10), n_target))
    pool_idx = stratified_subset_indices(full_exs, pool_size, subset_seed)
    tried: set[int] = set()
    completed_global: list[int] = []
    overflow_seen = 0
    rounds = 0
    while True:
        untried = [i for i in pool_idx if i not in tried]
        if untried:
            rounds += 1
            tried.update(untried)
            pool_exs = [full_exs[i] for i in untried]
            out = generate_cot_cached(
                model,
                pool_exs,
                budget,
                device=device,
                strict_context_guard=False,
                allow_overflow_skip=True,
                decoder=decoder,
            )
            comp = np.asarray(out["completed"], dtype=bool)
            overflow_seen += int((~comp).sum())
            completed_global.extend([int(untried[j]) for j in np.where(comp)[0]])
            completed_global = sorted(set(completed_global))
        if len(completed_global) >= n_target:
            break
        remaining = [i for i in range(N) if i not in tried]
        if not remaining:
            break
        # Expand from remaining examples, stratified by k.
        rem_exs = [full_exs[i] for i in remaining]
        rel = stratified_subset_indices(rem_exs, min(len(remaining), max(16, n_target - len(completed_global))), subset_seed + 31 * rounds + 7)
        pool_idx = [remaining[j] for j in rel]
        if not pool_idx:
            break
    comp_exs = [full_exs[i] for i in completed_global]
    sel_pos = stratified_subset_indices(comp_exs, n_target, subset_seed + 1)
    selected = sorted(completed_global[j] for j in sel_pos)
    info = {
        "n_target": int(n_target),
        "n_selected": int(len(selected)),
        "pool_candidates_tried": int(len(tried)),
        "overflow_candidates_excluded": int(overflow_seen),
        "selection_rounds": int(rounds),
        "note": (
            "T>16: selected k-stratified subset of examples that complete within max_seq_len=48; "
            "overflow candidates (would need context >48) are excluded and counted; latency/validity are conditional on completion."
        ),
    }
    return selected, info


def _flatten_cot_metrics(res: dict[str, Any]) -> dict[str, Any]:
    overall = res["row"]["overall"]
    return {
        "final_accuracy": overall.get("final_accuracy"),
        "mean_trace_len": overall.get("mean_trace_len"),
        "marker_emitted_rate": overall.get("marker_emitted_rate"),
        "forced_marker_rate": overall.get("forced_marker_rate"),
        "trace_prefix_exact_rate": overall.get("trace_prefix_exact_rate"),
        "trace_prefix_exact_nonempty_rate": overall.get("trace_prefix_exact_nonempty_rate"),
        "trace_full_exact_rate": overall.get("trace_full_exact_rate"),
        "trace_step_accuracy_micro": overall.get("trace_step_accuracy_micro"),
        "trace_step_fraction_mean_nonempty": overall.get("trace_step_fraction_mean_nonempty"),
        "mean_steps_correct": overall.get("mean_steps_correct"),
        "mean_steps_emitted": overall.get("mean_steps_emitted"),
        "n": overall.get("n"),
    }


def _cot_timing_row(
    *,
    seed: int,
    split: str,
    budget: int,
    full_exs: list[dict[str, Any]],
    selected_indices: list[int],
    selection_info: dict[str, Any],
    model: torch.nn.Module,
    decoder: KVCachedStandardTransformer,
    repeats: int,
    warmup_examples: int,
    device: torch.device,
    cot_lookup: dict[tuple[str, str, int], dict[str, Any]],
    subset_seed: int,
) -> dict[str, Any]:
    relaxed = budget > STRICT_CONTEXT_BUDGET_MAX
    exs = [full_exs[i] for i in selected_indices]
    n = len(exs)
    if n == 0:
        raise RuntimeError(f"no examples selected for split={split} budget={budget}")

    def run_nocache(sub_exs: list[dict[str, Any]]) -> dict[str, Any]:
        if relaxed:
            return generate_cot_nocache_relaxed(
                model, sub_exs, budget, device=device, allow_overflow_skip=False, record_logits=False
            )
        return generate_cot(model, sub_exs, budget, batch_size=1, device=device)

    def run_cached(sub_exs: list[dict[str, Any]]) -> dict[str, Any]:
        return generate_cot_cached(
            model,
            sub_exs,
            budget,
            device=device,
            strict_context_guard=not relaxed,
            allow_overflow_skip=False,
            decoder=decoder,
        )

    # Warmup (same modes, tiny number of examples, untimed).
    if warmup_examples > 0:
        w_exs = exs[: min(int(warmup_examples), n)]
        _ = run_nocache(w_exs)
        _ = run_cached(w_exs)

    nc_repeat_ms: list[float] = []
    c_repeat_ms: list[float] = []
    orders: list[str] = []
    nc_first: dict[str, Any] | None = None
    c_first: dict[str, Any] | None = None
    nc_consistent = True
    c_consistent = True
    for r in range(int(repeats)):
        order = ["nocache", "cached"] if r % 2 == 0 else ["cached", "nocache"]
        orders.append("->".join(order))
        for mode_i in order:
            t0 = time.perf_counter()
            out = run_nocache(exs) if mode_i == "nocache" else run_cached(exs)
            _sync(device)
            elapsed = time.perf_counter() - t0
            ms = 1000.0 * elapsed / n
            if mode_i == "nocache":
                nc_repeat_ms.append(ms)
                if nc_first is None:
                    nc_first = out
                else:
                    cmp_i = compare_cot_outputs(nc_first, out)
                    if cmp_i["all_match"] != n or not np.array_equal(
                        np.asarray(nc_first["no_cache_flops"]), np.asarray(out["no_cache_flops"])
                    ):
                        nc_consistent = False
            else:
                c_repeat_ms.append(ms)
                if c_first is None:
                    c_first = out
                else:
                    cmp_i = compare_cot_outputs(c_first, out)
                    if cmp_i["all_match"] != n or not np.array_equal(
                        np.asarray(c_first["no_cache_flops"]), np.asarray(out["no_cache_flops"])
                    ):
                        c_consistent = False
    assert nc_first is not None and c_first is not None
    match = compare_cot_outputs(nc_first, c_first)
    cost_arrays_match = bool(
        np.array_equal(np.asarray(nc_first["no_cache_flops"]), np.asarray(c_first["no_cache_flops"]))
        and np.array_equal(np.asarray(nc_first["kv_cache_flops"]), np.asarray(c_first["kv_cache_flops"]))
    )
    metrics = _flatten_cot_metrics(evaluate_cot_outputs(exs, c_first if "cached" in c_first else c_first))
    # Use cached output for metrics only if present; both identical when match.
    stats_nc = ms_stats(nc_repeat_ms)
    stats_c = ms_stats(c_repeat_ms)
    paired = [float(a / b) for a, b in zip(nc_repeat_ms, c_repeat_ms)]
    paired_stats = ms_stats(paired)
    mean_nc = float(stats_nc["mean"])
    mean_c = float(stats_c["mean"])
    median_nc = float(stats_nc["median"])
    median_c = float(stats_c["median"])
    mean_nocache_flops = float(np.mean(c_first["no_cache_flops"]))
    mean_kv_flops = float(np.mean(c_first["kv_cache_flops"]))
    mean_trace_len = float(np.mean(c_first["trace_len"]))
    marker_emitted = np.asarray(c_first["marker_emitted"], dtype=bool)
    forced_marker = np.asarray(c_first["forced_marker"], dtype=bool)
    head_calls_per_ex = np.where(marker_emitted, c_first["trace_len"] + 2, c_first["trace_len"] + 1).astype(np.float64)
    step_calls_per_ex = np.asarray(c_first["incremental_steps"], dtype=np.float64)
    official = cot_lookup.get((split, "cot_l2", int(budget)))
    row: dict[str, Any] = {
        "seed": int(seed),
        "split": split,
        "budget": int(budget),
        "n_requested_target": int(selection_info.get("n_target", n)),
        "n_examples": int(n),
        "n_completed": int(n),
        "n_overflow_excluded_from_selection": int(selection_info.get("overflow_candidates_excluded", 0)),
        "selection": selection_info,
        "selected_indices": [int(i) for i in selected_indices],
        "relaxed_context": bool(relaxed),
        "strict_context_guard": bool(not relaxed),
        "reference_kind": "phase3_nocache_relaxed_mirror_dynamic_context" if relaxed else "phase2_generate_cot",
        "repeats": int(repeats),
        "warmup_examples": int(warmup_examples),
        "repeat_orders": orders,
        "ms_per_example_no_cache_repeats": [float(x) for x in nc_repeat_ms],
        "ms_per_example_cached_repeats": [float(x) for x in c_repeat_ms],
        "ms_per_example_no_cache_mean": mean_nc,
        "ms_per_example_no_cache_median": median_nc,
        "ms_per_example_no_cache_std": float(stats_nc["std"]),
        "ms_per_example_no_cache_min": float(stats_nc["min"]),
        "ms_per_example_no_cache_max": float(stats_nc["max"]),
        "ms_per_example_cached_mean": mean_c,
        "ms_per_example_cached_median": median_c,
        "ms_per_example_cached_std": float(stats_c["std"]),
        "ms_per_example_cached_min": float(stats_c["min"]),
        "ms_per_example_cached_max": float(stats_c["max"]),
        "speedup_mean": float(mean_nc / mean_c) if mean_c > 0 else None,
        "speedup_median": float(median_nc / median_c) if median_c > 0 else None,
        "paired_speedup_per_repeat": paired,
        "paired_speedup_mean": float(paired_stats["mean"]),
        "paired_speedup_median": float(paired_stats["median"]),
        "paired_speedup_std": float(paired_stats["std"]),
        "ratio_cached_over_no_cache_mean": float(mean_c / mean_nc) if mean_nc > 0 else None,
        "ratio_cached_over_no_cache_median": float(median_c / median_nc) if median_nc > 0 else None,
        "measured_prediction_match": {
            "n": int(match["n"]),
            "answers_match": int(match["answers_match"]),
            "trace_tokens_match": int(match["trace_tokens_match"]),
            "trace_len_match": int(match["trace_len_match"]),
            "markers_match": int(match["markers_match"]),
            "all_match": int(match["all_match"]),
            "first_mismatch_index": match["first_mismatch_index"],
            "match_rate": float(match["match_rate"]),
        },
        "cost_arrays_match": bool(cost_arrays_match),
        "no_cache_repeat_consistent": bool(nc_consistent),
        "cached_repeat_consistent": bool(c_consistent),
        "mean_no_cache_flops": mean_nocache_flops,
        "mean_kv_cache_flops": mean_kv_flops,
        "analytic_speedup_flops": float(mean_nocache_flops / mean_kv_flops) if mean_kv_flops > 0 else None,
        "analytic_kv_over_no_cache_flops_ratio": float(mean_kv_flops / mean_nocache_flops) if mean_nocache_flops > 0 else None,
        "mean_incremental_steps": float(np.mean(step_calls_per_ex)),
        "mean_prefill_calls": 1.0,
        "mean_head_calls": float(np.mean(head_calls_per_ex)),
        "mean_trace_len": mean_trace_len,
        "marker_emitted_rate": float(marker_emitted.mean()),
        "forced_marker_rate": float(forced_marker.mean()),
        "cache_bytes_per_stream": int(decoder.cache.nbytes),
        "subset_metrics": metrics,
        "official_seed0_final_accuracy": None,
        "official_3seed_mean_final_accuracy": None,
        "official_3seed_std_final_accuracy": None,
    }
    # Convenience duplicate top-level metrics.
    row.update(metrics)
    if official is not None:
        row["official_3seed_mean_final_accuracy"] = official.get("final_accuracy_mean")
        row["official_3seed_std_final_accuracy"] = official.get("final_accuracy_std")
    # Seed-0 official accuracy lookup from per-budget rows not stored in aggregates;
    # cot_rows has per-seed values; caller patches this below if needed.
    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark single-stream CPU latency (CoT no-cache vs KV cache, direct models).")
    parser.add_argument("--n-examples", type=int, default=200, help="CoT examples per split/budget (k-stratified; >=1)")
    parser.add_argument("--repeats", type=int, default=3, help="Timing repeats for CoT (alternating order)")
    parser.add_argument("--device", default="cpu", help="Torch device (default cpu)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output dir (default for benchmark_raw.json)")
    parser.add_argument(
        "--output-file",
        default=None,
        help=(
            "Raw benchmark JSON output path. Default: <output-dir>/benchmark_raw.json. "
            "Use e.g. results/phase3/cost/benchmark_raw_quiet.json for the quiet rerun so existing "
            "benchmark_raw.json/run1/run2 raw artifacts stay untouched."
        ),
    )
    parser.add_argument("--official-dir", default=str(DEFAULT_OFFICIAL_DIR), help="Phase 2 official results dir")
    parser.add_argument("--seeds", default="0", help="Comma-separated seed indices for cot_l2 timing (default 0)")
    parser.add_argument("--splits", default=",".join(SPLITS), help="Comma-separated splits")
    parser.add_argument("--cot-budgets", default="0,1,2,4,8,12,16,32,64", help="Comma-separated CoT budgets")
    parser.add_argument("--num-threads", type=int, default=1, help="torch intra-op threads (default 1)")
    parser.add_argument("--subset-seed", type=int, default=0, help="Seed for deterministic k-stratified subset selection")
    parser.add_argument("--warmup-examples", type=int, default=5, help="Warmup examples per CoT job and mode")
    parser.add_argument("--direct-n-examples", type=int, default=None, help="Examples per split/condition for direct headline timing (default: --n-examples)")
    parser.add_argument("--direct-repeats", type=int, default=None, help="Repeats for direct headline timing (default: --repeats)")
    parser.add_argument(
        "--direct-sweep-n-examples",
        type=int,
        default=None,
        help=(
            "Examples per split/config for sweep-only direct loop-t latency points used in matched-validity curves. "
            "Default: same as --direct-n-examples (i.e. same 200-example k-stratified subset as CoT/headline). "
            "Earlier shared-load run1/run2 used 50; pass 200 for the quiet rerun."
        ),
    )
    parser.add_argument(
        "--direct-sweep-repeats",
        type=int,
        default=None,
        help=(
            "Repeats for sweep-only direct loop-t configs. Default: same as --direct-repeats. "
            "Recommended for quiet rerun: 5 (headline uses --direct-repeats; pass --direct-repeats 5 for all-5)."
        ),
    )
    parser.add_argument("--direct-warmup-calls", type=int, default=2, help="Warmup forward calls per direct job")
    parser.add_argument("--skip-cot", action="store_true")
    parser.add_argument("--skip-direct", action="store_true")
    return parser


def resolve_direct_timing_settings(args: argparse.Namespace) -> dict[str, int]:
    """Resolve direct headline/sweep n-examples and repeats (pure, testable)."""
    direct_n = int(args.direct_n_examples if args.direct_n_examples is not None else args.n_examples)
    direct_repeats = int(args.direct_repeats if args.direct_repeats is not None else args.repeats)
    direct_sweep_n = int(args.direct_sweep_n_examples if args.direct_sweep_n_examples is not None else direct_n)
    direct_sweep_repeats = int(
        args.direct_sweep_repeats if args.direct_sweep_repeats is not None else direct_repeats
    )
    if direct_n < 1 or direct_repeats < 1 or direct_sweep_n < 1 or direct_sweep_repeats < 1:
        raise ValueError("direct n-examples/repeats and sweep n-examples/repeats must all be >= 1")
    return {
        "direct_n": direct_n,
        "direct_repeats": direct_repeats,
        "direct_sweep_n": direct_sweep_n,
        "direct_sweep_repeats": direct_sweep_repeats,
    }


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if int(args.n_examples) < 1:
        raise SystemExit("--n-examples must be >= 1")
    if int(args.repeats) < 1:
        raise SystemExit("--repeats must be >= 1")
    try:
        resolved = resolve_direct_timing_settings(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    direct_n = resolved["direct_n"]
    direct_repeats = resolved["direct_repeats"]
    direct_sweep_n = resolved["direct_sweep_n"]
    direct_sweep_repeats = resolved["direct_sweep_repeats"]

    t_start = time.perf_counter()
    official_dir = Path(args.official_dir)
    out_dir = ensure_dir(Path(args.output_dir))
    out_json = Path(args.output_file) if args.output_file else out_dir / "benchmark_raw.json"
    ensure_dir(out_json.parent)
    threads = configure_torch_threads(args.num_threads)
    device = torch.device(args.device)
    seeds = parse_int_list(args.seeds)
    if not seeds:
        raise SystemExit("--seeds must contain at least one seed")
    splits = parse_str_list(args.splits)
    budgets = parse_int_list(args.cot_budgets)
    env = collect_env(str(device), args.num_threads)
    env.update(threads)
    cpu_load: list[dict[str, Any]] = [cpu_load_snapshot("benchmark start")]
    print_progress(
        f"benchmark start seeds={seeds} splits={splits} cot_budgets={budgets} n_examples={args.n_examples} repeats={args.repeats} "
        f"direct_n={direct_n} direct_repeats={direct_repeats} direct_sweep_n={direct_sweep_n} "
        f"direct_sweep_repeats={direct_sweep_repeats} output={out_json} device={device} threads={threads}"
    )

    summary = load_official_summary(official_dir)
    cot_lookup = official_cot_lookup(summary)
    cot_seed0_lookup: dict[tuple[str, str, int], float] = {}
    for r in summary.get("cot_rows", []):
        if str(r.get("condition_id")) == "cot_l2" and int(r.get("seed_index", 0)) == 0:
            cot_seed0_lookup[(str(r["split"]), "cot_l2", int(r["budget"]))] = float(r["final_accuracy"])
    direct_seed0 = official_direct_seed0_lookup(summary)
    direct_sweep = official_direct_sweep_lookup(summary)
    direct_headline_agg = official_direct_headline_lookup(summary)

    data_splits = load_eval_splits(official_dir, splits)

    # Precompute direct job specifications from requested headline labels + official sweep grid.
    fixed_keys: set[tuple[str, int]] = set()
    adaptive_keys: set[str] = set()
    for lab in DIRECT_HEADLINE_LABELS:
        if lab["mode"] == "fixed_t":
            fixed_keys.add((str(lab["condition_id"]), int(lab["t"])))
        else:
            adaptive_keys.add(str(lab["condition_id"]))
    sweep_t_grid: dict[str, dict[str, list[int]]] = {split: {} for split in splits}
    for split in splits:
        for cid in SWEEP_CONDITIONS:
            ts = sorted(
                {
                    int(row["t"])
                    for row in summary.get("aggregates", {}).get("direct_loop_sweep", [])
                    if str(row["split"]) == split and str(row["condition_id"]) == cid and isinstance(row.get("t"), (int, np.integer))
                }
            )
            sweep_t_grid[split][cid] = ts
            for t in ts:
                fixed_keys.add((cid, int(t)))
    head_labels_by_key: dict[tuple[str, str, str], list[str]] = {}
    for lab in DIRECT_HEADLINE_LABELS:
        key = _config_key(lab["condition_id"], lab["mode"], lab["t"])
        head_labels_by_key.setdefault(key, []).append(str(lab["label"]))

    meta: dict[str, Any] = {
        "schema": "phase3-cost-benchmark-v1",
        "script": "phase3/cost/benchmark_latency.py",
        "started_at": env["timestamp"],
        "finished_at": None,
        "complete": False,
        "official_dir": str(official_dir),
        "output_dir": str(out_dir),
        "output_file": str(out_json),
        "args": vars(args),
        "env": env,
        "cpu_load": cpu_load,
        "methodology": {
            "batch_size": 1,
            "streams": "single stream per example",
            "device": str(device),
            "torch_num_threads": threads["torch_num_threads"],
            "greedy": True,
            "temperature": 0.0,
            "cot_no_cache": "phase2.core.generate.generate_cot(batch_size=1) for T<=16; phase3 per-example relaxed no-cache mirror for T=32/64 (dynamic context check)",
            "cot_cached": "phase3.cost.kv_cache.generate_cot_cached with preallocated per-layer K/V caches (real incremental KV-cached decoding)",
            "cot_timing_scope": "end-to-end per-subset decoding call divided by n_examples; output/cost bookkeeping included in both paths; repeat consistency/output comparison outside timed loop; warmup untimed; repeats alternate AB/BA order",
            "cot_subsets": "deterministic k-stratified subset per split/budget (same subset across strict budgets for a given n_examples/subset_seed); T=32/64 select k-stratified examples that complete within max_seq_len=48, overflow candidates excluded/counted",
            "cot_latency_primary": "mean over repeat per-example means; median and sample SD over repeats also recorded; speedup = no-cache mean / cached mean",
            "direct_timing_scope": "forward-only single forward call model(ids, n_steps=steps) under no_grad with batch=1 and prebuilt prompt tensor; excludes LM-head argmax, accuracy pass, tensor construction, and bookkeeping (contrast CoT timing, which is the full decode loop); warmup untimed; job order shuffled per repeat",
            "direct_steps": "fixed-t: n_steps=t for every example; adaptive-k: n_steps=k_i per example (oracle prompt horizon k, NOT learned halting/adaptive judging); hrt at headline t=12; std_p t=1; std_c_r2 is std_c_r8 checkpoint (8 blocks / 274,304 params) early-exit at t=2; looped_r2 is looped_r8 checkpoint (40,000 params) evaluated at t=2",
            "direct_subsets": f"k-stratified deterministic subsets (subset_seed={int(args.subset_seed)}); headline configs use direct_n_examples={direct_n}; sweep-only loop-t points used for matched-validity curves use direct_sweep_n_examples={direct_sweep_n} (same subset as headline/CoT when equal to direct_n_examples); headline repeats={direct_repeats}, sweep-only repeats={direct_sweep_repeats}; subset indices stored in meta",
            "direct_latency_primary": "mean over repeat per-example means; median and sample SD over repeats also recorded (per-config repeats: headline vs sweep-only)",
            "direct_accuracy": "official seed-0 and 3-seed mean/std full-split accuracies are recorded and used for validation/matching; measured subset accuracy (headline configs only) is a sanity check on the timed subset, never an accuracy headline",
            "accuracy_provenance": "official 3-seed full-split (2,000 examples/split/seed) accuracy curves are paired with seed-0 subset latency (n_examples k-stratified subset); mixed provenance by design; subset accuracy is sanity-only",
            "analytic_flops": "phase2.core.costs conventions (matmuls only, 1 MAC = 2 FLOPs, LM head at all positions for no-cache and last position only for optimistic KV, etc.)",
            "timing_scope_contrast": "CoT cached/no-cache ms = full end-to-end decode loop + token selection + output/cost bookkeeping; direct ms = forward-only on prebuilt tensors (excludes argmax/accuracy pass); matched-validity measured CoT/direct ratios are therefore end-to-end CoT decode vs forward-only direct forward (not apples-to-apples)",
            "timing_warning": "single-stream CPU microbenchmark on a shared machine; not production throughput, GPU latency, batching, or energy",
        },
        "n_examples": int(args.n_examples),
        "repeats": int(args.repeats),
        "direct_n_examples": int(direct_n),
        "direct_sweep_n_examples": int(direct_sweep_n),
        "direct_repeats": int(direct_repeats),
        "direct_sweep_repeats": int(direct_sweep_repeats),
        "direct_sweep_same_subset_as_headline": bool(direct_sweep_n == direct_n),
        "direct_sweep_same_repeats_as_headline": bool(direct_sweep_repeats == direct_repeats),
        "seeds": seeds,
        "splits": splits,
        "cot_budgets": budgets,
        "strict_context_budget_max": STRICT_CONTEXT_BUDGET_MAX,
        "relaxed_context_budgets": [int(b) for b in budgets if int(b) > STRICT_CONTEXT_BUDGET_MAX],
        "subset_seed": int(args.subset_seed),
        "warmup_examples": int(args.warmup_examples),
        "direct_warmup_calls": int(args.direct_warmup_calls),
        "direct_headline_labels": DIRECT_HEADLINE_LABELS,
        "direct_sweep_conditions": list(SWEEP_CONDITIONS),
        "direct_sweep_t_grid": sweep_t_grid,
        "direct_subset_indices": {},
        "direct_sweep_subset_indices": {},
        "cot_partial_seconds": None,
        "direct_partial_seconds": None,
    }
    cot_rows: list[dict[str, Any]] = []
    direct_rows: list[dict[str, Any]] = []

    def _save(complete: bool = False) -> None:
        meta["complete"] = bool(complete)
        meta["elapsed_seconds"] = float(time.perf_counter() - t_start)
        if complete:
            meta["finished_at"] = utc_now_iso()
        save_json(out_json, {"meta": meta, "cot": cot_rows, "direct": direct_rows})

    # Direct subset indices: headline configs use the --direct-n-examples subset;
    # sweep-only loop-t points use --direct-sweep-n-examples (defaults to the same
    # n as headline, so identical deterministic k-stratified subset index list).
    for split in splits:
        meta["direct_subset_indices"][split] = stratified_subset_indices(data_splits[split], direct_n, args.subset_seed)
        meta["direct_sweep_subset_indices"][split] = (
            meta["direct_subset_indices"][split]
            if direct_sweep_n == direct_n
            else stratified_subset_indices(data_splits[split], direct_sweep_n, args.subset_seed)
        )

    # ------------------------------------------------------------------ CoT
    if not args.skip_cot:
        for seed in seeds:
            ckpt = official_dir / "checkpoints" / f"cot_l2__s{seed}.pt"
            model, _payload = load_checkpoint(ckpt, device=device)
            model.eval()
            decoder = KVCachedStandardTransformer(model, device=device)
            print_progress(f"CoT seed {seed}: loaded {ckpt.name}")
            for split in splits:
                full_exs = data_splits[split]
                for budget in budgets:
                    relaxed = int(budget) > STRICT_CONTEXT_BUDGET_MAX
                    if relaxed:
                        selected, sel_info = _select_relaxed_completed(
                            model, decoder, full_exs, int(budget), int(args.n_examples), int(args.subset_seed), device
                        )
                    else:
                        selected = stratified_subset_indices(full_exs, int(args.n_examples), int(args.subset_seed))
                        sel_info = {
                            "n_target": int(min(int(args.n_examples), len(full_exs))),
                            "n_selected": int(len(selected)),
                            "pool_candidates_tried": int(len(selected)),
                            "overflow_candidates_excluded": 0,
                            "selection_rounds": 0,
                            "note": "strict protocol: preflight guard passes; deterministic k-stratified subset",
                        }
                    t_row = time.perf_counter()
                    row = _cot_timing_row(
                        seed=int(seed),
                        split=split,
                        budget=int(budget),
                        full_exs=full_exs,
                        selected_indices=selected,
                        selection_info=sel_info,
                        model=model,
                        decoder=decoder,
                        repeats=int(args.repeats),
                        warmup_examples=int(args.warmup_examples),
                        device=device,
                        cot_lookup=cot_lookup,
                        subset_seed=int(args.subset_seed),
                    )
                    row["official_seed0_final_accuracy"] = cot_seed0_lookup.get((split, "cot_l2", int(budget)))
                    row["row_seconds"] = float(time.perf_counter() - t_row)
                    cot_rows.append(row)
                    print_progress(
                        f"CoT seed={seed} {split} T={budget}: n={row['n_examples']} "
                        f"nocache={row['ms_per_example_no_cache_mean']:.3f}ms cached={row['ms_per_example_cached_mean']:.3f}ms "
                        f"speedup={row['speedup_mean']:.3f}x analytic_speedup={row['analytic_speedup_flops']:.3f}x "
                        f"acc={row['final_accuracy']:.4f} trace_len={row['mean_trace_len']:.2f} "
                        f"match={row['measured_prediction_match']['all_match']}/{row['n_examples']} "
                        f"overflow_excl={row['n_overflow_excluded_from_selection']}"
                    )
                    _save(complete=False)
            cpu_load.append(cpu_load_snapshot(f"after CoT seed={seed}"))
            meta["cot_partial_seconds"] = float(time.perf_counter() - t_start)
            _save(complete=False)

    # --------------------------------------------------------------- Direct
    if not args.skip_direct:
        for seed in seeds:
            # Build all jobs for this seed across splits, loading each condition model once.
            models: dict[str, torch.nn.Module] = {}
            split_examples_head: dict[str, list[dict[str, Any]]] = {}
            split_inputs_head: dict[str, list[torch.Tensor]] = {}
            split_examples_sweep: dict[str, list[dict[str, Any]]] = {}
            split_inputs_sweep: dict[str, list[torch.Tensor]] = {}
            for split in splits:
                idxs = meta["direct_subset_indices"][split]
                exs = [data_splits[split][i] for i in idxs]
                split_examples_head[split] = exs
                split_inputs_head[split] = [
                    torch.as_tensor([ex["prompt"]], dtype=torch.long, device=device) for ex in exs
                ]
                sidx = meta["direct_sweep_subset_indices"][split]
                sexs = [data_splits[split][i] for i in sidx]
                split_examples_sweep[split] = sexs
                split_inputs_sweep[split] = (
                    split_inputs_head[split]
                    if direct_sweep_n == direct_n
                    else [torch.as_tensor([ex["prompt"]], dtype=torch.long, device=device) for ex in sexs]
                )
            jobs: list[dict[str, Any]] = []
            for split in splits:
                configs: list[tuple[str, str, Any]] = []
                for cid, t in sorted(fixed_keys, key=lambda x: (x[0], x[1])):
                    configs.append((cid, "fixed_t", int(t)))
                for cid in sorted(adaptive_keys):
                    configs.append((cid, "adaptive_k", "k"))
                for cid, mode, t in configs:
                    if cid not in models:
                        ckpt = official_dir / "checkpoints" / f"{cid}__s{seed}.pt"
                        m, _pl = load_checkpoint(ckpt, device=device)
                        m.eval()
                        models[cid] = m
                    model = models[cid]
                    key = _config_key(cid, mode, t)
                    is_headline_cfg = bool(head_labels_by_key.get(key))
                    if is_headline_cfg:
                        exs = split_examples_head[split]
                        inputs = split_inputs_head[split]
                        subset_kind = "headline"
                    else:
                        exs = split_examples_sweep[split]
                        inputs = split_inputs_sweep[split]
                        subset_kind = "sweep_only"
                    if mode == "fixed_t":
                        steps = [int(t)] * len(exs)
                    else:
                        steps = [int(ex["k"]) for ex in exs]
                    jobs.append(
                        {
                            "seed": int(seed),
                            "split": split,
                            "condition_id": cid,
                            "mode": mode,
                            "t": int(t) if mode == "fixed_t" else "k",
                            "steps": steps,
                            "inputs": inputs,
                            "examples": exs,
                            "model": model,
                            "subset_kind": subset_kind,
                            "repeats": int(direct_repeats if is_headline_cfg else direct_sweep_repeats),
                            "headline_labels": list(head_labels_by_key.get(key, [])),
                            "is_sweep_point": bool(
                                mode == "fixed_t"
                                and cid in SWEEP_CONDITIONS
                                and int(t) in sweep_t_grid.get(split, {}).get(cid, [])
                            ),
                            "repeat_ms": [],
                        }
                    )
            print_progress(
                f"Direct seed {seed}: {len(jobs)} jobs ({len(models)} models: {sorted(models.keys())}), "
                f"headline n={direct_n} repeats={direct_repeats}; sweep-only n={direct_sweep_n} repeats={direct_sweep_repeats}"
            )
            # Warmup all jobs (untimed).
            with torch.no_grad():
                for job in jobs:
                    w = min(int(args.direct_warmup_calls), len(job["inputs"]))
                    m = job["model"]
                    for j in range(w):
                        m(job["inputs"][j], n_steps=int(job["steps"][j]))
            # Interleaved repeat rounds with shuffled job order per round.  Each
            # job participates in rounds 0..job["repeats"]-1, so headline and
            # sweep-only configs can use different repeat counts cleanly.
            max_direct_repeats = max(int(j["repeats"]) for j in jobs) if jobs else 0
            for r in range(max_direct_repeats):
                t_round = time.perf_counter()
                active_jobs = [j for j in jobs if r < int(j["repeats"])]
                order = list(range(len(active_jobs)))
                random.Random(20261226 + int(seed) * 1009 + r * 97).shuffle(order)
                for ji in order:
                    job = active_jobs[ji]
                    m = job["model"]
                    inputs = job["inputs"]
                    steps = job["steps"]
                    n = len(inputs)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        for inp, st in zip(inputs, steps):
                            m(inp, n_steps=st)
                    _sync(device)
                    elapsed = time.perf_counter() - t0
                    job["repeat_ms"].append(1000.0 * elapsed / n)
                print_progress(
                    f"Direct seed {seed} repeat {r + 1}/{max_direct_repeats} ({len(active_jobs)} jobs) done in "
                    f"{time.perf_counter() - t_round:.1f}s (elapsed {time.perf_counter() - t_start:.1f}s)"
                )
            # Accuracy pass (untimed).  Measured subset accuracy is recorded for
            # headline configs; sweep-only points use the official accuracy
            # curves in reconciliation (avoids extra forwards on shared CPU).
            for job in jobs:
                model = job["model"]
                exs = job["examples"]
                steps = job["steps"]
                if job["headline_labels"]:
                    accuracy, n_correct, n_total = _direct_subset_accuracy(model, exs, steps, device)
                else:
                    accuracy, n_correct, n_total = None, None, int(len(exs))
                stats = ms_stats(job["repeat_ms"])
                spec = model.spec
                cid = job["condition_id"]
                split = job["split"]
                mode = job["mode"]
                t = job["t"]
                no_cache_vals: list[float] = []
                kv_vals: list[float] = []
                for ex, st in zip(exs, steps):
                    c = direct_inference_costs(len(ex["prompt"]), int(st), spec)
                    no_cache_vals.append(float(c["no_cache_flops"]))
                    kv_vals.append(float(c["kv_cache_flops"]))
                mean_nc = float(np.mean(no_cache_vals))
                mean_kv = float(np.mean(kv_vals))
                if mode == "fixed_t":
                    key_t = str(int(t))
                    seed0_acc = direct_seed0.get((split, cid, key_t))
                    agg = direct_sweep.get((split, cid, key_t))
                    agg_mean = agg.get("accuracy_mean") if agg else None
                    agg_std = agg.get("accuracy_std") if agg else None
                else:
                    seed0_acc = direct_seed0.get((split, cid, "k"))
                    agg = direct_headline_agg.get((split, cid))
                    if agg is not None and str(agg.get("t")) != "k":
                        agg = None
                    agg_mean = agg.get("accuracy_mean") if agg else None
                    agg_std = agg.get("accuracy_std") if agg else None
                notes = [lab.get("note") for lab in DIRECT_HEADLINE_LABELS if lab["label"] in job["headline_labels"] and lab.get("note")]
                row = {
                    "seed": int(seed),
                    "split": split,
                    "condition_id": cid,
                    "mode": mode,
                    "t": int(t) if mode == "fixed_t" else "k",
                    "headline_labels": list(job["headline_labels"]),
                    "headline_notes": notes,
                    "subset_kind": job["subset_kind"],
                    "is_sweep_point": bool(job["is_sweep_point"]),
                    "n_examples": int(len(exs)),
                    "repeats": int(job["repeats"]),
                    "repeat_ms_per_example": [float(x) for x in job["repeat_ms"]],
                    "ms_per_example_mean": stats["mean"],
                    "ms_per_example_median": stats["median"],
                    "ms_per_example_std": stats["std"],
                    "ms_per_example_min": stats["min"],
                    "ms_per_example_max": stats["max"],
                    "measured_accuracy": float(accuracy) if accuracy is not None else None,
                    "measured_n_correct": int(n_correct) if n_correct is not None else None,
                    "measured_n": int(n_total),
                    "official_seed0_accuracy": float(seed0_acc) if seed0_acc is not None else None,
                    "official_3seed_mean_accuracy": float(agg_mean) if agg_mean is not None else None,
                    "official_3seed_std_accuracy": float(agg_std) if agg_std is not None else None,
                    "steps_actual_min": int(min(steps)),
                    "steps_actual_max": int(max(steps)),
                    "steps_actual_mean": float(np.mean(steps)),
                    "mean_no_cache_flops": mean_nc,
                    "mean_kv_cache_flops": mean_kv,
                    "analytic_kv_over_no_cache_flops_ratio": float(mean_kv / mean_nc) if mean_nc > 0 else None,
                    "analytic_kv_saving_fraction": float(1.0 - mean_kv / mean_nc) if mean_nc > 0 else None,
                    "params": int(sum(p.numel() for p in model.parameters())),
                    "n_layers": int(spec.n_layers),
                    "variant": str(spec.variant),
                    "d_model": int(spec.d_model),
                    "n_heads": int(spec.n_heads),
                    "d_ff": int(spec.d_ff),
                    "model_spec": spec.to_dict(),
                }
                direct_rows.append(row)
            cpu_load.append(cpu_load_snapshot(f"after Direct seed={seed}"))
            meta["direct_partial_seconds"] = float(time.perf_counter() - t_start)
            _save(complete=False)

    cpu_load.append(cpu_load_snapshot("benchmark end"))
    meta["finished_at"] = utc_now_iso()
    meta["total_seconds"] = float(time.perf_counter() - t_start)
    meta["complete"] = True
    _save(complete=True)
    print_progress(
        f"benchmark DONE in {meta['total_seconds']:.1f}s: cot_rows={len(cot_rows)} direct_rows={len(direct_rows)} -> {out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
