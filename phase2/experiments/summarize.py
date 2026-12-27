"""Aggregate Phase 2 per-run results into summary.json, summary.md and CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

from ..core.config import load_config, public_config, resolve_output_dir
from ..core.costs import COST_CONVENTIONS
from ..core.utils import ensure_dir, fmt_seconds, load_json, now_iso, save_json


def _mean_std(values: list[float | None]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {"mean": None, "std": None, "n": 0}
    mean = sum(vals) / n
    if n > 1:
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {"mean": float(mean), "std": float(std), "n": int(n)}


def _summary_stats(values: list[float | None]) -> dict[str, Any]:
    """Mean, sample SD (ddof=1), min, max and n over non-missing values."""
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    st = _mean_std(vals)
    return {
        "mean": st["mean"],
        "std": st["std"],
        "min": float(min(vals)) if vals else None,
        "max": float(max(vals)) if vals else None,
        "n": st["n"],
    }


def _load_results(out_dir: Path, order: list[str] | None = None) -> list[dict[str, Any]]:
    cond_dir = out_dir / "conditions"
    if not cond_dir.exists():
        return []
    results: list[dict[str, Any]] = []
    for p in sorted(cond_dir.glob("*.json")):
        results.append(load_json(p))
    if order:
        pos = {rid: i for i, rid in enumerate(order)}
        results.sort(key=lambda r: (pos.get(r["run_id"], 10**9), r["run_id"]))
    else:
        results.sort(key=lambda r: r["run_id"])
    return results


def _fmt_pct(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "-"
    return f"{100.0 * float(v):.{digits}f}%"


def _fmt_acc_cell(stat: dict[str, Any] | None, show_range: bool = False) -> str:
    if not stat or stat.get("mean") is None:
        return "-"
    if stat.get("n", 0) > 1:
        base = f"{100.0 * stat['mean']:.1f} +/- {100.0 * stat['std']:.1f}%"
        if show_range and stat.get("min") is not None and stat.get("max") is not None:
            base += f" [{100.0 * stat['min']:.1f}, {100.0 * stat['max']:.1f}]"
        return base
    return f"{100.0 * stat['mean']:.1f}%"


def _fmt_pct_span(rec: dict[str, Any] | None, mean_key: str, n_key: str = "n_seeds", with_sd: bool = False) -> str:
    """Format mean [min, max] (and optionally +/- SD) from an aggregate record."""
    if rec is None or rec.get(mean_key) is None:
        return "-"
    mean = 100.0 * float(rec[mean_key])
    n = int(rec.get(n_key, 1) or 1)
    if n <= 1:
        return f"{mean:.1f}%"
    mn = rec.get(mean_key.replace("_mean", "_min"))
    mx = rec.get(mean_key.replace("_mean", "_max"))
    sd = rec.get(mean_key.replace("_mean", "_std"))
    if with_sd and sd is not None:
        txt = f"{mean:.1f} +/- {100.0 * float(sd):.1f}%"
    else:
        txt = f"{mean:.1f}%"
    if mn is not None and mx is not None:
        txt += f" [{100.0 * float(mn):.1f}, {100.0 * float(mx):.1f}]"
    return txt


def _fmt_flops(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{float(v):.3e}"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})
    tmp.replace(path)


def build_summary(cfg: dict[str, Any], out_dir: str | Path, write: bool = True) -> dict[str, Any]:
    out_dir = Path(out_dir)
    run_meta = load_json(out_dir / "run_meta.json") if (out_dir / "run_meta.json").exists() else {}
    results = _load_results(out_dir, order=run_meta.get("runs_order"))
    data_meta = load_json(out_dir / "data" / "split_meta.json") if (out_dir / "data" / "split_meta.json").exists() else {}

    conds_meta = run_meta.get("conditions", [])
    cond_order = [c["id"] for c in conds_meta]

    direct_rows: list[dict[str, Any]] = []
    direct_by_k_rows: list[dict[str, Any]] = []
    cot_rows: list[dict[str, Any]] = []
    cot_by_k_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []

    for res in results:
        base = {
            "run_id": res["run_id"],
            "condition_id": res["condition_id"],
            "seed_index": int(res["seed_index"]),
            "seed": int(res["seed"]),
            "params": int(res["params"]),
            "target": res.get("target_kind", res.get("target", "direct")),
            "n_layers": int(res["model_spec"]["n_layers"]),
            "d_model": int(res["model_spec"]["d_model"]),
            "d_ff": int(res["model_spec"]["d_ff"]),
        }
        train = res.get("train", {})
        run_rows.append(
            {
                **base,
                "arch": res["cond"].get("arch"),
                "epochs": train.get("epochs"),
                "n_samples": train.get("n_samples"),
                "batch_size": train.get("batch_size"),
                "lr": train.get("lr"),
                "final_loss": train.get("final_loss"),
                "train_seconds": res.get("train_seconds"),
                "eval_seconds": res.get("eval_seconds"),
                "total_seconds": res.get("total_seconds"),
                "train_device": res.get("train_device"),
                "eval_device": res.get("eval_device"),
                "checkpoint_loaded": res.get("checkpoint_loaded"),
            }
        )
        ev = res.get("evaluation", {})
        if "direct" in ev:
            d = ev["direct"]
            eval_mode = str(d.get("eval_mode", "fixed_t"))
            headline_mode = str(d.get("headline_mode", "fixed_t"))
            headline_t = d.get("headline_t")
            if headline_t is not None:
                headline_t = int(headline_t)
            for split, sdata in d["splits"].items():
                for t_str, trow in sdata["by_t"].items():
                    t = int(trow["t"])
                    cost = trow["cost"]
                    cs = trow.get("cycle_shortcut", {})
                    is_hl = bool(eval_mode == "fixed_t" and headline_t is not None and t == headline_t)
                    row = {
                        **base,
                        "split": split,
                        "eval_mode": eval_mode,
                        "headline_mode": headline_mode,
                        "n": int(trow["n"]),
                        "t": t,
                        "is_headline": is_hl,
                        "accuracy": trow["overall"],
                        "n_correct": trow.get("n_correct"),
                        "noncoincident_accuracy": cs.get("noncoincident_accuracy"),
                        "coincidence_rate_overall": cs.get("coincidence_rate_overall"),
                        "n_noncoincident": cs.get("n_noncoincident"),
                        "oracle_shortcut_accuracy": cs.get("oracle_shortcut_accuracy"),
                        "mean_no_cache_flops": cost.get("mean_no_cache_flops"),
                        "mean_kv_cache_flops": cost.get("mean_kv_cache_flops"),
                        "cost_kind_no_cache": cost.get("cost_kind_no_cache"),
                        "cost_kind_kv_cache": cost.get("cost_kind_kv_cache"),
                    }
                    direct_rows.append(row)
                    for k_str, krow in trow["by_k"].items():
                        direct_by_k_rows.append(
                            {
                                **base,
                                "split": split,
                                "eval_mode": eval_mode,
                                "t": t,
                                "is_headline": is_hl,
                                "k": int(k_str),
                                "n": int(krow["n"]),
                                "accuracy": krow["accuracy"],
                                "cycle_coincidence_rate": krow.get("coincidence_rate"),
                                "n_noncoincident": krow.get("n_noncoincident"),
                                "noncoincident_accuracy": krow.get("noncoincident_accuracy"),
                            }
                        )
                if eval_mode == "adaptive_k":
                    trow = sdata["headline"]
                    cost = trow["cost"]
                    cs = trow.get("cycle_shortcut", {})
                    row = {
                        **base,
                        "split": split,
                        "eval_mode": eval_mode,
                        "headline_mode": headline_mode,
                        "n": int(trow["n"]),
                        "t": "k",
                        "is_headline": True,
                        "accuracy": trow["overall"],
                        "n_correct": trow.get("n_correct"),
                        "noncoincident_accuracy": cs.get("noncoincident_accuracy"),
                        "coincidence_rate_overall": cs.get("coincidence_rate_overall"),
                        "n_noncoincident": cs.get("n_noncoincident"),
                        "oracle_shortcut_accuracy": cs.get("oracle_shortcut_accuracy"),
                        "mean_no_cache_flops": cost.get("mean_no_cache_flops"),
                        "mean_kv_cache_flops": cost.get("mean_kv_cache_flops"),
                        "cost_kind_no_cache": cost.get("cost_kind_no_cache"),
                        "cost_kind_kv_cache": cost.get("cost_kind_kv_cache"),
                    }
                    direct_rows.append(row)
                    for k_str, krow in trow["by_k"].items():
                        direct_by_k_rows.append(
                            {
                                **base,
                                "split": split,
                                "eval_mode": eval_mode,
                                "t": "k",
                                "is_headline": True,
                                "k": int(k_str),
                                "n": int(krow["n"]),
                                "accuracy": krow["accuracy"],
                                "cycle_coincidence_rate": krow.get("coincidence_rate"),
                                "n_noncoincident": krow.get("n_noncoincident"),
                                "noncoincident_accuracy": krow.get("noncoincident_accuracy"),
                            }
                        )
        if "cot" in ev:
            c = ev["cot"]
            for split, sdata in c["splits"].items():
                for b_str, brow in sdata["by_budget"].items():
                    b = int(brow["budget"])
                    ov = brow["overall"]
                    cost = brow["cost"]
                    row = {
                        **base,
                        "split": split,
                        "n": int(ov["n"]),
                        "budget": b,
                        "final_accuracy": ov.get("final_accuracy"),
                        "mean_trace_len": ov.get("mean_trace_len"),
                        "marker_emitted_rate": ov.get("marker_emitted_rate"),
                        "forced_marker_rate": ov.get("forced_marker_rate"),
                        "trace_prefix_exact_rate": ov.get("trace_prefix_exact_rate"),
                        "trace_prefix_exact_nonempty_rate": ov.get("trace_prefix_exact_nonempty_rate"),
                        "trace_full_exact_rate": ov.get("trace_full_exact_rate"),
                        "trace_step_accuracy_micro": ov.get("trace_step_accuracy_micro"),
                        "trace_step_fraction_mean_nonempty": ov.get("trace_step_fraction_mean_nonempty"),
                        "mean_steps_correct": ov.get("mean_steps_correct"),
                        "mean_steps_emitted": ov.get("mean_steps_emitted"),
                        "mean_no_cache_flops": cost.get("mean_no_cache_flops"),
                        "mean_kv_cache_flops": cost.get("mean_kv_cache_flops"),
                        "cost_kind_no_cache": cost.get("cost_kind_no_cache"),
                        "cost_kind_kv_cache": cost.get("cost_kind_kv_cache"),
                    }
                    cot_rows.append(row)
                    for k_str, krow in brow["by_k"].items():
                        if not krow or krow.get("n", 0) == 0:
                            continue
                        cot_by_k_rows.append(
                            {
                                **base,
                                "split": split,
                                "budget": b,
                                "k": int(k_str),
                                "n": int(krow["n"]),
                                "final_accuracy": krow.get("final_accuracy"),
                                "mean_trace_len": krow.get("mean_trace_len"),
                                "marker_emitted_rate": krow.get("marker_emitted_rate"),
                                "forced_marker_rate": krow.get("forced_marker_rate"),
                                "trace_prefix_exact_rate": krow.get("trace_prefix_exact_rate"),
                                "trace_full_exact_rate": krow.get("trace_full_exact_rate"),
                                "trace_step_accuracy_micro": krow.get("trace_step_accuracy_micro"),
                            }
                        )

    # ---------------- condition-level aggregates across seeds ----------------
    # Every aggregate row includes mean, sample SD (ddof=1, 0 for one seed), min, max, n_seeds.
    direct_headline_agg: list[dict[str, Any]] = []
    if direct_rows:
        groups: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        for row in direct_rows:
            if row["is_headline"]:
                groups.setdefault((row["condition_id"], row["split"]), []).append(row)
        for (cid, split), rows in groups.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            acc = _summary_stats([r["accuracy"] for r in rows_sorted])
            nca = _summary_stats([r.get("noncoincident_accuracy") for r in rows_sorted])
            nc = _summary_stats([r["mean_no_cache_flops"] for r in rows_sorted])
            kv = _summary_stats([r["mean_kv_cache_flops"] for r in rows_sorted])
            direct_headline_agg.append(
                {
                    "condition_id": cid,
                    "split": split,
                    "t": rows_sorted[0]["t"],
                    "eval_mode": rows_sorted[0].get("eval_mode", "fixed_t"),
                    "headline_mode": rows_sorted[0].get("headline_mode", "fixed_t"),
                    "params": rows_sorted[0]["params"],
                    "target": rows_sorted[0]["target"],
                    "n_seeds": acc["n"],
                    "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
                    "accuracy_values": [float(r["accuracy"]) for r in rows_sorted],
                    "accuracy_mean": acc["mean"],
                    "accuracy_std": acc["std"],
                    "accuracy_min": acc["min"],
                    "accuracy_max": acc["max"],
                    "noncoincident_accuracy_values": [r.get("noncoincident_accuracy") for r in rows_sorted],
                    "noncoincident_accuracy_mean": nca["mean"],
                    "noncoincident_accuracy_std": nca["std"],
                    "noncoincident_accuracy_min": nca["min"],
                    "noncoincident_accuracy_max": nca["max"],
                    "noncoincident_n": nca["n"],
                    "no_cache_flops_values": [r["mean_no_cache_flops"] for r in rows_sorted],
                    "no_cache_flops_mean": nc["mean"],
                    "no_cache_flops_std": nc["std"],
                    "no_cache_flops_min": nc["min"],
                    "no_cache_flops_max": nc["max"],
                    "kv_cache_flops_values": [r["mean_kv_cache_flops"] for r in rows_sorted],
                    "kv_cache_flops_mean": kv["mean"],
                    "kv_cache_flops_std": kv["std"],
                    "kv_cache_flops_min": kv["min"],
                    "kv_cache_flops_max": kv["max"],
                }
            )

    direct_sweep_agg: list[dict[str, Any]] = []
    if direct_rows:
        groups2: OrderedDict[tuple[str, str, int], list[dict[str, Any]]] = OrderedDict()
        for row in direct_rows:
            if not isinstance(row["t"], int):
                continue  # adaptive-k headline rows are not part of the fixed-t sweep
            groups2.setdefault((row["condition_id"], row["split"], int(row["t"])), []).append(row)
        for (cid, split, t), rows in groups2.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            acc = _summary_stats([r["accuracy"] for r in rows_sorted])
            nca = _summary_stats([r.get("noncoincident_accuracy") for r in rows_sorted])
            coinc = _summary_stats([r.get("coincidence_rate_overall") for r in rows_sorted])
            nc = _summary_stats([r["mean_no_cache_flops"] for r in rows_sorted])
            kv = _summary_stats([r["mean_kv_cache_flops"] for r in rows_sorted])
            direct_sweep_agg.append(
                {
                    "condition_id": cid,
                    "split": split,
                    "t": t,
                    "is_headline": bool(any(r["is_headline"] for r in rows_sorted)),
                    "n_seeds": acc["n"],
                    "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
                    "accuracy_values": [float(r["accuracy"]) for r in rows_sorted],
                    "accuracy_mean": acc["mean"],
                    "accuracy_std": acc["std"],
                    "accuracy_min": acc["min"],
                    "accuracy_max": acc["max"],
                    "noncoincident_accuracy_values": [r.get("noncoincident_accuracy") for r in rows_sorted],
                    "noncoincident_accuracy_mean": nca["mean"],
                    "noncoincident_accuracy_std": nca["std"],
                    "noncoincident_accuracy_min": nca["min"],
                    "noncoincident_accuracy_max": nca["max"],
                    "noncoincident_n": nca["n"],
                    "coincidence_rate_overall_mean": coinc["mean"],
                    "coincidence_rate_overall_std": coinc["std"],
                    "coincidence_rate_overall_min": coinc["min"],
                    "coincidence_rate_overall_max": coinc["max"],
                    "no_cache_flops_mean": nc["mean"],
                    "no_cache_flops_std": nc["std"],
                    "no_cache_flops_min": nc["min"],
                    "no_cache_flops_max": nc["max"],
                    "kv_cache_flops_mean": kv["mean"],
                    "kv_cache_flops_std": kv["std"],
                    "kv_cache_flops_min": kv["min"],
                    "kv_cache_flops_max": kv["max"],
                }
            )

    direct_by_k_agg: list[dict[str, Any]] = []
    if direct_by_k_rows:
        groups_k: OrderedDict[tuple[str, str, Any, int], list[dict[str, Any]]] = OrderedDict()
        for row in direct_by_k_rows:
            groups_k.setdefault((row["condition_id"], row["split"], row["t"], int(row["k"])), []).append(row)
        for (cid, split, t, k), rows in groups_k.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            acc = _summary_stats([r["accuracy"] for r in rows_sorted])
            nca = _summary_stats([r.get("noncoincident_accuracy") for r in rows_sorted])
            coinc = _summary_stats([r.get("cycle_coincidence_rate") for r in rows_sorted])
            direct_by_k_agg.append(
                {
                    "condition_id": cid,
                    "split": split,
                    "t": t,
                    "eval_mode": rows_sorted[0].get("eval_mode", "fixed_t"),
                    "is_headline": bool(rows_sorted[0]["is_headline"]),
                    "k": k,
                    "n": int(rows_sorted[0]["n"]),
                    "n_seeds": acc["n"],
                    "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
                    "accuracy_mean": acc["mean"],
                    "accuracy_std": acc["std"],
                    "accuracy_min": acc["min"],
                    "accuracy_max": acc["max"],
                    "accuracy_values": [float(r["accuracy"]) for r in rows_sorted],
                    "noncoincident_accuracy_mean": nca["mean"],
                    "noncoincident_accuracy_std": nca["std"],
                    "noncoincident_accuracy_min": nca["min"],
                    "noncoincident_accuracy_max": nca["max"],
                    "cycle_coincidence_rate_mean": coinc["mean"],
                    "cycle_coincidence_rate_std": coinc["std"],
                }
            )

    cot_agg: list[dict[str, Any]] = []
    metric_keys = [
        "final_accuracy",
        "mean_trace_len",
        "marker_emitted_rate",
        "forced_marker_rate",
        "trace_prefix_exact_rate",
        "trace_prefix_exact_nonempty_rate",
        "trace_full_exact_rate",
        "trace_step_accuracy_micro",
        "trace_step_fraction_mean_nonempty",
        "mean_no_cache_flops",
        "mean_kv_cache_flops",
    ]
    if cot_rows:
        groups3: OrderedDict[tuple[str, int, str], list[dict[str, Any]]] = OrderedDict()
        for row in cot_rows:
            groups3.setdefault((row["condition_id"], int(row["budget"]), row["split"]), []).append(row)
        for (cid, budget, split), rows in groups3.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            rec: dict[str, Any] = {
                "condition_id": cid,
                "budget": budget,
                "split": split,
                "n_seeds": len(rows_sorted),
                "n": int(rows_sorted[0]["n"]),
                "params": rows_sorted[0]["params"],
                "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
            }
            for mk in metric_keys:
                st = _summary_stats([r.get(mk) for r in rows_sorted])
                rec[f"{mk}_mean"] = st["mean"]
                rec[f"{mk}_std"] = st["std"]
                rec[f"{mk}_min"] = st["min"]
                rec[f"{mk}_max"] = st["max"]
            rec["final_accuracy_values"] = [r.get("final_accuracy") for r in rows_sorted]
            cot_agg.append(rec)

    cot_by_k_agg: list[dict[str, Any]] = []
    cot_k_keys = [
        "final_accuracy",
        "mean_trace_len",
        "marker_emitted_rate",
        "forced_marker_rate",
        "trace_prefix_exact_rate",
        "trace_full_exact_rate",
        "trace_step_accuracy_micro",
    ]
    if cot_by_k_rows:
        groups_ck: OrderedDict[tuple[str, int, str, int], list[dict[str, Any]]] = OrderedDict()
        for row in cot_by_k_rows:
            groups_ck.setdefault((row["condition_id"], int(row["budget"]), row["split"], int(row["k"])), []).append(row)
        for (cid, budget, split, k), rows in groups_ck.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            rec_k: dict[str, Any] = {
                "condition_id": cid,
                "budget": budget,
                "split": split,
                "k": k,
                "n": int(rows_sorted[0]["n"]),
                "n_seeds": len(rows_sorted),
                "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
            }
            for mk in cot_k_keys:
                st = _summary_stats([r.get(mk) for r in rows_sorted])
                rec_k[f"{mk}_mean"] = st["mean"]
                rec_k[f"{mk}_std"] = st["std"]
                rec_k[f"{mk}_min"] = st["min"]
                rec_k[f"{mk}_max"] = st["max"]
            cot_by_k_agg.append(rec_k)

    # diagnostics info (single-target files at diagnostics/ or multi-target subdirs diagnostics/<condition>/)
    diag_root = out_dir / "diagnostics"
    diag_summary = None

    def _diag_entry(dag: dict[str, Any], files: list[str]) -> dict[str, Any]:
        by_loop = dag.get("attention_lookup", {}).get("by_loop", [])
        return {
            "condition": dag.get("condition"),
            "seed_index": dag.get("seed_index"),
            "variant_info": dag.get("variant_info"),
            "t_max": dag.get("t_max"),
            "n_selected_examples": len(dag.get("selected_examples", [])),
            "selection": dag.get("selection"),
            "pca_explained_variance_ratio": dag.get("pca", {}).get("explained_variance_ratio"),
            "selected_logit_lens": dag.get("selected_logit_lens"),
            "loopwise_logit_lens_iid": dag.get("loopwise_logit_lens_iid"),
            "linear_probe_accuracy_by_loop": dag.get("linear_probes"),
            "probe_split": dag.get("probe_split"),
            "attention_lookup_mean_head": [
                {"t": r["t"], **r["mean_head"]} for r in by_loop if isinstance(r, dict) and "mean_head" in r
            ],
            "alignment_rate_by_loop_mean_head": {
                str(r["t"]): r["mean_head"]["alignment_rate"] for r in by_loop if isinstance(r, dict) and "mean_head" in r
            },
            "protocol": dag.get("protocol"),
            "saved_evaluation_reference": dag.get("saved_evaluation_reference"),
            "runtime_seconds": dag.get("runtime_seconds"),
            "files": files,
        }

    try:
        diag_targets: list[dict[str, Any]] = []
        root_agg = diag_root / "aggregate.json"
        if root_agg.exists():
            diag_targets.append(_diag_entry(load_json(root_agg), ["diagnostics/aggregate.json", "diagnostics/examples.json"]))
        if diag_root.exists():
            for sub in sorted(p for p in diag_root.iterdir() if p.is_dir() and (p / "aggregate.json").exists()):
                diag_targets.append(
                    _diag_entry(
                        load_json(sub / "aggregate.json"),
                        [f"diagnostics/{sub.name}/aggregate.json", f"diagnostics/{sub.name}/examples.json"],
                    )
                )
        if len(diag_targets) == 1:
            diag_summary = diag_targets[0]
        elif len(diag_targets) > 1:
            diag_summary = dict(diag_targets[0])
            diag_summary["additional_targets"] = diag_targets[1:]
            diag_summary["targets"] = diag_targets
    except Exception as exc:  # noqa: BLE001
        diag_summary = {"error": str(exc)}

    timings = run_meta.get("timings", {})
    summary: dict[str, Any] = {
        "meta": {
            "summary_schema": "phase2-summary-v2",
            "name": cfg.get("name"),
            "config_path": cfg.get("_config_path"),
            "output_dir": str(out_dir),
            "generated_at": now_iso(),
            "seeds": cfg.get("seeds"),
            "base_seed": cfg.get("seed"),
            "device_requested": run_meta.get("device", {}).get("requested"),
            "device_selected": run_meta.get("device", {}).get("selected"),
            "total_seconds": timings.get("total_seconds"),
            "conditions": conds_meta,
            "data": {k: v for k, v in data_meta.items() if k != "config_signature"},
            "cost_conventions": COST_CONVENTIONS,
            "config": public_config(cfg),
        },
        "runs": run_rows,
        "direct_rows": direct_rows,
        "direct_by_k_rows": direct_by_k_rows,
        "cot_rows": cot_rows,
        "cot_by_k_rows": cot_by_k_rows,
        "aggregates": {
            "direct_headline": direct_headline_agg,
            "direct_loop_sweep": direct_sweep_agg,
            "direct_by_k": direct_by_k_agg,
            "cot": cot_agg,
            "cot_by_k": cot_by_k_agg,
        },
        "diagnostics": diag_summary,
        "aggregates_schema": {
            "direct_headline": "one row per (condition_id, split); mean/std/min/max over seeds for accuracy (raw), noncoincident_accuracy, no_cache_flops, kv_cache_flops; plus per-seed values",
            "direct_loop_sweep": "one row per (condition_id, split, t) for fixed-t sweeps (adaptive headline rows with t='k' are excluded); mean/std/min/max over seeds",
            "direct_by_k": "one row per (condition_id, split, t, k) including headline and sweep rows (t int or 'k'); mean/std/min/max over seeds; n = examples per seed for that k",
            "cot": "one row per (condition_id, budget, split); mean/std/min/max over seeds for final_accuracy, trace length, marker/forced rates, trace prefix/full exactness, step accuracy, both cost kinds",
            "cot_by_k": "one row per (condition_id, budget, split, k); mean/std/min/max over seeds",
            "per_seed_raw": "direct_rows / direct_by_k_rows / cot_rows / cot_by_k_rows and the corresponding CSVs",
        },
    }

    if write:
        save_json(out_dir / "summary.json", summary)
        _write_csv(
            out_dir / "training_runs.csv",
            run_rows,
            [
                "run_id", "condition_id", "seed_index", "seed", "arch", "target", "params", "n_layers", "d_model", "d_ff",
                "epochs", "n_samples", "batch_size", "lr", "final_loss", "train_seconds", "eval_seconds", "total_seconds",
                "train_device", "eval_device", "checkpoint_loaded",
            ],
        )
        _write_csv(
            out_dir / "direct_metrics.csv",
            direct_rows,
            [
                "run_id", "condition_id", "seed_index", "seed", "target", "eval_mode", "headline_mode", "params", "n_layers",
                "d_model", "d_ff", "split", "n", "t", "is_headline", "accuracy", "n_correct", "noncoincident_accuracy",
                "n_noncoincident", "coincidence_rate_overall", "oracle_shortcut_accuracy", "mean_no_cache_flops",
                "mean_kv_cache_flops", "cost_kind_no_cache", "cost_kind_kv_cache",
            ],
        )
        _write_csv(
            out_dir / "direct_by_k.csv",
            direct_by_k_rows,
            [
                "run_id", "condition_id", "seed_index", "target", "eval_mode", "split", "t", "is_headline", "k", "n", "accuracy",
                "cycle_coincidence_rate", "n_noncoincident", "noncoincident_accuracy",
            ],
        )
        _write_csv(
            out_dir / "cot_metrics.csv",
            cot_rows,
            [
                "run_id", "condition_id", "seed_index", "seed", "params", "n_layers", "split", "n", "budget", "final_accuracy",
                "mean_trace_len", "marker_emitted_rate", "forced_marker_rate", "trace_prefix_exact_rate",
                "trace_prefix_exact_nonempty_rate", "trace_full_exact_rate", "trace_step_accuracy_micro",
                "trace_step_fraction_mean_nonempty", "mean_steps_correct", "mean_steps_emitted", "mean_no_cache_flops",
                "mean_kv_cache_flops", "cost_kind_no_cache", "cost_kind_kv_cache",
            ],
        )
        _write_csv(
            out_dir / "cot_by_k.csv",
            cot_by_k_rows,
            [
                "run_id", "condition_id", "seed_index", "split", "budget", "k", "n", "final_accuracy", "mean_trace_len",
                "marker_emitted_rate", "forced_marker_rate", "trace_prefix_exact_rate", "trace_full_exact_rate",
                "trace_step_accuracy_micro",
            ],
        )
        # ---- multi-seed aggregates (mean/SD/min/max across seeds) ----
        _write_csv(
            out_dir / "direct_headline_aggregates.csv",
            [
                {**{k: v for k, v in r.items() if not isinstance(v, list)}, "seed_indices": "|".join(str(s) for s in r.get("seed_indices", []))}
                for r in direct_headline_agg
            ],
            [
                "condition_id", "split", "t", "eval_mode", "headline_mode", "params", "target", "n_seeds", "seed_indices",
                "accuracy_mean", "accuracy_std", "accuracy_min", "accuracy_max",
                "noncoincident_accuracy_mean", "noncoincident_accuracy_std", "noncoincident_accuracy_min", "noncoincident_accuracy_max",
                "noncoincident_n", "no_cache_flops_mean", "no_cache_flops_std", "no_cache_flops_min", "no_cache_flops_max",
                "kv_cache_flops_mean", "kv_cache_flops_std", "kv_cache_flops_min", "kv_cache_flops_max",
            ],
        )
        _write_csv(
            out_dir / "direct_loop_sweep_aggregates.csv",
            [
                {**{k: v for k, v in r.items() if not isinstance(v, list)}, "seed_indices": "|".join(str(s) for s in r.get("seed_indices", []))}
                for r in direct_sweep_agg
            ],
            [
                "condition_id", "split", "t", "is_headline", "n_seeds", "seed_indices",
                "accuracy_mean", "accuracy_std", "accuracy_min", "accuracy_max",
                "noncoincident_accuracy_mean", "noncoincident_accuracy_std", "noncoincident_accuracy_min", "noncoincident_accuracy_max",
                "coincidence_rate_overall_mean", "coincidence_rate_overall_std", "coincidence_rate_overall_min", "coincidence_rate_overall_max",
                "no_cache_flops_mean", "no_cache_flops_std", "no_cache_flops_min", "no_cache_flops_max",
                "kv_cache_flops_mean", "kv_cache_flops_std", "kv_cache_flops_min", "kv_cache_flops_max",
            ],
        )
        _write_csv(
            out_dir / "direct_by_k_aggregates.csv",
            [
                {**{k: v for k, v in r.items() if not isinstance(v, list)}, "seed_indices": "|".join(str(s) for s in r.get("seed_indices", []))}
                for r in direct_by_k_agg
            ],
            [
                "condition_id", "split", "t", "eval_mode", "is_headline", "k", "n", "n_seeds", "seed_indices",
                "accuracy_mean", "accuracy_std", "accuracy_min", "accuracy_max",
                "noncoincident_accuracy_mean", "noncoincident_accuracy_std", "noncoincident_accuracy_min", "noncoincident_accuracy_max",
                "cycle_coincidence_rate_mean", "cycle_coincidence_rate_std",
            ],
        )
        _write_csv(
            out_dir / "cot_aggregates.csv",
            [
                {**{k: v for k, v in r.items() if not isinstance(v, list)}, "seed_indices": "|".join(str(s) for s in r.get("seed_indices", []))}
                for r in cot_agg
            ],
            ["condition_id", "split", "budget", "n_seeds", "n", "params", "seed_indices"]
            + [f"{mk}_{stat}" for mk in metric_keys for stat in ("mean", "std", "min", "max")],
        )
        _write_csv(
            out_dir / "cot_by_k_aggregates.csv",
            [
                {**{k: v for k, v in r.items() if not isinstance(v, list)}, "seed_indices": "|".join(str(s) for s in r.get("seed_indices", []))}
                for r in cot_by_k_agg
            ],
            ["condition_id", "split", "budget", "k", "n", "n_seeds", "seed_indices"]
            + [f"{mk}_{stat}" for mk in cot_k_keys for stat in ("mean", "std", "min", "max")],
        )
        md = render_summary_md(summary)
        tmp = (out_dir / "summary.md").with_suffix(".md.tmp")
        tmp.write_text(md, encoding="utf-8")
        tmp.replace(out_dir / "summary.md")
    return summary


def render_summary_md(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    lines: list[str] = []
    lines.append(f"# Phase 2 summary - {meta.get('name')}")
    lines.append("")
    lines.append(f"- Config: `{meta.get('config_path')}`")
    lines.append(f"- Output: `{meta.get('output_dir')}`")
    lines.append(f"- Generated: {meta.get('generated_at')}")
    lines.append(
        f"- Device requested `{meta.get('device_requested')}` -> selected `{meta.get('device_selected')}`; "
        f"total wall time {fmt_seconds(meta.get('total_seconds') or 0.0)}"
    )
    lines.append(f"- Seeds (indices): {meta.get('seeds')}; base seed {meta.get('base_seed')}")
    runs = summary["runs"]
    n_done = len({r["run_id"] for r in runs})
    lines.append(f"- Completed runs: {n_done}")
    lines.append("")

    # Conditions
    lines.append("## Conditions")
    lines.append("")
    lines.append("| Condition | Arch | Target | Loops/blocks | d_model | d_ff | Params | Headline t |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    seen: set[str] = set()
    for c in meta.get("conditions", []):
        if c["id"] in seen:
            continue
        seen.add(c["id"])
        hl_disp = c.get("headline_t")
        if hl_disp is None:
            hl_disp = "k (adaptive)" if c.get("headline_mode") == "k" else "-"
        lines.append(
            f"| {c['id']} | {c.get('arch')} | {c.get('target')} | {c.get('n_layers')} | {c.get('d_model')} | "
            f"{c.get('d_ff')} | {c.get('params')} | {hl_disp} |"
        )
    lines.append("")

    # Direct headline
    if summary["aggregates"]["direct_headline"]:
        lines.append("## Direct models - headline accuracy")
        lines.append("")
        lines.append("Headline t is the model's full training depth (Looped R_train, Std_c depth, HRT R_train_max). For adaptive-k variants, headline runs exactly t = k loops per example (no single fixed t; listed as `k (adaptive)`). Cells show mean +/- sample SD across seeds with [min, max] across seeds when >1 seed (single seed: plain mean; min = max = mean; full per-seed values in `summary.json` / `direct_metrics.csv`).")
        lines.append("")
        lines.append("Raw accuracy = final VALUE match. `non-coinc` = accuracy restricted to examples with k <= t or f^t(s) != f^k(s), i.e. excluding cycle-coincident examples where returning f^t(s) already equals f^k(s) by periodicity of the functional graph.")
        lines.append("")
        lines.append("| Condition | Target t | Params | IID | IID non-coinc | OOD_MID | OOD_MID non-coinc | OOD_LONG | OOD_LONG non-coinc | IID FLOPs no-cache | IID FLOPs KV-cache* |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        order: list[str] = []
        for rec in summary["aggregates"]["direct_headline"]:
            if rec["condition_id"] not in order:
                order.append(rec["condition_id"])
        by_key = {(r["condition_id"], r["split"]): r for r in summary["aggregates"]["direct_headline"]}
        for cid in order:
            iid = by_key.get((cid, "iid"))
            mid = by_key.get((cid, "ood_mid"))
            long = by_key.get((cid, "ood_long"))
            any_rec = iid or mid or long
            if any_rec is None:
                continue

            def _st(rec, noncoinc: bool = False):
                if rec is None:
                    return "-"
                if noncoinc:
                    return _fmt_acc_cell(
                        {
                            "mean": rec.get("noncoincident_accuracy_mean"),
                            "std": rec.get("noncoincident_accuracy_std"),
                            "min": rec.get("noncoincident_accuracy_min"),
                            "max": rec.get("noncoincident_accuracy_max"),
                            "n": rec.get("n_seeds", 0),
                        },
                        show_range=True,
                    )
                return _fmt_acc_cell(
                    {
                        "mean": rec["accuracy_mean"],
                        "std": rec["accuracy_std"],
                        "min": rec.get("accuracy_min"),
                        "max": rec.get("accuracy_max"),
                        "n": rec["n_seeds"],
                    },
                    show_range=True,
                )

            t_disp = any_rec["t"] if isinstance(any_rec["t"], int) else f"{any_rec['t']} (adaptive)"
            lines.append(
                f"| {cid} | {t_disp} | {any_rec['params']} | {_st(iid)} | {_st(iid, True)} | {_st(mid)} | {_st(mid, True)} | "
                f"{_st(long)} | {_st(long, True)} | "
                f"{_fmt_flops(iid['no_cache_flops_mean'] if iid else None)} | {_fmt_flops(iid['kv_cache_flops_mean'] if iid else None)} |"
            )
        lines.append("")
        lines.append("\\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. See cost conventions below.")
        lines.append("")

    # Direct per-t sweep
    if summary["aggregates"]["direct_loop_sweep"]:
        lines.append("## Direct models - loop / early-exit sweep")
        lines.append("")
        lines.append("Mean accuracy over seeds by loop/early-exit count t. `*` marks the headline t. Looped models are evaluated with t sinusoidal loops (including t > R_train); standard models use the first t blocks (t <= depth). `raw` is final-answer accuracy; `adj` is accuracy on non-coincident examples only (k <= t or f^t(s) != f^k(s)). For t < k, raw accuracy can be high from cycle coincidence plus chance/lucky guesses (e.g. f^8(s) = f^14(s) on 2-cycles); adj removes the coincident examples.")
        lines.append("")
        sweep = summary["aggregates"]["direct_loop_sweep"]
        conds: list[str] = []
        for rec in sweep:
            if rec["condition_id"] not in conds:
                conds.append(rec["condition_id"])
        t_by_cond: dict[str, list[int]] = {}
        for rec in sweep:
            t_by_cond.setdefault(rec["condition_id"], [])
            if rec["t"] not in t_by_cond[rec["condition_id"]]:
                t_by_cond[rec["condition_id"]].append(rec["t"])
        lookup = {(r["condition_id"], r["split"], r["t"]): r for r in sweep}
        for cid in conds:
            ts = sorted(t_by_cond[cid])
            lines.append(f"### {cid}")
            lines.append("")
            lines.append("| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for t in ts:
                cells = []
                is_h = False
                for split in ("iid", "ood_mid", "ood_long"):
                    rec = lookup.get((cid, split, t))
                    if rec is None:
                        cells.extend(["-", "-"])
                    else:
                        is_h = is_h or rec.get("is_headline", False)
                        cells.append(_fmt_pct(rec["accuracy_mean"]))
                        cells.append(_fmt_pct(rec.get("noncoincident_accuracy_mean")))
                mark = " *" if is_h else ""
                lines.append(f"| {t}{mark} | " + " | ".join(cells) + " |")
            lines.append("")

    # per-k headline tables by split (mean over seeds)
    if summary["aggregates"].get("direct_by_k") or summary["direct_by_k_rows"]:
        lines.append("## Direct models - accuracy by k at headline t (mean over seeds)")
        lines.append("")
        lines.append("Cells: raw accuracy, or `raw / non-coincident` when they differ (fixed-t models with k > t). Adaptive-k models have t = k so raw = non-coincident. Per-seed values, SD and ranges are in `direct_by_k_aggregates.csv` and `summary.json` (`aggregates.direct_by_k`).")
        lines.append("")
        agg_rows = summary["aggregates"].get("direct_by_k", [])
        cond_order: list[str] = []
        table: dict[tuple[str, str, int], dict[str, Any]] = {}
        for row in agg_rows:
            if row.get("is_headline"):
                table[(row["condition_id"], row["split"], int(row["k"]))] = row
                if row["condition_id"] not in cond_order:
                    cond_order.append(row["condition_id"])
        if not agg_rows:
            tmp: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
            for row in summary["direct_by_k_rows"]:
                if row["is_headline"]:
                    tmp.setdefault((row["condition_id"], row["split"], int(row["k"])), []).append(row)
            for (cid, split, k), rows in tmp.items():
                if cid not in cond_order:
                    cond_order.append(cid)
                accs = [r["accuracy"] for r in rows]
                ncas = [r["noncoincident_accuracy"] for r in rows if r.get("noncoincident_accuracy") is not None]
                table[(cid, split, k)] = {
                    "accuracy_mean": sum(accs) / len(accs),
                    "noncoincident_accuracy_mean": (sum(ncas) / len(ncas)) if ncas else None,
                    "t": rows[0]["t"],
                }
        for split, title in (("iid", "IID"), ("ood_mid", "OOD_MID"), ("ood_long", "OOD_LONG")):
            ks = sorted({k for (_cid, sp, k) in table if sp == split})
            if not ks:
                continue
            lines.append(f"### {title} by k (headline)")
            lines.append("")
            lines.append("| Condition | headline t | " + " | ".join(f"k={k}" for k in ks) + " |")
            lines.append("|---|---:|" + "---:|" * len(ks))
            for cid in cond_order:
                row0 = next((table[(cid, split, k)] for k in ks if (cid, split, k) in table), None)
                if row0 is None:
                    continue
                cells = []
                for k in ks:
                    r = table.get((cid, split, k))
                    if r is None:
                        cells.append("-")
                        continue
                    raw = _fmt_pct(r.get("accuracy_mean"))
                    nc = r.get("noncoincident_accuracy_mean")
                    if nc is not None and r.get("accuracy_mean") is not None and abs(float(nc) - float(r["accuracy_mean"])) > 1e-9:
                        cells.append(f"{raw} / {_fmt_pct(nc)}")
                    else:
                        cells.append(raw)
                lines.append(f"| {cid} | {row0.get('t')} | " + " | ".join(cells) + " |")
            lines.append("")
        lines.append("Full per-k, per-t, per-seed tables: `direct_by_k.csv` (raw) and `direct_by_k_aggregates.csv` (mean/SD/min/max).")
        lines.append("")

    # CoT
    if summary["aggregates"]["cot"]:
        lines.append("## CoT baselines - by trace budget")
        lines.append("")
        lines.append("Budget T is the maximum number of trace VALUE tokens; at T=0 ANSWER_MARK is forced immediately. Final-accuracy cells show mean [min, max] across seeds (single seed: plain mean). Trace prefix exact counts the empty emitted trace as exact (vacuously); non-empty variant is in `cot_metrics.csv`; full mean/SD/range aggregates for every metric are in `cot_aggregates.csv` and `summary.json` (`aggregates.cot`, `aggregates.cot_by_k`).")
        lines.append("")
        cot = summary["aggregates"]["cot"]
        conds_c: list[str] = []
        for rec in cot:
            if rec["condition_id"] not in conds_c:
                conds_c.append(rec["condition_id"])
        budgets = sorted({int(r["budget"]) for r in cot})
        look = {(r["condition_id"], r["split"], int(r["budget"])): r for r in cot}
        lines.append("| Condition | T | IID final | OOD_MID final | OOD_LONG final | IID trace len | IID marker em. | IID trace prefix | IID step acc | IID FLOPs no-cache | IID FLOPs KV-cache* |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cid in conds_c:
            for b in budgets:
                cells = []
                for split in ("iid", "ood_mid", "ood_long"):
                    rec = look.get((cid, split, b))
                    cells.append(_fmt_pct_span(rec, "final_accuracy_mean") if rec else "-")
                ri = look.get((cid, "iid", b))
                if ri:
                    lines.append(
                        f"| {cid} | {b} | {cells[0]} | {cells[1]} | {cells[2]} | {ri['mean_trace_len_mean']:.2f} | "
                        f"{_fmt_pct(ri['marker_emitted_rate_mean'])} | {_fmt_pct(ri['trace_prefix_exact_rate_mean'])} | "
                        f"{_fmt_pct(ri['trace_step_accuracy_micro_mean'])} | {_fmt_flops(ri['mean_no_cache_flops_mean'])} | "
                        f"{_fmt_flops(ri['mean_kv_cache_flops_mean'])} |"
                    )
                else:
                    lines.append(f"| {cid} | {b} | {cells[0]} | {cells[1]} | {cells[2]} | - | - | - | - | - | - |")
        lines.append("")
        lines.append("\\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. CoT training allows voluntary ANSWER_MARK only at k-1 trace tokens and forced-marker cutoffs drawn from budgets strictly below k-1; inference allows voluntary marker emission at any step (train/inference mismatch).")
        lines.append("")

    # Cost conventions
    lines.append("## Cost conventions")
    lines.append("")
    for k, v in COST_CONVENTIONS.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")

    # Training summary
    if runs:
        lines.append("## Training summary")
        lines.append("")
        lines.append("| Run | Target | Params | Samples | Epochs | Final loss | Train s | Eval s | Device |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in runs:
            lines.append(
                f"| {r['run_id']} | {r['target']} | {r['params']} | {r.get('n_samples')} | {r.get('epochs')} | "
                f"{r.get('final_loss'):.4f} | {r.get('train_seconds'):.1f} | {r.get('eval_seconds'):.1f} | {r.get('eval_device')} |"
                if r.get("final_loss") is not None and r.get("train_seconds") is not None and r.get("eval_seconds") is not None
                else f"| {r['run_id']} | {r['target']} | {r['params']} | {r.get('n_samples')} | {r.get('epochs')} | - | - | - | {r.get('eval_device')} |"
            )
        lines.append("")

    # Diagnostics
    lines.append("## Diagnostics")
    lines.append("")
    diag = summary.get("diagnostics")

    def _render_diag_entry(entry: dict[str, Any]) -> None:
        lines.append(
            f"### Diagnostics target `{entry.get('condition')}` (seed_index {entry.get('seed_index')})"
        )
        lines.append("")
        lines.append(f"- Selected examples: {entry.get('n_selected_examples')}")
        evr = entry.get("pca_explained_variance_ratio")
        if evr:
            lines.append("- PCA explained variance ratio: " + ", ".join(f"{float(v):.3f}" for v in evr))
        ll = entry.get("loopwise_logit_lens_iid")
        if isinstance(ll, list):
            parts = []
            for r in ll:
                acc = r.get("accuracy_t_le_k")
                parts.append(f"t={r['t']}:{'n/a' if acc is None else f'{100.0 * float(acc):.1f}%'}")
            lines.append("- Loop-wise logit-lens accuracy on IID (restricted to k >= t): " + ", ".join(parts))
        probes = entry.get("linear_probe_accuracy_by_loop")
        if isinstance(probes, list):
            parts = []
            for p in probes:
                if p.get("status") == "ok":
                    parts.append(f"t={p['t']}:{100.0 * float(p['test_accuracy']):.1f}%")
                else:
                    parts.append(f"t={p['t']}:n/a")
            lines.append("- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): " + ", ".join(parts))
        align = entry.get("alignment_rate_by_loop_mean_head")
        if isinstance(align, dict) and align:
            parts = [f"t={t}:{100.0 * float(v):.1f}%" for t, v in sorted(align.items(), key=lambda kv: int(kv[0]))]
            lines.append("- Attention-table lookup alignment rate, mean head (chance = 16.7%): " + ", ".join(parts))
        files = entry.get("files") or []
        if files:
            lines.append("- Files: " + ", ".join(f"`{f}`" for f in files))
        lines.append("")

    if diag:
        targets = diag.get("targets") if isinstance(diag.get("targets"), list) else None
        if targets:
            for entry in targets:
                _render_diag_entry(entry)
        elif diag.get("condition") is not None:
            _render_diag_entry(diag)
        else:
            lines.append("Diagnostics were not run or did not complete.")
            lines.append("")
    else:
        lines.append("Diagnostics were not run or did not complete.")
        lines.append("")

    # Output schema
    lines.append("## Output files and summary schema")
    lines.append("")
    lines.append("- `summary.json` (`meta.summary_schema = phase2-summary-v2`): `meta` (config, device, wall time, conditions, data/split metadata, cost conventions), `runs` (per-run training/eval timing and loss), per-seed raw rows `direct_rows`, `direct_by_k_rows`, `cot_rows`, `cot_by_k_rows`, multi-seed `aggregates` (`direct_headline`, `direct_loop_sweep`, `direct_by_k`, `cot`, `cot_by_k`; each with mean, SD, min, max, n_seeds and per-seed values where applicable), `aggregates_schema`, and `diagnostics` (one entry per target with PCA EVR, loop-wise logit lens, linear probes, attention lookup mean-head metrics, files).")
    lines.append("- CSVs: `training_runs.csv` (per-run), `direct_metrics.csv` (per-run x split x t), `direct_by_k.csv` (per-run x split x t x k), `cot_metrics.csv` (per-run x split x budget), `cot_by_k.csv` (per-run x split x budget x k); multi-seed aggregate CSVs `direct_headline_aggregates.csv`, `direct_loop_sweep_aggregates.csv`, `direct_by_k_aggregates.csv`, `cot_aggregates.csv`, `cot_by_k_aggregates.csv`.")
    lines.append("- Diagnostics: `diagnostics/<condition>/aggregate.json` and `diagnostics/<condition>/examples.json` per configured target (single-target runs keep `diagnostics/aggregate.json` + `examples.json`).")
    lines.append("- Per-run artifacts: `conditions/<condition>__s<seed_index>.{json,npz}` (full metrics + per-example predictions/traces/costs/non-coincidence masks), `checkpoints/<condition>__s<seed_index>.pt`, `data/{train,iid,ood_mid,ood_long}.npz` + `data/split_meta.json`, `run_meta.json`, `run_timings.json`, `run.log`.")
    lines.append("")

    # Caveats
    lines.append("## Caveats / notes")
    lines.append("")
    pm = [c for c in meta.get("conditions", []) if c.get("param_match")]
    for c in pm:
        p = c["param_match"]
        lines.append(
            f"- `{c['id']}` parameter search: target {p['target']} = {p['target_params']} params; selected one-block standard "
            f"d_model={p['d_model']}, d_ff={p['d_ff']} -> {p['params']} params ({p['relative_diff_percent']:.4f}% diff). "
            "With parameter-free sinusoidal encodings, Looped-R8 and one-block Std have identical parameter counts, so the "
            "parameter-matched baseline coincides with the compute-matched std_c R1 architecture."
        )
    lines.append("- Standard model depth limits early exit to t <= depth; looped models can be run at any t >= 1 using the fixed sinusoidal loop-step encodings.")
    lines.append("- Cycle coincidence: on a random function over 6 values, orbits enter short cycles quickly, so for t < k, f^t(s) = f^k(s) fairly often (e.g. f^8(s) = f^14(s) on cycles of length 1, 2, or 3). Final-answer accuracy at t < k is therefore not zero even without k pointer-chasing steps; `direct_metrics.csv` and the sweep tables also report non-coincident accuracy restricted to examples where k <= t or f^t(s) != f^k(s).")
    lines.append("- KV-cache FLOPs are analytic hypotheticals; no cached runtime is implemented.")
    lines.append("")
    return "\n".join(lines) + "\n"


def summarize_output_dir(cfg: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    return build_summary(cfg, out_dir, write=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rebuild Phase 2 summary.json / summary.md / CSVs from existing per-run artifacts.")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = resolve_output_dir(cfg, args.output_dir)
    summary = summarize_output_dir(cfg, out_dir)
    print(f"[summarize] wrote {out_dir / 'summary.json'} ({len(summary['runs'])} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
