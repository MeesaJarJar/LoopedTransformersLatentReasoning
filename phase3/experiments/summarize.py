"""Aggregate Phase 3 per-run results into summary.json, summary.md and CSVs.

Handles clean-split baselines (Phase 2 schema: direct / cot) and Phase 3 halting
results (evaluation["halting"]). Every aggregate reports mean, sample SD
(ddof=1, 0 for one seed), min, max, n_seeds and per-seed values where useful.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

from phase2.core.config import load_config, public_config, resolve_output_dir
from phase2.core.costs import COST_CONVENTIONS
from phase2.core.utils import ensure_dir, fmt_seconds, load_json, now_iso, save_json
from phase3.core.halting import HALTING_COST_CONVENTIONS

HALTING_METRIC_KEYS = [
    "accuracy",
    "noncoincident_accuracy",
    "mixture_accuracy",
    "mean_t_star",
    "mean_k",
    "mean_abs_t_star_minus_k",
    "under_halt_rate",
    "exact_halt_rate",
    "over_halt_rate",
    "expected_loops",
    "halt_entropy_nats",
    "loops_saved_vs_tmax",
    "oracle_horizon_accuracy_tk",
    "final_answer_accuracy_t16",
    "mean_no_cache_flops",
    "mean_kv_cache_flops",
]
SPLITS = ("iid", "ood_mid", "ood_long")


def _summary_stats(values: list[float | None]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return {"mean": float(mean), "std": float(std), "min": float(min(vals)), "max": float(max(vals)), "n": n}


def _fmt_pct(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{100.0 * float(v):.{digits}f}%"


def _fmt_num(v: float | None, digits: int = 2) -> str:
    return "-" if v is None else f"{float(v):.{digits}f}"


def _fmt_flops(v: float | None) -> str:
    return "-" if v is None else f"{float(v):.3e}"


def _fmt_stat_pct(rec: dict[str, Any] | None, key: str, with_range: bool = True) -> str:
    if rec is None or rec.get(f"{key}_mean") is None:
        return "-"
    mean = 100.0 * float(rec[f"{key}_mean"])
    n = int(rec.get("n_seeds", 1) or 1)
    txt = f"{mean:.1f}%"
    if n > 1:
        txt = f"{mean:.1f} +/- {100.0 * float(rec.get(f'{key}_std', 0.0)):.1f}%"
        if with_range and rec.get(f"{key}_min") is not None:
            txt += f" [{100.0 * float(rec[f'{key}_min']):.1f}, {100.0 * float(rec[f'{key}_max']):.1f}]"
    return txt


def _fmt_stat_pct_plain(rec: dict[str, Any] | None, key: str) -> str:
    if rec is None or rec.get(f"{key}_mean") is None:
        return "-"
    return f"{100.0 * float(rec[f'{key}_mean']):.1f}%"


def _fmt_stat_num(rec: dict[str, Any] | None, key: str, digits: int = 2) -> str:
    if rec is None or rec.get(f"{key}_mean") is None:
        return "-"
    mean = float(rec[f"{key}_mean"])
    n = int(rec.get("n_seeds", 1) or 1)
    if n > 1:
        txt = f"{mean:.{digits}f} +/- {float(rec.get(f'{key}_std', 0.0)):.{digits}f}"
        if rec.get(f"{key}_min") is not None:
            txt += f" [{float(rec[f'{key}_min']):.{digits}f}, {float(rec[f'{key}_max']):.{digits}f}]"
        return txt
    return f"{mean:.{digits}f}"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})
    tmp.replace(path)


def _load_results(out_dir: Path, order: list[str] | None = None) -> list[dict[str, Any]]:
    cond_dir = out_dir / "conditions"
    if not cond_dir.exists():
        return []
    results = [load_json(p) for p in sorted(cond_dir.glob("*.json"))]
    if order:
        pos = {rid: i for i, rid in enumerate(order)}
        results.sort(key=lambda r: (pos.get(r["run_id"], 10**9), r["run_id"]))
    else:
        results.sort(key=lambda r: r["run_id"])
    return results


def build_summary(cfg: dict[str, Any], out_dir: str | Path, write: bool = True) -> dict[str, Any]:
    out_dir = Path(out_dir)
    run_meta = load_json(out_dir / "run_meta.json") if (out_dir / "run_meta.json").exists() else {}
    results = _load_results(out_dir, order=run_meta.get("runs_order"))
    data_meta = load_json(out_dir / "data" / "split_meta.json") if (out_dir / "data" / "split_meta.json").exists() else {}

    run_rows: list[dict[str, Any]] = []
    halting_rows: list[dict[str, Any]] = []
    halting_by_k_rows: list[dict[str, Any]] = []
    halting_loop_rows: list[dict[str, Any]] = []
    direct_rows: list[dict[str, Any]] = []
    cot_rows: list[dict[str, Any]] = []

    for res in results:
        cond = res["cond"]
        base = {
            "run_id": res["run_id"],
            "condition_id": res["condition_id"],
            "seed_index": int(res["seed_index"]),
            "seed": int(res["seed"]),
            "arch": cond.get("arch"),
            "target": cond.get("target"),
            "model_kind": cond.get("model_kind", "base"),
            "scheme": cond.get("scheme"),
            "t_max": cond.get("t_max"),
            "halt_head_params": cond.get("params_halt_head"),
            "params": int(res["params"]),
            "d_model": int(res["model_spec"]["d_model"]),
            "d_ff": int(res["model_spec"]["d_ff"]),
        }
        train = res.get("train", {})
        run_rows.append(
            {
                **base,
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
        if "halting" in ev:
            h = ev["halting"]
            hbase = {
                **base,
                "threshold": h.get("threshold"),
                "beta": cond.get("beta"),
                "aux_lambda": cond.get("aux_lambda"),
                "lambda_h": cond.get("lambda_h"),
                "final_ce_weight": cond.get("final_ce_weight"),
                "params_base": cond.get("params_base"),
            }
            for split, srow in h["splits"].items():
                ov = srow["overall"]
                crow = {**hbase, "eval_mode": "halting", "split": split, "n": int(ov["n"])}
                for key in HALTING_METRIC_KEYS + ["n_correct", "n_noncoincident", "total_no_cache_flops", "total_kv_cache_flops"]:
                    val = ov.get(key)
                    # backward compatibility with early pilot JSONs that used *_mean suffix in overall names
                    if val is None and key == "expected_loops":
                        val = ov.get("expected_loops_mean")
                    if val is None and key == "halt_entropy_nats":
                        val = ov.get("halt_entropy_mean_nats")
                    if val is not None:
                        crow[key] = val
                crow["cost_kind_no_cache"] = srow["cost"].get("cost_kind_no_cache")
                crow["cost_kind_kv_cache"] = srow["cost"].get("cost_kind_kv_cache")
                halting_rows.append(crow)
                for k_str, krow in srow["by_k"].items():
                    if not krow or krow.get("n", 0) == 0:
                        continue
                    kr = {**hbase, "eval_mode": "halting", "split": split, "k": int(k_str), "n": int(krow["n"])}
                    for key in HALTING_METRIC_KEYS:
                        val = krow.get(key)
                        if val is None and key == "expected_loops":
                            val = krow.get("expected_loops_mean")
                        if val is None and key == "halt_entropy_nats":
                            val = krow.get("halt_entropy_mean_nats")
                        if val is not None:
                            kr[key] = val
                    halting_by_k_rows.append(kr)
                for t_str, acc in srow.get("loop_target_accuracy_by_t", {}).items():
                    halting_loop_rows.append(
                        {
                            "run_id": res["run_id"],
                            "condition_id": res["condition_id"],
                            "seed_index": int(res["seed_index"]),
                            "scheme": cond.get("scheme"),
                            "split": split,
                            "t": int(t_str),
                            "loop_target_accuracy": float(acc),
                        }
                    )
        if "direct" in ev:
            d = ev["direct"]
            eval_mode = str(d.get("eval_mode", "fixed_t"))
            headline_t = d.get("headline_t")
            if headline_t is not None:
                headline_t = int(headline_t)
            for split, sdata in d["splits"].items():
                for t_str, trow in sdata["by_t"].items():
                    t = int(trow["t"])
                    cost = trow["cost"]
                    cs = trow.get("cycle_shortcut", {})
                    direct_rows.append(
                        {
                            **base,
                            "eval_mode": eval_mode,
                            "split": split,
                            "n": int(trow["n"]),
                            "t": t,
                            "is_headline": bool(eval_mode == "fixed_t" and headline_t is not None and t == headline_t),
                            "accuracy": trow["overall"],
                            "n_correct": trow.get("n_correct"),
                            "noncoincident_accuracy": cs.get("noncoincident_accuracy"),
                            "coincidence_rate_overall": cs.get("coincidence_rate_overall"),
                            "n_noncoincident": cs.get("n_noncoincident"),
                            "mean_no_cache_flops": cost.get("mean_no_cache_flops"),
                            "mean_kv_cache_flops": cost.get("mean_kv_cache_flops"),
                            "mean_accuracy_by_k": {k: v["accuracy"] for k, v in trow["by_k"].items()},
                        }
                    )
                if eval_mode == "adaptive_k":
                    trow = sdata["headline"]
                    cost = trow["cost"]
                    cs = trow.get("cycle_shortcut", {})
                    direct_rows.append(
                        {
                            **base,
                            "eval_mode": eval_mode,
                            "split": split,
                            "n": int(trow["n"]),
                            "t": "k",
                            "is_headline": True,
                            "accuracy": trow["overall"],
                            "n_correct": trow.get("n_correct"),
                            "noncoincident_accuracy": cs.get("noncoincident_accuracy"),
                            "coincidence_rate_overall": cs.get("coincidence_rate_overall"),
                            "n_noncoincident": cs.get("n_noncoincident"),
                            "mean_no_cache_flops": cost.get("mean_no_cache_flops"),
                            "mean_kv_cache_flops": cost.get("mean_kv_cache_flops"),
                            "mean_accuracy_by_k": {k: v["accuracy"] for k, v in trow["by_k"].items()},
                        }
                    )
        if "cot" in ev:
            for split, sdata in ev["cot"]["splits"].items():
                for b_str, brow in sdata["by_budget"].items():
                    ov = brow["overall"]
                    cost = brow["cost"]
                    cot_rows.append(
                        {
                            **base,
                            "split": split,
                            "n": int(ov["n"]),
                            "budget": int(brow["budget"]),
                            "final_accuracy": ov.get("final_accuracy"),
                            "mean_trace_len": ov.get("mean_trace_len"),
                            "marker_emitted_rate": ov.get("marker_emitted_rate"),
                            "forced_marker_rate": ov.get("forced_marker_rate"),
                            "trace_prefix_exact_rate": ov.get("trace_prefix_exact_rate"),
                            "trace_full_exact_rate": ov.get("trace_full_exact_rate"),
                            "trace_step_accuracy_micro": ov.get("trace_step_accuracy_micro"),
                            "mean_no_cache_flops": cost.get("mean_no_cache_flops"),
                            "mean_kv_cache_flops": cost.get("mean_kv_cache_flops"),
                        }
                    )

    # -------- aggregates across seeds --------
    halting_agg: list[dict[str, Any]] = []
    if halting_rows:
        groups: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        for row in halting_rows:
            groups.setdefault((row["condition_id"], row["split"]), []).append(row)
        for (cid, split), rows in groups.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            rec: dict[str, Any] = {
                "condition_id": cid,
                "split": split,
                "scheme": rows_sorted[0].get("scheme"),
                "threshold": rows_sorted[0].get("threshold"),
                "t_max": rows_sorted[0].get("t_max"),
                "params": rows_sorted[0].get("params"),
                "params_base": rows_sorted[0].get("params_base"),
                "params_halt_head": rows_sorted[0].get("halt_head_params"),
                "beta": rows_sorted[0].get("beta"),
                "aux_lambda": rows_sorted[0].get("aux_lambda"),
                "lambda_h": rows_sorted[0].get("lambda_h"),
                "final_ce_weight": rows_sorted[0].get("final_ce_weight"),
                "n_seeds": len(rows_sorted),
                "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
                "n": int(rows_sorted[0]["n"]),
            }
            for mk in HALTING_METRIC_KEYS:
                st = _summary_stats([r.get(mk) for r in rows_sorted])
                rec[f"{mk}_mean"] = st["mean"]
                rec[f"{mk}_std"] = st["std"]
                rec[f"{mk}_min"] = st["min"]
                rec[f"{mk}_max"] = st["max"]
                rec[f"{mk}_values"] = [r.get(mk) for r in rows_sorted]
            halting_agg.append(rec)

    halting_by_k_agg: list[dict[str, Any]] = []
    if halting_by_k_rows:
        groups_k: OrderedDict[tuple[str, str, int], list[dict[str, Any]]] = OrderedDict()
        for row in halting_by_k_rows:
            groups_k.setdefault((row["condition_id"], row["split"], int(row["k"])), []).append(row)
        for (cid, split, k), rows in groups_k.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            rec_k: dict[str, Any] = {
                "condition_id": cid,
                "split": split,
                "k": k,
                "scheme": rows_sorted[0].get("scheme"),
                "n": int(rows_sorted[0]["n"]),
                "n_seeds": len(rows_sorted),
                "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
            }
            for mk in HALTING_METRIC_KEYS:
                st = _summary_stats([r.get(mk) for r in rows_sorted])
                rec_k[f"{mk}_mean"] = st["mean"]
                rec_k[f"{mk}_std"] = st["std"]
                rec_k[f"{mk}_min"] = st["min"]
                rec_k[f"{mk}_max"] = st["max"]
            halting_by_k_agg.append(rec_k)

    halting_loop_agg: list[dict[str, Any]] = []
    if halting_loop_rows:
        groups_l: OrderedDict[tuple[str, str, int], list[dict[str, Any]]] = OrderedDict()
        for row in halting_loop_rows:
            groups_l.setdefault((row["condition_id"], row["split"], int(row["t"])), []).append(row)
        for (cid, split, t), rows in groups_l.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            st = _summary_stats([r["loop_target_accuracy"] for r in rows_sorted])
            halting_loop_agg.append(
                {
                    "condition_id": cid,
                    "split": split,
                    "t": t,
                    "scheme": rows_sorted[0].get("scheme"),
                    "n_seeds": st["n"],
                    "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
                    "loop_target_accuracy_mean": st["mean"],
                    "loop_target_accuracy_std": st["std"],
                    "loop_target_accuracy_min": st["min"],
                    "loop_target_accuracy_max": st["max"],
                    "loop_target_accuracy_values": [float(r["loop_target_accuracy"]) for r in rows_sorted],
                }
            )

    direct_headline_agg: list[dict[str, Any]] = []
    if direct_rows:
        groups_d: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        for row in direct_rows:
            if row["is_headline"]:
                groups_d.setdefault((row["condition_id"], row["split"]), []).append(row)
        for (cid, split), rows in groups_d.items():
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
                    "eval_mode": rows_sorted[0]["eval_mode"],
                    "params": rows_sorted[0]["params"],
                    "n_seeds": acc["n"],
                    "seed_indices": [int(r["seed_index"]) for r in rows_sorted],
                    "accuracy_mean": acc["mean"],
                    "accuracy_std": acc["std"],
                    "accuracy_min": acc["min"],
                    "accuracy_max": acc["max"],
                    "accuracy_values": [r["accuracy"] for r in rows_sorted],
                    "noncoincident_accuracy_mean": nca["mean"],
                    "noncoincident_accuracy_std": nca["std"],
                    "noncoincident_accuracy_min": nca["min"],
                    "noncoincident_accuracy_max": nca["max"],
                    "no_cache_flops_mean": nc["mean"],
                    "kv_cache_flops_mean": kv["mean"],
                }
            )

    cot_agg: list[dict[str, Any]] = []
    if cot_rows:
        groups_c: OrderedDict[tuple[str, int, str], list[dict[str, Any]]] = OrderedDict()
        for row in cot_rows:
            groups_c.setdefault((row["condition_id"], int(row["budget"]), row["split"]), []).append(row)
        cot_keys = [
            "final_accuracy", "mean_trace_len", "marker_emitted_rate", "forced_marker_rate",
            "trace_prefix_exact_rate", "trace_full_exact_rate", "trace_step_accuracy_micro",
            "mean_no_cache_flops", "mean_kv_cache_flops",
        ]
        for (cid, budget, split), rows in groups_c.items():
            rows_sorted = sorted(rows, key=lambda r: int(r["seed_index"]))
            rec_c: dict[str, Any] = {
                "condition_id": cid, "budget": budget, "split": split, "n_seeds": len(rows_sorted),
                "seed_indices": [int(r["seed_index"]) for r in rows_sorted], "n": int(rows_sorted[0]["n"]),
            }
            for mk in cot_keys:
                st = _summary_stats([r.get(mk) for r in rows_sorted])
                rec_c[f"{mk}_mean"] = st["mean"]
                rec_c[f"{mk}_std"] = st["std"]
                rec_c[f"{mk}_min"] = st["min"]
                rec_c[f"{mk}_max"] = st["max"]
            cot_agg.append(rec_c)

    timings = run_meta.get("timings", {})
    summary: dict[str, Any] = {
        "meta": {
            "summary_schema": "phase3-summary-v1",
            "name": cfg.get("name"),
            "config_path": cfg.get("_config_path"),
            "output_dir": str(out_dir),
            "generated_at": now_iso(),
            "seeds": cfg.get("seeds"),
            "base_seed": cfg.get("seed"),
            "device_requested": run_meta.get("device", {}).get("requested"),
            "device_selected": run_meta.get("device", {}).get("selected"),
            "total_seconds": timings.get("total_seconds"),
            "conditions": run_meta.get("conditions", []),
            "clean_split": data_meta,
            "cost_conventions": {**COST_CONVENTIONS, **HALTING_COST_CONVENTIONS},
            "config": public_config(cfg),
        },
        "clean_split": data_meta,
        "runs": run_rows,
        "halting_rows": halting_rows,
        "halting_by_k_rows": halting_by_k_rows,
        "halting_loop_target_rows": halting_loop_rows,
        "direct_rows": direct_rows,
        "cot_rows": cot_rows,
        "aggregates": {
            "halting": halting_agg,
            "halting_by_k": halting_by_k_agg,
            "halting_loop_target_accuracy": halting_loop_agg,
            "direct_headline": direct_headline_agg,
            "cot": cot_agg,
        },
        "aggregates_schema": {
            "halting": "per (condition_id, split): mean/std/min/max over seeds and per-seed values for accuracy (raw), noncoincident_accuracy, mixture_accuracy (Ponder only), mean_t_star, mean_k, mean_abs_t_star_minus_k, under/exact/over_halt_rate, expected_loops, halt_entropy_nats, loops_saved_vs_tmax, oracle_horizon_accuracy_tk, final_answer_accuracy_t16, mean no-cache/KV FLOPs",
            "halting_by_k": "same metrics per (condition_id, split, k)",
            "halting_loop_target_accuracy": "per (condition_id, split, t): accuracy of argmax z_t against hold target x_{min(t,k)}, mean/std/min/max over seeds",
            "direct_headline": "baseline direct conditions per (condition_id, split) at headline t ('k' for adaptive)",
            "cot": "baseline CoT conditions per (condition_id, budget, split)",
            "clean_split": "table pools, overlap zeros, unique tables/reuse, k histograms, signatures",
        },
    }

    if write:
        save_json(out_dir / "summary.json", summary)
        _write_csv(
            out_dir / "training_runs.csv", run_rows,
            [
                "run_id", "condition_id", "seed_index", "seed", "arch", "target", "model_kind", "scheme", "t_max",
                "params", "halt_head_params", "d_model", "d_ff", "epochs", "n_samples", "batch_size", "lr", "final_loss",
                "train_seconds", "eval_seconds", "total_seconds", "train_device", "eval_device", "checkpoint_loaded",
            ],
        )
        if halting_rows:
            hfields = [
                "run_id", "condition_id", "seed_index", "seed", "scheme", "threshold", "t_max", "beta", "aux_lambda",
                "lambda_h", "final_ce_weight", "params", "params_base", "params_halt_head", "split", "n",
                "accuracy", "n_correct", "noncoincident_accuracy", "n_noncoincident", "coincidence_rate_overall",
                "mixture_accuracy", "mean_t_star", "mean_k", "mean_abs_t_star_minus_k", "under_halt_rate",
                "exact_halt_rate", "over_halt_rate", "expected_loops", "halt_entropy_nats",
                "loops_saved_vs_tmax", "oracle_horizon_accuracy_tk", "final_answer_accuracy_t16",
                "mean_no_cache_flops", "mean_kv_cache_flops", "cost_kind_no_cache", "cost_kind_kv_cache",
            ]
            _write_csv(out_dir / "halting_metrics.csv", halting_rows, hfields)
            _write_csv(
                out_dir / "halting_by_k.csv", halting_by_k_rows,
                [
                    "run_id", "condition_id", "seed_index", "scheme", "split", "k", "n", "accuracy",
                    "noncoincident_accuracy", "mixture_accuracy", "mean_t_star", "mean_k", "mean_abs_t_star_minus_k",
                    "under_halt_rate", "exact_halt_rate", "over_halt_rate", "expected_loops",
                    "halt_entropy_nats", "loops_saved_vs_tmax", "mean_no_cache_flops", "mean_kv_cache_flops",
                ],
            )
            _write_csv(
                out_dir / "halting_loop_target_accuracy.csv", halting_loop_rows,
                ["run_id", "condition_id", "seed_index", "scheme", "split", "t", "loop_target_accuracy"],
            )
            hagg_fields = [
                "condition_id", "split", "scheme", "threshold", "t_max", "params", "params_base", "params_halt_head",
                "beta", "aux_lambda", "lambda_h", "final_ce_weight", "n_seeds", "seed_indices", "n",
            ]
            for mk in HALTING_METRIC_KEYS:
                hagg_fields += [f"{mk}_mean", f"{mk}_std", f"{mk}_min", f"{mk}_max"]
            _write_csv(
                out_dir / "halting_aggregates.csv",
                [
                    {
                        **{k: v for k, v in r.items() if not isinstance(v, list)},
                        "seed_indices": "|".join(str(s) for s in r.get("seed_indices", [])),
                    }
                    for r in halting_agg
                ],
                hagg_fields,
            )
            _write_csv(
                out_dir / "halting_by_k_aggregates.csv",
                [
                    {
                        **{k: v for k, v in r.items() if not isinstance(v, list)},
                        "seed_indices": "|".join(str(s) for s in r.get("seed_indices", [])),
                    }
                    for r in halting_by_k_agg
                ],
                ["condition_id", "split", "k", "scheme", "n", "n_seeds", "seed_indices"]
                + [f"{mk}_{stat}" for mk in HALTING_METRIC_KEYS for stat in ("mean", "std", "min", "max")],
            )
            _write_csv(
                out_dir / "halting_loop_target_aggregates.csv",
                [
                    {**{k: v for k, v in r.items() if not isinstance(v, list)}, "seed_indices": "|".join(str(s) for s in r.get("seed_indices", []))}
                    for r in halting_loop_agg
                ],
                [
                    "condition_id", "split", "t", "scheme", "n_seeds", "seed_indices", "loop_target_accuracy_mean",
                    "loop_target_accuracy_std", "loop_target_accuracy_min", "loop_target_accuracy_max",
                ],
            )
        if direct_rows:
            _write_csv(
                out_dir / "direct_metrics.csv", direct_rows,
                [
                    "run_id", "condition_id", "seed_index", "seed", "target", "eval_mode", "params", "split", "n", "t",
                    "is_headline", "accuracy", "noncoincident_accuracy", "n_noncoincident", "coincidence_rate_overall",
                    "mean_no_cache_flops", "mean_kv_cache_flops",
                ],
            )
            _write_csv(
                out_dir / "direct_headline_aggregates.csv",
                [r for r in direct_headline_agg],
                [
                    "condition_id", "split", "t", "eval_mode", "params", "n_seeds", "seed_indices", "accuracy_mean",
                    "accuracy_std", "accuracy_min", "accuracy_max", "noncoincident_accuracy_mean",
                    "noncoincident_accuracy_std", "noncoincident_accuracy_min", "noncoincident_accuracy_max",
                    "no_cache_flops_mean", "kv_cache_flops_mean",
                ],
            )
        if cot_rows:
            _write_csv(
                out_dir / "cot_metrics.csv", cot_rows,
                [
                    "run_id", "condition_id", "seed_index", "seed", "params", "split", "n", "budget", "final_accuracy",
                    "mean_trace_len", "marker_emitted_rate", "forced_marker_rate", "trace_prefix_exact_rate",
                    "trace_full_exact_rate", "trace_step_accuracy_micro", "mean_no_cache_flops", "mean_kv_cache_flops",
                ],
            )
        md = render_summary_md(summary)
        tmp = out_dir / "summary.md.tmp"
        tmp.write_text(md, encoding="utf-8")
        tmp.replace(out_dir / "summary.md")
    return summary


def render_summary_md(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    cs = summary["clean_split"] or {}
    lines: list[str] = []
    lines.append(f"# Phase 3 summary - {meta.get('name')}")
    lines.append("")
    lines.append(f"- Config: `{meta.get('config_path')}`")
    lines.append(f"- Output: `{meta.get('output_dir')}`")
    lines.append(f"- Generated: {meta.get('generated_at')}")
    lines.append(
        f"- Device requested `{meta.get('device_requested')}` -> selected `{meta.get('device_selected')}`; "
        f"total wall time {fmt_seconds(meta.get('total_seconds') or 0.0)}"
    )
    lines.append(f"- Seeds (indices): {meta.get('seeds')}; base seed {meta.get('base_seed')}")
    lines.append(f"- Completed runs: {len({r['run_id'] for r in summary['runs']})}")
    lines.append("")

    # clean split
    lines.append("## Clean table-disjoint data")
    lines.append("")
    if cs:
        lines.append(
            f"- Schema `{cs.get('dataset_schema')}`; pool rule: {cs.get('pool_rule')}"
        )
        lines.append(
            f"- Pool seed {cs.get('pool_seed')}; train pool {cs.get('train_pool_size')} tables "
            f"(sha256 `{str(cs.get('train_pool_sha256'))[:16]}...`), eval pool {cs.get('eval_pool_size')} tables "
            f"(sha256 `{str(cs.get('eval_pool_sha256'))[:16]}...`); pools disjoint."
        )
        sizes = cs.get("sizes", {})
        lines.append("- Sizes: " + ", ".join(f"{s}={sizes.get(s)}" for s in ["train", *SPLITS]))
        for s in SPLITS:
            ru = cs.get("table_reuse", {}).get(s, {})
            lines.append(
                f"- `{s}` k histogram {cs.get('k_histograms', {}).get(s)}; unique tables {ru.get('unique_tables')}, "
                f"unique (table,start) {ru.get('unique_table_start_pairs')}, mean prompts/unique table "
                f"{_fmt_num(ru.get('mean_prompts_per_unique_table'), 3)}, max prompts per table {ru.get('max_prompts_per_table')}"
            )
        ov = cs.get("overlap_counts", {})
        lines.append(f"- Prompt-key overlaps: {ov.get('prompt_key')}; table-ID overlaps: {ov.get('table_id')} (all zero).")
        usage = cs.get("table_pool_usage", {})
        lines.append(
            f"- Pool usage: train pool unused {usage.get('train_pool_unused')}, eval pool unused {usage.get('eval_pool_unused')}; "
            "train tables inside eval pool = 0, eval tables inside train pool = 0."
        )
    else:
        lines.append("Clean-split metadata missing.")
    lines.append("")

    # conditions
    lines.append("## Conditions")
    lines.append("")
    lines.append("| Condition | Arch / kind | Config | Params (base + halt head = total) | t_max / loops |")
    lines.append("|---|---|---|---|---:|")
    seen: set[str] = set()
    for c in meta.get("conditions", []):
        if c["id"] in seen:
            continue
        seen.add(c["id"])
        if c.get("model_kind") == "halting":
            cfg_txt = (
                f"scheme={c.get('scheme')}, beta={c.get('beta')}, aux_lambda={c.get('aux_lambda')}, "
                f"lambda_h={c.get('lambda_h')}, final_ce_weight={c.get('final_ce_weight')}, threshold={c.get('threshold')}"
            )
            params_txt = f"{c.get('params_base')} + {c.get('params_halt_head')} = {c.get('params_total')}"
            tm = c.get("t_max")
        else:
            cfg_txt = (
                f"eval_mode={c.get('eval_mode')}, aux={c.get('aux')}, hrt={c.get('hrt')}"
            )
            params_txt = str(c.get("params"))
            tm = f"{c.get('n_layers')} (headline {c.get('headline_t')})"
        lines.append(f"| {c['id']} | {c.get('arch')} / {c.get('model_kind', 'base')} | {cfg_txt} | {params_txt} | {tm} |")
    lines.append("")

    # halting results
    agg_h = summary["aggregates"]["halting"]
    if agg_h:
        lines.append("## Explicit-k learned halting (hard halt)")
        lines.append("")
        lines.append(
            "Hard-halt inference uses the learned hazards: Ponder = first t with cumulative halting mass >= threshold (fallback T_max); "
            "BCE = first t with sigmoid(hazard_t) >= threshold (fallback T_max); answer = argmax VALUE-class logits z_t at halted step. "
            "No oracle loop schedule is used at inference. Cells show mean +/- sample SD [min, max] across seeds when >1 seed (single seed: plain value). "
            "Non-coincident accuracy excludes examples with t* < k where returning f^{t*}(s) already equals f^k(s); mixture accuracy uses all T_max loops (Ponder only, not saved compute)."
        )
        lines.append("")
        conds_h: list[str] = []
        for r in agg_h:
            if r["condition_id"] not in conds_h:
                conds_h.append(r["condition_id"])
        splits_present = [s for s in SPLITS if any(r["split"] == s for r in agg_h)]
        lookh = {(r["condition_id"], r["split"]): r for r in agg_h}
        for split in splits_present:
            lines.append(f"### Halting - {split}")
            lines.append("")
            lines.append(
                "| Condition | Accuracy | Non-coincident | Mixture | mean t* | mean k | mean abs(t*-k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs T_max | No-cache FLOPs | KV-cache FLOPs* |"
            )
            lines.append("|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
            for cid in conds_h:
                r = lookh.get((cid, split))
                if r is None:
                    continue
                lines.append(
                    f"| {cid} | {_fmt_stat_pct(r, 'accuracy')} | {_fmt_stat_pct(r, 'noncoincident_accuracy')} | "
                    f"{_fmt_stat_pct(r, 'mixture_accuracy')} | {_fmt_stat_num(r, 'mean_t_star')} | "
                    f"{_fmt_stat_num(r, 'mean_k')} | {_fmt_stat_num(r, 'mean_abs_t_star_minus_k')} | "
                    f"{_fmt_stat_pct_plain(r, 'under_halt_rate')} / {_fmt_stat_pct_plain(r, 'exact_halt_rate')} / {_fmt_stat_pct_plain(r, 'over_halt_rate')} | "
                    f"{_fmt_stat_num(r, 'expected_loops')} | {_fmt_stat_num(r, 'halt_entropy_nats')} | "
                    f"{_fmt_stat_pct_plain(r, 'loops_saved_vs_tmax')} | {_fmt_flops(r.get('mean_no_cache_flops_mean'))} | "
                    f"{_fmt_flops(r.get('mean_kv_cache_flops_mean'))} |"
                )
            lines.append("")
            lines.append("\\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. Hard-halt FLOPs include t* block passes, one LM head (Phase 2 convention), and t* halting-head evaluations.")
            lines.append("")

        # by-k headline
        agg_hk = summary["aggregates"]["halting_by_k"]
        if agg_hk:
            lines.append("### Halting - accuracy and loop counts by k (mean over seeds)")
            lines.append("")
            lines.append("Cells: accuracy (raw), or raw / non-coincident when they differ; `t*` is mean halted loops. Full per-k tables in `halting_by_k.csv` / `halting_by_k_aggregates.csv`.")
            lines.append("")
            for split in splits_present:
                ks = sorted({int(r["k"]) for r in agg_hk if r["split"] == split})
                if not ks:
                    continue
                lines.append(f"#### {split} by k")
                lines.append("")
                lines.append("| Condition | " + " | ".join(f"k={k}" for k in ks) + " |")
                lines.append("|---|" + "---:|" * len(ks))
                for cid in conds_h:
                    cells = []
                    for k in ks:
                        r = next((x for x in agg_hk if x["condition_id"] == cid and x["split"] == split and int(x["k"]) == k), None)
                        if r is None:
                            cells.append("-")
                            continue
                        raw = _fmt_stat_pct_plain(r, "accuracy")
                        nc = r.get("noncoincident_accuracy_mean")
                        if nc is not None and r.get("accuracy_mean") is not None and abs(float(nc) - float(r["accuracy_mean"])) > 1e-9:
                            raw += f" / {_fmt_stat_pct_plain(r, 'noncoincident_accuracy')}"
                        if r.get("mean_t_star_mean") is not None:
                            raw += f" (t*={float(r['mean_t_star_mean']):.1f})"
                        cells.append(raw)
                    lines.append(f"| {cid} | " + " | ".join(cells) + " |")
                lines.append("")

        # loop-target accuracy curves
        agg_hl = summary["aggregates"]["halting_loop_target_accuracy"]
        if agg_hl:
            lines.append("### Halting - loop-wise answer accuracy vs hold target x_{min(t,k)} (mean over seeds, IID)")
            lines.append("")
            lines.append("Accuracy of argmax z_t against x_{min(t,k)} at each loop t (training-time readout quality; full curves for all splits in `halting_loop_target_accuracy.csv`).")
            lines.append("")
            ts = sorted({int(r["t"]) for r in agg_hl if r["split"] == "iid"})
            lines.append("| Condition | " + " | ".join(f"t={t}" for t in ts) + " |")
            lines.append("|---|" + "---:|" * len(ts))
            for cid in conds_h:
                cells = []
                for t in ts:
                    r = next((x for x in agg_hl if x["condition_id"] == cid and x["split"] == "iid" and int(x["t"]) == t), None)
                    cells.append(_fmt_pct(r["loop_target_accuracy_mean"]) if r else "-")
                lines.append(f"| {cid} | " + " | ".join(cells) + " |")
            lines.append("")

    # baseline direct headline
    agg_d = summary["aggregates"]["direct_headline"]
    if agg_d:
        lines.append("## Clean-split baselines - direct headline accuracy")
        lines.append("")
        lines.append("Headline t: `k` = adaptive k loops per example (oracle horizon, raw = non-coincident); integer = fixed loops/blocks. Mean +/- SD [min, max] over seeds.")
        lines.append("")
        lines.append("| Condition | t | Params | IID raw | IID non-coinc | OOD_MID raw | OOD_MID non-coinc | OOD_LONG raw | OOD_LONG non-coinc | IID no-cache FLOPs |")
        lines.append("|---|---:|---:|---|---|---|---|---|---|---:|")
        conds_d: list[str] = []
        for r in agg_d:
            if r["condition_id"] not in conds_d:
                conds_d.append(r["condition_id"])
        lookd = {(r["condition_id"], r["split"]): r for r in agg_d}

        def _cell(rec: dict[str, Any] | None, key: str = "accuracy") -> str:
            if rec is None or rec.get(f"{key}_mean") is None:
                return "-"
            n = int(rec.get("n_seeds", 1) or 1)
            if n > 1:
                return (
                    f"{100.0 * float(rec[f'{key}_mean']):.1f} +/- {100.0 * float(rec.get(f'{key}_std', 0.0)):.1f}% "
                    f"[{100.0 * float(rec[f'{key}_min']):.1f}, {100.0 * float(rec[f'{key}_max']):.1f}]"
                )
            return f"{100.0 * float(rec[f'{key}_mean']):.1f}%"

        for cid in conds_d:
            iid = lookd.get((cid, "iid"))
            mid = lookd.get((cid, "ood_mid"))
            lng = lookd.get((cid, "ood_long"))
            anyr = iid or mid or lng
            if anyr is None:
                continue
            lines.append(
                f"| {cid} | {anyr['t']} | {anyr['params']} | {_cell(iid)} | {_cell(iid, 'noncoincident_accuracy')} | "
                f"{_cell(mid)} | {_cell(mid, 'noncoincident_accuracy')} | {_cell(lng)} | {_cell(lng, 'noncoincident_accuracy')} | "
                f"{_fmt_flops(iid['no_cache_flops_mean'] if iid else None)} |"
            )
        lines.append("")
        lines.append("Full fixed-t sweep rows for baselines are in `direct_metrics.csv` (per run) and `summary.json -> direct_rows`; `direct_headline_aggregates.csv` has the multi-seed headline aggregates.")
        lines.append("")

    # baseline CoT
    agg_c = summary["aggregates"]["cot"]
    if agg_c:
        lines.append("## Clean-split baselines - CoT (by trace budget)")
        lines.append("")
        lines.append("Cells: final accuracy mean [min, max] across seeds (single seed: plain mean); full mean/SD/range for all metrics in `cot_metrics.csv` / `summary.json -> aggregates.cot`.")
        lines.append("")
        conds_c: list[str] = []
        for r in agg_c:
            if r["condition_id"] not in conds_c:
                conds_c.append(r["condition_id"])
        budgets = sorted({int(r["budget"]) for r in agg_c})
        lookc = {(r["condition_id"], r["split"], int(r["budget"])): r for r in agg_c}
        lines.append("| Condition | T | IID final | OOD_MID final | OOD_LONG final | IID trace len | IID prefix exact | IID step acc | IID FLOPs no-cache / KV* |")
        lines.append("|---|---:|---|---|---|---:|---:|---:|---:|")
        for cid in conds_c:
            for b in budgets:
                cells = []
                for split in SPLITS:
                    r = lookc.get((cid, split, b))
                    if r is None or r.get("final_accuracy_mean") is None:
                        cells.append("-")
                    else:
                        txt = f"{100.0 * float(r['final_accuracy_mean']):.1f}%"
                        if int(r.get("n_seeds", 1) or 1) > 1 and r.get("final_accuracy_min") is not None:
                            txt += f" [{100.0 * float(r['final_accuracy_min']):.1f}, {100.0 * float(r['final_accuracy_max']):.1f}]"
                        cells.append(txt)
                ri = lookc.get((cid, "iid", b))
                if ri:
                    step = _fmt_pct(ri.get("trace_step_accuracy_micro_mean"))
                    lines.append(
                        f"| {cid} | {b} | {cells[0]} | {cells[1]} | {cells[2]} | {_fmt_num(ri.get('mean_trace_len_mean'), 2)} | "
                        f"{_fmt_pct(ri.get('trace_prefix_exact_rate_mean'))} | {step} | "
                        f"{_fmt_flops(ri.get('mean_no_cache_flops_mean'))} / {_fmt_flops(ri.get('mean_kv_cache_flops_mean'))} |"
                    )
                else:
                    lines.append(f"| {cid} | {b} | {cells[0]} | {cells[1]} | {cells[2]} | - | - | - | - |")
        lines.append("")
        lines.append("\\* KV-cache FLOPs are analytic hypotheticals, not implemented runtime.")
        lines.append("")

    # cost conventions
    lines.append("## Cost conventions")
    lines.append("")
    for k, v in summary["meta"].get("cost_conventions", {}).items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")

    # training summary
    if summary["runs"]:
        lines.append("## Training summary")
        lines.append("")
        lines.append("| Run | Kind | Samples | Epochs | Final loss | Train s | Eval s | Device |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for r in summary["runs"]:
            fl = r.get("final_loss")
            ts = r.get("train_seconds")
            es = r.get("eval_seconds")
            lines.append(
                f"| {r['run_id']} | {r.get('model_kind')} | {r.get('n_samples')} | {r.get('epochs')} | "
                f"{fl:.4f} | {ts:.1f} | {es:.1f} | {r.get('eval_device')} |"
                if fl is not None and ts is not None and es is not None
                else f"| {r['run_id']} | {r.get('model_kind')} | {r.get('n_samples')} | {r.get('epochs')} | - | - | - | {r.get('eval_device')} |"
            )
        lines.append("")

    # schema
    lines.append("## Output files and summary schema")
    lines.append("")
    lines.append("- `summary.json` (`phase3-summary-v1`): `meta` (config, device, wall time, conditions, clean split, cost conventions), `clean_split`, `runs`, `halting_rows` (per-run x split), `halting_by_k_rows`, `halting_loop_target_rows`, `direct_rows` (baselines), `cot_rows` (baselines), `aggregates` (`halting`, `halting_by_k`, `halting_loop_target_accuracy`, `direct_headline`, `cot`; each with mean, SD, min, max, n_seeds and values where useful), `aggregates_schema`.")
    lines.append("- CSVs: `training_runs.csv`, `halting_metrics.csv`, `halting_by_k.csv`, `halting_loop_target_accuracy.csv`, `halting_aggregates.csv`, `halting_by_k_aggregates.csv`, `halting_loop_target_aggregates.csv`; baseline CSVs `direct_metrics.csv`, `direct_headline_aggregates.csv`, `cot_metrics.csv` when baselines are present.")
    lines.append("- Per-run artifacts: `conditions/<run_id>.{json,npz}`, `checkpoints/<run_id>.pt`, `data/{train,iid,ood_mid,ood_long}.npz` + `data/split_meta.json` (clean table-disjoint metadata), `run_meta.json`, `run_timings.json`, `run.log`.")
    lines.append("")

    # caveats
    lines.append("## Caveats / notes")
    lines.append("")
    lines.append("- Clean table-disjoint split: train prompts use only train-pool tables; IID/OOD_MID/OOD_LONG use only disjoint eval-pool tables; prompt keys `(table_id,start,k)` are unique with zero overlap; eval splits are identical across train sizes and a smaller train set is a prefix of a larger one.")
    lines.append("- Halting training uses oracle information: PonderNet-style schemes use the final VALUE target and optional loop-wise oracle iterates `x_{min(t,k)}`; Halt-BCE uses loop-wise oracle iterates and halt labels `1[t=k]`. No oracle loop schedule is supplied at inference; only learned hazards + threshold decide t*.")
    lines.append("- Answer logits z_t are restricted to the 6 VALUE classes; inference emits argmax over those classes at the halted step. Ponder mixture accuracy uses all T_max loops and is reported separately (not saved compute); BCE has no mixture prediction.")
    lines.append("- Non-coincident accuracy for halting uses each example's actual t*: examples with t* < k are excluded when f^{t*}(s) = f^k(s); raw accuracy includes them.")
    lines.append("- Halting-head cost is included analytically as t* halting-head evaluations at QUERY; base block/head costs follow Phase 2 conventions. KV-cache numbers are optimistic analytic hypotheticals, not implemented runtime.")
    lines.append("- n=3 is descriptive; use ranges/SDs rather than significance claims. Baseline conditions on the clean split are retrained, not reused from Phase 2.")
    lines.append("")
    return "\n".join(lines) + "\n"


def summarize_output_dir(cfg: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    return build_summary(cfg, out_dir, write=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rebuild Phase 3 summary files from existing artifacts.")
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
