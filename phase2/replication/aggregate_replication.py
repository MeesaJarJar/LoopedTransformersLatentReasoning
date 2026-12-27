"""Aggregate the official coloring/diversity run and two replication seeds.

Inputs (read-only):
  results/default/                          seed 20261226 (official, Phase 1)
  results/phase2/replication/seed_20261227/ seed 20261227 (replication)
  results/phase2/replication/seed_20261228/ seed 20261228 (replication)

Outputs (written under results/phase2/replication/):
  replication_summary.json / replication_summary.md
  coloring_replication.csv
  cost_ratios_no_cache.csv
  cost_curves_no_cache.csv
  diversity_replication.csv
  probes_replication.csv

Run from the project root:
  D:\\python312\\python.exe -m phase2.replication.aggregate_replication
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.exp_coloring import EXP_DIR as EXP2_DIR  # noqa: E402
from src.exp_diversity import EXP_DIR as EXP3_DIR, diversity_rows  # noqa: E402
from src.summarize import TARGETS, interpolate_flops_at_validity  # noqa: E402

# src/summarize.py names ratios with a "_flops_ratio" suffix; internal names are shorter.
OFFICIAL_RATIO_KEY_MAP = {
    "cot_over_looped_flops_ratio": "cot_over_looped",
    "cot_over_std_c_flops_ratio": "cot_over_std_c",
    "std_c_over_looped_flops_ratio": "std_c_over_looped",
}

DEFAULT_OUT = REPO_ROOT / "results" / "phase2" / "replication"

SEED_SPECS: list[dict[str, Any]] = [
    {
        "seed": 20261226,
        "label": "official",
        "dir": REPO_ROOT / "results" / "default",
        "config": REPO_ROOT / "configs" / "default.json",
    },
    {
        "seed": 20261227,
        "label": "replication",
        "dir": REPO_ROOT / "results" / "phase2" / "replication" / "seed_20261227",
        "config": REPO_ROOT / "phase2" / "replication" / "configs" / "replication_seed_20261227.json",
    },
    {
        "seed": 20261228,
        "label": "replication",
        "dir": REPO_ROOT / "results" / "phase2" / "replication" / "seed_20261228",
        "config": REPO_ROOT / "phase2" / "replication" / "configs" / "replication_seed_20261228.json",
    },
]

COLORING_ROW_ORDER = [
    "looped_r1", "looped_r2", "looped_r4", "looped_r8",
    "std_c_r1", "std_c_r2", "std_c_r4", "std_c_r8",
    "std_p",
    "cot_std_c_r8__T0", "cot_std_c_r8__T8", "cot_std_c_r8__T16",
    "cot_std_c_r8__T32", "cot_std_c_r8__T64",
]

DIVERSITY_METRICS = [
    "raw_valid_rate",
    "frac_graphs_reached_target",
    "unique_valid_mean_given_valid",
    "coverage_mean_given_valid",
    "entropy_norm_mean_given_valid",
    "mean_flops_per_valid_answer",
    # extra context (not part of the six headline metrics)
    "mean_inference_flops",
    "frac_graphs_with_any_valid",
    "valid_target_fraction_collected",
    "mean_trace_len",
]
PROBE_METRICS = ["validity_auroc", "validity_accuracy", "violated_edge_macro_ap", "validity_ap"]
PROBE_COUNT_FIELDS = ["n_candidates", "n_train", "n_test"]

CAVEATS = [
    "n=3 training seeds (20261226 official, 20261227 and 20261228 replication). Means, ranges and SDs are descriptive summaries of three runs, not high-powered confidence intervals. SD is the sample standard deviation across seeds (ddof=1).",
    "Each seed's coloring dataset is regenerated with that seed: src.tasks_coloring.build_coloring_datasets uses seed+22000 for the train/val/test split (12,000/500/1,000 graphs per seed), and src.exp_coloring uses train_seed=seed+600. Per-seed splits therefore differ, so the SD/range across seeds includes data-sampling variance as well as training-seed variance (initialisation and minibatch order). Direct training is deterministic given data/init and evaluation is greedy, but direct rows need not be identical across seeds because the data splits and initialisation/order differ; CoT rows can additionally vary through path-dependent greedy decoding. Whether the observed FLOPs rows were identical across seeds is recorded per row.",
    "Cost ratios use the Phase 1 analytic no-KV-cache inference-FLOPs counter (src/flops.py) and the same lowest-compute / linear-validity-vs-log10-FLOPs interpolation as src/summarize.py, with no extrapolation. At 50% the direct curves may return the lowest evaluated compute point (a boundary value, not an interior interpolation). Analytic matmul counts are not wall-clock, energy or production-LLM costs.",
    "Diversity metrics remain conditional on the fixed-valid-sample protocol (first K=8 valid draws per graph, fewer if not enough; means over graphs with >=1 valid sample; normalised entropy depends on how many valid draws were collected). Raw validity and reach-K are not matched across rows, each row uses its own deterministic sampling seed derived from the cfg seed, and graphs have at most 12 canonical solutions. These are not open-ended novelty/creativity measures.",
    "Toy probes use controlled, non-balanced candidates, a single final-layer hidden state after the complete candidate answer, graph-level 70/30 splits, and oracle-trace prefixes for CoT. Probe candidate counts vary by seed because each seed's coloring dataset is regenerated with that seed, changing the 200 selected test graphs (and hence the candidate set); per-seed counts are recorded per row (n_train + n_test = n_candidates). They are not internal-state or online monitoring evaluations.",
    "The CoT baseline is an 8-layer standard model trained with oracle DFS traces; the cost gap partly reflects that baseline choice. Phase 1 no-KV-cache ratios are implementation-specific and inflated relative to KV-cached decoding; see kv_sensitivity.md for the optimistic analytic KV-cache sensitivity.",
]


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def _stats(values: list[float], seed_keys: list[int] | None = None) -> dict[str, Any]:
    """Descriptive stats across seeds; SD is sample SD (ddof=1 when n>=2)."""
    vals = [float(v) for v in values]
    n = len(vals)
    arr = np.asarray(vals, dtype=np.float64)
    out: dict[str, Any] = {
        "mean": float(arr.mean()) if n else None,
        "min": float(arr.min()) if n else None,
        "max": float(arr.max()) if n else None,
        "range": float(arr.max() - arr.min()) if n else None,
        "sd": float(arr.std(ddof=1)) if n >= 2 else None,
        "n": n,
    }
    if seed_keys is not None:
        out["per_seed"] = {str(k): v for k, v in zip(seed_keys, vals)}
    return out


def _all_equal(values: list[float], tol: float = 1e-12) -> bool:
    if not values:
        return True
    lo, hi = min(values), max(values)
    return abs(hi - lo) <= tol * max(1.0, abs(lo), abs(hi))


def _load_seed_coloring(seed_dir: Path) -> dict[str, dict[str, Any]]:
    exp_dir = seed_dir / EXP2_DIR
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(exp_dir.glob("*.json")):
        if p.name in {"dataset_meta.json", "param_match.json"}:
            continue
        data = _read_json(p)
        if isinstance(data, dict) and data.get("experiment") == EXP2_DIR and "condition" in data:
            out[str(data["condition"])] = data
    return out


def _flatten_coloring_rows(results: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for cond, r in results.items():
        ev = r["eval"]
        base = {
            "condition": cond,
            "kind": r["kind"],
            "mode": r["mode"],
            "params": r["params"],
            "num_blocks": r["num_blocks"],
            "loops": r.get("loops"),
        }
        if ev.get("direct"):
            d = ev["direct"]
            rows[cond] = {
                **base,
                "budget": None,
                "n": d["n"],
                "n_valid": d["n_valid"],
                "valid_rate": d["valid_rate"],
                "mean_inference_flops": d["mean_inference_flops"],
                "mean_violated_edges": d.get("mean_violated_edges"),
                "mean_trace_len": None,
                "marker_emitted_rate": None,
                "forced_marker_rate": None,
            }
        for bkey, b in sorted(ev.get("budgets", {}).items(), key=lambda kv: int(kv[0])):
            row_id = f"{cond}__T{int(b['budget'])}"
            rows[row_id] = {
                **base,
                "budget": int(b["budget"]),
                "n": b["n"],
                "n_valid": b["n_valid"],
                "valid_rate": b["valid_rate"],
                "mean_inference_flops": b["mean_inference_flops"],
                "mean_violated_edges": b.get("mean_violated_edges"),
                "mean_trace_len": b.get("mean_trace_len"),
                "marker_emitted_rate": b.get("marker_emitted_rate"),
                "forced_marker_rate": b.get("forced_marker_rate"),
            }
    return rows


def _curve_points_from_rows(
    rows: dict[str, dict[str, Any]],
    *,
    cost_key: str = "mean_inference_flops",
) -> dict[str, list[dict[str, Any]]]:
    """Build looped / std_c / cot point lists from row dicts keyed by row_id."""
    curve: dict[str, list[dict[str, Any]]] = {"looped": [], "std_c": [], "cot": []}
    for row in rows.values():
        kind = row["kind"]
        if kind == "looped":
            curve["looped"].append(
                {
                    "label": f"looped_r{row['loops']}",
                    "mean_inference_flops": row[cost_key],
                    "valid_rate": row["valid_rate"],
                }
            )
        elif kind == "std_c":
            curve["std_c"].append(
                {
                    "label": f"std_c_r{row['num_blocks']}",
                    "mean_inference_flops": row[cost_key],
                    "valid_rate": row["valid_rate"],
                }
            )
        elif kind == "cot":
            curve["cot"].append(
                {
                    "label": f"cot_T{row['budget']}",
                    "mean_inference_flops": row[cost_key],
                    "valid_rate": row["valid_rate"],
                }
            )
    return curve


def _cost_from_points(curves: dict[str, list[dict[str, Any]]], targets: tuple[float, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"targets": {}}
    for t in targets:
        tkey = f"{int(round(t * 100))}pct"
        looped = interpolate_flops_at_validity(curves["looped"], t)
        std_c = interpolate_flops_at_validity(curves["std_c"], t)
        cot = interpolate_flops_at_validity(curves["cot"], t)
        ratios: dict[str, float] = {}
        if looped.get("reached") and cot.get("reached") and looped["flops"] and cot["flops"]:
            ratios["cot_over_looped"] = float(cot["flops"] / looped["flops"])
        if std_c.get("reached") and cot.get("reached") and std_c["flops"] and cot["flops"]:
            ratios["cot_over_std_c"] = float(cot["flops"] / std_c["flops"])
        if looped.get("reached") and std_c.get("reached") and looped["flops"] and std_c["flops"]:
            ratios["std_c_over_looped"] = float(std_c["flops"] / looped["flops"])
        out["targets"][tkey] = {
            "target": t,
            "looped": looped,
            "std_c": std_c,
            "cot": cot,
            "ratios": ratios,
        }
    out["note"] = (
        "Same interpolation as src/summarize.py (interpolate_flops_at_validity): sort points by FLOPs ascending, "
        "take the first point with validity >= target (lowest_compute_point if it is the first point), otherwise "
        "linearly interpolate validity in log10(FLOPs) between the bracketing points. No extrapolation; unreached "
        "targets are reported as reached=false."
    )
    return out


def _verify_official_no_cache(
    official_rows: dict[str, dict[str, Any]],
    official_summary: dict[str, Any],
    targets: tuple[float, ...] = TARGETS,
) -> dict[str, Any]:
    """Recompute official-seed no-cache interpolation and compare to results/default/summary.json."""
    official_cost = official_summary["coloring"]["cost_interpolation"]["targets"]
    curves = _curve_points_from_rows(official_rows)
    recomputed = _cost_from_points(curves, targets)
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    checks: list[dict[str, Any]] = []
    for t in targets:
        tkey = f"{int(round(t * 100))}pct"
        ref = official_cost[tkey]
        got = recomputed["targets"][tkey]
        for curve_name in ("looped", "std_c", "cot"):
            for field in ("reached", "flops", "method"):
                rv = ref[curve_name].get(field)
                gv = got[curve_name].get(field)
                if field == "reached":
                    ok = bool(rv) == bool(gv)
                    diff = 0.0 if ok else float("inf")
                elif field == "flops":
                    if rv is None or gv is None:
                        ok = rv is None and gv is None
                        diff = 0.0 if ok else float("inf")
                    else:
                        diff = abs(float(rv) - float(gv))
                        rel = diff / max(1e-30, abs(float(rv)))
                        max_abs_diff = max(max_abs_diff, diff)
                        max_rel_diff = max(max_rel_diff, rel)
                        ok = math.isclose(float(rv), float(gv), rel_tol=1e-12, abs_tol=1e-9)
                else:
                    ok = rv == gv
                    diff = 0.0
                checks.append(
                    {
                        "target": tkey,
                        "curve": curve_name,
                        "field": field,
                        "reference": rv,
                        "recomputed": gv,
                        "ok": bool(ok),
                    }
                )
                if not ok:
                    raise AssertionError(
                        f"Official no-cache interpolation mismatch at {tkey}/{curve_name}/{field}: ref={rv!r} got={gv!r}"
                    )
        ref_ratios = ref.get("ratios", {})
        got_ratios = got.get("ratios", {})
        unknown = [k for k in ref_ratios if k not in OFFICIAL_RATIO_KEY_MAP]
        if unknown:
            raise AssertionError(f"Unmapped official ratio keys at {tkey}: {unknown}")
        if set(OFFICIAL_RATIO_KEY_MAP[k] for k in ref_ratios) != set(got_ratios):
            raise AssertionError(f"Official ratio key mismatch at {tkey}: ref={sorted(ref_ratios)} got={sorted(got_ratios)}")
        for rkey, rv in ref_ratios.items():
            internal = OFFICIAL_RATIO_KEY_MAP[rkey]
            gv = got_ratios.get(internal)
            if gv is None:
                raise AssertionError(f"Missing official ratio {tkey}/{rkey}")
            diff = abs(float(rv) - float(gv))
            rel = diff / max(1e-30, abs(float(rv)))
            max_abs_diff = max(max_abs_diff, diff)
            max_rel_diff = max(max_rel_diff, rel)
            ok = math.isclose(float(rv), float(gv), rel_tol=1e-12, abs_tol=1e-9)
            checks.append(
                {
                    "target": tkey,
                    "curve": "ratios",
                    "field": rkey,
                    "internal_name": internal,
                    "reference": rv,
                    "recomputed": gv,
                    "ok": bool(ok),
                }
            )
            if not ok:
                raise AssertionError(f"Official no-cache ratio mismatch at {tkey}/{rkey}: ref={rv!r} got={gv!r}")
    return {
        "passed": True,
        "reference_file": "results/default/summary.json#coloring.cost_interpolation.targets",
        "n_checks": len(checks),
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "checks": checks,
    }


def _load_side(seed_dir: Path, row_ids: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    div_dir = seed_dir / EXP3_DIR / "diversity"
    probe_dir = seed_dir / EXP3_DIR / "probes"
    div: dict[str, dict[str, Any]] = {}
    probes: dict[str, dict[str, Any]] = {}
    for p in sorted(div_dir.glob("*.json")):
        d = _read_json(p)
        m = d.get("metrics", {})
        if m:
            div[str(m.get("row_id", p.stem))] = m
    for p in sorted(probe_dir.glob("*.json")):
        pr = _read_json(p)
        if "validity" in pr:
            probes[str(pr.get("row_id", p.stem))] = pr
    missing_div = [r for r in row_ids if r not in div]
    missing_pr = [r for r in row_ids if r not in probes]
    if missing_div:
        raise FileNotFoundError(f"Missing diversity rows in {div_dir}: {missing_div}")
    if missing_pr:
        raise FileNotFoundError(f"Missing probe rows in {probe_dir}: {missing_pr}")
    return div, probes


def _probe_flat(pr: dict[str, Any]) -> dict[str, Any]:
    vp = pr.get("validity") or {}
    ve = pr.get("violated_edges") or {}
    return {
        "row_id": pr.get("row_id"),
        "condition": pr.get("condition"),
        "kind": pr.get("kind"),
        "mode": pr.get("mode"),
        "loops": pr.get("loops"),
        "budget": pr.get("budget"),
        "n_candidates": pr.get("n_candidates"),
        "n_train": pr.get("n_train"),
        "n_test": pr.get("n_test"),
        "validity_auroc": vp.get("auroc"),
        "validity_accuracy": vp.get("accuracy"),
        "validity_ap": vp.get("average_precision"),
        "violated_edges_n": ve.get("n_edges_evaluated"),
        "violated_edge_macro_ap": ve.get("macro_average_precision"),
        "violated_edge_macro_auroc": ve.get("macro_auroc"),
    }


def _seed_meta(spec: dict[str, Any]) -> dict[str, Any]:
    seed_dir = Path(spec["dir"])
    meta: dict[str, Any] = {
        "seed": spec["seed"],
        "label": spec["label"],
        "dir": str(seed_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "config": str(Path(spec["config"]).relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    run_meta_p = seed_dir / "run_meta.json"
    if run_meta_p.exists():
        rm = _read_json(run_meta_p)
        meta["run_meta"] = rm
        meta["resolved_device"] = rm.get("resolved_device")
        meta["device_info"] = rm.get("device_info")
    timings_p = seed_dir / "run_timings.json"
    if timings_p.exists():
        meta["timings_seconds"] = _read_json(timings_p)
    wall_p = seed_dir / "wall_time.txt"
    if wall_p.exists():
        meta["wall_time_txt"] = wall_p.read_text(encoding="utf-8").strip()
    log_p = seed_dir / "run.log"
    if log_p.exists():
        text = log_p.read_text(encoding="utf-8", errors="replace")
        meta["oom_event_count"] = text.count("[oom]")
        meta["log_has_oom"] = "[oom]" in text
        meta["log_cpu_fallback_mentions"] = text.count("using CPU")
    # Per-condition training devices/timings from coloring JSONs.
    results = _load_seed_coloring(seed_dir)
    meta["coloring_condition_devices"] = {c: r.get("device") for c, r in results.items()}
    meta["coloring_conditions_all_cuda"] = all(r.get("device") == "cuda" for r in results.values()) if results else False
    meta["n_coloring_conditions"] = len(results)
    meta["n_coloring_checkpoints"] = len(list((seed_dir / "checkpoints" / EXP2_DIR).glob("*.pt")))
    meta["has_summary_json"] = (seed_dir / "summary.json").exists()
    meta["has_summary_md"] = (seed_dir / "summary.md").exists()
    return meta


def _markdown(summary: dict[str, Any]) -> str:
    def f(x: Any, nd: int = 3) -> str:
        if x is None:
            return "—"
        if isinstance(x, (float, np.floating)):
            if not math.isfinite(float(x)):
                return "—"
            return f"{float(x):.{nd}f}"
        return str(x)

    def fe(x: Any) -> str:
        return "—" if x is None else f"{float(x):.3e}"

    def fr(stat: dict[str, Any], nd: int = 2, fmt: str = "f") -> str:
        if stat is None or stat.get("mean") is None:
            return "—"
        if fmt == "e":
            return f"{float(stat['mean']):.3e} [{float(stat['min']):.3e}, {float(stat['max']):.3e}]"
        return f"{float(stat['mean']):.{nd}f} [{float(stat['min']):.{nd}f}, {float(stat['max']):.{nd}f}]"

    L: list[str] = []
    L.append("# Phase 2 replication summary — coloring (Claims B & C), 3 training seeds")
    L.append("")
    L.append(f"_Generated: {summary['meta']['generated_utc']}_")
    L.append("")
    L.append("## Seeds and runs")
    L.append("")
    L.append("| Seed | Role | Output dir | Device | CUDA free at start (GiB) | Coloring s | Diversity s | Total s | OOM events |")
    L.append("|---:|---|---|---|---:|---:|---:|---:|---:|")
    for s in summary["seeds"]:
        di = s.get("device_info") or {}
        tm = (s.get("timings_seconds") or {}).get("timings_seconds", {})
        L.append(
            f"| {s['seed']} | {s['label']} | `{s['dir']}` | {s.get('resolved_device')} | "
            f"{f(di.get('cuda_free_gb'), 2)} | {f(tm.get('coloring'), 1)} | {f(tm.get('diversity'), 1)} | "
            f"{f((s.get('timings_seconds') or {}).get('total_seconds'), 1)} | {s.get('oom_event_count', '—')} |"
        )
    L.append("")
    L.append("Configs differ from `configs/default.json` only in `name`, `seed`, and `output_dir`; every modeling, training, data and evaluation setting is identical. Replication runs were invoked with `--only diversity --device auto`, which runs coloring first and then diversity/probes (no geometry).")
    L.append("")
    L.append("**Per-seed dataset note:** each seed's coloring dataset is regenerated with that seed (`src.tasks_coloring.build_coloring_datasets(cfg, seed)` uses `seed + 22000` for the train/val/test split, and `src.exp_coloring` uses `train_seed = seed + 600`). Per-seed splits therefore differ (12,000/500/1,000 train/val/test graphs per seed), and the SD/range across seeds includes data-sampling variance as well as training-seed variance (initialisation and minibatch order). This also changes the 200 selected test graphs and hence probe candidate counts per seed.")
    L.append("")
    L.append("## Caveats")
    L.append("")
    for c in summary["caveats"]:
        L.append(f"- {c}")
    L.append("")

    # Coloring
    L.append("## Coloring validity and inference FLOPs (mean [min, max] across 3 seeds)")
    L.append("")
    L.append("Per-seed validity is shown as `seed1 / seed2 / seed3` (in seed order below); SD is sample SD across seeds.")
    L.append("")
    seed_order = [str(s["seed"]) for s in summary["seeds"]]
    L.append(f"Seeds in order: {', '.join(seed_order)}.")
    L.append("")
    L.append("| Row | Kind | Budget | Params | Valid mean [min, max] | Per-seed validity | SD | Mean inf. FLOPs (no KV cache) | FLOPs identical? |")
    L.append("|---|---|---:|---:|---:|---|---:|---:|---|")
    for row in summary["coloring"]["rows"]:
        v = row["metrics"]["valid_rate"]
        fl = row["metrics"]["mean_inference_flops"]
        per_seed_v = " / ".join(f(v["per_seed"][k], 3) for k in seed_order)
        b = "—" if row["budget"] is None else str(row["budget"])
        L.append(
            f"| {row['row_id']} | {row['kind']} | {b} | {row['params']:,} | {fr(v, 3)} | {per_seed_v} | "
            f"{f(v['sd'], 4)} | {fe(fl['mean'])} | {'yes' if fl['identical_across_seeds'] else 'no'} |"
        )
    L.append("")
    L.append("Observed across these 3 seeds: direct FLOPs are identical (fixed architecture and greedy 6-token path) and direct training is deterministic given data/init, but direct validity rows differ because each seed uses a different coloring train/test split (seed+22000); CoT rows also vary in validity, trace path/cost at T=32–64, diversity and probes.")
    L.append("")
    L.append("CoT trace / marker diagnostics (mean across seeds; per-seed details in JSON):")
    L.append("")
    L.append("| Row | Mean trace len | Marker emitted rate | Forced marker rate |")
    L.append("|---|---:|---:|---:|")
    for row in summary["coloring"]["rows"]:
        if row["kind"] != "cot":
            continue
        m = row["metrics"]
        L.append(
            f"| {row['row_id']} | {fr(m['mean_trace_len'], 2)} | {fr(m['marker_emitted_rate'], 3)} | {fr(m['forced_marker_rate'], 3)} |"
        )
    L.append("")

    # Cost
    cost = summary["cost_interpolation_no_cache"]
    L.append("## Cost at matched validity — no-KV-cache FLOPs (Phase 1 convention)")
    L.append("")
    L.append("Per-seed interpolation uses the same method as `src/summarize.py` (lowest compute reaching target, else linear validity vs log10 FLOPs; no extrapolation). `Aggregate curve` interpolates the 3-seed mean validity curve against the 3-seed mean FLOPs curve. Official-seed values were verified against `results/default/summary.json` before aggregation.")
    L.append("")
    L.append("| Target | Seed | Looped FLOPs | Std_c FLOPs | CoT FLOPs | CoT / Looped | CoT / Std_c | Std_c / Looped |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tkey, entry in cost["targets"].items():
        for seed in seed_order:
            ps = entry["per_seed"][seed]
            L.append(
                f"| {tkey} | {seed} | {fe(ps['looped_flops'])} | {fe(ps['std_c_flops'])} | {fe(ps['cot_flops'])} | "
                f"{f(ps['ratios'].get('cot_over_looped'), 2)} | {f(ps['ratios'].get('cot_over_std_c'), 2)} | "
                f"{f(ps['ratios'].get('std_c_over_looped'), 3)} |"
            )
        ag = entry["aggregate_curve"]
        L.append(
            f"| {tkey} | **3-seed mean curve** | {fe(ag['looped']['flops'])} | {fe(ag['std_c']['flops'])} | {fe(ag['cot']['flops'])} | "
            f"{f(ag['ratios'].get('cot_over_looped'), 2)} | {f(ag['ratios'].get('cot_over_std_c'), 2)} | "
            f"{f(ag['ratios'].get('std_c_over_looped'), 3)} |"
        )
    L.append("")
    L.append("Ratio summaries across seeds (mean [min, max]):")
    L.append("")
    L.append("| Target | Ratio | Mean [min, max] | SD | 3-seed mean curve | Bracketing rows (per seed; CoT brackets for cot ratios, looped brackets for std_c/looped) |")
    L.append("|---:|---|---:|---:|---:|---|")
    for tkey, entry in cost["targets"].items():
        for rname in ("cot_over_looped", "cot_over_std_c", "std_c_over_looped"):
            st = entry["ratios_summary"].get(rname)
            br = entry["bracketing_per_seed"]
            br_s = "; ".join(
                f"{seed}: {br[seed]['cot'][0]}–{br[seed]['cot'][1]}" if rname.startswith("cot") else
                f"{seed}: {br[seed]['looped'][0]}–{br[seed]['looped'][1]}"
                for seed in seed_order
            )
            L.append(
                f"| {tkey} | {rname} | {fr(st, 2)} | {f(st['sd'], 2)} | {f(entry['aggregate_curve']['ratios'].get(rname), 2)} | {br_s} |"
            )
    L.append("")

    # Diversity
    L.append("## Diversity (11 rows; 3-seed mean [min, max])")
    L.append("")
    L.append("Fixed-valid-sample protocol: 200 graphs x 64 temperature-1 samples, first K=8 valid draws per graph (or all valid draws if fewer). Conditional metrics average over graphs with at least one valid sample.")
    L.append("")
    L.append("| Row | Raw valid | Reach K=8 | Unique valid (given valid) | Coverage (given valid) | Norm. entropy (given valid) | FLOPs per valid answer |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary["diversity"]["rows"]:
        m = row["metrics"]
        L.append(
            f"| {row['row_id']} | {fr(m['raw_valid_rate'], 3)} | {fr(m['frac_graphs_reached_target'], 3)} | "
            f"{fr(m['unique_valid_mean_given_valid'], 2)} | {fr(m['coverage_mean_given_valid'], 3)} | "
            f"{fr(m['entropy_norm_mean_given_valid'], 3)} | {fr(m['mean_flops_per_valid_answer'], 3, fmt='e')} |"
        )
    L.append("")
    L.append("Per-seed diversity values and SDs are in `replication_summary.json` and `diversity_replication.csv`.")
    L.append("")

    # Probes
    L.append("## Toy linear probes (3-seed mean [min, max])")
    L.append("")
    cnt_note = summary["probes"].get("counts_note", "")
    if cnt_note:
        L.append(cnt_note)
        L.append("")
    L.append("| Row | Validity AUROC | Validity accuracy | Violated-edge macro AP | Counts per seed: candidates (train/test) |")
    L.append("|---|---:|---:|---:|---|")
    for row in summary["probes"]["rows"]:
        m = row["metrics"]
        cnt = row.get("counts", {})
        if cnt:
            cnt_s = " / ".join(
                f"{int(cnt['n_candidates']['per_seed'][s])} ({int(cnt['n_train']['per_seed'][s])}/{int(cnt['n_test']['per_seed'][s])})"
                for s in seed_order
            )
        else:
            cnt_s = "—"
        L.append(
            f"| {row['row_id']} | {fr(m['validity_auroc'], 3)} | {fr(m['validity_accuracy'], 3)} | "
            f"{fr(m['violated_edge_macro_ap'], 3)} | {cnt_s} |"
        )
    L.append("")
    L.append(
        "Counts column is in seed order (" + ", ".join(seed_order) + "). Probe candidate counts differ across seeds because each seed's coloring dataset is regenerated with that seed (different split -> different selected test graphs -> different candidate set); within a seed, counts are constant across rows in this run, and n_train + n_test = n_candidates per seed."
    )
    L.append("")
    L.append("Probe caveats: controlled, non-balanced candidates; final-layer hidden state after the complete candidate answer; graph-level 70/30 split; CoT probes use oracle-trace prefixes, not model-generated traces. Not an online monitor.")
    L.append("")
    L.append("## Files")
    L.append("")
    L.append("- `results/phase2/replication/replication_summary.json` — full per-seed and aggregate numbers, verification record.")
    L.append("- `results/phase2/replication/replication_summary.md` — this file.")
    L.append("- `results/phase2/replication/coloring_replication.csv`, `cost_ratios_no_cache.csv`, `cost_curves_no_cache.csv`, `diversity_replication.csv`, `probes_replication.csv`.")
    L.append("- KV-cache sensitivity: `results/phase2/replication/kv_sensitivity.json` / `.md` (from `phase2/replication/kv_cost_sensitivity.py`).")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)

    seed_order = [int(s["seed"]) for s in SEED_SPECS]
    seeds_meta: list[dict[str, Any]] = []
    coloring_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    coloring_flat_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    div_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    probes_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    summaries_by_seed: dict[int, dict[str, Any]] = {}

    for spec in SEED_SPECS:
        seed = int(spec["seed"])
        seed_dir = Path(spec["dir"])
        if not seed_dir.exists():
            raise FileNotFoundError(f"Seed output directory missing: {seed_dir}")
        seeds_meta.append(_seed_meta(spec))
        res = _load_seed_coloring(seed_dir)
        flat = _flatten_coloring_rows(res)
        coloring_by_seed[seed] = res
        coloring_flat_by_seed[seed] = flat
        summary_p = seed_dir / "summary.json"
        if summary_p.exists():
            summaries_by_seed[seed] = _read_json(summary_p)
        else:
            summaries_by_seed[seed] = None  # type: ignore[assignment]

    for seed in seed_order:
        flat = coloring_flat_by_seed[seed]
        missing = [r for r in COLORING_ROW_ORDER if r not in flat]
        if missing:
            raise FileNotFoundError(f"Seed {seed} missing coloring rows: {missing}")
        extra = [r for r in flat if r not in COLORING_ROW_ORDER]
        if extra:
            raise ValueError(f"Seed {seed} has unexpected coloring rows: {extra}")

    # --- Official verification against results/default/summary.json ---
    official_seed = seed_order[0]
    official_summary = summaries_by_seed[official_seed]
    if official_summary is None:
        raise FileNotFoundError("results/default/summary.json is required for official verification")
    official_verification = _verify_official_no_cache(coloring_flat_by_seed[official_seed], official_summary)

    # Also cross-check every seed's own summary.json interpolation, when present.
    summary_cross_checks: dict[str, Any] = {}
    for seed in seed_order:
        s = summaries_by_seed[seed]
        if s is None:
            summary_cross_checks[str(seed)] = {"present": False}
            continue
        curves = _curve_points_from_rows(coloring_flat_by_seed[seed])
        recomp = _cost_from_points(curves, TARGETS)
        ref_targets = s["coloring"]["cost_interpolation"]["targets"]
        max_diff = 0.0
        for t in TARGETS:
            tkey = f"{int(round(t * 100))}pct"
            for cname in ("looped", "std_c", "cot"):
                rv = ref_targets[tkey][cname]["flops"]
                gv = recomp["targets"][tkey][cname]["flops"]
                if (rv is None) != (gv is None):
                    raise AssertionError(f"Seed {seed} summary interpolation mismatch at {tkey}/{cname}")
                if rv is not None:
                    diff = abs(float(rv) - float(gv))
                    max_diff = max(max_diff, diff)
                    if not math.isclose(float(rv), float(gv), rel_tol=1e-12, abs_tol=1e-9):
                        raise AssertionError(f"Seed {seed} summary interpolation mismatch at {tkey}/{cname}: {rv} vs {gv}")
            for rkey, rv in ref_targets[tkey].get("ratios", {}).items():
                if rkey not in OFFICIAL_RATIO_KEY_MAP:
                    raise AssertionError(f"Unmapped summary ratio key {rkey}")
                gv = recomp["targets"][tkey]["ratios"][OFFICIAL_RATIO_KEY_MAP[rkey]]
                diff = abs(float(rv) - float(gv))
                max_diff = max(max_diff, diff)
                if not math.isclose(float(rv), float(gv), rel_tol=1e-12, abs_tol=1e-9):
                    raise AssertionError(f"Seed {seed} summary ratio mismatch at {tkey}/{rkey}: {rv} vs {gv}")
        summary_cross_checks[str(seed)] = {"present": True, "passed": True, "max_abs_diff": max_diff}

    # --- Coloring aggregation ---
    coloring_rows_out: list[dict[str, Any]] = []
    coloring_metric_cols = [
        "valid_rate", "n_valid", "n", "mean_inference_flops", "mean_violated_edges",
        "mean_trace_len", "marker_emitted_rate", "forced_marker_rate",
    ]
    for row_id in COLORING_ROW_ORDER:
        first = coloring_flat_by_seed[official_seed][row_id]
        metrics_out: dict[str, Any] = {}
        for mname in coloring_metric_cols:
            vals = [coloring_flat_by_seed[seed][row_id].get(mname) for seed in seed_order]
            if all(v is None for v in vals):
                metrics_out[mname] = {"per_seed": {}, "mean": None, "min": None, "max": None, "range": None, "sd": None, "n": 0}
                continue
            if any(v is None for v in vals):
                raise ValueError(f"Metric {mname} partially missing for {row_id}: {vals}")
            st = _stats([float(v) for v in vals], seed_order)
            if mname == "mean_inference_flops":
                st["identical_across_seeds"] = _all_equal([float(v) for v in vals])
            if mname in {"n", "n_valid"}:
                st["per_seed"] = {str(k): int(v) for k, v in zip(seed_order, vals)}
            metrics_out[mname] = st
        coloring_rows_out.append(
            {
                "row_id": row_id,
                "condition": first["condition"],
                "kind": first["kind"],
                "mode": first["mode"],
                "budget": first["budget"],
                "params": first["params"],
                "num_blocks": first["num_blocks"],
                "loops": first["loops"],
                "metrics": metrics_out,
            }
        )

    # --- Cost interpolation: per seed + aggregate 3-seed mean curve + ratios ---
    cost_targets_out: dict[str, Any] = {}
    for t in TARGETS:
        tkey = f"{int(round(t * 100))}pct"
        per_seed_cost: dict[str, Any] = {}
        per_seed_curves: dict[str, Any] = {}
        for seed in seed_order:
            curves = _curve_points_from_rows(coloring_flat_by_seed[seed])
            per_seed_curves[str(seed)] = curves
            cost = _cost_from_points(curves, (t,))["targets"][tkey]
            per_seed_cost[str(seed)] = {
                "looped_flops": cost["looped"].get("flops"),
                "looped_reached": cost["looped"].get("reached"),
                "looped_method": cost["looped"].get("method"),
                "looped_bracketing_labels": cost["looped"].get("bracketing_labels"),
                "std_c_flops": cost["std_c"].get("flops"),
                "std_c_reached": cost["std_c"].get("reached"),
                "std_c_method": cost["std_c"].get("method"),
                "std_c_bracketing_labels": cost["std_c"].get("bracketing_labels"),
                "cot_flops": cost["cot"].get("flops"),
                "cot_reached": cost["cot"].get("reached"),
                "cot_method": cost["cot"].get("method"),
                "cot_bracketing_labels": cost["cot"].get("bracketing_labels"),
                "ratios": cost["ratios"],
            }
        # Aggregate 3-seed-mean curves.
        mean_rows: dict[str, dict[str, Any]] = {}
        for row_id in COLORING_ROW_ORDER:
            first = coloring_flat_by_seed[official_seed][row_id]
            v_st = _stats([float(coloring_flat_by_seed[s][row_id]["valid_rate"]) for s in seed_order])
            f_st = _stats([float(coloring_flat_by_seed[s][row_id]["mean_inference_flops"]) for s in seed_order])
            mean_rows[row_id] = {
                "condition": first["condition"],
                "kind": first["kind"],
                "mode": first["mode"],
                "budget": first["budget"],
                "params": first["params"],
                "num_blocks": first["num_blocks"],
                "loops": first["loops"],
                "valid_rate": v_st["mean"],
                "mean_inference_flops": f_st["mean"],
            }
        mean_curves = _curve_points_from_rows(mean_rows)
        agg = _cost_from_points(mean_curves, (t,))["targets"][tkey]

        ratio_names = ("cot_over_looped", "cot_over_std_c", "std_c_over_looped")
        ratios_summary: dict[str, Any] = {}
        for rname in ratio_names:
            vals = [per_seed_cost[str(s)]["ratios"].get(rname) for s in seed_order]
            if any(v is None for v in vals):
                ratios_summary[rname] = {"per_seed": {str(s): v for s, v in zip(seed_order, vals)}, "mean": None, "min": None, "max": None, "range": None, "sd": None, "n": sum(v is not None for v in vals)}
            else:
                ratios_summary[rname] = _stats([float(v) for v in vals], seed_order)

        bracketing_per_seed = {
            str(s): {
                "looped": per_seed_cost[str(s)]["looped_bracketing_labels"],
                "std_c": per_seed_cost[str(s)]["std_c_bracketing_labels"],
                "cot": per_seed_cost[str(s)]["cot_bracketing_labels"],
            }
            for s in seed_order
        }
        cost_targets_out[tkey] = {
            "target": t,
            "per_seed": per_seed_cost,
            "ratios_summary": ratios_summary,
            "aggregate_curve": {
                "curve_points": mean_curves,
                "looped": agg["looped"],
                "std_c": agg["std_c"],
                "cot": agg["cot"],
                "ratios": agg["ratios"],
            },
            "bracketing_per_seed": bracketing_per_seed,
            "note": "per_seed interpolates each seed's own validity/FLOPs curve; aggregate_curve interpolates the 3-seed mean curves. Ratio > 1 means CoT used more FLOPs than the reference at the target validity.",
        }
    cost_out = {
        "targets": cost_targets_out,
        "curves_per_seed": {
            str(seed): _curve_points_from_rows(coloring_flat_by_seed[seed]) for seed in seed_order
        },
        "aggregate_mean_rows": mean_rows,
        "note": (
            "Same interpolation as src/summarize.py (interpolate_flops_at_validity): sort by FLOPs ascending, first point "
            "with validity >= target (lowest_compute_point if it is the first), otherwise linear validity vs log10 FLOPs; "
            "no extrapolation. At targets where a direct curve's lowest point already exceeds the target, the reported FLOPs "
            "are the lowest evaluated compute (boundary value)."
        ),
        "official_verification": official_verification,
        "seed_summary_cross_checks": summary_cross_checks,
    }

    # --- Diversity + probes ---
    cfg_default = _read_json(REPO_ROOT / "configs" / "default.json")
    row_ids = [r["row_id"] for r in diversity_rows(cfg_default)]
    for spec in SEED_SPECS:
        seed = int(spec["seed"])
        div, pr = _load_side(Path(spec["dir"]), row_ids)
        div_by_seed[seed] = div
        probes_by_seed[seed] = pr

    diversity_rows_out: list[dict[str, Any]] = []
    for row_id in row_ids:
        first = div_by_seed[official_seed][row_id]
        metrics_out = {}
        for mname in DIVERSITY_METRICS:
            vals = [div_by_seed[s][row_id].get(mname) for s in seed_order]
            if all(v is None for v in vals):
                metrics_out[mname] = {"per_seed": {}, "mean": None, "min": None, "max": None, "range": None, "sd": None, "n": 0}
                continue
            if any(v is None for v in vals):
                raise ValueError(f"Diversity metric {mname} partially missing for {row_id}: {vals}")
            metrics_out[mname] = _stats([float(v) for v in vals], seed_order)
        diversity_rows_out.append(
            {
                "row_id": row_id,
                "condition": first.get("condition"),
                "kind": first.get("kind"),
                "mode": first.get("mode"),
                "loops": first.get("loops"),
                "budget": first.get("budget"),
                "metrics": metrics_out,
            }
        )

    probes_rows_out: list[dict[str, Any]] = []
    for row_id in row_ids:
        flat_by_seed = {s: _probe_flat(probes_by_seed[s][row_id]) for s in seed_order}
        flat0 = flat_by_seed[official_seed]
        metrics_out = {}
        for mname in PROBE_METRICS:
            vals = [float(flat_by_seed[s][mname]) for s in seed_order]
            metrics_out[mname] = _stats(vals, seed_order)
        counts_out: dict[str, Any] = {}
        for cname in PROBE_COUNT_FIELDS:
            vals = [int(flat_by_seed[s][cname]) for s in seed_order]
            st = _stats([float(v) for v in vals], seed_order)
            st["per_seed"] = {str(k): int(v) for k, v in zip(seed_order, vals)}
            st["sd"] = float(np.std(np.asarray(vals, dtype=np.float64), ddof=1)) if len(vals) >= 2 else None
            st["identical_across_seeds"] = _all_equal([float(v) for v in vals])
            counts_out[cname] = st
        for s in seed_order:
            fc = flat_by_seed[s]
            if int(fc["n_train"]) + int(fc["n_test"]) != int(fc["n_candidates"]):
                raise ValueError(
                    f"Probe count mismatch for seed {s}, {row_id}: "
                    f"n_train + n_test = {fc['n_train']} + {fc['n_test']} != n_candidates {fc['n_candidates']}"
                )
            if int(fc["violated_edges_n"]) != 15:
                raise ValueError(f"Unexpected violated_edges_n for seed {s}, {row_id}: {fc['violated_edges_n']}")
        probes_rows_out.append(
            {
                "row_id": row_id,
                "condition": flat0.get("condition"),
                "kind": flat0.get("kind"),
                "mode": flat0.get("mode"),
                "loops": flat0.get("loops"),
                "budget": flat0.get("budget"),
                "counts": counts_out,
                "violated_edges_n": flat0.get("violated_edges_n"),
                "metrics": metrics_out,
            }
        )

    probes_counts_by_seed: dict[str, Any] = {}
    for s in seed_order:
        per_field: dict[str, Any] = {}
        all_const = True
        for cname in PROBE_COUNT_FIELDS:
            uniq = sorted({int(r["counts"][cname]["per_seed"][str(s)]) for r in probes_rows_out})
            if len(uniq) == 1:
                per_field[cname] = uniq[0]
            else:
                per_field[cname] = uniq
                all_const = False
        per_field["constant_across_rows"] = all_const
        probes_counts_by_seed[str(s)] = per_field
    probes_counts_note = (
        "Probe candidate counts vary by seed because each seed's coloring dataset is regenerated with that seed "
        "(build_coloring_datasets uses seed+22000, changing the 200 selected test graphs and hence the candidate set). "
        "Counts are recorded per row and per seed in probes[].counts.{n_candidates,n_train,n_test} (with mean/min/max/"
        "range/SD), not as a single constant; n_train + n_test = n_candidates per seed. In this run counts are constant "
        "across rows within a seed but differ across seeds."
    )

    summary: dict[str, Any] = {
        "meta": {
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "description": "3-seed replication (official 20261226 + seeds 20261227, 20261228) for coloring Claim B (cost) and Claim C (diversity) plus probes. No geometry.",
            "dataset_regeneration_note": "Each seed's coloring dataset is regenerated with that seed (train/val/test split uses seed+22000); per-seed splits differ, so cross-seed SD/range includes data-sampling variance as well as training-seed variance, and probe candidate counts vary by seed.",
            "seeds": seed_order,
            "n_seeds": len(seed_order),
            "sd_definition": "sample standard deviation across seeds (ddof=1)",
            "stats_definition": "mean/min/max/range(=max-min)/sd across seeds; per_seed keyed by seed string",
            "files": {
                "json": "results/phase2/replication/replication_summary.json",
                "md": "results/phase2/replication/replication_summary.md",
            },
        },
        "seeds": seeds_meta,
        "caveats": CAVEATS,
        "coloring": {
            "rows": coloring_rows_out,
            "row_order": COLORING_ROW_ORDER,
            "n_rows": len(coloring_rows_out),
            "note": "14 evaluation rows (9 direct conditions + 5 CoT budgets) from 10 trained models per seed. n=1000 test graphs per seed; each seed's coloring dataset is regenerated with that seed (split seed = seed+22000), so per-seed splits differ and SD/range includes data-sampling variance.",
        },
        "cost_interpolation_no_cache": cost_out,
        "diversity": {
            "rows": diversity_rows_out,
            "row_order": row_ids,
            "n_rows": len(diversity_rows_out),
            "headline_metrics": [
                "raw_valid_rate", "frac_graphs_reached_target", "unique_valid_mean_given_valid",
                "coverage_mean_given_valid", "entropy_norm_mean_given_valid", "mean_flops_per_valid_answer",
            ],
        },
        "probes": {
            "rows": probes_rows_out,
            "row_order": row_ids,
            "n_rows": len(probes_rows_out),
            "headline_metrics": ["validity_auroc", "validity_accuracy", "violated_edge_macro_ap"],
            "count_fields": PROBE_COUNT_FIELDS,
            "counts_by_seed": probes_counts_by_seed,
            "counts_note": probes_counts_note,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    # JSON (no NaN allowed)
    tmp = out_dir / "replication_summary.json.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)
        fh.write("\n")
    tmp.replace(out_dir / "replication_summary.json")
    md = _markdown(summary)
    (out_dir / "replication_summary.md").write_text(md, encoding="utf-8")

    # --- CSVs ---
    c_rows = []
    for row in coloring_rows_out:
        m = row["metrics"]
        rec: dict[str, Any] = {
            "row_id": row["row_id"], "condition": row["condition"], "kind": row["kind"],
            "mode": row["mode"], "budget": row["budget"], "params": row["params"],
        }
        for metric in ("valid_rate", "mean_inference_flops", "mean_trace_len", "marker_emitted_rate", "forced_marker_rate", "mean_violated_edges"):
            st = m[metric]
            if st.get("n", 0) == 0:
                continue
            for seed in seed_order:
                rec[f"{metric}_seed_{seed}"] = st["per_seed"][str(seed)]
            rec[f"{metric}_mean"] = st["mean"]
            rec[f"{metric}_min"] = st["min"]
            rec[f"{metric}_max"] = st["max"]
            rec[f"{metric}_range"] = st["range"]
            rec[f"{metric}_sd"] = st["sd"]
        rec["flops_identical_across_seeds"] = m["mean_inference_flops"].get("identical_across_seeds")
        c_rows.append(rec)
    _write_csv(out_dir / "coloring_replication.csv", c_rows)

    ratio_rows = []
    curve_rows = []
    for tkey, entry in cost_targets_out.items():
        for rname in ("cot_over_looped", "cot_over_std_c", "std_c_over_looped"):
            st = entry["ratios_summary"][rname]
            rec = {"target": tkey, "ratio": rname, "aggregate_mean_curve": entry["aggregate_curve"]["ratios"].get(rname)}
            for seed in seed_order:
                rec[f"seed_{seed}"] = st["per_seed"].get(str(seed))
            for k in ("mean", "min", "max", "range", "sd"):
                rec[k] = st.get(k)
            ratio_rows.append(rec)
        for curve_name in ("looped", "std_c", "cot"):
            rec = {
                "target": tkey, "curve": curve_name,
                "aggregate_flops": entry["aggregate_curve"][curve_name].get("flops"),
                "aggregate_method": entry["aggregate_curve"][curve_name].get("method"),
                "aggregate_bracketing": " -> ".join(entry["aggregate_curve"][curve_name].get("bracketing_labels") or []),
            }
            for seed in seed_order:
                ps = entry["per_seed"][str(seed)]
                rec[f"flops_seed_{seed}"] = ps[f"{curve_name}_flops"]
                rec[f"method_seed_{seed}"] = ps[f"{curve_name}_method"]
                rec[f"bracketing_seed_{seed}"] = " -> ".join(ps[f"{curve_name}_bracketing_labels"] or [])
            curve_rows.append(rec)
    _write_csv(out_dir / "cost_ratios_no_cache.csv", ratio_rows)
    _write_csv(out_dir / "cost_curves_no_cache.csv", curve_rows)

    def _metric_csv(
        rows: list[dict[str, Any]],
        metrics: list[str],
        id_fields: list[str],
        path: Path,
        count_fields: list[str] | None = None,
    ) -> None:
        out_rows = []
        for row in rows:
            rec = {k: row.get(k) for k in id_fields}
            for cname in (count_fields or []):
                st = row["counts"][cname]
                for seed in seed_order:
                    rec[f"{cname}_seed_{seed}"] = st["per_seed"][str(seed)]
                rec[f"{cname}_mean"] = st["mean"]
                rec[f"{cname}_min"] = st["min"]
                rec[f"{cname}_max"] = st["max"]
                rec[f"{cname}_range"] = st["range"]
                rec[f"{cname}_sd"] = st["sd"]
                rec[f"{cname}_identical_across_seeds"] = st["identical_across_seeds"]
            for mname in metrics:
                st = row["metrics"][mname]
                if st.get("n", 0) == 0:
                    continue
                for seed in seed_order:
                    rec[f"{mname}_seed_{seed}"] = st["per_seed"][str(seed)]
                rec[f"{mname}_mean"] = st["mean"]
                rec[f"{mname}_min"] = st["min"]
                rec[f"{mname}_max"] = st["max"]
                rec[f"{mname}_range"] = st["range"]
                rec[f"{mname}_sd"] = st["sd"]
            out_rows.append(rec)
        _write_csv(path, out_rows)

    _metric_csv(diversity_rows_out, DIVERSITY_METRICS, ["row_id", "condition", "kind", "mode", "loops", "budget"], out_dir / "diversity_replication.csv")
    _metric_csv(
        probes_rows_out,
        PROBE_METRICS,
        ["row_id", "condition", "kind", "mode", "loops", "budget"],
        out_dir / "probes_replication.csv",
        count_fields=PROBE_COUNT_FIELDS,
    )

    print(f"[replication] official no-cache verification passed: {official_verification['n_checks']} checks, max_abs_diff={official_verification['max_abs_diff']:.3e}")
    for seed in seed_order:
        print(f"[replication] seed {seed} summary.json cross-check: {summary_cross_checks[str(seed)]}")
    print(f"[replication] wrote {out_dir / 'replication_summary.json'} and .md + CSVs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
