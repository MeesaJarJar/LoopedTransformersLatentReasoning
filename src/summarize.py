"""Aggregate per-condition results into CSV/JSON/Markdown summaries and plots."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import resolve_output_dir
from .exp_coloring import EXP_DIR as EXP2_DIR, coloring_conditions
from .exp_diversity import EXP_DIR as EXP3_DIR, diversity_rows
from .exp_geometry import EXP_DIR as EXP1_DIR, geometry_conditions
from .utils import ensure_dir, fmt_seconds, load_json, save_json, to_jsonable

TARGETS = (0.5, 0.8)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def _load_conditions(directory: Path, experiment: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not directory.exists():
        return out
    for p in sorted(directory.glob("*.json")):
        if p.name in {"dataset_meta.json", "param_match.json"}:
            continue
        try:
            data = load_json(p)
        except Exception:
            continue
        if isinstance(data, dict) and data.get("experiment") == experiment and "condition" in data:
            out[str(data["condition"])] = data
    return out


def _order_map(conds: list[dict[str, Any]]) -> dict[str, int]:
    return {c["id"]: i for i, c in enumerate(conds)}


def _safe_round(x: Any, nd: int = 4) -> Any:
    if x is None:
        return None
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return round(x, nd)
    return x


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def _geometry_summary(cfg: dict[str, Any], exp_dir: Path) -> dict[str, Any]:
    results = _load_conditions(exp_dir, EXP1_DIR)
    if not results:
        return {"rows": [], "available": False}
    order = _order_map(geometry_conditions(cfg))
    rows: list[dict[str, Any]] = []
    for cond in sorted(results, key=lambda c: (order.get(c, 999), c)):
        r = results[cond]
        m = r["metrics"]
        iid, ood = m["iid"], m["ood"]
        fam = iid.get("family_exact_match", {})
        rows.append(
            {
                "condition": cond,
                "kind": r["kind"],
                "mode": r["mode"],
                "params": r["params"],
                "num_blocks": r["num_blocks"],
                "loops": r.get("loops"),
                "iid_exact": iid["exact_match"],
                "ood_exact": ood["exact_match"],
                "iid_cell_acc": iid["cell_accuracy"],
                "ood_cell_acc": ood["cell_accuracy"],
                "iid_d4_only_exact": fam.get("d4_only"),
                "iid_translation_exact": fam.get("translation"),
                "iid_mean_flops": iid.get("mean_inference_flops"),
                "ood_mean_flops": ood.get("mean_inference_flops"),
                "trace_accuracy_iid": iid.get("trace_accuracy"),
                "trace_accuracy_ood": ood.get("trace_accuracy"),
                "train_seconds": r.get("train_seconds"),
                "eval_seconds": r.get("eval_seconds"),
                "device": r.get("device"),
            }
        )
    dataset_meta = load_json(exp_dir / "dataset_meta.json") if (exp_dir / "dataset_meta.json").exists() else None
    param_match = load_json(exp_dir / "param_match.json") if (exp_dir / "param_match.json").exists() else None
    return {"available": True, "rows": rows, "dataset_meta": dataset_meta, "param_match": param_match}


# ---------------------------------------------------------------------------
# Coloring + cost interpolation
# ---------------------------------------------------------------------------
def interpolate_flops_at_validity(points: list[dict[str, Any]], target: float) -> dict[str, Any]:
    """Lowest-compute interpolation reaching a validity target.

    points: dicts with numeric ``mean_inference_flops`` and ``valid_rate``.
    Sort by FLOPs ascending; find the first point whose validity >= target.
    If it is the first point, return its FLOPs (no lower compute was evaluated).
    Otherwise linearly interpolate log10(FLOPs) between the previous and this
    point at ``target``. Returns reached=False if no point reaches target.
    """
    pts = [
        {"flops": float(p["mean_inference_flops"]), "valid_rate": float(p["valid_rate"]), "label": p.get("label", "")}
        for p in points
        if p.get("mean_inference_flops") is not None and p.get("valid_rate") is not None
    ]
    pts = sorted(pts, key=lambda p: p["flops"])
    if not pts:
        return {"target": target, "reached": False, "flops": None, "bracketing_labels": None}
    for i, p in enumerate(pts):
        if p["valid_rate"] >= target:
            if i == 0:
                return {
                    "target": target,
                    "reached": True,
                    "flops": p["flops"],
                    "method": "lowest_compute_point",
                    "bracketing_labels": [p["label"], p["label"]],
                    "bracketing_validity": [p["valid_rate"], p["valid_rate"]],
                }
            prev = pts[i - 1]
            v0, v1 = prev["valid_rate"], p["valid_rate"]
            f0, f1 = prev["flops"], p["flops"]
            if f0 <= 0 or f1 <= 0:
                return {"target": target, "reached": True, "flops": p["flops"], "method": "fallback", "bracketing_labels": [prev["label"], p["label"]]}
            # Validities are linearly interpolated in log10(FLOPs).
            frac = 0.0 if v1 == v0 else (target - v0) / (v1 - v0)
            frac = min(1.0, max(0.0, frac))
            logf = math.log10(f0) + frac * (math.log10(f1) - math.log10(f0))
            return {
                "target": target,
                "reached": True,
                "flops": float(10.0**logf),
                "method": "linear_validity_vs_log10_flops",
                "bracketing_labels": [prev["label"], p["label"]],
                "bracketing_validity": [v0, v1],
                "bracketing_flops": [f0, f1],
            }
    return {
        "target": target,
        "reached": False,
        "flops": None,
        "max_validity": max(p["valid_rate"] for p in pts),
        "bracketing_labels": None,
    }


def _coloring_summary(cfg: dict[str, Any], exp_dir: Path) -> dict[str, Any]:
    results = _load_conditions(exp_dir, EXP2_DIR)
    if not results:
        return {"available": False, "rows": [], "cost_interpolation": None}
    order = _order_map(coloring_conditions(cfg))
    rows: list[dict[str, Any]] = []
    for cond in sorted(results, key=lambda c: (order.get(c, 999), c)):
        r = results[cond]
        ev = r["eval"]
        base = {
            "condition": cond,
            "kind": r["kind"],
            "mode": r["mode"],
            "params": r["params"],
            "num_blocks": r["num_blocks"],
            "loops": r.get("loops"),
            "train_seconds": r.get("train_seconds"),
            "eval_seconds": r.get("eval_seconds"),
            "device": r.get("device"),
        }
        if ev.get("direct"):
            d = ev["direct"]
            rows.append(
                {
                    **base,
                    "budget": None,
                    "valid_rate": d["valid_rate"],
                    "n": d["n"],
                    "n_valid": d["n_valid"],
                    "mean_inference_flops": d["mean_inference_flops"],
                    "mean_violated_edges": d.get("mean_violated_edges"),
                    "mean_trace_len": None,
                    "marker_emitted_rate": None,
                    "forced_marker_rate": None,
                }
            )
        for bkey, b in sorted(ev.get("budgets", {}).items(), key=lambda kv: int(kv[0])):
            rows.append(
                {
                    **base,
                    "budget": int(b["budget"]),
                    "valid_rate": b["valid_rate"],
                    "n": b["n"],
                    "n_valid": b["n_valid"],
                    "mean_inference_flops": b["mean_inference_flops"],
                    "mean_violated_edges": b.get("mean_violated_edges"),
                    "mean_trace_len": b.get("mean_trace_len"),
                    "marker_emitted_rate": b.get("marker_emitted_rate"),
                    "forced_marker_rate": b.get("forced_marker_rate"),
                }
            )

    looped_pts = [
        {
            "label": f"looped_r{row['loops']}",
            "mean_inference_flops": row["mean_inference_flops"],
            "valid_rate": row["valid_rate"],
        }
        for row in rows
        if row["kind"] == "looped"
    ]
    std_c_pts = [
        {
            "label": f"std_c_r{row['num_blocks']}",
            "mean_inference_flops": row["mean_inference_flops"],
            "valid_rate": row["valid_rate"],
        }
        for row in rows
        if row["kind"] == "std_c"
    ]
    cot_pts = [
        {
            "label": f"cot_T{row['budget']}",
            "mean_inference_flops": row["mean_inference_flops"],
            "valid_rate": row["valid_rate"],
        }
        for row in rows
        if row["kind"] == "cot"
    ]
    std_p_pts = [
        {"label": "std_p", "mean_inference_flops": row["mean_inference_flops"], "valid_rate": row["valid_rate"]}
        for row in rows
        if row["kind"] == "std_p"
    ]
    cost: dict[str, Any] = {"targets": {}}
    for t in TARGETS:
        tkey = f"{int(round(t * 100))}pct"
        looped = interpolate_flops_at_validity(looped_pts, t)
        std_c = interpolate_flops_at_validity(std_c_pts, t)
        cot = interpolate_flops_at_validity(cot_pts, t)
        ratios: dict[str, Any] = {}
        if looped.get("reached") and cot.get("reached") and looped["flops"] and cot["flops"]:
            ratios["cot_over_looped_flops_ratio"] = cot["flops"] / looped["flops"]
        if std_c.get("reached") and cot.get("reached") and std_c["flops"] and cot["flops"]:
            ratios["cot_over_std_c_flops_ratio"] = cot["flops"] / std_c["flops"]
        if looped.get("reached") and std_c.get("reached") and looped["flops"] and std_c["flops"]:
            ratios["std_c_over_looped_flops_ratio"] = std_c["flops"] / looped["flops"]
        # Single-point parameter-matched baseline (validity at its own FLOPs).
        cost["targets"][tkey] = {
            "target": t,
            "looped": looped,
            "std_c": std_c,
            "cot": cot,
            "std_p_single_point": std_p_pts[0] if std_p_pts else None,
            "ratios": ratios,
        }
    cost["note"] = (
        "FLOPs interpolated between evaluated configurations in log10(FLOPs); validity linearly interpolated "
        "between bracketing points. Ratio > 1 means CoT used more inference FLOPs than the reference at target validity. "
        "Unreached targets are reported as reached=false, not extrapolated."
    )
    dataset_meta = load_json(exp_dir / "dataset_meta.json") if (exp_dir / "dataset_meta.json").exists() else None
    param_match = load_json(exp_dir / "param_match.json") if (exp_dir / "param_match.json").exists() else None
    return {
        "available": True,
        "rows": rows,
        "curves": {"looped": looped_pts, "std_c": std_c_pts, "cot": cot_pts, "std_p": std_p_pts},
        "cost_interpolation": cost,
        "dataset_meta": dataset_meta,
        "param_match": param_match,
    }


# ---------------------------------------------------------------------------
# Diversity + probes
# ---------------------------------------------------------------------------
def _diversity_probe_summary(cfg: dict[str, Any], exp_dir: Path) -> dict[str, Any]:
    div_dir = exp_dir / "diversity"
    probe_dir = exp_dir / "probes"
    if not div_dir.exists() and not probe_dir.exists():
        return {"available": False, "diversity_rows": [], "probe_rows": []}
    order = {r["row_id"]: i for i, r in enumerate(diversity_rows(cfg))}
    div_rows: list[dict[str, Any]] = []
    probe_rows: list[dict[str, Any]] = []
    if div_dir.exists():
        for p in sorted(div_dir.glob("*.json")):
            d = load_json(p)
            m = d.get("metrics", {})
            if not m:
                continue
            div_rows.append(
                {
                    "row_id": m.get("row_id", p.stem),
                    "condition": m.get("condition"),
                    "kind": m.get("kind"),
                    "mode": m.get("mode"),
                    "loops": m.get("loops"),
                    "budget": m.get("budget"),
                    "n_graphs": m.get("n_graphs"),
                    "samples_per_graph": m.get("samples_per_graph"),
                    "valid_target": m.get("valid_target"),
                    "temperature": m.get("temperature"),
                    "raw_valid_rate": m.get("raw_valid_rate"),
                    "mean_raw_valid_rate_per_graph": m.get("mean_raw_valid_rate_per_graph"),
                    "frac_graphs_with_any_valid": m.get("frac_graphs_with_any_valid"),
                    "frac_graphs_reached_target": m.get("frac_graphs_reached_target"),
                    "valid_target_fraction_collected": m.get("valid_target_fraction_collected"),
                    "valid_samples_collected_per_graph": m.get("valid_samples_collected_per_graph"),
                    "attempts_per_valid_mean": m.get("attempts_per_valid_mean"),
                    "unique_valid_mean_given_valid": m.get("unique_valid_mean_given_valid"),
                    "unique_valid_mean_all_graphs": m.get("unique_valid_mean_all_graphs"),
                    "coverage_mean_given_valid": m.get("coverage_mean_given_valid"),
                    "coverage_mean_all_graphs": m.get("coverage_mean_all_graphs"),
                    "entropy_norm_mean_given_valid": m.get("entropy_norm_mean_given_valid"),
                    "mean_inference_flops": m.get("mean_inference_flops"),
                    "mean_flops_per_valid_answer": m.get("mean_flops_per_valid_answer"),
                    "mean_trace_len": m.get("mean_trace_len"),
                    "marker_emitted_rate": m.get("marker_emitted_rate"),
                    "forced_marker_rate": m.get("forced_marker_rate"),
                    "sampling_seconds": m.get("sampling_seconds"),
                }
            )
    if probe_dir.exists():
        for p in sorted(probe_dir.glob("*.json")):
            pr = load_json(p)
            if "validity" not in pr:
                continue
            vp = pr.get("validity") or {}
            ve = pr.get("violated_edges") or {}
            probe_rows.append(
                {
                    "row_id": pr.get("row_id", p.stem),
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
                    "validity_train_positive_rate": vp.get("train_positive_rate"),
                    "validity_test_positive_rate": vp.get("test_positive_rate"),
                    "violated_edges_n": ve.get("n_edges_evaluated"),
                    "violated_edge_macro_ap": ve.get("macro_average_precision"),
                    "violated_edge_macro_auroc": ve.get("macro_auroc"),
                    "extract_and_fit_seconds": pr.get("extract_and_fit_seconds"),
                }
            )
    div_rows.sort(key=lambda r: (order.get(r["row_id"], 999), r["row_id"]))
    probe_rows.sort(key=lambda r: (order.get(r["row_id"], 999), r["row_id"]))
    protocol = load_json(exp_dir / "protocol.json") if (exp_dir / "protocol.json").exists() else None
    return {"available": bool(div_rows or probe_rows), "diversity_rows": div_rows, "probe_rows": probe_rows, "protocol": protocol}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _make_plots(out_dir: Path, geometry: dict[str, Any], coloring: dict[str, Any], log=print) -> list[str]:
    made: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - plotting is optional
        log(f"[summary] plots skipped (matplotlib unavailable: {exc})")
        return made

    if geometry.get("available") and geometry["rows"]:
        rows = geometry["rows"]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for label_key, color, marker in (("iid_exact", "#1f77b4", "o"), ("ood_exact", "#d62728", "s")):
            xs = [r["iid_mean_flops"] for r in rows if r["iid_mean_flops"]]
            ys = [r[label_key] for r in rows]
            if xs:
                ax.plot(xs, ys, marker=marker, linestyle="none", label=("IID" if label_key == "iid_exact" else "OOD"), color=color, alpha=0.85)
        for r in rows:
            if r["iid_mean_flops"]:
                ax.annotate(r["condition"], (r["iid_mean_flops"], r["iid_exact"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("Mean inference FLOPs per example (no-KV-cache analytic)")
        ax.set_ylabel("Exact match")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        ax.set_title("Exp 1: geometry analogy (latent vs CoT)")
        fig.tight_layout()
        p = out_dir / "exp1_accuracy_vs_flops.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p))

    if coloring.get("available") and coloring["rows"]:
        rows = coloring["rows"]
        fig, ax = plt.subplots(figsize=(7.8, 4.8))
        styles = {
            "looped": ("#1f77b4", "o"),
            "std_c": ("#ff7f0e", "s"),
            "std_p": ("#2ca02c", "D"),
            "cot": ("#9467bd", "^"),
        }
        for kind, (color, marker) in styles.items():
            sub = [r for r in rows if r["kind"] == kind and r["mean_inference_flops"]]
            if not sub:
                continue
            sub = sorted(sub, key=lambda r: r["mean_inference_flops"])
            xs = [r["mean_inference_flops"] for r in sub]
            ys = [r["valid_rate"] for r in sub]
            ax.plot(xs, ys, marker=marker, color=color, label=kind, alpha=0.9)
            if kind in {"cot"}:
                for r in sub:
                    ax.annotate(f"T{r['budget']}", (r["mean_inference_flops"], r["valid_rate"]), fontsize=7, xytext=(3, -8), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("Mean inference FLOPs per test graph (analytic)")
        ax.set_ylabel("Validity rate")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        ax.set_title("Exp 2: graph coloring (greedy decoding)")
        fig.tight_layout()
        p = out_dir / "exp2_validity_vs_flops.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p))
    return made


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return "—"
        return f"{float(x):.{nd}f}"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    return str(x)


def _fmt_flops(x: Any) -> str:
    if x is None:
        return "—"
    return f"{float(x):.3e}"


def _markdown(cfg: dict[str, Any], geometry: dict[str, Any], coloring: dict[str, Any], side: dict[str, Any], plots: list[str]) -> str:
    lines: list[str] = []
    lines.append(f"# Results summary — `{cfg.get('name', 'config')}`")
    lines.append("")
    lines.append(
        "This POC tests whether weight-looped depth helps on specific synthetic latent-reasoning tasks under "
        "matched-compute baselines. It does **not** fit trends or forecast future capability; single synthetic "
        "tasks and tiny models are not evidence about frontier-model scaling."
    )
    lines.append("")

    # Geometry
    if geometry.get("available"):
        lines.append("## Experiment 1 — geometry analogy (5×5 grid)")
        meta = geometry.get("dataset_meta") or {}
        pm = geometry.get("param_match") or {}
        if meta:
            lines.append(
                f"- Transform classes: IID D4-only={meta.get('n_classes_iid_d4_only')}, "
                f"IID pure-translation={meta.get('n_classes_iid_translation')}, OOD compositions={meta.get('n_classes_ood')}."
            )
            lines.append(f"- Split sizes: {meta.get('sizes')}; families: {meta.get('families')}.")
        if pm:
            lines.append(
                f"- Parameter-matched `std_p` search: target={pm.get('target_params'):,}, got={pm.get('params'):,} "
                f"({pm.get('relative_diff_percent'):.2f}% diff), checked {pm.get('n_candidates_checked')} configs."
            )
        lines.append("")
        lines.append("| condition | kind | blocks/loops | params | IID exact | OOD exact | IID cell | OOD cell | IID D4-only | IID trans | mean inf. FLOPs | train s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in geometry["rows"]:
            lines.append(
                f"| {r['condition']} | {r['kind']} | {r['num_blocks']} | {r['params']:,} | {_fmt(r['iid_exact'])} | "
                f"{_fmt(r['ood_exact'])} | {_fmt(r['iid_cell_acc'])} | {_fmt(r['ood_cell_acc'])} | "
                f"{_fmt(r['iid_d4_only_exact'])} | {_fmt(r['iid_translation_exact'])} | {_fmt_flops(r['iid_mean_flops'])} | "
                f"{_fmt(r['train_seconds'], 1)} |"
            )
        lines.append("")
    else:
        lines.append("## Experiment 1 — geometry analogy\n\n_Not run in this output directory._\n")

    # Coloring
    if coloring.get("available"):
        lines.append("## Experiment 2 — graph-coloring search cost")
        meta = coloring.get("dataset_meta") or {}
        pm = coloring.get("param_match") or {}
        if meta:
            lines.append(
                f"- Eligible unique graphs (canonical solutions {cfg['coloring'].get('min_canonical_solutions', 2)}–"
                f"{cfg['coloring'].get('max_canonical_solutions', 12)}, trace ≤ {cfg['coloring'].get('trace_max_len', 40)}): "
                f"{meta.get('eligible_pool_size')}; splits={meta.get('sizes')}; canonical-count histogram={meta.get('canonical_count_histogram')}."
            )
        if pm:
            lines.append(
                f"- Parameter-matched `std_p` search: target={pm.get('target_params'):,}, got={pm.get('params'):,} "
                f"({pm.get('relative_diff_percent'):.2f}% diff)."
            )
        lines.append("")
        lines.append("| condition | kind | budget T | blocks/loops | params | valid rate | mean inf. FLOPs | mean trace len | forced marker | train s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in coloring["rows"]:
            b = "—" if r["budget"] is None else str(r["budget"])
            loops_or_layers = r["loops"] if r["loops"] is not None else r["num_blocks"]
            lines.append(
                f"| {r['condition']} | {r['kind']} | {b} | {loops_or_layers} | {r['params']:,} | {_fmt(r['valid_rate'])} | "
                f"{_fmt_flops(r['mean_inference_flops'])} | {_fmt(r['mean_trace_len'], 1) if r['mean_trace_len'] is not None else '—'} | "
                f"{_fmt(r['forced_marker_rate']) if r['forced_marker_rate'] is not None else '—'} | {_fmt(r['train_seconds'], 1)} |"
            )
        lines.append("")
        cost = coloring.get("cost_interpolation") or {}
        lines.append("### Cost at matched validity (interpolated; no extrapolation)")
        lines.append("")
        lines.append("| target validity | looped FLOPs | compute-matched std_c FLOPs | CoT FLOPs | CoT / looped FLOPs | CoT / std_c FLOPs |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for tkey, entry in (cost.get("targets") or {}).items():
            ratios = entry.get("ratios", {})
            lines.append(
                f"| {tkey} | {_fmt_flops(entry['looped'].get('flops'))} | {_fmt_flops(entry['std_c'].get('flops'))} | "
                f"{_fmt_flops(entry['cot'].get('flops'))} | {_fmt(ratios.get('cot_over_looped_flops_ratio'), 2)} | "
                f"{_fmt(ratios.get('cot_over_std_c_flops_ratio'), 2)} |"
            )
        lines.append("")
        lines.append(f"_{cost.get('note', '')}_")
        lines.append("")
    else:
        lines.append("## Experiment 2 — graph-coloring search cost\n\n_Not run in this output directory._\n")

    # Diversity + probes
    if side.get("available"):
        lines.append("## Experiment 3 — side tests: diversity and toy linear probes")
        lines.append("")
        lines.append("### Diversity (fixed-valid-sample protocol; raw validity reported separately)")
        lines.append("")
        if side.get("diversity_rows"):
            lines.append("| row | kind | loops/budget | raw valid | reach K | collected K frac | unique valid (given valid) | coverage (given valid) | norm. entropy | mean FLOPs |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for r in side["diversity_rows"]:
                lb = f"R{r['loops']}" if r["loops"] is not None else (f"T{r['budget']}" if r["budget"] is not None else "—")
                lines.append(
                    f"| {r['row_id']} | {r['kind']} | {lb} | {_fmt(r['raw_valid_rate'])} | {_fmt(r['frac_graphs_reached_target'])} | "
                    f"{_fmt(r['valid_target_fraction_collected'])} | {_fmt(r['unique_valid_mean_given_valid'], 2)} | "
                    f"{_fmt(r['coverage_mean_given_valid'])} | {_fmt(r['entropy_norm_mean_given_valid'])} | {_fmt_flops(r['mean_inference_flops'])} |"
                )
            lines.append("")
            lines.append(
                "Diversity metrics are conditional on collecting valid samples (first K valid draws per graph); raw validity and "
                "the fraction of graphs reaching K must be read alongside them. Unique/coverage/entropy are not measures of "
                "open-ended novelty or creativity."
            )
            lines.append("")
        if side.get("probe_rows"):
            lines.append("### Toy linear probes (native-format valid + corrupted candidates; graph-level split)")
            lines.append("")
            lines.append("| row | kind | loops/budget | validity AUROC | validity acc. | violated-edge macro AP | edges evaluated |")
            lines.append("|---|---|---|---:|---:|---:|---:|")
            for r in side["probe_rows"]:
                lb = f"R{r['loops']}" if r["loops"] is not None else (f"T{r['budget']}" if r["budget"] is not None else "—")
                lines.append(
                    f"| {r['row_id']} | {r['kind']} | {lb} | {_fmt(r['validity_auroc'])} | {_fmt(r['validity_accuracy'])} | "
                    f"{_fmt(r['violated_edge_macro_ap'])} | {_fmt(r['violated_edges_n'])} |"
                )
            lines.append("")
            lines.append(
                "Probes are weak toy proxies: controlled candidate colorings, a logistic regression on one hidden vector, "
                "and a 64–96-dimensional tiny model. They say nothing definitive about misalignment or real-world harm monitoring."
            )
            lines.append("")
    else:
        lines.append("## Experiment 3 — side tests\n\n_Not run in this output directory._\n")

    if plots:
        lines.append("## Plots")
        for p in plots:
            lines.append(f"- `{Path(p).name}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def summarize_output_dir(
    cfg: dict[str, Any],
    out_dir: str | Path | None = None,
    log=print,
) -> dict[str, Any]:
    out_path = resolve_output_dir(cfg, out_dir)
    ensure_dir(out_path)
    geometry = _geometry_summary(cfg, out_path / EXP1_DIR)
    coloring = _coloring_summary(cfg, out_path / EXP2_DIR)
    side = _diversity_probe_summary(cfg, out_path / EXP3_DIR)

    if geometry.get("rows"):
        _write_csv(out_path / "exp1_geometry.csv", geometry["rows"])
    if coloring.get("rows"):
        _write_csv(out_path / "exp2_coloring.csv", coloring["rows"])
    if side.get("diversity_rows"):
        _write_csv(out_path / "exp3_diversity.csv", side["diversity_rows"])
    if side.get("probe_rows"):
        _write_csv(out_path / "exp3_probes.csv", side["probe_rows"])

    plots = _make_plots(out_path, geometry, coloring, log=log)
    summary = {
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "geometry": geometry,
        "coloring": coloring,
        "side_tests": side,
        "plots": [Path(p).name for p in plots],
    }
    save_json(out_path / "summary.json", to_jsonable(summary))
    md = _markdown(cfg, geometry, coloring, side, plots)
    (out_path / "summary.md").write_text(md, encoding="utf-8")
    if log:
        log(f"[summary] wrote {out_path / 'summary.md'}, summary.json, CSVs" + (f", plots={len(plots)}" if plots else ""))
    return summary
