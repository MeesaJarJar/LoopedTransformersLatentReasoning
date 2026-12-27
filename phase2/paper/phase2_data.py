#!/usr/bin/env python3
"""Phase 2 empirical data loading + paper views (official results, diagnostics, replication).

All numbers, tables, figures and trajectory-explorer payloads in the empirical sections
are derived from the Phase 2 artifact files through this module. Templates only format
already-computed fields; they do not hard-code empirical results.

Cached FLOPs are optimistic analytic hypotheticals (never measured runtime).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

SANS = "Segoe UI, system-ui, sans-serif"

TARGET_ORDER_DEFAULT = ["looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt"]
TARGET_LABELS = {
    "looped_r8": "Looped R8",
    "looped_adaptive": "k-conditioned / oracle-horizon (t = k)",
    "looped_r8_aux": "Looped R8 + aux",
    "looped_adaptive_aux": "k-conditioned / oracle-horizon + aux (t = k)",
    "hrt": "HRT (R_train, max 12)",
}
# Consistent color roles for Phase 2 figures / diagnostics / trajectory explorer.
CONDITION_ROLE = {
    "looped_adaptive_aux": "cot",  # rust
    "looped_adaptive": "std_c",  # teal
    "looped_r8": "looped",  # indigo
    "looped_r8_aux": "olive",
    "hrt": "slate",
    "std_c_r8": "neutral",
    "std_p": "std_p",  # amber
    "cot_l2": "ink2",
    "cot_l1": "neutral",
}
CONDITION_SHORT = {
    "looped_adaptive_aux": "k-cond.+aux",
    "looped_adaptive": "k-cond.",
    "looped_r8": "Looped R8",
    "looped_r8_aux": "R8+aux",
    "hrt": "HRT",
    "std_c_r8": "Std_c R8",
    "std_p": "Std_p",
    "cot_l2": "CoT L2",
    "cot_l1": "CoT L1",
}
KIND_ROLE = {"looped": "looped", "std_c": "std_c", "std_p": "std_p", "cot": "cot"}
SPLIT_ROLE = {"iid": "looped", "ood_mid": "std_c", "ood_long": "std_p"}
SPLIT_LABEL = {"iid": "IID", "ood_mid": "OOD_MID", "ood_long": "OOD_LONG"}
SPLIT_LONG = {
    "iid": "IID (k 1–8)",
    "ood_mid": "OOD_MID (k 9–12)",
    "ood_long": "OOD_LONG (k 13–16)",
}
HEADLINE_ORDER = [
    "looped_adaptive_aux",
    "looped_adaptive",
    "looped_r8",
    "looped_r8_aux",
    "hrt",
    "std_c_r8",
    "std_p",
]
COT_BUDGETS = [0, 1, 2, 4, 8, 12, 16]
ROLE_TEXT = {
    "looped_r8": "Fixed-depth weight-looped baseline: one shared block applied 8 times.",
    "looped_adaptive": "Oracle-horizon / k-conditioned looping (not learned halting): the harness supplies t = k from the unary STEPS count at train and eval. Headline t = k is on-protocol; fixed-t sweep rows at t ≠ k are off-protocol and are not headline evidence.",
    "looped_r8_aux": "Fixed R = 8 plus training-only oracle auxiliary readouts (λ = 1.0, shared readout; target x_{min(t,k)}, holding x_k beyond k); no auxiliary readout or tokens at inference.",
    "looped_adaptive_aux": "Oracle-horizon / k-conditioned t = k plus training-only oracle auxiliary readouts after every loop (λ = 1.0, shared readout; target x_t); no auxiliary readout or tokens at inference. Loop-wise readability is partly by construction.",
    "hrt": "Horizon-randomised looped training: R_eff sampled from {k, …, 12}; headline t = 12, sweep 1–16.",
    "std_c_r8": "Compute-matched untied standard baseline: 8 separate blocks, 274,304 params, same FLOPs at t = 8.",
    "std_p": "Parameter-matched 1-block standard (40,000 params); with parameter-free sinusoidal encodings it coincides with Std_c R1.",
    "cot_l1": "Explicit CoT baseline: 1-layer standard Transformer (40,000 params), oracle trace, budgets T ∈ {0,1,2,4,8,12,16}.",
    "cot_l2": "Explicit CoT baseline: 2-layer standard Transformer (73,472 params), oracle trace, same budgets.",
}


class Phase2DataError(RuntimeError):
    """A provided Phase 2 manifest path or artifact has an invalid shape."""


# ---------------------------------------------------------------------------
# Small I/O and formatting helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(base_dir: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise Phase2DataError(f"{label}: expected a non-empty path string")
    path = (base_dir / value).resolve()
    if not path.exists():
        raise Phase2DataError(f"{label}: file not found: {path}")
    if not path.is_file():
        raise Phase2DataError(f"{label}: not a file: {path}")
    return path


def _load_json(path: Path, label: str) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise Phase2DataError(f"{label}: invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise Phase2DataError(f"{label}: cannot read {path}: {exc}") from exc


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _check_keys(obj: Any, required: tuple[str, ...], label: str) -> None:
    if not isinstance(obj, dict):
        raise Phase2DataError(f"{label}: expected a JSON object")
    missing = [k for k in required if k not in obj]
    if missing:
        raise Phase2DataError(f"{label}: missing keys {missing}")


def pm(mean: float | None, sd: float | None, scale: float = 100.0, digits: int = 1, suffix: str = "%") -> str:
    if mean is None:
        return "—"
    if sd is None:
        return f"{mean * scale:.{digits}f}{suffix}"
    return f"{mean * scale:.{digits}f} ± {sd * scale:.{digits}f}{suffix}"


def rng(lo: float | None, hi: float | None, scale: float = 100.0, digits: int = 1, suffix: str = "%") -> str:
    if lo is None or hi is None:
        return "—"
    return f"[{lo * scale:.{digits}f}, {hi * scale:.{digits}f}]{suffix}"


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def flops(x: float | None) -> str:
    if x is None:
        return "—"
    if x >= 1e9:
        return f"{x / 1e9:.3f}B"
    if x >= 1e6:
        return f"{x / 1e6:.3f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}K"
    return f"{x:.0f}"


def pp(a: float, b: float) -> str:
    return f"{(a - b) * 100:+.1f} pp"


def cell(text: str, sort: Any, *, cls: str = "", strong: bool = False, sub: str | None = None) -> dict[str, Any]:
    return {"text": text, "sort": sort, "cls": cls, "strong": strong, "sub": sub}


def hdr(label: str, tip: str, align: str = "right", sort_type: str = "number") -> dict[str, str]:
    return {"label": label, "align": align, "sort_type": sort_type, "tip": tip}


def make_table(tbl_id: str, number: str, caption: str, note: str, headers: list[dict[str, str]], rows: list[dict[str, Any]], *, sortable: bool = True) -> dict[str, Any]:
    return {"id": tbl_id, "number": number, "caption": caption, "note": note, "sortable": sortable, "headers": headers, "rows": rows}


def fb(columns: list[str], rows: list[list[str]]) -> dict[str, Any]:
    return {"columns": columns, "rows": rows}


# ---------------------------------------------------------------------------
# Section loaders (manifest paths resolved relative to the manifest)
# ---------------------------------------------------------------------------


def load_results_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise Phase2DataError("manifest 'results': expected an object")
    allowed = {"summary_json", "summary_md", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase2DataError(f"manifest 'results': unknown fields {unknown}")
    if "summary_json" not in spec:
        raise Phase2DataError("manifest 'results': missing 'summary_json'")
    path = _resolve(base_dir, spec["summary_json"], "manifest 'results.summary_json'")
    data = _load_json(path, "results.summary_json")
    _check_keys(data, ("meta", "runs", "direct_rows", "direct_by_k_rows", "cot_rows", "aggregates", "diagnostics"), "results.summary_json")
    meta = data["meta"]
    _check_keys(meta, ("summary_schema", "seeds", "conditions", "data", "config"), "results.summary_json.meta")
    if meta.get("summary_schema") != "phase2-summary-v2":
        raise Phase2DataError(f"results.summary_json: expected meta.summary_schema 'phase2-summary-v2', got {meta.get('summary_schema')!r}")
    aggs = data["aggregates"]
    _check_keys(aggs, ("direct_headline", "direct_loop_sweep", "direct_by_k", "cot", "cot_by_k"), "results.summary_json.aggregates")
    md_text = None
    md_sha = None
    if spec.get("summary_md"):
        md_path = _resolve(base_dir, spec["summary_md"], "manifest 'results.summary_md'")
        md_text = _read_text(md_path)
        md_sha = _sha256(md_path)
    return {
        "loaded": True,
        "status": "loaded",
        "summary": data,
        "summary_md": md_text,
        "summary_md_sha256": md_sha,
        "source": str(path),
        "source_name": path.name,
        "sha256": _sha256(path),
    }


def load_replication_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise Phase2DataError("manifest 'replication': expected an object")
    allowed = {"summary_json", "kv_sensitivity_json", "summary_md", "kv_sensitivity_md", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase2DataError(f"manifest 'replication': unknown fields {unknown}")
    for req in ("summary_json", "kv_sensitivity_json"):
        if req not in spec:
            raise Phase2DataError(f"manifest 'replication': missing '{req}'")
    summary_path = _resolve(base_dir, spec["summary_json"], "manifest 'replication.summary_json'")
    summary = _load_json(summary_path, "replication.summary_json")
    _check_keys(summary, ("meta", "seeds", "caveats", "coloring", "cost_interpolation_no_cache", "diversity", "probes"), "replication.summary_json")
    _check_keys(summary["coloring"], ("rows", "row_order"), "replication.summary_json.coloring")
    _check_keys(summary["cost_interpolation_no_cache"], ("targets",), "replication.summary_json.cost_interpolation_no_cache")
    kv_path = _resolve(base_dir, spec["kv_sensitivity_json"], "manifest 'replication.kv_sensitivity_json'")
    kv = _load_json(kv_path, "replication.kv_sensitivity_json")
    _check_keys(kv, ("meta", "caveats", "verification", "rows", "cost_interpolation"), "replication.kv_sensitivity_json")
    _check_keys(kv["cost_interpolation"], ("no_cache", "cached", "comparison"), "replication.kv_sensitivity_json.cost_interpolation")

    md_texts: dict[str, Any] = {}
    for key, field in (("summary_md", "summary_md"), ("kv_sensitivity_md", "kv_sensitivity_md")):
        if spec.get(field):
            md_path = _resolve(base_dir, spec[field], f"manifest 'replication.{field}'")
            md_texts[key] = {"text": _read_text(md_path), "sha256": _sha256(md_path), "name": md_path.name}
    return {
        "loaded": True,
        "status": "loaded",
        "summary": summary,
        "kv": kv,
        "md_texts": md_texts,
        "source": str(summary_path),
        "source_name": summary_path.name,
        "sha256": _sha256(summary_path),
        "kv_source": str(kv_path),
        "kv_source_name": kv_path.name,
        "kv_sha256": _sha256(kv_path),
    }


def load_diagnostics_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise Phase2DataError("manifest 'diagnostics': expected an object")
    allowed = {"dir", "targets", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase2DataError(f"manifest 'diagnostics': unknown fields {unknown}")
    if "dir" not in spec:
        raise Phase2DataError("manifest 'diagnostics': missing 'dir'")
    dir_path = (base_dir / spec["dir"]).resolve()
    if not dir_path.exists() or not dir_path.is_dir():
        raise Phase2DataError(f"manifest 'diagnostics.dir': directory not found: {dir_path}")
    targets = spec.get("targets") or TARGET_ORDER_DEFAULT
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) and t for t in targets):
        raise Phase2DataError("manifest 'diagnostics.targets': expected a non-empty list of target names")
    loaded: dict[str, Any] = {}
    files: list[dict[str, Any]] = []
    for target in targets:
        tdir = dir_path / target
        agg_path = tdir / "aggregate.json"
        ex_path = tdir / "examples.json"
        for p, lbl in ((agg_path, f"diagnostics[{target}].aggregate"), (ex_path, f"diagnostics[{target}].examples")):
            if not p.exists() or not p.is_file():
                raise Phase2DataError(f"manifest 'diagnostics': missing {lbl} file: {p}")
        agg = _load_json(agg_path, f"diagnostics[{target}].aggregate")
        ex = _load_json(ex_path, f"diagnostics[{target}].examples")
        _check_keys(agg, ("condition", "t_max", "pca", "loopwise_logit_lens_iid", "linear_probes", "attention_lookup", "selected_logit_lens", "selection", "protocol"), f"diagnostics[{target}].aggregate")
        _check_keys(ex, ("examples",), f"diagnostics[{target}].examples")
        if agg.get("condition") != target:
            raise Phase2DataError(f"diagnostics[{target}].aggregate: condition field is {agg.get('condition')!r}")
        if not isinstance(ex["examples"], list) or not ex["examples"]:
            raise Phase2DataError(f"diagnostics[{target}].examples: expected a non-empty examples array")
        if len(ex["examples"]) != agg.get("selection", {}).get("n_selected", len(ex["examples"])):
            raise Phase2DataError(f"diagnostics[{target}]: examples count disagrees with selection.n_selected")
        loaded[target] = {"aggregate": agg, "examples": ex, "aggregate_sha256": _sha256(agg_path), "examples_sha256": _sha256(ex_path)}
        files.append({"target": target, "aggregate": str(agg_path), "examples": str(ex_path)})
    return {
        "loaded": True,
        "status": "loaded",
        "dir": str(dir_path),
        "target_order": list(targets),
        "targets": loaded,
        "files": files,
    }


def load_stretch_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise Phase2DataError("manifest 'stretch': expected an object")
    allowed = {"summary_json", "summary_md", "split_meta_json", "calibration_json", "notes_md", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase2DataError(f"manifest 'stretch': unknown fields {unknown}")
    if "summary_json" not in spec:
        raise Phase2DataError("manifest 'stretch': missing 'summary_json'")
    summary_path = _resolve(base_dir, spec["summary_json"], "manifest 'stretch.summary_json'")
    summary = _load_json(summary_path, "stretch.summary_json")
    _check_keys(summary, ("task", "label", "protocol", "data", "timings", "run_meta", "conditions"), "stretch.summary_json")
    _check_keys(summary["data"], ("sizes", "L_histograms", "overlap_counts", "d4_axioms", "vocab"), "stretch.summary_json.data")
    _check_keys(summary["conditions"], ("looped_adaptive", "looped_adaptive_aux", "looped_r8", "std_c_r8", "cot_l2"), "stretch.summary_json.conditions")
    split_meta = summary["data"]
    split_meta_path = None
    if spec.get("split_meta_json"):
        split_meta_path = _resolve(base_dir, spec["split_meta_json"], "manifest 'stretch.split_meta_json'")
        split_meta = _load_json(split_meta_path, "stretch.split_meta_json")
        _check_keys(split_meta, ("sizes", "L_histograms", "overlap_counts", "d4_axioms", "vocab"), "stretch.split_meta_json")
    calibration = None
    calibration_path = None
    if spec.get("calibration_json"):
        calibration_path = _resolve(base_dir, spec["calibration_json"], "manifest 'stretch.calibration_json'")
        calibration = _load_json(calibration_path, "stretch.calibration_json")
        _check_keys(calibration, ("initial_brief_schedule", "chosen_final_schedule"), "stretch.calibration_json")
    texts: dict[str, Any] = {}
    for key, field in (("summary_md", "summary_md"), ("notes_md", "notes_md")):
        if spec.get(field):
            p = _resolve(base_dir, spec[field], f"manifest 'stretch.{field}'")
            texts[key] = {"text": _read_text(p), "sha256": _sha256(p), "name": p.name}
    return {
        "loaded": True,
        "status": "loaded-exploratory",
        "summary": summary,
        "split_meta": split_meta,
        "calibration": calibration,
        "texts": texts,
        "notes_text": (texts.get("notes_md") or {}).get("text", ""),
        "source": str(summary_path),
        "source_name": summary_path.name,
        "sha256": _sha256(summary_path),
        "split_meta_source": str(split_meta_path) if split_meta_path else str(summary_path),
        "calibration_source": str(calibration_path) if calibration_path else None,
    }


# ---------------------------------------------------------------------------
# Phase 2 view assembly
# ---------------------------------------------------------------------------


def build_phase2_view(bundle: dict[str, Any], palette: dict[str, str], repo_root: Path) -> dict[str, Any]:
    view: dict[str, Any] = {
        "facts": {},
        "headline": {},
        "tables": {},
        "figures": {},
        "fallbacks": {},
        "trajectory": None,
        "diag": None,
        "replication": None,
        "evidence": {
            "theory": bool(bundle.get("theory", {}).get("loaded")),
            "literature": bool(bundle.get("literature", {}).get("loaded")),
            "results": bool(bundle.get("results", {}).get("loaded")),
            "replication": bool(bundle.get("replication", {}).get("loaded")),
            "diagnostics": bool(bundle.get("diagnostics", {}).get("loaded")),
            "stretch": bool(bundle.get("stretch", {}).get("loaded")),
            "lab_notebook": bool(bundle.get("lab_notebook", {}).get("loaded")),
        },
    }
    if bundle.get("results", {}).get("loaded"):
        _process_results(view, bundle["results"], palette, repo_root)
    if bundle.get("diagnostics", {}).get("loaded"):
        _process_diagnostics(view, bundle["diagnostics"], palette)
    if bundle.get("replication", {}).get("loaded"):
        _process_replication(view, bundle["replication"], palette, repo_root)
    if bundle.get("stretch", {}).get("loaded") and bundle["stretch"].get("status") == "loaded-exploratory":
        _process_stretch(view, bundle["stretch"], palette, repo_root)
    _build_status_table(view, bundle)
    # Fixed manifest provenance used by the appendix even if a section is missing.
    view["evidence"]["stretch_note"] = (
        "A stretch payload was supplied via the optional manifest key."
        if view["evidence"]["stretch"]
        else "No results/phase2/stretch artifact has been supplied; this slot remains reserved."
    )
    return view


# ---------------------------------------------------------------------------
# Results (pointer chasing)
# ---------------------------------------------------------------------------


def _index_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {tuple(row[k] for k in keys): row for row in rows}


def _base_layout(palette: dict[str, str], **overrides: Any) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "autosize": True,
        "font": {"family": SANS, "size": 12, "color": palette["ink"]},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 62, "r": 22, "t": 20, "b": 72},
        "hovermode": "closest",
        "hoverlabel": {"bgcolor": palette["card"], "bordercolor": palette["rule_strong"], "font": {"family": SANS, "size": 12, "color": palette["ink"]}},
        "legend": {"orientation": "h", "x": 0.0, "y": -0.24, "xanchor": "left", "yanchor": "top", "font": {"size": 10.5, "color": palette["ink2"]}, "bgcolor": "rgba(0,0,0,0)"},
    }
    layout.update(overrides)
    return layout


def _axis(title: str, palette: dict[str, str], **extra: Any) -> dict[str, Any]:
    d = {
        "title": {"text": title, "font": {"size": 11.5, "color": palette["ink2"]}},
        "gridcolor": palette["grid"],
        "zerolinecolor": "rgba(0,0,0,0)",
        "linecolor": palette["rule_strong"],
        "tickfont": {"size": 10.5, "color": palette["muted"]},
        "automargin": True,
    }
    d.update(extra)
    return d


def _anno(text: str, x: Any, y: Any, palette: dict[str, str], **extra: Any) -> dict[str, Any]:
    d = {
        "x": x,
        "y": y,
        "text": text,
        "showarrow": False,
        "font": {"size": 10.5, "color": palette["muted"], "family": SANS},
        "bgcolor": "rgba(0,0,0,0)",
        "xref": "x",
        "yref": "y",
    }
    d.update(extra)
    return d


def _log_ticks(lo: float, hi: float) -> tuple[list[float], list[str]]:
    exp_lo, exp_hi = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    vals: list[float] = []
    texts: list[str] = []
    for e in range(exp_lo, exp_hi + 1):
        for m in (1, 3):
            v = m * (10 ** e)
            if lo <= v <= hi:
                vals.append(v)
                texts.append(flops(v).replace(".000K", "K"))
    return vals, texts


def _process_results(view: dict[str, Any], section: dict[str, Any], palette: dict[str, str], repo_root: Path) -> None:
    s = section["summary"]
    meta = s["meta"]
    cfg = meta["config"]
    data_meta = meta["data"]
    aggs = s["aggregates"]
    head_rows = aggs["direct_headline"]
    cot_rows = aggs["cot"]
    sweep_rows = aggs["direct_loop_sweep"]
    byk_rows = aggs["direct_by_k"]
    head = _index_rows(head_rows, ("condition_id", "split"))
    cot = _index_rows(cot_rows, ("condition_id", "budget", "split"))
    sweep = _index_rows(sweep_rows, ("condition_id", "split", "t"))
    byk = _index_rows(byk_rows, ("condition_id", "split", "t", "k"))
    conds = {c["id"]: c for c in meta["conditions"]}
    facts = view["facts"]

    # --- protocol and run facts (all from official config / summary meta) ---
    total_s = float(meta["total_seconds"])
    notes_tests = None
    notes_path = repo_root / "phase2" / "OFFICIAL_NOTES.md"
    if notes_path.exists():
        m = re.search(r"(\d+)\s+passed", notes_text := notes_path.read_text(encoding="utf-8"))
        notes_tests = int(m.group(1)) if m else None
    cfg_conditions = {c["id"]: c for c in cfg["conditions"]}
    run_ids = {r["condition_id"]: r for r in s["runs"]}
    aa_losses = [r["final_loss"] for r in s["runs"] if r["condition_id"] == "looped_adaptive_aux"]
    # Seed offsets: looped variants share offset 8 (paired init); controls use other offsets.
    offset_groups: dict[int, list[str]] = {}
    for c in meta["conditions"]:
        off = c.get("seed_offset")
        if off is not None:
            offset_groups.setdefault(int(off), []).append(c["id"])
    loom = next((grp for grp in offset_groups.values() if "looped_r8" in grp), [])
    other_offsets = ", ".join(f"{cid}={off}" for off, grp in offset_groups.items() if grp is not loom for cid in grp)
    facts.update(
        {
            "p2_schema": meta["summary_schema"],
            "p2_n_runs": str(len(s["runs"])),
            "p2_n_conditions": str(len(meta["conditions"])),
            "p2_n_seeds": str(len(meta["seeds"])),
            "p2_seeds": ", ".join(str(x) for x in meta["seeds"]),
            "p2_base_seed": str(meta.get("base_seed")),
            "p2_device": str(meta.get("device_selected", "")).upper(),
            "p2_wall_min": f"{total_s / 60.0:.1f}",
            "p2_wall_s": f"{total_s:,.1f}",
            "p2_tests": str(notes_tests) if notes_tests else "—",
            "p2_chance": f"{100.0 / float(data_meta['m']):.1f}%",
            "p2_m": str(data_meta["m"]),
            "p2_vocab": str(data_meta["vocab_size"]),
            "p2_max_seq": str(data_meta["max_seq_len"]),
            "p2_train_size": f"{data_meta['sizes']['train']:,}",
            "p2_eval_size": f"{data_meta['sizes']['iid']:,}",
            "p2_train_k": f"{data_meta['train_k'][0]}–{data_meta['train_k'][-1]}",
            "p2_mid_k": f"{data_meta['eval_k_ranges']['ood_mid'][0]}–{data_meta['eval_k_ranges']['ood_mid'][1]}",
            "p2_long_k": f"{data_meta['eval_k_ranges']['ood_long'][0]}–{data_meta['eval_k_ranges']['ood_long'][1]}",
            "p2_d_model": str(cfg["model"]["d_model"]),
            "p2_n_heads": str(cfg["model"]["n_heads"]),
            "p2_d_ff": str(cfg["model"]["d_ff"]),
            "p2_loop_enc_scale": str(cfg["model"]["loop_enc_scale"]),
            "p2_direct_epochs": str(cfg["training"]["epochs"]),
            "p2_cot_epochs": str(cfg["training"]["cot_overrides"]["epochs"]),
            "p2_batch": str(cfg["training"]["batch_size"]),
            "p2_lr": str(cfg["training"]["lr"]),
            "p2_cot_samples": f"{int(run_ids['cot_l2']['n_samples']):,}",
            "p2_cutoffs": "{" + ", ".join(str(x) for x in cfg["cot"]["cutoff_budgets"]) + "}",
            "p2_aa_total_loss_min": f"{min(aa_losses):.2f}",
            "p2_aa_total_loss_max": f"{max(aa_losses):.2f}",
            "p2_config_rel": "phase2/configs/official.json",
            "p2_total_unique_tables_train": f"{data_meta['unique_tables']['train']:,}",
            "p2_seed_offset_note": (
                f"Looped variants share seed offset {next((off for off, grp in offset_groups.items() if grp is loom), '—')} "
                f"({', '.join(loom)}) and are paired; controls use unpaired offsets ({other_offsets})."
            ),
            "p2_data_seed": str(data_meta.get("base_seed", meta.get("base_seed", "—"))),
            "p2_cost_convention_no_cache": (
                "No-cache FLOPs count logical unpadded token positions; real batched matmuls include padding overhead."
            ),
            "p2_cost_convention_kv": (
                "Optimistic analytic KV-cache estimates (not an implemented decoder or runtime). Phase 2 prefill counts a "
                "last-position-only LM head when budget > 0, whereas Phase 1 and the colouring replication count the LM head "
                "over all prefill positions; absolute KV numbers are not directly comparable across phases (ratios are within-analysis)."
            ),
        }
    )
    # Dataset reuse at table level (disjointness is at prompt-key level, not table level).
    # Computed from data/*.npz so the statement stays tied to the artifact.
    try:
        import numpy as _np

        data_dir = Path(section["source"]).parent / "data"
        tr = _np.load(data_dir / "train.npz")
        tr_tables = {int(t) for t in tr["table_id"]}
        tr_pairs = {(int(t), int(st)) for t, st in zip(tr["table_id"], tr["start"])}
        reuse_txt, pair_txt = [], []
        for split_key, split_name in (("iid", "IID"), ("ood_mid", "OOD_MID"), ("ood_long", "OOD_LONG")):
            z = _np.load(data_dir / f"{split_key}.npz")
            rows = list(zip(map(int, z["table_id"]), map(int, z["start"]), map(int, z["k"])))
            tab_shared = sum(1 for t, _, _ in rows if t in tr_tables) / len(rows) * 100
            pair_shared = sum(1 for t, st, k in rows if (t, st) in tr_pairs) / len(rows) * 100
            reuse_txt.append(f"{split_name} {tab_shared:.1f}%")
            pair_txt.append(f"{split_name} {pair_shared:.1f}%")
        facts["p2_eval_table_reuse"] = " / ".join(reuse_txt)
        facts["p2_eval_pair_reuse"] = " / ".join(pair_txt)
    except Exception:
        facts["p2_eval_table_reuse"] = "—"
        facts["p2_eval_pair_reuse"] = "—"
    # Mean k values from the official split histograms (used in prose about cost curves).
    kh = data_meta.get("k_histograms", {})
    for key, hist_key in (("iid", "iid"), ("mid", "ood_mid"), ("long", "ood_long")):
        hist = kh.get(hist_key, {})
        total = sum(hist.values()) if isinstance(hist, dict) else 0
        if total:
            facts[f"p2_mean_k_{key}"] = f"{sum(int(k) * n for k, n in hist.items()) / total:.1f}"
    facts["p2_iid_k_lo"], facts["p2_iid_k_hi"] = str(data_meta["train_k"][0]), str(data_meta["train_k"][-1])
    facts["p2_train_tables"] = f"{data_meta['unique_tables'].get('train', 0):,}"
    facts["p2_eval_overlaps"] = ", ".join(
        f"{k}={v}" for k, v in (data_meta.get("overlap_counts") or {}).items()
    ) if isinstance(data_meta.get("overlap_counts"), dict) else str(data_meta.get("overlap_counts", "—"))

    # --- headline dict for templates ---
    for cid in HEADLINE_ORDER:
        view["headline"][cid] = {}
        for split in ("iid", "ood_mid", "ood_long"):
            r = head[(cid, split)]
            raw_pm = pm(r["accuracy_mean"], r["accuracy_std"])
            nonc_pm = pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"])
            view["headline"][cid][split] = {
                "t": r["t"],
                "t_label": "k" if r["t"] == "k" else str(r["t"]),
                "params": r["params"],
                "raw_pm": raw_pm,
                "raw_rng": rng(r["accuracy_min"], r["accuracy_max"]),
                "raw_mean": r["accuracy_mean"],
                "raw_std": r["accuracy_std"],
                "raw_min": r["accuracy_min"],
                "raw_max": r["accuracy_max"],
                "nonc_pm": nonc_pm,
                "nonc_rng": rng(r["noncoincident_accuracy_min"], r["noncoincident_accuracy_max"]),
                "nonc_mean": r["noncoincident_accuracy_mean"],
                "nonc_std": r["noncoincident_accuracy_std"],
                "nonc_min": r["noncoincident_accuracy_min"],
                "nonc_max": r["noncoincident_accuracy_max"],
                "same": abs(r["accuracy_mean"] - r["noncoincident_accuracy_mean"]) < 1e-12,
                "nc": r["no_cache_flops_mean"],
                "kv": r["kv_cache_flops_mean"],
                "nc_fmt": flops(r["no_cache_flops_mean"]),
                "kv_fmt": flops(r["kv_cache_flops_mean"]),
                "seeds": r["accuracy_values"],
            }

    h = view["headline"]

    def nonc(cid: str, split: str) -> float:
        return h[cid][split]["nonc_mean"]

    # --- direct headline facts ---
    f = facts
    for key, cid in (
        ("aa", "looped_adaptive_aux"),
        ("ad", "looped_adaptive"),
        ("l8", "looped_r8"),
        ("l8a", "looped_r8_aux"),
        ("hrt", "hrt"),
        ("sc8", "std_c_r8"),
        ("sp", "std_p"),
    ):
        for split, sfx in (("iid", "iid"), ("ood_mid", "mid"), ("ood_long", "long")):
            row = h[cid][split]
            f[f"{key}_{sfx}_nonc"] = row["nonc_pm"]
            f[f"{key}_{sfx}_nonc_rng"] = row["nonc_rng"]
            f[f"{key}_{sfx}_raw"] = row["raw_pm"]
            f[f"{key}_{sfx}_raw_rng"] = row["raw_rng"]
    f["aa_gain_iid"] = pp(nonc("looped_adaptive_aux", "iid"), nonc("looped_adaptive", "iid"))
    f["aa_gain_mid"] = pp(nonc("looped_adaptive_aux", "ood_mid"), nonc("looped_adaptive", "ood_mid"))
    f["aa_gain_long"] = pp(nonc("looped_adaptive_aux", "ood_long"), nonc("looped_adaptive", "ood_long"))
    # Per-seed paired IID aux gain (same shared init/data order for the k-conditioned pair).
    _aa_iid_vals = next(r["accuracy_values"] for r in head_rows if r["condition_id"] == "looped_adaptive_aux" and r["split"] == "iid")
    _ad_iid_vals = next(r["accuracy_values"] for r in head_rows if r["condition_id"] == "looped_adaptive" and r["split"] == "iid")
    _gains = [(a - b) * 100 for a, b in zip(_aa_iid_vals, _ad_iid_vals)]
    f["aa_gain_iid_perseed"] = " / ".join(f"{g:+.2f}".rstrip("0").rstrip(".") for g in _gains) + " pp"
    f["aa_gain_iid_seeds_positive"] = str(sum(1 for g in _gains if g > 0))
    f["aa_gain_iid_concentrated"] = "yes" if max(_gains) > 2 * (sum(_gains) / len(_gains)) else "no"
    f["aa_vs_sc8_iid"] = pp(nonc("looped_adaptive_aux", "iid"), nonc("std_c_r8", "iid"))
    f["aa_vs_l8_long"] = pp(nonc("looped_adaptive_aux", "ood_long"), nonc("looped_r8", "ood_long"))
    f["aa_vs_sc8_long"] = pp(nonc("looped_adaptive_aux", "ood_long"), nonc("std_c_r8", "ood_long"))
    f["aa_vs_sp_long"] = pp(nonc("looped_adaptive_aux", "ood_long"), nonc("std_p", "ood_long"))
    f["l8_nonc_gap_mid"] = f"{(h['looped_r8']['ood_mid']['raw_mean'] - h['looped_r8']['ood_mid']['nonc_mean']) * 100:.1f} pp"
    f["l8_nonc_gap_long"] = f"{(h['looped_r8']['ood_long']['raw_mean'] - h['looped_r8']['ood_long']['nonc_mean']) * 100:.1f} pp"
    f["hrt_nonc_gap_long"] = f"{(h['hrt']['ood_long']['raw_mean'] - h['hrt']['ood_long']['nonc_mean']) * 100:.1f} pp"
    f["aa_iid_spread_pp"] = f"{(h['looped_adaptive_aux']['iid']['raw_max'] - h['looped_adaptive_aux']['iid']['raw_min']) * 100:.1f}"
    f["aa_iid_err"] = f"{100 - nonc('looped_adaptive_aux', 'iid') * 100:.0f}%"
    f["aa_long_err"] = f"{100 - nonc('looped_adaptive_aux', 'ood_long') * 100:.0f}%"
    f["aa_iid_byk"] = " / ".join(
        f"{byk[('looped_adaptive_aux', 'iid', 'k', k)]['accuracy_mean'] * 100:.1f}" for k in range(1, 9)
    )
    f["aa_long_byk"] = " / ".join(
        f"{byk[('looped_adaptive_aux', 'ood_long', 'k', k)]['accuracy_mean'] * 100:.1f}%" for k in range(13, 17)
    )
    f["aa_iid_t16_fixed"] = pm(sweep[("looped_adaptive_aux", "iid", 16)]["noncoincident_accuracy_mean"], sweep[("looped_adaptive_aux", "iid", 16)]["noncoincident_accuracy_std"])
    f["aa_long_t16_fixed"] = pm(sweep[("looped_adaptive_aux", "ood_long", 16)]["noncoincident_accuracy_mean"], sweep[("looped_adaptive_aux", "ood_long", 16)]["noncoincident_accuracy_std"])
    f["aa_long_nocache"] = flops(h["looped_adaptive_aux"]["ood_long"]["nc"])
    f["aa_long_kv"] = flops(h["looped_adaptive_aux"]["ood_long"]["kv"])
    f["aa_iid_nocache"] = flops(h["looped_adaptive_aux"]["iid"]["nc"])
    f["aa_iid_kv"] = flops(h["looped_adaptive_aux"]["iid"]["kv"])
    f["aa_mid_nocache"] = flops(h["looped_adaptive_aux"]["ood_mid"]["nc"])
    f["aa_mid_kv"] = flops(h["looped_adaptive_aux"]["ood_mid"]["kv"])
    f["l8_iid_nocache"] = flops(h["looped_r8"]["iid"]["nc"])
    f["l8_iid_kv"] = flops(h["looped_r8"]["iid"]["kv"])
    f["l8_long_nocache"] = flops(h["looped_r8"]["ood_long"]["nc"])
    f["l8_long_kv"] = flops(h["looped_r8"]["ood_long"]["kv"])
    f["l8_mid_nocache"] = flops(h["looped_r8"]["ood_mid"]["nc"])
    f["ad_long_nocache"] = flops(h["looped_adaptive"]["ood_long"]["nc"])
    f["ad_long_kv"] = flops(h["looped_adaptive"]["ood_long"]["kv"])
    f["ad_iid_nocache"] = flops(h["looped_adaptive"]["iid"]["nc"])
    f["ad_iid_kv"] = flops(h["looped_adaptive"]["iid"]["kv"])
    # std_p raw/non-coincident decomposition on OOD_LONG at t = 1.
    _sp_rows = [r for r in s["direct_rows"] if r["condition_id"] == "std_p" and r["split"] == "ood_long" and r["is_headline"]]
    if _sp_rows:
        _coinc_rate = sum(float(r.get("coincidence_rate_overall", 0.0)) for r in _sp_rows) / len(_sp_rows)
        _corr_share = []
        for r in _sp_rows:
            nc = int(r.get("n_noncoincident", 0))
            tot_corr = float(r.get("accuracy", 0.0)) * int(r.get("n", 1))
            nc_corr = float(r.get("noncoincident_accuracy", 0.0)) * nc
            if tot_corr > 0:
                _corr_share.append(max(0.0, (tot_corr - nc_corr) / tot_corr))
        f["sp_long_coincident_rate"] = pct(_coinc_rate)
        if _corr_share:
            _lo, _hi = min(_corr_share) * 100, max(_corr_share) * 100
            f["sp_long_coincident_correct_share"] = f"{_lo:.1f}%" if abs(_hi - _lo) < 0.05 else f"{_lo:.1f}–{_hi:.1f}%"
        else:
            f["sp_long_coincident_correct_share"] = "—"
    else:
        f["sp_long_coincident_rate"] = "—"
        f["sp_long_coincident_correct_share"] = "—"
    f["sc8_iid_nocache"] = flops(h["std_c_r8"]["iid"]["nc"])
    f["sp_iid_nocache"] = flops(h["std_p"]["iid"]["nc"])
    f["sp_iid_kv"] = flops(h["std_p"]["iid"]["kv"])
    f["sp_long_nocache"] = flops(h["std_p"]["ood_long"]["nc"])
    f["hrt_iid_nocache"] = flops(h["hrt"]["iid"]["nc"])
    f["hrt_iid_kv"] = flops(h["hrt"]["iid"]["kv"])
    f["hrt_long_nocache"] = flops(h["hrt"]["ood_long"]["nc"])
    f["hrt_long_kv"] = flops(h["hrt"]["ood_long"]["kv"])

    # --- HRT fixed-t sweep facts ---
    for t in (12, 16):
        for split, sfx in (("iid", "iid"), ("ood_mid", "mid"), ("ood_long", "long")):
            r = sweep[("hrt", split, t)]
            f[f"hrt_t{t}_{sfx}_raw"] = pm(r["accuracy_mean"], r["accuracy_std"])
            f[f"hrt_t{t}_{sfx}_nonc"] = pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"])
            f[f"hrt_t{t}_{sfx}_nonc_rng"] = rng(r["noncoincident_accuracy_min"], r["noncoincident_accuracy_max"])
            f[f"hrt_t{t}_{sfx}_raw_rng"] = rng(r["accuracy_min"], r["accuracy_max"])
    f["hrt_t16_long_nocache"] = flops(sweep[("hrt", "ood_long", 16)]["no_cache_flops_mean"])
    f["hrt_t12_long_nocache"] = flops(sweep[("hrt", "ood_long", 12)]["no_cache_flops_mean"])
    f["hrt_t12_iid_nocache"] = flops(sweep[("hrt", "iid", 12)]["no_cache_flops_mean"])
    l8_16 = sweep[("looped_r8", "ood_long", 16)]
    f["l8_t16_long_nonc"] = pm(l8_16["noncoincident_accuracy_mean"], l8_16["noncoincident_accuracy_std"])
    f["l8_t16_long_raw"] = pm(l8_16["accuracy_mean"], l8_16["accuracy_std"])
    f["l8_t16_iid_nonc"] = pm(sweep[("looped_r8", "iid", 16)]["noncoincident_accuracy_mean"], sweep[("looped_r8", "iid", 16)]["noncoincident_accuracy_std"])
    aa16 = sweep[("looped_adaptive_aux", "ood_long", 16)]
    f["aa_t16_long_nonc"] = pm(aa16["noncoincident_accuracy_mean"], aa16["noncoincident_accuracy_std"])
    f["aa_t16_nocache"] = flops(aa16["no_cache_flops_mean"])
    aa16_iid = sweep[("looped_adaptive_aux", "iid", 16)]
    ad16_iid = sweep[("looped_adaptive", "iid", 16)]
    f["aa_t16_iid_nonc"] = pm(aa16_iid["noncoincident_accuracy_mean"], aa16_iid["noncoincident_accuracy_std"])
    f["ad_t16_iid_nonc"] = pm(ad16_iid["noncoincident_accuracy_mean"], ad16_iid["noncoincident_accuracy_std"])
    f["hrt_t16_iid_nonc_short"] = f"{sweep[('hrt', 'iid', 16)]['noncoincident_accuracy_mean'] * 100:.1f}%"
    f["ad_t16_iid_short"] = f"{ad16_iid['noncoincident_accuracy_mean'] * 100:.1f}%"
    f["aa_t16_iid_short"] = f"{aa16_iid['noncoincident_accuracy_mean'] * 100:.1f}%"
    f["aa_t16_long_short"] = f"{aa16['noncoincident_accuracy_mean'] * 100:.1f}%"
    f["hrt_t16_long_short"] = f"{sweep[('hrt', 'ood_long', 16)]['noncoincident_accuracy_mean'] * 100:.1f}%"
    f["hrt_t16_long_nocache_short"] = flops(sweep[("hrt", "ood_long", 16)]["no_cache_flops_mean"])
    f["hrt_t16_iid_nocache"] = flops(sweep[("hrt", "iid", 16)]["no_cache_flops_mean"])
    f["hrt_t16_sweep_note"] = "At fixed t = 16 all splits have t ≥ k; fixed-t=16 includes loop/position extrapolation for looped, HRT and k-conditioned models."

    # --- CoT facts ---
    cot_facts = {}
    for cid in ("cot_l1", "cot_l2"):
        for T in COT_BUDGETS:
            for split in ("iid", "ood_mid", "ood_long"):
                r = cot[(cid, T, split)]
                cot_facts[(cid, T, split)] = r
    f["cot2_t0_iid"] = pm(cot_facts[("cot_l2", 0, "iid")]["final_accuracy_mean"], cot_facts[("cot_l2", 0, "iid")]["final_accuracy_std"])
    f["cot1_t8_iid"] = pm(cot_facts[("cot_l1", 8, "iid")]["final_accuracy_mean"], cot_facts[("cot_l1", 8, "iid")]["final_accuracy_std"])
    f["cot1_t8_iid_rng"] = rng(cot_facts[("cot_l1", 8, "iid")]["final_accuracy_min"], cot_facts[("cot_l1", 8, "iid")]["final_accuracy_max"])
    f["cot1_t8_prefix"] = pct(cot_facts[("cot_l1", 8, "iid")]["trace_prefix_exact_rate_mean"])
    f["cot2_t8_iid"] = pm(cot_facts[("cot_l2", 8, "iid")]["final_accuracy_mean"], cot_facts[("cot_l2", 8, "iid")]["final_accuracy_std"])
    f["cot2_t8_iid_rng"] = rng(cot_facts[("cot_l2", 8, "iid")]["final_accuracy_min"], cot_facts[("cot_l2", 8, "iid")]["final_accuracy_max"])
    f["cot2_t8_mid"] = pm(cot_facts[("cot_l2", 8, "ood_mid")]["final_accuracy_mean"], cot_facts[("cot_l2", 8, "ood_mid")]["final_accuracy_std"])
    f["cot2_t8_mid_rng"] = rng(cot_facts[("cot_l2", 8, "ood_mid")]["final_accuracy_min"], cot_facts[("cot_l2", 8, "ood_mid")]["final_accuracy_max"])
    f["cot2_t8_mid_spread"] = f"{(cot_facts[('cot_l2', 8, 'ood_mid')]['final_accuracy_max'] - cot_facts[('cot_l2', 8, 'ood_mid')]['final_accuracy_min']) * 100:.1f} pp"
    f["cot2_t8_long"] = pm(cot_facts[("cot_l2", 8, "ood_long")]["final_accuracy_mean"], cot_facts[("cot_l2", 8, "ood_long")]["final_accuracy_std"])
    f["cot2_t8_long_rng"] = rng(cot_facts[("cot_l2", 8, "ood_long")]["final_accuracy_min"], cot_facts[("cot_l2", 8, "ood_long")]["final_accuracy_max"])
    c2i = cot_facts[("cot_l2", 8, "iid")]
    c2m = cot_facts[("cot_l2", 8, "ood_mid")]
    c2l = cot_facts[("cot_l2", 8, "ood_long")]
    f["cot2_t8_iid_prefix"] = pct(c2i["trace_prefix_exact_rate_mean"])
    f["cot2_t8_iid_full"] = pct(c2i["trace_full_exact_rate_mean"])
    f["cot2_t8_iid_step"] = pct(c2i["trace_step_accuracy_micro_mean"])
    f["cot2_t8_iid_trace"] = f"{c2i['mean_trace_len_mean']:.2f}"
    f["cot2_t8_mid_trace"] = f"{c2m['mean_trace_len_mean']:.2f}"
    f["cot2_t8_mid_marker"] = pct(c2m["marker_emitted_rate_mean"])
    f["cot2_t8_mid_forced"] = pct(c2m["forced_marker_rate_mean"])
    f["cot2_t8_mid_prefix"] = pct(c2m["trace_prefix_exact_rate_mean"])
    f["cot2_t8_mid_full"] = pct(c2m["trace_full_exact_rate_mean"], 3)
    f["cot2_t8_mid_step"] = pct(c2m["trace_step_accuracy_micro_mean"])
    f["cot2_t8_long_trace"] = f"{c2l['mean_trace_len_mean']:.2f}"
    f["cot2_t8_long_marker"] = pct(c2l["marker_emitted_rate_mean"])
    f["cot2_t8_long_forced"] = pct(c2l["forced_marker_rate_mean"])
    f["cot2_t8_long_prefix"] = pct(c2l["trace_prefix_exact_rate_mean"])
    f["cot2_t8_long_prefix_nonempty"] = pct(c2l["trace_prefix_exact_nonempty_rate_mean"])
    f["cot2_t8_long_full"] = pct(c2l["trace_full_exact_rate_mean"])
    f["cot2_t8_long_step"] = pct(c2l["trace_step_accuracy_micro_mean"])
    f["cot2_t8_mid_prefix_nonempty"] = pct(c2m["trace_prefix_exact_nonempty_rate_mean"])
    f["cot2_t0_iid_prefix"] = pct(cot_facts[("cot_l2", 0, "iid")]["trace_prefix_exact_rate_mean"])
    f["cot2_t0_iid_full"] = pct(cot_facts[("cot_l2", 0, "iid")]["trace_full_exact_rate_mean"])
    f["cot2_kmax_train_tokens"] = str(int(data_meta["train_k"][-1]) - 1)
    f["cot2_kmax_mid_tokens"] = str(int(data_meta["eval_k_ranges"]["ood_mid"][1]) - 1)
    f["cot2_kmax_long_tokens"] = str(int(data_meta["eval_k_ranges"]["ood_long"][1]) - 1)
    f["cot2_train_k_hi"] = str(int(data_meta["train_k"][-1]))
    # Required trace tokens = k - 1; report the full per-example range and its mean, not just the max k.
    _mid_lo, _mid_hi = (int(x) for x in data_meta["eval_k_ranges"]["ood_mid"])
    _long_lo, _long_hi = (int(x) for x in data_meta["eval_k_ranges"]["ood_long"])
    f["cot2_mid_trace_needed"] = f"{_mid_lo - 1}–{_mid_hi - 1} (mean {((_mid_lo - 1) + (_mid_hi - 1)) / 2:.1f})"
    f["cot2_long_trace_needed"] = f"{_long_lo - 1}–{_long_hi - 1} (mean {((_long_lo - 1) + (_long_hi - 1)) / 2:.1f})"
    f["cot2_iid_nc"] = flops(c2i["mean_no_cache_flops_mean"])
    f["cot2_iid_kv"] = flops(c2i["mean_kv_cache_flops_mean"])
    f["cot2_mid_nc"] = flops(c2m["mean_no_cache_flops_mean"])
    f["cot2_mid_kv"] = flops(c2m["mean_kv_cache_flops_mean"])
    f["cot2_long_nc"] = flops(c2l["mean_no_cache_flops_mean"])
    f["cot2_long_kv"] = flops(c2l["mean_kv_cache_flops_mean"])
    # Cost comparisons across accounting regimes
    f["ratio_cot_aa_iid_nc"] = f"{c2i['mean_no_cache_flops_mean'] / h['looped_adaptive_aux']['iid']['nc']:.2f}×"
    f["ratio_cot_aa_iid_kv"] = f"{c2i['mean_kv_cache_flops_mean'] / h['looped_adaptive_aux']['iid']['kv']:.2f}×"
    f["ratio_cot_aa_long_nc"] = f"{c2l['mean_no_cache_flops_mean'] / h['looped_adaptive_aux']['ood_long']['nc']:.2f}×"
    f["ratio_cot_aa_long_kv"] = f"{c2l['mean_kv_cache_flops_mean'] / h['looped_adaptive_aux']['ood_long']['kv']:.2f}×"
    # Trace-budget shape facts
    f["cot2_t0_iid_trace"] = f"{cot_facts[('cot_l2', 0, 'iid')]['mean_trace_len_mean']:.2f}"
    f["cot2_t0_long_trace"] = f"{cot_facts[('cot_l2', 0, 'ood_long')]['mean_trace_len_mean']:.2f}"
    f["cot2_t16_long"] = pm(cot_facts[("cot_l2", 16, "ood_long")]["final_accuracy_mean"], cot_facts[("cot_l2", 16, "ood_long")]["final_accuracy_std"])
    f["cot2_t16_long_rng"] = rng(cot_facts[("cot_l2", 16, "ood_long")]["final_accuracy_min"], cot_facts[("cot_l2", 16, "ood_long")]["final_accuracy_max"])

    _results_tables(view, s, head, cot, sweep, head_rows, conds)
    _results_figures(view, s, palette, head, cot, sweep, byk, head_rows, cot_rows, sweep_rows, byk_rows)
    _build_comparison(view, s, head, cot, conds)


COMPARISON_LABELS = {
    "looped_adaptive_aux": "k-conditioned + aux (t = k)",
    "looped_adaptive": "k-conditioned (t = k)",
    "looped_r8_aux": "Looped R8 + aux (t = 8)",
    "looped_r8": "Looped R8 (t = 8)",
    "hrt": "HRT (t = 12)",
    "std_c_r8": "Std_c R8 (t = 8)",
    "std_p": "Std_p (t = 1)",
}
COMPARISON_SHORT = {
    "looped_adaptive_aux": "k-cond.+aux",
    "looped_adaptive": "k-cond.",
    "looped_r8_aux": "Looped R8 + aux",
    "looped_r8": "Looped R8",
    "hrt": "HRT (t=12)",
    "std_c_r8": "Std_c R8",
    "std_p": "Std_p (t=1)",
}
COMPARISON_BADGE = {
    "looped_adaptive_aux": "oracle horizon · t = k · +aux",
    "looped_adaptive": "oracle horizon · t = k",
    "looped_r8_aux": "fixed t = 8 · +aux",
    "looped_r8": "fixed t = 8",
    "hrt": "HRT · headline t = 12",
    "std_c_r8": "untied 8-block · t = 8",
    "std_p": "1-block · t = 1",
}
COMPARISON_PROTOCOL = {
    "looped_adaptive_aux": "Oracle-horizon k-conditioned loop (harness supplies t = k; no learned halting) with training-only auxiliary readouts. Raw = non-coincident because t = k.",
    "looped_adaptive": "Oracle-horizon k-conditioned loop (harness supplies t = k; no learned halting). Raw = non-coincident because t = k.",
    "looped_r8_aux": "Fixed-depth weight-looped model with training-only auxiliary readouts; t = 8. OOD rows at t < k are sensitive to cycle coincidence.",
    "looped_r8": "Fixed-depth weight-looped model; t = 8. OOD rows at t < k are sensitive to cycle coincidence.",
    "hrt": "Horizon-randomised looped arm; headline fixed t = 12. IID and OOD_MID (k ≤ 12) are genuine; OOD_LONG (k = 13–16) raw is cycle-coincidence inflated, so compare with non-coincident.",
    "std_c_r8": "Compute-matched untied 8-block standard baseline; t = 8. OOD rows at t < k are sensitive to cycle coincidence.",
    "std_p": "Parameter-matched one-block standard baseline; t = 1. Raw vs non-coincident differ substantially on OOD because many examples satisfy f^1(s) = f^k(s).",
}


def _build_comparison(
    view: dict[str, Any],
    s: dict[str, Any],
    head: dict[tuple[Any, ...], dict[str, Any]],
    cot: dict[tuple[Any, ...], dict[str, Any]],
    conds: dict[str, dict[str, Any]],
) -> None:
    """Pruned payload + fallback for the Phase 2 comparison explorer (built from summary.json)."""
    rows: list[dict[str, Any]] = []
    fb_rows: list[list[str]] = []
    for cid in HEADLINE_ORDER:
        r0 = head[(cid, "iid")]
        splits: dict[str, Any] = {}
        for split in ("iid", "ood_mid", "ood_long"):
            r = head[(cid, split)]
            splits[split] = {
                "raw": {"mean": r["accuracy_mean"], "sd": r["accuracy_std"], "min": r["accuracy_min"], "max": r["accuracy_max"]},
                "nonc": {
                    "mean": r["noncoincident_accuracy_mean"],
                    "sd": r["noncoincident_accuracy_std"],
                    "min": r["noncoincident_accuracy_min"],
                    "max": r["noncoincident_accuracy_max"],
                },
                "nc": r["no_cache_flops_mean"],
                "kv": r["kv_cache_flops_mean"],
            }
            for metric_key, metric_label in (("nonc", "Non-coincident"), ("raw", "Raw")):
                st = splits[split][metric_key]
                fb_rows.append(
                    [
                        cid,
                        SPLIT_LABEL[split],
                        metric_label,
                        pm(st["mean"], st["sd"]),
                        rng(st["min"], st["max"]),
                        flops(r["no_cache_flops_mean"]),
                        flops(r["kv_cache_flops_mean"]),
                        f"{int(r['params']):,}",
                    ]
                )
        rows.append(
            {
                "id": cid,
                "kind": "direct",
                "label": COMPARISON_LABELS[cid],
                "short": COMPARISON_SHORT[cid],
                "badge": COMPARISON_BADGE[cid],
                "protocol": COMPARISON_PROTOCOL[cid],
                "role": CONDITION_ROLE.get(cid, "neutral"),
                "params": int(r0["params"]),
                "t_label": "k" if r0["t"] == "k" else str(r0["t"]),
                "splits": splits,
            }
        )
    cot_payload_splits: dict[str, Any] = {}
    cot_params = int(conds["cot_l2"].get("params", 0))
    for split in ("iid", "ood_mid", "ood_long"):
        r = cot[("cot_l2", 8, split)]
        cot_payload_splits[split] = {
            "final": {
                "mean": r["final_accuracy_mean"],
                "sd": r["final_accuracy_std"],
                "min": r["final_accuracy_min"],
                "max": r["final_accuracy_max"],
            },
            "nc": r["mean_no_cache_flops_mean"],
            "kv": r["mean_kv_cache_flops_mean"],
        }
        fb_rows.append(
            [
                "cot_l2 · T=8",
                SPLIT_LABEL[split],
                "Final (reference)",
                pm(r["final_accuracy_mean"], r["final_accuracy_std"]),
                rng(r["final_accuracy_min"], r["final_accuracy_max"]),
                flops(r["mean_no_cache_flops_mean"]),
                flops(r["mean_kv_cache_flops_mean"]),
                f"{cot_params:,}",
            ]
        )
    rows.append(
        {
            "id": "cot_l2_T8",
            "kind": "cot",
            "label": "CoT L2 T=8 (reference)",
            "short": "CoT L2 T=8 (ref)",
            "badge": "reference · T = 8 · final accuracy",
            "protocol": "Explicit 2-layer CoT baseline at trace budget T = 8. Shown as a reference: its plotted accuracy is final-answer accuracy (unaffected by the raw/non-coincident toggle), and on OOD_LONG early markers make that number shallow / partly cycle-coincident (full chain 0%).",
            "role": "ink2",
            "params": cot_params,
            "t_label": "T=8",
            "splits": cot_payload_splits,
        }
    )
    payload = {"rows": rows, "split_order": ["iid", "ood_mid", "ood_long"]}
    comparison_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    view["comparison"] = {"payload": payload, "json": comparison_json, "bytes": len(comparison_json.encode("utf-8")), "n_rows": len(rows)}
    view["comparison_json"] = comparison_json
    view["comparison_fallback"] = fb(
        ["Condition", "Split", "Metric", "Accuracy (mean ± SD)", "[min, max]", "No-cache FLOPs", "Optimistic KV FLOPs*", "Params"],
        fb_rows,
    )


def _results_tables(
    view: dict[str, Any],
    s: dict[str, Any],
    head: dict[tuple[Any, ...], dict[str, Any]],
    cot: dict[tuple[Any, ...], dict[str, Any]],
    sweep: dict[tuple[Any, ...], dict[str, Any]],
    head_rows: list[dict[str, Any]],
    conds: dict[str, dict[str, Any]],
) -> None:
    # Table: model arms and protocol
    rows = []
    for cid in ["looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt", "std_c_r8", "std_p", "cot_l1", "cot_l2"]:
        c = conds[cid]
        h = view["headline"].get(cid)
        if c["target"] == "cot":
            t_label = "T ∈ {0,1,2,4,8,12,16}"
        elif h:
            t_label = "t = k (oracle horizon)" if h["iid"]["t"] == "k" else f"t = {h['iid']['t_label']}"
        else:
            t_label = "—"
        arch = str(c["arch"])
        rows.append(
            {
                "kind": cid,
                "cells": [
                    cell(cid, cid, cls="left", strong=True),
                    cell(arch, arch, cls="left mono-cell"),
                    cell(t_label, t_label, cls="left"),
                    cell(f"{int(c['params']):,}", int(c["params"])),
                    cell(ROLE_TEXT[cid], ROLE_TEXT[cid], cls="left wrap-cell"),
                ],
            }
        )
    view["tables"]["phase2_arms"] = make_table(
        "table-p2-arms",
        "Table 9",
        f"Phase 2 pointer-chasing model arms ({len(conds)} conditions × {len(s['meta']['seeds'])} seeds = {len(s['runs'])} runs). Direct models output one VALUE token; CoT models write a trace and a final VALUE.",
        "All models share d_model = 64, 4 heads, d_ff = 128, dropout 0, fixed sinusoidal positional and loop-step encodings (loop_enc_scale = 0.1), and a tie-free head. With parameter-free encodings, Looped R8 and one-block Std both have 40,000 parameters, so Std_p coincides architecturally with Std_c R1. “Adaptive” is the artifact's condition name for oracle-horizon / k-conditioned looping: the harness supplies t = k, no halting is learned, and only headline t = k is on-protocol (fixed-t sweep rows at t ≠ k are off-protocol). Auxiliary readouts are training-only oracle supervision (no auxiliary readout or tokens at inference); fixed-R aux targets x_{min(t,k)} and k-conditioned aux targets x_t. Source: summary.json → meta.conditions, config.",
        [hdr("Condition", "Model condition id", "left", "text"), hdr("Architecture", "Architecture key", "left", "text"), hdr("Inference loops / budget", "Headline inference t or CoT trace budget", "left", "text"), hdr("Params", "Parameter count"), hdr("Role and protocol", "Role in the Phase 2 comparison", "left", "text")],
        rows,
    )

    # Table: direct headline accuracy
    rows = []
    for cid in HEADLINE_ORDER:
        cells = [cell(cid, cid, cls="left", strong=(cid == "looped_adaptive_aux")), cell(view["headline"][cid]["iid"]["t_label"], view["headline"][cid]["iid"]["t_label"], cls="left"), cell(f"{int(view['headline'][cid]['iid']['params']):,}", view["headline"][cid]["iid"]["params"])]
        for split in ("iid", "ood_mid", "ood_long"):
            r = head[(cid, split)]
            cells.append(cell(pm(r["accuracy_mean"], r["accuracy_std"]), r["accuracy_mean"], sub=rng(r["accuracy_min"], r["accuracy_max"])))
            cells.append(cell(pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]), r["noncoincident_accuracy_mean"], sub=rng(r["noncoincident_accuracy_min"], r["noncoincident_accuracy_max"])))
        rows.append({"kind": cid, "cls": "highlight-row" if cid == "looped_adaptive_aux" else "", "cells": cells})
    view["tables"]["phase2_headline"] = make_table(
        "table-p2-headline",
        "Table 10",
        "Phase 2 direct models — headline accuracy across 3 seeds on one shared dataset (mean ± sample SD, with [min, max] ranges below).",
        f"Headline t is the training depth for fixed-t models and the oracle-supplied t = k for k-conditioned variants. Raw = final VALUE match. Non-coincident accuracy restricts to examples where k ≤ t or f^t(s) ≠ f^k(s); for k-conditioned variants t = k on every split so raw = non-coincident. Chance = {view['facts'].get('p2_chance', '—')}. Seed SDs exclude data-sampling variance (one shared dataset across conditions and seeds); n = 3, descriptive only. Highlighted row: looped_adaptive_aux. Source: summary.json → aggregates.direct_headline.",
        [hdr("Condition", "Direct model condition", "left", "text"), hdr("Headline t", "Headline inference loop count", "left", "text"), hdr("Params", "Parameter count"), hdr("IID raw", "IID raw accuracy"), hdr("IID non-coincident", "IID accuracy on non-coincident examples"), hdr("OOD_MID raw", "OOD_MID raw accuracy"), hdr("OOD_MID non-coincident", "OOD_MID accuracy on non-coincident examples"), hdr("OOD_LONG raw", "OOD_LONG raw accuracy"), hdr("OOD_LONG non-coincident", "OOD_LONG accuracy on non-coincident examples")],
        rows,
        sortable=False,
    )

    # Table: HRT t=12 vs t=16
    rows = []
    for t, role in ((12, "Headline R_train_max; t < k on OOD_LONG"), (16, "Sweep endpoint; t ≥ k on all IID and OOD examples")):
        cells = [cell(f"t = {t}", t, cls="left", strong=True), cell(role, role, cls="left wrap-cell")]
        for split in ("iid", "ood_mid", "ood_long"):
            r = sweep[("hrt", split, t)]
            cells.append(cell(pm(r["accuracy_mean"], r["accuracy_std"]), r["accuracy_mean"], sub=rng(r["accuracy_min"], r["accuracy_max"])))
            cells.append(cell(pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]), r["noncoincident_accuracy_mean"], sub=rng(r["noncoincident_accuracy_min"], r["noncoincident_accuracy_max"])))
        cells.append(cell(flops(sweep[("hrt", "iid", t)]["no_cache_flops_mean"]), sweep[("hrt", "iid", t)]["no_cache_flops_mean"]))
        cells.append(cell(flops(sweep[("hrt", "ood_long", t)]["no_cache_flops_mean"]), sweep[("hrt", "ood_long", t)]["no_cache_flops_mean"]))
        rows.append({"kind": "hrt", "cells": cells})
    view["tables"]["phase2_hrt"] = make_table(
        "table-p2-hrt",
        "Table 11",
        "HRT horizon-randomised arm — raw vs non-coincident accuracy at the headline t = 12 and the horizon-unbiased t = 16 (3-seed mean ± SD [min, max]).",
        "HRT samples R_eff uniformly from {k, …, 12} during training and can be run at any t ≥ 1 with fixed sinusoidal loop encodings. At t = 12, IID (t ≥ k) and OOD_MID (k ≤ 12) are genuine, while OOD_LONG has k ∈ 13–16 and its raw accuracy is inflated by cycle coincidence; at t = 16 every example satisfies t ≥ k and all splits are genuine. Fixed-t = 16 includes loop/position extrapolation for looped, HRT and k-conditioned arms; compare like-for-like at fixed t = 16 (k-conditioned plain IID 58.2%; k-conditioned+aux 61.3%; HRT 58.3%). Mean no-cache FLOPs are shown; optimistic KV-cache values are slightly lower (see summary.json aggregates.direct_loop_sweep). Source: summary.json → aggregates.direct_loop_sweep.",
        [hdr("HRT run", "Fixed-t evaluation setting", "left", "text"), hdr("Why this t", "Interpretation of t relative to k", "left", "text"), hdr("IID raw", "IID raw accuracy"), hdr("IID non-coincident", "IID accuracy on non-coincident examples"), hdr("OOD_MID raw", "OOD_MID raw accuracy"), hdr("OOD_MID non-coincident", "OOD_MID accuracy on non-coincident examples"), hdr("OOD_LONG raw", "OOD_LONG raw accuracy"), hdr("OOD_LONG non-coincident", "OOD_LONG accuracy on non-coincident examples"), hdr("IID no-cache FLOPs", "Mean no-cache IID FLOPs"), hdr("OOD_LONG no-cache FLOPs", "Mean no-cache OOD_LONG FLOPs")],
        rows,
        sortable=False,
    )

    # Table: CoT budgets
    rows = []
    for cid, budgets in (("cot_l1", [8]), ("cot_l2", COT_BUDGETS)):
        for T in budgets:
            cells = [cell(f"{cid} · T={T}", f"{cid}-{T}", cls="left", strong=True)]
            ri, rm, rl = cot[(cid, T, "iid")], cot[(cid, T, "ood_mid")], cot[(cid, T, "ood_long")]
            cells.append(cell(pm(ri["final_accuracy_mean"], ri["final_accuracy_std"]), ri["final_accuracy_mean"], sub=rng(ri["final_accuracy_min"], ri["final_accuracy_max"])))
            cells.append(cell(f"{pct(ri['trace_prefix_exact_rate_mean'])} / {pct(ri['trace_full_exact_rate_mean'])}", ri["trace_full_exact_rate_mean"]))
            cells.append(cell(pm(rm["final_accuracy_mean"], rm["final_accuracy_std"]), rm["final_accuracy_mean"], sub=rng(rm["final_accuracy_min"], rm["final_accuracy_max"])))
            cells.append(cell(pm(rl["final_accuracy_mean"], rl["final_accuracy_std"]), rl["final_accuracy_mean"], sub=rng(rl["final_accuracy_min"], rl["final_accuracy_max"])))
            cells.append(cell(f"{rl['mean_trace_len_mean']:.2f}", rl["mean_trace_len_mean"]))
            cells.append(cell(pct(rl["marker_emitted_rate_mean"]), rl["marker_emitted_rate_mean"]))
            cells.append(cell(pct(rl["trace_prefix_exact_rate_mean"]), rl["trace_prefix_exact_rate_mean"]))
            cells.append(cell(flops(ri["mean_no_cache_flops_mean"]), ri["mean_no_cache_flops_mean"]))
            cells.append(cell(flops(ri["mean_kv_cache_flops_mean"]), ri["mean_kv_cache_flops_mean"]))
            rows.append({"kind": cid, "cells": cells})
    _c2m8 = cot[("cot_l2", 8, "ood_mid")]
    _c2l8 = cot[("cot_l2", 8, "ood_long")]
    _dm = s["meta"]["data"]
    _mid_lo, _mid_hi = (int(x) for x in _dm["eval_k_ranges"]["ood_mid"])
    _long_lo, _long_hi = (int(x) for x in _dm["eval_k_ranges"]["ood_long"])
    _mid_need = f"{_mid_lo - 1}–{_mid_hi - 1} (mean {((_mid_lo - 1) + (_mid_hi - 1)) / 2:.1f})"
    _long_need = f"{_long_lo - 1}–{_long_hi - 1} (mean {((_long_lo - 1) + (_long_hi - 1)) / 2:.1f})"
    view["tables"]["phase2_cot"] = make_table(
        "table-p2-cot",
        "Table 12",
        "CoT baselines — final-answer accuracy at selected trace budgets (3-seed mean ± SD [min, max]), trace correctness, and analytic FLOPs.",
        f"T is the maximum number of trace VALUE tokens; at T=0 ANSWER_MARK is forced immediately and the empty emitted trace counts as exact vacuously (prefix 100%, full exact 12.5% only for k=1), so T=0 trace metrics are not performance. CoT models saw only k ≤ 8 prompts and full traces ≤ 7 tokens; OOD is length/position extrapolation with a known train/inference marker mismatch. At T=8, cot_l2 on OOD_MID emits a mean {_c2m8['mean_trace_len_mean']:.2f} trace tokens, compared with per-example required traces of {_mid_need} for k=9–12 (k−1 steps); prefix exact {pct(_c2m8['trace_prefix_exact_rate_mean'])}, step acc {pct(_c2m8['trace_step_accuracy_micro_mean'])}, full exact {pct(_c2m8['trace_full_exact_rate_mean'], 1)}. On OOD_LONG it emits a mean {_c2l8['mean_trace_len_mean']:.2f} trace tokens compared with {_long_need} required for k=13–16; voluntary marker {pct(_c2l8['marker_emitted_rate_mean'])}, prefix exact {pct(_c2l8['trace_prefix_exact_rate_mean'])} / non-empty {pct(_c2l8['trace_prefix_exact_nonempty_rate_mean'])}, step acc {pct(_c2l8['trace_step_accuracy_micro_mean'])}, full exact {pct(_c2l8['trace_full_exact_rate_mean'])}. Raw OOD final accuracy is therefore partly cycle coincidence and not a full-chain solution. IID FLOPs are no-cache (logical unpadded positions) and optimistic KV cache (analytic hypothetical, not implemented runtime; Phase 2 prefill uses a last-position-only LM head when budget > 0). Source: summary.json → aggregates.cot.",
        [hdr("Condition · budget", "CoT condition and trace-token budget", "left", "text"), hdr("IID final", "IID final-answer accuracy"), hdr("IID trace prefix / full", "IID emitted trace prefix exact / full trace exact"), hdr("OOD_MID final", "OOD_MID final-answer accuracy"), hdr("OOD_LONG final", "OOD_LONG final-answer accuracy"), hdr("OOD_LONG trace len", "Mean emitted trace tokens on OOD_LONG"), hdr("OOD_LONG marker emitted", "Fraction of OOD_LONG examples where the model emits ANSWER_MARK voluntarily"), hdr("OOD_LONG trace prefix", "OOD_LONG emitted trace prefix exact rate"), hdr("IID no-cache FLOPs", "Mean IID no-cache FLOPs"), hdr("IID KV-cache FLOPs*", "Mean IID optimistic KV-cache FLOPs (analytic hypothetical)")],
        rows,
        sortable=False,
    )

    # Table: cost-accuracy comparison across regimes
    rows = []
    settings = [
        ("looped_adaptive_aux", "t = k", "Oracle-horizon k-conditioned + aux (genuine at t = k)"),
        ("looped_adaptive", "t = k", "Oracle-horizon k-conditioned (genuine at t = k)"),
        ("looped_r8", "t = 8", "Fixed R8; OOD_LONG non-coincident"),
        ("std_c_r8", "t = 8", "Compute-matched 8-layer standard; OOD_LONG non-coincident"),
        ("std_p", "t = 1", "Parameter-matched 1-block standard; raw vs non-coincident differ (Table 10)"),
        ("cot_l2", "T = 8", "CoT L2; OOD_LONG raw final (early marker, full trace 0%); see Table 12"),
    ]
    for cid, setting, role in settings:
        cells = [cell(cid, cid, cls="left", strong=(cid == "looped_adaptive_aux")), cell(setting, setting, cls="left"), cell(role, role, cls="left wrap-cell")]
        if cid == "cot_l2":
            for split in ("iid", "ood_long"):
                r = cot[("cot_l2", 8, split)]
                sub = f"prefix {pct(r['trace_prefix_exact_rate_mean'])}" if split == "ood_long" else f"full trace {pct(r['trace_full_exact_rate_mean'])}"
                cells.append(cell(pm(r["final_accuracy_mean"], r["final_accuracy_std"]), r["final_accuracy_mean"], sub=sub))
                cells.append(cell(flops(r["mean_no_cache_flops_mean"]), r["mean_no_cache_flops_mean"]))
                cells.append(cell(flops(r["mean_kv_cache_flops_mean"]), r["mean_kv_cache_flops_mean"]))
        else:
            for split in ("iid", "ood_long"):
                r = head[(cid, split)]
                cells.append(cell(pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]), r["noncoincident_accuracy_mean"], sub="non-coincident"))
                cells.append(cell(flops(r["no_cache_flops_mean"]), r["no_cache_flops_mean"]))
                cells.append(cell(flops(r["kv_cache_flops_mean"]), r["kv_cache_flops_mean"]))
        rows.append({"kind": cid, "cls": "highlight-row" if cid == "looped_adaptive_aux" else "", "cells": cells})
    view["tables"]["phase2_cost_compare"] = make_table(
        "table-p2-cost-compare",
        "Table 13",
        "Cost–accuracy trade-off at headline settings under both accounting bases and both regimes (IID and OOD_LONG).",
        f"Direct rows report non-coincident accuracy (equivalently raw for k-conditioned oracle-horizon variants at t = k). The CoT L2 row reports raw final accuracy; on OOD_LONG its trace terminates early (mean {_c2l8['mean_trace_len_mean']:.2f} emitted tokens, compared with {_long_need} required per example for k=13–16; prefix exact {pct(_c2l8['trace_prefix_exact_rate_mean'])}, full {pct(_c2l8['trace_full_exact_rate_mean'])}), so its {pct(_c2l8['final_accuracy_mean'])} final accuracy is not a full-chain solution. No-cache FLOPs count logical unpadded positions (batched matmuls include padding overhead). Optimistic KV-cache FLOPs are analytic hypotheticals with no cache memory, bandwidth or kernel costs; for Phase 2, prefill counts a last-position-only LM head when budget > 0, unlike the Phase 1/colouring convention. Fixed-t = 16 includes loop/position extrapolation. Direct models make one forward call whose cost is independent of the answer token. Source: summary.json → aggregates.direct_headline, aggregates.cot.",
        [hdr("Setting", "Model or baseline", "left", "text"), hdr("Headline", "Evaluation setting", "left", "text"), hdr("Regime note", "What the accuracy measures", "left", "text"), hdr("IID accuracy", "IID accuracy used for comparison"), hdr("IID no-cache FLOPs", "Mean IID no-cache FLOPs"), hdr("IID KV-opt FLOPs*", "Mean IID optimistic KV-cache FLOPs"), hdr("OOD_LONG accuracy", "OOD_LONG accuracy used for comparison"), hdr("OOD_LONG no-cache FLOPs", "Mean OOD_LONG no-cache FLOPs"), hdr("OOD_LONG KV-opt FLOPs*", "Mean OOD_LONG optimistic KV-cache FLOPs")],
        rows,
        sortable=False,
    )


def _results_figures(
    view: dict[str, Any],
    s: dict[str, Any],
    palette: dict[str, str],
    head: dict[tuple[Any, ...], dict[str, Any]],
    cot: dict[tuple[Any, ...], dict[str, Any]],
    sweep: dict[tuple[Any, ...], dict[str, Any]],
    byk: dict[tuple[Any, ...], dict[str, Any]],
    head_rows: list[dict[str, Any]],
    cot_rows: list[dict[str, Any]],
    sweep_rows: list[dict[str, Any]],
    byk_rows: list[dict[str, Any]],
) -> None:
    # ---- Fig 6a: headline non-coincident accuracy ----
    fig = go.Figure()
    for split in ("iid", "ood_mid", "ood_long"):
        xs = [CONDITION_SHORT[c] for c in HEADLINE_ORDER]
        ys = [head[(c, split)]["noncoincident_accuracy_mean"] * 100 for c in HEADLINE_ORDER]
        std = [head[(c, split)]["noncoincident_accuracy_std"] * 100 for c in HEADLINE_ORDER]
        raw = [head[(c, split)]["accuracy_mean"] * 100 for c in HEADLINE_ORDER]
        custom = [[SPLIT_LONG[split], c, pm(head[(c, split)]["noncoincident_accuracy_mean"], head[(c, split)]["noncoincident_accuracy_std"]), rng(head[(c, split)]["noncoincident_accuracy_min"], head[(c, split)]["noncoincident_accuracy_max"]), pm(head[(c, split)]["accuracy_mean"], head[(c, split)]["accuracy_std"])] for c in HEADLINE_ORDER]
        fig.add_trace(
            go.Bar(
                x=xs,
                y=ys,
                name=SPLIT_LONG[split],
                meta={"role": SPLIT_ROLE[split]},
                marker={"color": palette[SPLIT_ROLE[split]]},
                error_y={"type": "data", "array": std, "visible": True, "color": palette["muted"], "thickness": 1, "width": 3},
                customdata=custom,
                hovertemplate="<b>%{customdata[1]} · %{customdata[0]}</b><br>Non-coincident: %{customdata[2]} %{customdata[3]}<br>Raw: %{customdata[4]}<extra></extra>",
            )
        )
    fig.add_hline(y=100 / 6, line_dash="dot", line_color=palette["rule_strong"], annotation_text="chance 16.7%", annotation_position="top left", annotation_font_size=10)
    fig.update_layout(**_base_layout(palette, height=430, barmode="group", bargap=0.26, bargroupgap=0.06, margin={"l": 58, "r": 18, "t": 18, "b": 92}, xaxis=_axis("", palette, gridcolor="rgba(0,0,0,0)", tickangle=-22), yaxis=_axis("Non-coincident accuracy (%)", palette, range=[0, 86], dtick=20, ticksuffix="%")))
    view["figures"]["fig-p2-headline"] = fig.to_plotly_json()
    view["fallbacks"]["fig-p2-headline"] = fb(
        ["Condition", "Split", "Headline t", "Non-coincident (mean ± SD)", "[min, max]", "Raw (mean ± SD)"],
        [[c, SPLIT_LABEL[sp], str(head[(c, sp)]["t"]), pm(head[(c, sp)]["noncoincident_accuracy_mean"], head[(c, sp)]["noncoincident_accuracy_std"]), rng(head[(c, sp)]["noncoincident_accuracy_min"], head[(c, sp)]["noncoincident_accuracy_max"]), pm(head[(c, sp)]["accuracy_mean"], head[(c, sp)]["accuracy_std"])] for c in HEADLINE_ORDER for sp in ("iid", "ood_mid", "ood_long")],
    )

    # ---- Fig 6b: accuracy by k at headline t ----
    fig = go.Figure()
    series = ["looped_adaptive_aux", "looped_adaptive", "looped_r8", "std_c_r8", "hrt", "std_p"]
    for cid in series:
        pts = []
        for k in range(1, 17):
            key = (cid, "iid" if k <= 8 else "ood_mid" if k <= 12 else "ood_long", "k" if cid in ("looped_adaptive", "looped_adaptive_aux") else str(head[(cid, "iid")]["t"]), k)
            if key in byk:
                pts.append((k, byk[key]))
        if not pts:
            continue
        dash = "solid" if cid in ("looped_adaptive_aux", "looped_adaptive") else "dot" if cid in ("std_c_r8", "std_p") else "dash"
        xs = [k for k, _ in pts]
        ys = [r["noncoincident_accuracy_mean"] * 100 for _, r in pts]
        cd = [[CONDITION_SHORT[cid], k, pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]), rng(r["noncoincident_accuracy_min"], r["noncoincident_accuracy_max"]), pm(r["accuracy_mean"], r["accuracy_std"])] for k, r in pts]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=CONDITION_SHORT[cid], meta={"role": CONDITION_ROLE[cid]}, line={"width": 2.2, "dash": dash, "color": palette.get(CONDITION_ROLE[cid], palette["ink2"])}, marker={"size": 6.5, "color": palette.get(CONDITION_ROLE[cid], palette["ink2"]), "line": {"width": 1.2, "color": palette["card"]}}, customdata=cd, hovertemplate="<b>%{customdata[0]} · k=%{customdata[1]}</b><br>Non-coincident: %{customdata[2]} %{customdata[3]}<br>Raw: %{customdata[4]}<extra></extra>"))
    fig.add_vline(x=8.5, line_dash="dot", line_color=palette["rule_strong"])
    fig.add_vline(x=12.5, line_dash="dot", line_color=palette["rule_strong"])
    fig.add_annotation(_anno("IID training k", 4.5, 86, palette, yshift=0))
    fig.add_annotation(_anno("OOD_MID", 10.5, 86, palette))
    fig.add_annotation(_anno("OOD_LONG", 14.5, 86, palette))
    fig.add_hline(y=100 / 6, line_dash="dot", line_color=palette["rule_strong"])
    fig.update_layout(**_base_layout(palette, height=430, margin={"l": 58, "r": 18, "t": 26, "b": 88}, xaxis=_axis("Exponent k (applications of f)", palette, dtick=1, range=[0.5, 16.5], gridcolor="rgba(0,0,0,0)"), yaxis=_axis("Non-coincident accuracy (%)", palette, range=[0, 92], dtick=20, ticksuffix="%")))
    view["figures"]["fig-p2-byk"] = fig.to_plotly_json()
    view["fallbacks"]["fig-p2-byk"] = fb(
        ["Condition", "k", "Non-coincident (mean ± SD)", "[min, max]", "Raw (mean ± SD)"],
        [[c, str(k), pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]), rng(r["noncoincident_accuracy_min"], r["noncoincident_accuracy_max"]), pm(r["accuracy_mean"], r["accuracy_std"])] for c in series for k in range(1, 17) for key in [((c, "iid" if k <= 8 else "ood_mid" if k <= 12 else "ood_long", "k" if c in ("looped_adaptive", "looped_adaptive_aux") else str(head[(c, "iid")]["t"]), k))] if key in byk for r in [byk[key]]],
    )

    # ---- Fig 7: HRT raw vs non-coincident ----
    fig = go.Figure()
    hrt_ts = sorted({r["t"] for r in sweep_rows if r["condition_id"] == "hrt"})
    for split in ("iid", "ood_mid", "ood_long"):
        color = palette[SPLIT_ROLE[split]]
        raw_x, raw_y = [], []
        adj_x, adj_y = [], []
        for t in hrt_ts:
            r = sweep[("hrt", split, t)]
            raw_x.append(t); raw_y.append(r["accuracy_mean"] * 100)
            adj_x.append(t); adj_y.append(r["noncoincident_accuracy_mean"] * 100)
        fig.add_trace(go.Scatter(x=raw_x, y=raw_y, mode="lines+markers", name=f"{SPLIT_LABEL[split]} raw", meta={"role": SPLIT_ROLE[split]}, line={"color": color, "width": 2.0}, marker={"size": 5, "color": color}, hovertemplate=f"<b>HRT {SPLIT_LABEL[split]} raw · t=%{{x}}</b><br>%{{y:.1f}}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=adj_x, y=adj_y, mode="lines", name=f"{SPLIT_LABEL[split]} non-coincident", meta={"role": SPLIT_ROLE[split]}, line={"color": color, "width": 2.2, "dash": "dash"}, hovertemplate=f"<b>HRT {SPLIT_LABEL[split]} non-coincident · t=%{{x}}</b><br>%{{y:.1f}}%<extra></extra>"))
    for t, label in ((12, "t=12 (headline)"), (16, "t=16 (t ≥ k)")):
        fig.add_vline(x=t, line_dash="dot", line_color=palette["muted"], line_width=1)
        fig.add_annotation(_anno(label, t, 20.5, palette, xanchor="center", yshift=-2))
    fig.add_hline(y=100 / 6, line_dash="dot", line_color=palette["rule_strong"])
    fig.update_layout(**_base_layout(palette, height=430, margin={"l": 58, "r": 18, "t": 24, "b": 86}, xaxis=_axis("Inference loops t (fixed-t sweep)", palette, dtick=1, range=[0.5, 16.5], gridcolor="rgba(0,0,0,0)"), yaxis=_axis("Accuracy (%)", palette, range=[14, 72], dtick=10, ticksuffix="%")))
    view["figures"]["fig-p2-hrt"] = fig.to_plotly_json()
    view["fallbacks"]["fig-p2-hrt"] = fb(
        ["t", "IID raw", "IID non-coincident", "OOD_MID raw", "OOD_MID non-coincident", "OOD_LONG raw", "OOD_LONG non-coincident", "No-cache FLOPs OOD_LONG"],
        [[str(t), pm(sweep[("hrt", "iid", t)]["accuracy_mean"], sweep[("hrt", "iid", t)]["accuracy_std"]), pm(sweep[("hrt", "iid", t)]["noncoincident_accuracy_mean"], sweep[("hrt", "iid", t)]["noncoincident_accuracy_std"]), pm(sweep[("hrt", "ood_mid", t)]["accuracy_mean"], sweep[("hrt", "ood_mid", t)]["accuracy_std"]), pm(sweep[("hrt", "ood_mid", t)]["noncoincident_accuracy_mean"], sweep[("hrt", "ood_mid", t)]["noncoincident_accuracy_std"]), pm(sweep[("hrt", "ood_long", t)]["accuracy_mean"], sweep[("hrt", "ood_long", t)]["accuracy_std"]), pm(sweep[("hrt", "ood_long", t)]["noncoincident_accuracy_mean"], sweep[("hrt", "ood_long", t)]["noncoincident_accuracy_std"]), flops(sweep[("hrt", "ood_long", t)]["no_cache_flops_mean"])] for t in hrt_ts],
    )

    # ---- Fig 8: cost-accuracy in four regime panels ----
    direct_set = ["looped_adaptive_aux", "looped_adaptive", "looped_r8", "std_c_r8", "std_p"]
    for split, sname in (("iid", "iid"), ("ood_long", "long")):
        for regime, rname, rtitle in (("nc", "nocache", "No KV cache (implemented accounting)"), ("kv", "kv", "Optimistic KV cache (analytic hypothetical)")):
            fig = go.Figure()
            for cid in direct_set:
                r = head[(cid, split)]
                x = r["no_cache_flops_mean"] if regime == "nc" else r["kv_cache_flops_mean"]
                y = r["noncoincident_accuracy_mean"] * 100
                err = r["noncoincident_accuracy_std"] * 100
                color = palette.get(CONDITION_ROLE[cid], palette["ink2"])
                label = CONDITION_SHORT[cid]
                fig.add_trace(
                    go.Scatter(
                        x=[x], y=[y], mode="markers+text", name=label, text=[label], textposition="top center",
                        textfont={"size": 9.6, "color": palette["ink2"], "family": SANS},
                        meta={"role": CONDITION_ROLE[cid]},
                        marker={"size": 10, "color": color, "line": {"width": 1.4, "color": palette["card"]}},
                        error_y={"type": "data", "array": [err], "visible": True, "color": palette["muted"], "thickness": 1, "width": 3},
                        customdata=[[label, pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]), rng(r["noncoincident_accuracy_min"], r["noncoincident_accuracy_max"]), flops(r["no_cache_flops_mean"]), flops(r["kv_cache_flops_mean"])]],
                        hovertemplate="<b>%{customdata[0]} · headline t</b><br>Non-coincident: %{customdata[1]} %{customdata[2]}<br>No-cache: %{customdata[3]} · KV-opt: %{customdata[4]}<extra></extra>",
                        showlegend=False,
                    )
                )
            cot_x, cot_y, cot_err, cot_cd = [], [], [], []
            for T in COT_BUDGETS:
                r = cot[("cot_l2", T, split)]
                cot_x.append(r["mean_no_cache_flops_mean"] if regime == "nc" else r["mean_kv_cache_flops_mean"])
                cot_y.append(r["final_accuracy_mean"] * 100)
                cot_err.append(r["final_accuracy_std"] * 100)
                cot_cd.append([f"T={T}", pm(r["final_accuracy_mean"], r["final_accuracy_std"]), rng(r["final_accuracy_min"], r["final_accuracy_max"]), f"{r['mean_trace_len_mean']:.2f}", pct(r["trace_prefix_exact_rate_mean"])])
            fig.add_trace(go.Scatter(x=cot_x, y=cot_y, mode="lines+markers", name="CoT L2", meta={"role": "ink2"}, line={"color": palette["ink2"], "width": 2.0, "dash": "dot"}, marker={"size": 6.5, "color": palette["ink2"], "line": {"width": 1, "color": palette["card"]}}, error_y={"type": "data", "array": cot_err, "visible": True, "color": palette["muted"], "thickness": 1, "width": 3}, customdata=cot_cd, hovertemplate="<b>CoT L2 · %{customdata[0]}</b><br>Raw final: %{customdata[1]} %{customdata[2]}<br>Trace len: %{customdata[3]} · prefix exact: %{customdata[4]}<extra></extra>", showlegend=False))
            t8 = cot[("cot_l2", 8, split)]
            t8x = t8["mean_no_cache_flops_mean"] if regime == "nc" else t8["mean_kv_cache_flops_mean"]
            fig.add_annotation(_anno("CoT L2 T=8", t8x, t8["final_accuracy_mean"] * 100, palette, xshift=-8, yshift=18, xanchor="right", font={"size": 9.8, "color": palette["ink2"], "family": SANS}))
            xs = ([head[(c, split)]["no_cache_flops_mean"] if regime == "nc" else head[(c, split)]["kv_cache_flops_mean"] for c in direct_set] + cot_x)
            lo, hi = min(xs) * 0.62, max(xs) * 2.6
            tv, tt = _log_ticks(lo, hi)
            ylo, yhi = (42, 104) if split == "iid" else (26, 74)
            fig.update_layout(**_base_layout(palette, height=350, margin={"l": 56, "r": 18, "t": 26, "b": 64}, xaxis=_axis("Mean FLOPs per example (log scale)", palette, type="log", range=[math.log10(lo), math.log10(hi)], tickmode="array", tickvals=tv, ticktext=tt, minor={"showgrid": False, "ticks": ""}), yaxis=_axis("IID accuracy (%)" if split == "iid" else "OOD_LONG accuracy (%)", palette, range=[ylo, yhi], dtick=10 if split == "iid" else 10, ticksuffix="%")))
            key = f"fig-p2-cost-{sname}-{regime}"
            view["figures"][key] = fig.to_plotly_json()
    # One shared fallback table for the four cost panels
    fb_rows = []
    for cid in direct_set:
        for split in ("iid", "ood_long"):
            r = head[(cid, split)]
            fb_rows.append([CONDITION_SHORT[cid], SPLIT_LABEL[split], pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]), flops(r["no_cache_flops_mean"]), flops(r["kv_cache_flops_mean"]), "direct · non-coincident"])
    for T in COT_BUDGETS:
        for split in ("iid", "ood_long"):
            r = cot[("cot_l2", T, split)]
            fb_rows.append([f"CoT L2 T={T}", SPLIT_LABEL[split], pm(r["final_accuracy_mean"], r["final_accuracy_std"]), flops(r["mean_no_cache_flops_mean"]), flops(r["mean_kv_cache_flops_mean"]), f"CoT · raw final · trace {r['mean_trace_len_mean']:.2f}"])
    cost_fb = fb(["Setting", "Split", "Accuracy", "No-cache FLOPs", "KV-opt FLOPs*", "Metric"], fb_rows)
    for split in ("iid", "long"):
        for regime in ("nc", "kv"):
            view["fallbacks"][f"fig-p2-cost-{split}-{regime}"] = cost_fb


# ---------------------------------------------------------------------------
# Diagnostics (seed-0 selected trajectories, logit lens, probes, attention, PCA)
# ---------------------------------------------------------------------------

DIAG_SHORT = {
    "looped_adaptive_aux": "aa",
    "looped_adaptive": "ad",
    "looped_r8": "l8",
    "looped_r8_aux": "l8a",
    "hrt": "hrt",
}


def _norm_stats(st: dict[str, Any] | None) -> dict[str, Any]:
    st = st or {}
    return {
        "mean": st.get("mean"),
        "min": st.get("min"),
        "max": st.get("max"),
        "sd": st.get("sd"),
        "n": st.get("n"),
        "per_seed": st.get("per_seed") or {},
    }


def _mean_rng(st: dict[str, Any] | None, digits: int = 3, suffix: str = "") -> str:
    st = st or {}
    if st.get("mean") is None:
        return "—"
    if st.get("min") is None or st.get("max") is None:
        return f"{st['mean']:.{digits}f}{suffix}"
    return f"{st['mean']:.{digits}f} [{st['min']:.{digits}f}, {st['max']:.{digits}f}]{suffix}"


def _ratio_rng(st: dict[str, Any] | None) -> str:
    st = st or {}
    if st.get("mean") is None:
        return "—"
    return f"{st['mean']:.2f}× [{st['min']:.2f}, {st['max']:.2f}]"


def _ratio_agg(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}×"


def _row_at(rows: list[dict[str, Any]], t: int) -> dict[str, Any] | None:
    for r in rows:
        if int(r.get("t", -1)) == int(t):
            return r
    return None


def _cosine(a: list[float], b: list[float]) -> float | None:
    if not a or not b or len(a) != len(b):
        return None
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 0 or nb <= 0:
        return None
    return max(-1.0, min(1.0, dot / (na * nb)))


def _process_diagnostics(view: dict[str, Any], section: dict[str, Any], palette: dict[str, str]) -> None:
    targets = section["targets"]
    order = section["target_order"]
    facts = view["facts"]
    diag: dict[str, Any] = {"target_order": list(order), "targets": {}, "selection": None}
    first_examples = targets[order[0]]["examples"]["examples"]
    vocab = targets[order[0]]["examples"].get("vocab") or {}
    value_labels = [str(vocab.get(str(i), f"VALUE({i - 8})")) for i in range(8, 14)]
    diag["value_labels"] = value_labels

    sel = targets[order[0]]["aggregate"].get("selection", {})
    diag["selection"] = sel
    facts["diag_n_targets"] = str(len(order))
    facts["diag_n_selected"] = str(sel.get("n_selected", len(first_examples)))
    facts["diag_seed_index"] = str(targets[order[0]]["aggregate"].get("seed_index", "—"))
    facts["diag_sel_seed"] = str(sel.get("seed", "—"))
    by_split = sel.get("by_split", {})
    facts["diag_n_iid"] = str(by_split.get("iid", "—"))
    facts["diag_n_mid"] = str(by_split.get("ood_mid", "—"))
    facts["diag_n_long"] = str(by_split.get("ood_long", "—"))
    facts["diag_by_k"] = ", ".join(f"k={k}: {v}" for k, v in (sel.get("by_k") or {}).items())
    facts["diag_by_cycle"] = ", ".join(f"{k}: {v}" for k, v in (sel.get("by_cycle_type") or {}).items())
    _mid_rng = facts.get("p2_mid_k", "9–12").split("–")
    _long_rng = facts.get("p2_long_k", "13–16").split("–")
    facts["diag_selected_desc"] = (
        f"{by_split.get('iid', '—')} IID (k=1–8) + {by_split.get('ood_mid', '—')} OOD_MID "
        f"(k={_mid_rng[-1]}) + {by_split.get('ood_long', '—')} OOD_LONG (k={_long_rng[-1]})"
    )
    facts["diag_attn_resolution"] = f"{100.0 / max(1, len(first_examples)):.1f} pp (n = {len(first_examples)} selected examples)"

    sum2s: list[float] = []
    attn_means: list[float] = []
    attn_anys: list[float] = []
    probe_ntest_t1: list[int] = []
    probe_ntest_t8: list[int] = []
    probe_split_ref: dict[str, Any] = {}
    payload_targets: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []
    selected_by_uid = {ex["uid"]: ex for ex in first_examples}

    for target in order:
        agg = targets[target]["aggregate"]
        ex_block = targets[target]["examples"]
        t_max = int(agg["t_max"])
        short = DIAG_SHORT.get(target, target)
        role = CONDITION_ROLE.get(target, "neutral")
        pca_evr = [float(x) for x in agg["pca"]["explained_variance_ratio"]]
        sum2 = float(sum(pca_evr))
        sum2s.append(sum2)

        loops_ll: list[dict[str, Any]] = []
        for row in agg["loopwise_logit_lens_iid"]:
            loops_ll.append(
                {
                    "t": int(row["t"]),
                    "n": int(row.get("n", 0)),
                    "acc": row.get("accuracy_t_le_k"),
                    "acc_all": row.get("accuracy_all_examples"),
                    "protocol": row.get("protocol", ""),
                }
            )
        probes: list[dict[str, Any]] = []
        for row in agg["linear_probes"]:
            probes.append(
                {
                    "t": int(row["t"]),
                    "n": int(row.get("n", 0)),
                    "status": str(row.get("status", "")),
                    "test": row.get("test_accuracy"),
                    "train": row.get("train_accuracy"),
                    "n_test": row.get("n_test"),
                    "chance": row.get("chance"),
                    "protocol": row.get("protocol", ""),
                }
            )
        _p1 = _row_at(probes, 1)
        _p8 = _row_at(probes, 8)
        if _p1 and _p1.get("n_test") is not None:
            probe_ntest_t1.append(int(_p1["n_test"]))
            facts[f"{short}_probe_ntest_t1"] = str(int(_p1["n_test"]))
        if _p8 and _p8.get("n_test") is not None:
            probe_ntest_t8.append(int(_p8["n_test"]))
            facts[f"{short}_probe_ntest_t8"] = str(int(_p8["n_test"]))
        if not probe_split_ref:
            probe_split_ref = agg.get("probe_split", {})
        attention: list[dict[str, Any]] = []
        for row in agg["attention_lookup"]["by_loop"]:
            mh = row["mean_head"]
            _tm = mh.get("table_mass_mean")
            _tm_list = _tm if isinstance(_tm, list) else []
            attention.append(
                {
                    "t": int(row["t"]),
                    "n": int(row.get("n_examples", 0)),
                    "mean_head": mh.get("alignment_rate"),
                    "any_head": mh.get("alignment_any_head_rate"),
                    "all_heads": mh.get("alignment_all_heads_rate"),
                    "table_mass": sum(float(v) for v in _tm_list) if _tm_list else (_tm if isinstance(_tm, (int, float)) else None),
                    "table_mass_positions": [float(v) for v in _tm_list],
                    "other_mass": mh.get("other_mass_mean"),
                    "target_mass": mh.get("target_table_mass_mean"),
                }
            )
        selected_ll: list[dict[str, Any]] = []
        for row in agg.get("selected_logit_lens", []):
            selected_ll.append(
                {
                    "t": int(row["t"]),
                    "n_examples": int(row.get("n_examples", 0)),
                    "acc_all": row.get("accuracy_all"),
                    "n_within_k": int(row.get("n_within_k", 0)),
                    "acc_within_k": row.get("accuracy_within_k"),
                }
            )
        for av in [a.get("mean_head") for a in attention if a.get("mean_head") is not None]:
            attn_means.append(float(av))
        for av in [a.get("any_head") for a in attention if a.get("any_head") is not None]:
            attn_anys.append(float(av))

        def at_t(rows: list[dict[str, Any]], t: int) -> dict[str, Any] | None:
            return _row_at(rows, t)

        for t in (1, 2, 3, 4, 8):
            ll_row = at_t(loops_ll, t)
            pr_row = at_t(probes, t)
            at_row = at_t(attention, t)
            facts[f"{short}_ll_t{t}"] = pct(ll_row["acc"]) if ll_row and ll_row["acc"] is not None else "—"
            facts[f"{short}_ll_t{t}_n"] = str(ll_row["n"]) if ll_row else "—"
            facts[f"{short}_probe_t{t}"] = pct(pr_row["test"]) if pr_row and pr_row.get("test") is not None else "—"
            facts[f"{short}_probe_t{t}_status"] = (pr_row["status"] if pr_row else "—")
            facts[f"{short}_attn_t{t}_mean"] = pct(at_row["mean_head"]) if at_row and at_row.get("mean_head") is not None else "—"
            facts[f"{short}_attn_t{t}_any"] = pct(at_row["any_head"]) if at_row and at_row.get("any_head") is not None else "—"
        facts[f"{short}_pca_evr"] = ", ".join(f"{x:.3f}" for x in pca_evr[:2])
        facts[f"{short}_pca_sum2"] = pct(sum2)
        facts[f"{short}_t_max"] = str(t_max)
        facts[f"{short}_label"] = TARGET_LABELS.get(target, target)

        # Probe / logit-lens skipped loop rows (HRT t=9..12).
        skipped_probe = [p["t"] for p in probes if p["status"] != "ok" and p["test"] is None]
        n0_ll = [l["t"] for l in loops_ll if l["n"] == 0]
        if skipped_probe or n0_ll:
            lo = min(skipped_probe + n0_ll)
            hi = max(skipped_probe + n0_ll)
            facts[f"{short}_skipped_range"] = f"t={lo}–{hi}"
            facts[f"{short}_skipped_note"] = (
                f"t={lo}–{hi}: IID logit-lens n=0; probes skipped (too few examples with k≥t)"
            )
        else:
            facts[f"{short}_skipped_range"] = "—"
            facts[f"{short}_skipped_note"] = ""

        # Table row for diagnostics summary (Table 14).
        vals_ll = " / ".join(pct((at_t(loops_ll, t) or {}).get("acc")) if (at_t(loops_ll, t) or {}).get("acc") is not None else "—" for t in (1, 2, 4, 8))
        vals_pr = " / ".join(pct((at_t(probes, t) or {}).get("test")) if (at_t(probes, t) or {}).get("test") is not None else "—" for t in (1, 2, 4, 8))
        vals_at = " / ".join(pct((at_t(attention, t) or {}).get("mean_head")) if (at_t(attention, t) or {}).get("mean_head") is not None else "—" for t in (1, 2, 4, 8))
        note_text = facts[f"{short}_skipped_note"] or f"40 selected examples; loops 1–{t_max}"
        table_rows.append(
            {
                "kind": target,
                "cls": "highlight-row" if target == "looped_adaptive_aux" else "",
                "cells": [
                    cell(target, target, cls="left", strong=(target == "looped_adaptive_aux")),
                    cell(str(t_max), t_max),
                    cell(f"{facts[f'{short}_pca_evr']} · {facts[f'{short}_pca_sum2']}", sum2),
                    cell(vals_ll, float((at_t(loops_ll, 8) or {}).get("acc") or 0)),
                    cell(vals_pr, float((at_t(probes, 8) or {}).get("test") or 0)),
                    cell(vals_at, float((at_t(attention, 2) or {}).get("mean_head") or 0)),
                    cell(pct((at_t(attention, 2) or {}).get("any_head")) if (at_t(attention, 2) or {}).get("any_head") is not None else "—", float((at_t(attention, 2) or {}).get("any_head") or 0)),
                    cell(note_text, note_text, cls="left wrap-cell"),
                ],
            }
        )

        # Trajectory explorer payload (pruned from examples.json; no raw 64-d hidden vectors).
        examples_payload: list[dict[str, Any]] = []
        coords = agg["pca"].get("coords", {})
        for ex in ex_block["examples"]:
            uid = ex["uid"]
            table = [int(v) for v in ex["table"]]
            k = int(ex["k"])
            start = int(ex["start"])
            traj_raw = [int(v) for v in (ex.get("trajectory") or [])]
            # x_0..x_t_max; compute from the table if an artifact omits trailing iterates.
            traj_payload: list[int] = []
            cur = start
            for t in range(t_max + 1):
                if t < len(traj_raw):
                    traj_payload.append(int(traj_raw[t]))
                else:
                    traj_payload.append(int(cur))
                    cur = table[cur]
            ex_loops = ex.get("loops") or []
            loops_out: list[dict[str, Any]] = []
            prev_hidden: list[float] | None = None
            for idx, lp in enumerate(ex_loops[:t_max]):
                hidden = lp.get("hidden") or []
                cos_prev = _cosine(prev_hidden, hidden) if prev_hidden is not None else None
                ll = lp.get("logit_lens") or {}
                attn_mass = [[round(float(v), 4) for v in head] for head in (lp.get("attention_table_mass") or [])]
                loops_out.append(
                    {
                        "t": int(lp.get("t", idx + 1)),
                        "x_t": int(ll.get("true_x_t")) if ll.get("true_x_t") is not None else None,
                        "pred": int(ll["top_value"]) if ll.get("top_value") is not None else None,
                        "correct": bool(ll.get("correct")),
                        "value_prob": round(float(ll.get("value_prob", 0.0)), 4),
                        "full_prob": round(float(ll.get("full_prob", 0.0)), 4),
                        "within_k": bool(ll.get("within_k")),
                        "hidden_norm": round(float(lp.get("hidden_norm", 0.0)), 3),
                        "delta_norm": round(float(lp.get("delta_norm", 0.0)), 3),
                        "delta_rel_norm": round(float(lp.get("delta_rel_norm", 0.0)), 3),
                        "cos_prev": round(float(cos_prev), 4) if cos_prev is not None else None,
                        "pointer": int(lp["pointer_for_lookup"]) if lp.get("pointer_for_lookup") is not None else None,
                        "attn_table_mass": attn_mass,
                        "attn_argmax": [int(v) for v in (lp.get("attention_table_argmax_value") or [])],
                        "aligned": [bool(v) for v in (lp.get("aligned_by_head") or [])],
                    }
                )
                prev_hidden = hidden
            pca_raw = coords.get(uid) or []
            pca_payload = [[round(float(x), 3), round(float(y), 3)] for x, y in pca_raw[:t_max]]
            cyc = ex.get("cycle") or {}
            examples_payload.append(
                {
                    "uid": uid,
                    "split": ex.get("split"),
                    "index": int(ex.get("index", 0)),
                    "table": table,
                    "start": start,
                    "k": k,
                    "cycle": {
                        "tail_len": int(cyc.get("tail_len", 0)),
                        "cycle_len": int(cyc.get("cycle_len", 0)),
                        "on_cycle": bool(cyc.get("on_cycle")),
                        "cycle_type": str(cyc.get("cycle_type", "")),
                    },
                    "trajectory": traj_payload,
                    "pca": pca_payload,
                    "loops": loops_out,
                }
            )

        if short == "hrt":
            _sel_hrt = [row for row in agg.get("selected_logit_lens", []) if int(row.get("t", 0)) >= 9]
            if _sel_hrt:
                _nw = [int(row.get("n_within_k", 0)) for row in _sel_hrt]
                facts["hrt_selected_nwithin_t9_12"] = f"{min(_nw)}–{max(_nw)}" if min(_nw) != max(_nw) else str(_nw[0])
            else:
                facts["hrt_selected_nwithin_t9_12"] = "—"

        diag["targets"][target] = {
            "id": target,
            "label": TARGET_LABELS.get(target, target),
            "short": CONDITION_SHORT.get(target, target),
            "role": role,
            "t_max": t_max,
            "pca_evr": pca_evr,
            "pca_sum2": sum2,
            "loops": loops_ll,
            "probes": probes,
            "attention": attention,
            "selected_logit_lens": selected_ll,
            "selection": agg.get("selection", {}),
            "protocol": agg.get("protocol", {}),
            "probe_split": agg.get("probe_split", {}),
        }
        payload_targets[target] = {
            "label": TARGET_LABELS.get(target, target),
            "short": CONDITION_SHORT.get(target, target),
            "t_max": t_max,
            "pca_evr": [round(x, 4) for x in pca_evr[:2]],
            "mean_ll": [{"t": l["t"], "n": l["n"], "acc": None if l["acc"] is None else round(float(l["acc"]), 4)} for l in loops_ll],
            "mean_probe": [{"t": p["t"], "n": p["n"], "n_test": p.get("n_test"), "test": None if p.get("test") is None else round(float(p["test"]), 4), "status": p["status"]} for p in probes],
            "mean_attn": [{"t": a["t"], "n": a["n"], "mean": None if a.get("mean_head") is None else round(float(a["mean_head"]), 4), "any": None if a.get("any_head") is None else round(float(a["any_head"]), 4)} for a in attention],
            "examples": examples_payload,
        }

    facts["diag_pca_range"] = f"{min(sum2s) * 100:.1f}–{max(sum2s) * 100:.1f}%" if sum2s else "—"
    facts["diag_attn_mean_range"] = f"{min(attn_means) * 100:.1f}–{max(attn_means) * 100:.1f}%" if attn_means else "—"
    facts["diag_attn_any_range"] = f"{min(attn_anys) * 100:.1f}–{max(attn_anys) * 100:.1f}%" if attn_anys else "—"
    facts["diag_chance"] = facts.get("p2_chance", "—")
    facts["diag_probe_ntest_t1"] = f"{min(probe_ntest_t1)}–{max(probe_ntest_t1)}" if probe_ntest_t1 and min(probe_ntest_t1) != max(probe_ntest_t1) else (str(probe_ntest_t1[0]) if probe_ntest_t1 else "—")
    facts["diag_probe_ntest_t8"] = f"{min(probe_ntest_t8)}–{max(probe_ntest_t8)}" if probe_ntest_t8 and min(probe_ntest_t8) != max(probe_ntest_t8) else (str(probe_ntest_t8[0]) if probe_ntest_t8 else "—")
    facts["diag_probe_tables_total"] = str(probe_split_ref.get("n_unique_tables", "—"))
    facts["diag_probe_tables_train"] = str(probe_split_ref.get("n_train_tables", "—"))
    facts["diag_probe_tables_test"] = str(probe_split_ref.get("n_test_tables", "—"))
    facts["diag_selected_seed"] = str(sel.get("seed", "—"))

    view["tables"]["phase2_diag_summary"] = make_table(
        "table-p2-diag-summary",
        "Table 14",
        "Phase 2 loop-state diagnostics for the five seed-0 targets (selected 40-example diagnostics; IID loop rows restricted to k ≥ t).",
        "Hidden state = residual stream at QUERY after each loop t, before ln_f. Logit lens = top VALUE token from head(ln_f(h_t)) vs true f^t(s); probe = multinomial logistic regression on h_t with a function-table-level 70/30 split; attention alignment = fraction of heads whose argmax over the six table positions matches pointer f^(t−1)(s) (chance 16.7% for a uniform table position; mean-head over heads and examples; resolution 2.5 pp on 40 selected examples). Rows restricted to k ≥ t mix intermediate (k > t) targets with final (k = t) targets, so n shrinks with t (and probe test n falls from ~599 at t=1 to ~69 at t=8). HRT t=9–12 have no IID examples with k ≥ t, so logit-lens rows are n=0/null and probes are skipped; as an exploratory multi-horizon arm HRT is evaluated at loops beyond k in the selected trajectories (selected logit lens t=9–12 has n_within_k≈2 and is not quoted). Plain k-conditioned adaptive was supervised only at t=k and looped_r8 only at t=8 (except aux models), so cross-variant loop-wise curves are confounded by where readout supervision occurred. Diagnostics are seed-0 only and selected examples are not a random sample. Source: results/phase2/official/diagnostics/<target>/aggregate.json.",
        [
            hdr("Target", "Diagnostic target (seed 0)", "left", "text"),
            hdr("t_max", "Maximum extracted loops"),
            hdr("PCA EVR (2 comps)", "Explained variance ratio of PC1, PC2 and their sum"),
            hdr("Logit lens IID t=1 / 2 / 4 / 8", "Top-VALUE accuracy of head(ln_f(h_t)) vs true f^t(s), restricted to k ≥ t"),
            hdr("Linear probe t=1 / 2 / 4 / 8", "Test accuracy of a logistic probe on h_t, function-table split, restricted to k ≥ t"),
            hdr("Attention mean-head t=1 / 2 / 4 / 8", "Mean-head alignment rate with pointer f^(t−1)(s)"),
            hdr("Any-head t=2", "Fraction of examples where at least one head aligns with the pointer at loop 2"),
            hdr("Note", "Skipped rows / selection note", "left", "text"),
        ],
        table_rows,
        sortable=False,
    )

    _diag_figures(view, diag, palette)

    payload = {
        "seed_index": targets[order[0]]["aggregate"].get("seed_index"),
        "n_selected": int(facts["diag_n_selected"]),
        "selection": sel,
        "value_labels": value_labels,
        "target_order": list(order),
        "targets": payload_targets,
    }
    traj_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    view["trajectory"] = {
        "payload": payload,
        "json": traj_json,
        "n_targets": len(payload_targets),
        "n_examples_per_target": len(first_examples),
        "bytes": len(traj_json.encode("utf-8")),
        "example_uids": [ex["uid"] for ex in first_examples],
    }
    view["trajectory_json"] = traj_json
    diag["trajectory_bytes"] = view["trajectory"]["bytes"]
    view["diag"] = diag


def _diag_figures(view: dict[str, Any], diag: dict[str, Any], palette: dict[str, str]) -> None:
    # ---- Figure 10: logit-lens and linear-probe readability by loop ----
    fig = go.Figure()
    for target in diag["target_order"]:
        tv = diag["targets"][target]
        role = tv["role"]
        color = palette.get(role, palette["ink2"])
        ll_rows = [l for l in tv["loops"] if l["acc"] is not None and l["n"] > 0]
        if ll_rows:
            xs = [l["t"] for l in ll_rows]
            ys = [l["acc"] * 100 for l in ll_rows]
            cd = [[tv["short"], l["t"], l["n"], pct(l["acc"]), pct(l["acc_all"])] for l in ll_rows]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=f"{tv['short']} · logit lens",
                    legendgroup=target,
                    meta={"role": role},
                    line={"width": 2.1, "color": color},
                    marker={"size": 6, "color": color, "line": {"width": 1, "color": palette["card"]}},
                    customdata=cd,
                    hovertemplate="<b>%{customdata[0]} · loop %{customdata[1]}</b><br>Logit lens (k ≥ t): %{customdata[3]} (n=%{customdata[2]})<br>All-example accuracy: %{customdata[4]}<extra></extra>",
                )
            )
        pr_rows = [p for p in tv["probes"] if p.get("test") is not None and p["status"] == "ok"]
        if pr_rows:
            xs = [p["t"] for p in pr_rows]
            ys = [p["test"] * 100 for p in pr_rows]
            cd = [[tv["short"], p["t"], p["n"], pct(p["test"]), pct(p["train"])] for p in pr_rows]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=f"{tv['short']} · probe",
                    legendgroup=target,
                    showlegend=True,
                    meta={"role": role},
                    line={"width": 1.8, "dash": "dash", "color": color},
                    marker={"size": 5, "symbol": "diamond", "color": color, "line": {"width": 1, "color": palette["card"]}},
                    customdata=cd,
                    hovertemplate="<b>%{customdata[0]} · probe · loop %{customdata[1]}</b><br>Test accuracy (k ≥ t): %{customdata[3]} (n=%{customdata[2]})<br>Train accuracy: %{customdata[4]}<extra></extra>",
                )
            )
    fig.add_hline(y=100 / 6, line_dash="dot", line_color=palette["rule_strong"], annotation_text="chance 16.7%", annotation_position="top left", annotation_font_size=10)
    fig.update_layout(
        **_base_layout(
            palette,
            height=480,
            margin={"l": 58, "r": 18, "t": 28, "b": 118},
            xaxis=_axis("Loop t (IID rows restricted to k ≥ t)", palette, dtick=1, range=[0.5, 8.5], gridcolor="rgba(0,0,0,0)"),
            yaxis=_axis("Accuracy vs true f^t(s) (%)", palette, range=[0, 100], dtick=20, ticksuffix="%"),
        )
    )
    fig.add_annotation(_anno("solid = logit lens · dashed = linear probe", 8.35, 97, palette, xanchor="right", yanchor="top", font={"size": 10, "color": palette["muted"], "family": SANS}))
    view["figures"]["fig-p2-diag-readability"] = fig.to_plotly_json()
    fb_rows = []
    for target in diag["target_order"]:
        tv = diag["targets"][target]
        probe_by_t = {p["t"]: p for p in tv["probes"]}
        for l in tv["loops"]:
            p = probe_by_t.get(l["t"], {})
            fb_rows.append(
                [
                    target,
                    str(l["t"]),
                    str(l["n"]),
                    pct(l["acc"]) if l["acc"] is not None else "—",
                    pct(l["acc_all"]) if l["acc_all"] is not None else "—",
                    pct(p.get("test")) if p.get("test") is not None else "—",
                    p["status"],
                ]
            )
    view["fallbacks"]["fig-p2-diag-readability"] = fb(
        ["Target", "Loop t", "n (k ≥ t)", "Logit lens (k ≥ t)", "Logit lens (all)", "Probe test", "Probe status"], fb_rows
    )

    # ---- Figure 11: attention alignment with pointer f^(t-1)(s) ----
    fig = go.Figure()
    for target in diag["target_order"]:
        tv = diag["targets"][target]
        role = tv["role"]
        color = palette.get(role, palette["ink2"])
        rows = [a for a in tv["attention"] if a.get("mean_head") is not None]
        if not rows:
            continue
        xs = [a["t"] for a in rows]
        ys = [a["mean_head"] * 100 for a in rows]
        cd = [[tv["short"], a["t"], a["n"], pct(a["mean_head"]), pct(a["any_head"]), pct(a["all_heads"]), pct(a["table_mass"]), pct(a["target_mass"])] for a in rows]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"{tv['short']} · mean head",
                legendgroup=target,
                meta={"role": role},
                line={"width": 2.1, "color": color},
                marker={"size": 6, "color": color, "line": {"width": 1, "color": palette["card"]}},
                customdata=cd,
                hovertemplate="<b>%{customdata[0]} · loop %{customdata[1]}</b><br>Mean-head alignment: %{customdata[3]} (any head %{customdata[4]}, all heads %{customdata[5]})<br>Table mass %{customdata[6]} · target-row mass %{customdata[7]} · n=%{customdata[2]}<extra></extra>",
            )
        )
        if target == "looped_adaptive_aux":
            ys_any = [a["any_head"] * 100 for a in rows]
            cd_any = [[tv["short"], a["t"], a["n"], pct(a["any_head"])] for a in rows]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys_any,
                    mode="lines+markers",
                    name=f"{tv['short']} · any head",
                    legendgroup=target,
                    meta={"role": role},
                    line={"width": 1.8, "dash": "dash", "color": color},
                    marker={"size": 5, "symbol": "diamond", "color": color, "line": {"width": 1, "color": palette["card"]}},
                    customdata=cd_any,
                    hovertemplate="<b>%{customdata[0]} · any-head alignment · loop %{customdata[1]}</b><br>%{customdata[3]} (n=%{customdata[2]})<extra></extra>",
                )
            )
    fig.add_hline(y=100 / 6, line_dash="dot", line_color=palette["rule_strong"], annotation_text="chance 16.7%", annotation_position="top left", annotation_font_size=10)
    fig.update_layout(
        **_base_layout(
            palette,
            height=440,
            margin={"l": 58, "r": 18, "t": 28, "b": 104},
            xaxis=_axis("Loop t", palette, dtick=1, range=[0.5, max(tv["t_max"] for tv in diag["targets"].values()) + 0.5], gridcolor="rgba(0,0,0,0)"),
            yaxis=_axis("Pointer alignment rate (%)", palette, range=[0, 100], dtick=20, ticksuffix="%"),
        )
    )
    view["figures"]["fig-p2-diag-attention"] = fig.to_plotly_json()
    fb_rows = []
    for target in diag["target_order"]:
        tv = diag["targets"][target]
        for a in tv["attention"]:
            fb_rows.append(
                [
                    target,
                    str(a["t"]),
                    str(a["n"]),
                    pct(a["mean_head"]) if a.get("mean_head") is not None else "—",
                    pct(a["any_head"]) if a.get("any_head") is not None else "—",
                    pct(a["all_heads"]) if a.get("all_heads") is not None else "—",
                    f"{a['table_mass']:.3f}" if a.get("table_mass") is not None else "—",
                    f"{a['target_mass']:.3f}" if a.get("target_mass") is not None else "—",
                ]
            )
    view["fallbacks"]["fig-p2-diag-attention"] = fb(
        ["Target", "Loop t", "n selected", "Mean-head aligned", "Any-head aligned", "All-heads aligned", "Table mass (mean)", "Target-row mass (mean)"], fb_rows
    )


# ---------------------------------------------------------------------------
# Replication (3-seed coloring, diversity, probes) + optimistic KV sensitivity
# ---------------------------------------------------------------------------


def _seed_meta(seed_entry: dict[str, Any]) -> dict[str, Any]:
    rm = seed_entry.get("run_meta") or {}
    timings = ((rm.get("timings_seconds") or {}).get("timings_seconds")) or rm.get("timings_seconds") or {}
    if not isinstance(timings, dict):
        timings = {}
    return {
        "seed": seed_entry.get("seed"),
        "label": seed_entry.get("label", ""),
        "dir": seed_entry.get("dir", ""),
        "device": rm.get("resolved_device", rm.get("device_info", {}).get("resolved_device", "—")),
        "coloring_s": timings.get("coloring"),
        "diversity_s": timings.get("diversity"),
        "geometry_s": timings.get("geometry"),
        "total_s": timings.get("total_seconds"),
        "oom_events": rm.get("oom_event_count"),
    }


def _hist_max(hist: dict[str, Any] | None) -> tuple[int | None, int]:
    if not hist:
        return None, 0
    pairs = [(int(k), int(v)) for k, v in hist.items() if int(v) > 0]
    if not pairs:
        return None, 0
    mx = max(k for k, _ in pairs)
    return mx, dict(pairs).get(mx, 0)


def _process_replication(view: dict[str, Any], section: dict[str, Any], palette: dict[str, str], repo_root: Path | None = None) -> None:
    summary = section["summary"]
    kv = section["kv"]
    facts = view["facts"]
    meta = summary.get("meta", {})
    seeds_raw = summary.get("seeds", [])
    seeds = [_seed_meta(s) for s in seeds_raw]
    seed_order = [str(s.get("seed")) for s in seeds]
    facts["rep_n_seeds"] = str(meta.get("n_seeds", len(seeds)))
    facts["rep_seeds"] = ", ".join(seed_order)
    facts["rep_seed_official"] = str(seeds_raw[0].get("seed")) if seeds_raw else "—"
    facts["rep_seed_new"] = ", ".join(str(s.get("seed")) for s in seeds_raw[1:]) if len(seeds_raw) > 1 else "—"
    facts["rep_generated"] = str(meta.get("generated_utc", "—"))
    facts["rep_kv_generated"] = str(kv.get("meta", {}).get("generated_utc", "—"))
    facts["rep_sd_definition"] = str(meta.get("sd_definition", "sample SD across seeds (ddof=1)"))
    facts["rep_description"] = str(meta.get("description", ""))

    # ---- Coloring rows (3-seed validity, no-cache and cached analytic FLOPs) ----
    nc_summary = summary.get("cost_interpolation_no_cache", {}).get("targets", {})
    kv_cached = kv.get("cost_interpolation", {}).get("cached", {}).get("targets", {})
    kv_all = kv.get("cost_interpolation", {})
    comparison = kv_all.get("comparison", {})
    s_rows = {r["row_id"]: r for r in summary["coloring"]["rows"]}
    k_rows = {r["row_id"]: r for r in kv["rows"]}
    row_order = summary["coloring"].get("row_order") or list(s_rows.keys())

    coloring_view: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    for rid in row_order:
        sr = s_rows.get(rid)
        kr = k_rows.get(rid)
        if not sr or not kr:
            continue
        sm = sr.get("metrics", {})
        km = kr.get("metrics", {})
        valid = _norm_stats(km.get("valid_rate") or sm.get("valid_rate"))
        nocache = _norm_stats(km.get("mean_no_cache_flops") or sm.get("mean_inference_flops"))
        cached = _norm_stats(km.get("mean_cached_flops"))
        trace_len = _norm_stats(km.get("mean_trace_len") or sm.get("mean_trace_len"))
        forced_rate = _norm_stats(km.get("forced_marker_rate") or sm.get("forced_marker_rate"))
        marker_rate = _norm_stats(km.get("marker_emitted_rate") or sm.get("marker_emitted_rate"))
        ratio = (cached["mean"] / nocache["mean"]) if cached.get("mean") and nocache.get("mean") else None
        per_seed_valid = [valid["per_seed"].get(seed, float("nan")) for seed in seed_order]
        per_seed_cached = [cached["per_seed"].get(seed) for seed in seed_order]
        kind_budget = rid if sr.get("budget") is None else f"{rid.split('__')[0].replace('cot_std_c_r8', 'CoT Std_c R8')} · T={sr.get('budget')}"
        coloring_view.append(
            {
                "row_id": rid,
                "kind": sr.get("kind"),
                "budget": sr.get("budget"),
                "params": sr.get("params"),
                "valid": valid,
                "nocache": nocache,
                "cached": cached,
                "ratio": ratio,
                "trace_len": trace_len,
                "forced_rate": forced_rate,
                "marker_rate": marker_rate,
                "per_seed_valid": valid["per_seed"],
                "per_seed_cached": cached["per_seed"],
            }
        )
        table_rows.append(
            {
                "kind": rid,
                "cls": "highlight-row" if rid == "looped_r1" else "",
                "cells": [
                    cell(rid, rid, cls="left", strong=rid == "looped_r1"),
                    cell(kind_budget, kind_budget, cls="left"),
                    cell(f"{int(sr.get('params', 0)):,}", int(sr.get("params", 0))),
                    cell(_mean_rng(valid, 3), valid.get("mean") or 0, sub="mean [min, max]"),
                    cell(" / ".join(f"{v:.3f}" for v in per_seed_valid), sum(v for v in per_seed_valid if v == v)),
                    cell(flops(nocache.get("mean")), nocache.get("mean") or 0),
                    cell(flops(cached.get("mean")), cached.get("mean") or 0),
                    cell(f"{ratio:.3f}" if ratio is not None else "—", ratio or 0),
                ],
            }
        )
    view["tables"]["phase2_repl_coloring"] = make_table(
        "table-p2-repl-coloring",
        "Table 15",
        "Three-seed graph-colouring replication — validity and analytic inference FLOPs per row (means with [min, max] across seeds 20261226, 20261227, 20261228).",
        "Replication seeds 20261227 and 20261228 are exact copies of configs/default.json except seed/name/output_dir; each seed also gets its own colouring train/test split (seed + 22000), so direct validity rows legitimately differ across seeds even though analytic direct FLOPs are identical. SDs are sample SDs (ddof=1) and descriptive, not confidence intervals. Cached FLOPs are optimistic analytic hypotheticals (exact KV cache, one prefill, single-token decode, no cache memory/bandwidth/kernel/sampling costs), not measured runtime. Source: replication_summary.json → coloring, diversity; kv_sensitivity.json → rows.",
        [
            hdr("Row", "Colouring condition / CoT budget row", "left", "text"),
            hdr("Kind / budget", "Kind and budget", "left", "text"),
            hdr("Params", "Parameter count"),
            hdr("Valid (mean [min, max])", "Mean validity with min/max across 3 seeds"),
            hdr("Per-seed valid", "Validity for seeds 20261226 / 20261227 / 20261228"),
            hdr("No-cache FLOPs", "Mean no-cache analytic inference FLOPs"),
            hdr("Cached FLOPs*", "Mean optimistic KV-cache analytic inference FLOPs"),
            hdr("Cached / no-cache", "Ratio of cached to no-cache mean FLOPs"),
        ],
        table_rows,
        sortable=False,
    )

    # ---- Matched-validity cost ratios, no-cache vs optimistic cached ----
    ratio_keys = [("cot_over_looped", "CoT / Looped"), ("cot_over_std_c", "CoT / Std_c"), ("std_c_over_looped", "Std_c / Looped")]
    cost_view: dict[str, Any] = {"targets": {}, "ratio_keys": [k for k, _ in ratio_keys]}
    cost_rows: list[dict[str, Any]] = []
    for tk, tlabel in (("50pct", "50%"), ("80pct", "80%")):
        cost_view["targets"][tk] = {}
        nc_t = nc_summary.get(tk, {})
        kv_t = kv_cached.get(tk, {})
        for rk, rlabel in ratio_keys:
            nc_stat = (nc_t.get("ratios_summary") or {}).get(rk)
            kv_stat = (kv_t.get("ratios_summary") or {}).get(rk)
            nc_agg = ((nc_t.get("aggregate_curve") or {}).get("ratios") or {}).get(rk)
            kv_agg = ((kv_t.get("aggregate_curve") or {}).get("ratios") or {}).get(rk)
            change = (((comparison.get(tk) or {}).get(rk) or {}).get("summary")) if comparison else None
            cost_view["targets"][tk][rk] = {
                "label": rlabel,
                "nocache": nc_stat,
                "cached": kv_stat,
                "nocache_agg": nc_agg,
                "cached_agg": kv_agg,
                "change": change,
            }
            if nc_stat is None or kv_stat is None:
                continue
            cost_rows.append(
                {
                    "kind": f"{tk}-{rk}",
                    "cells": [
                        cell(tlabel, tlabel, cls="left", strong=True),
                        cell(rlabel, rlabel, cls="left"),
                        cell(_ratio_rng(nc_stat), nc_stat.get("mean") or 0, sub=f"aggregate {_ratio_agg(nc_agg)}"),
                        cell(_ratio_rng(kv_stat), kv_stat.get("mean") or 0, sub=f"aggregate {_ratio_agg(kv_agg)}"),
                        cell(_ratio_rng(change) if change else "—", (change or {}).get("mean") or 0, sub=f"{change['mean'] * 100:.1f}% of no-cache" if change else ""),
                    ],
                }
            )
            suffix = "loop" if rk == "cot_over_looped" else "std" if rk == "cot_over_std_c" else "stdc_loop"
            base = f"rep_nc_{tk}_{suffix}"
            facts[f"{base}_mean"] = f"{nc_stat['mean']:.2f}×"
            facts[f"{base}_rng"] = _ratio_rng(nc_stat)
            facts[f"{base}_min"] = f"{nc_stat['min']:.2f}×"
            facts[f"{base}_max"] = f"{nc_stat['max']:.2f}×"
            facts[f"{base}_sd"] = f"{nc_stat.get('sd', 0):.2f}"
            facts[f"{base}_agg"] = _ratio_agg(nc_agg)
            facts[f"rep_kv_{tk}_{suffix}_mean"] = f"{kv_stat['mean']:.2f}×"
            facts[f"rep_kv_{tk}_{suffix}_rng"] = _ratio_rng(kv_stat)
            facts[f"rep_kv_{tk}_{suffix}_min"] = f"{kv_stat['min']:.2f}×"
            facts[f"rep_kv_{tk}_{suffix}_max"] = f"{kv_stat['max']:.2f}×"
            facts[f"rep_kv_{tk}_{suffix}_agg"] = _ratio_agg(kv_agg)
            if change:
                facts[f"rep_change_{tk}_{suffix}"] = f"{change['mean']:.2f}× [{change['min']:.2f}, {change['max']:.2f}]"
                facts[f"rep_change_{tk}_{suffix}_pct"] = f"{change['mean'] * 100:.1f}% [{change['min'] * 100:.1f}%, {change['max'] * 100:.1f}%]"
                if 0 < change["mean"] < 1:
                    facts[f"rep_change_{tk}_{suffix}_pct_below"] = f"{(1 - change['mean']) * 100:.0f}%"
                    facts[f"rep_change_{tk}_{suffix}_inverse"] = f"{1 / change['mean']:.1f}×"
            # Official-seed illustration (per-seed interpolation), useful in prose without implying typicality.
            ps_nc = ((nc_t.get("per_seed") or {}).get("20261226") or {}).get("ratios") or {}
            ps_kv = ((kv_t.get("per_seed") or {}).get("20261226") or {}).get("ratios") or {}
            if rk in ps_nc:
                facts[f"rep_official_{tk}_{suffix}_nc"] = f"{ps_nc[rk]:.2f}×"
            if rk in ps_kv:
                facts[f"rep_official_{tk}_{suffix}_kv"] = f"{ps_kv[rk]:.2f}×"

    # Is the official seed the maximum of the 50% no-cache ratios? (Avoid presenting it as typical.)
    _ps50 = (nc_summary.get("50pct") or {}).get("per_seed") or {}
    _v50 = {seed: (ps.get("ratios") or {}).get("cot_over_looped") for seed, ps in _ps50.items() if (ps.get("ratios") or {}).get("cot_over_looped") is not None}
    if _v50:
        _max_seed = max(_v50, key=_v50.get)
        facts["rep_50_max_seed"] = _max_seed
        facts["rep_50_official_is_max"] = "yes" if _max_seed == "20261226" else "no"
        facts["rep_50_official_position"] = "maximum" if _max_seed == "20261226" else ("minimum" if _v50["20261226"] == min(_v50.values()) else "interior")
    facts["rep_kv_prefill_note"] = (
        "Cached colouring FLOPs apply the LM head over all prefill positions (matching src/flops.py / Phase 1), unlike the "
        "Phase 2 pointer-chasing KV numbers when budget > 0, which count a last-position-only LM head; absolute KV costs are "
        "not directly comparable across the two analyses."
    )
    facts["rep_probe_candidates_note"] = (
        "Probe candidate counts vary by seed; no single n_candidates applies to all seeds, and probe splits are table-disjoint."
    )

    # Boundary note at 50% (lowest evaluated compute point, not interior interpolation).
    boundary_50 = []
    for seed in seed_order:
        ps = (nc_summary.get("50pct", {}).get("per_seed") or {}).get(seed, {})
        if ps.get("looped_method") == "lowest_compute_point" or ps.get("std_c_method") == "lowest_compute_point":
            boundary_50.append(seed)
    facts["rep_50_boundary_seeds"] = ", ".join(boundary_50) if boundary_50 else "none"
    facts["rep_50_boundary_count"] = str(len(boundary_50))
    facts["rep_50_boundary_note"] = (
        "At 50% the direct curves return the lowest evaluated compute point (boundary value, not an interior interpolation) on all three seeds."
        if len(boundary_50) == len(seed_order) and boundary_50
        else ("At 50% the direct curves return the lowest evaluated compute point on some seeds (boundary values, not interior interpolation)." if boundary_50 else "No 50% boundary value.")
    )

    view["tables"]["phase2_repl_cost"] = make_table(
        "table-p2-repl-cost",
        "Table 16",
        "Matched-validity cost ratios on graph colouring — no-KV-cache (Phase 1 convention) versus optimistic analytic KV cache, 3 seeds.",
        "Per-seed interpolation uses each seed's own validity/FLOPs curve; the aggregate column interpolates the 3-seed mean curves. Ratio > 1 means CoT used more FLOPs than the direct reference at the same validity. Values are per-seed mean [min, max] across seeds, with the 3-seed mean-curve aggregate in the subline. At 50% the direct curves hit the lowest evaluated compute point (boundary value). Cached numbers are optimistic analytic hypotheticals, not an implemented decoder or measured runtime; the cached/no-cache factor is the per-seed ratio of the cached-matched cost ratio to the no-cache-matched cost ratio. Source: replication_summary.json → cost_interpolation_no_cache; kv_sensitivity.json → cost_interpolation.cached and comparison.",
        [
            hdr("Target validity", "Validity target", "left", "text"),
            hdr("Ratio", "Matched-validity cost ratio", "left", "text"),
            hdr("No-cache mean [min, max]", "Per-seed no-cache ratio, mean [min, max]"),
            hdr("Cached mean [min, max]", "Per-seed optimistic cached ratio, mean [min, max]"),
            hdr("Cached / no-cache factor", "Per-seed ratio of cached to no-cache matched cost ratio"),
        ],
        cost_rows,
        sortable=False,
    )

    # ---- Validity-FLOPs aggregate curves (80% target carries the same curve points) ----
    curve_nc = ((nc_summary.get("80pct") or {}).get("aggregate_curve") or {}).get("curve_points") or {}
    curve_kv = ((kv_cached.get("80pct") or {}).get("aggregate_curve") or {}).get("curve_points") or {}
    cost_view["curves"] = {"nocache": curve_nc, "cached": curve_kv}

    # ---- Diversity (3-seed) ----
    div_rows_in = {r["row_id"]: r for r in summary["diversity"]["rows"]}
    div_order = summary["diversity"].get("row_order") or list(div_rows_in.keys())
    div_view: list[dict[str, Any]] = []
    div_table_rows: list[dict[str, Any]] = []
    for rid in div_order:
        r = div_rows_in.get(rid)
        if not r:
            continue
        m = r.get("metrics", {})
        dv = {k: _norm_stats(m.get(k)) for k in ("raw_valid_rate", "frac_graphs_reached_target", "unique_valid_mean_given_valid", "coverage_mean_given_valid", "entropy_norm_mean_given_valid", "mean_flops_per_valid_answer")}
        div_view.append({"row_id": rid, "kind": r.get("kind"), "mode": r.get("mode"), "budget": r.get("budget"), "metrics": dv})
        div_table_rows.append(
            {
                "kind": rid,
                "cls": "highlight-row" if rid in ("looped_r1", "std_p") else "",
                "cells": [
                    cell(rid, rid, cls="left", strong=rid in ("looped_r1", "std_p")),
                    cell(_mean_rng(dv["raw_valid_rate"], 3), dv["raw_valid_rate"].get("mean") or 0),
                    cell(_mean_rng(dv["frac_graphs_reached_target"], 3), dv["frac_graphs_reached_target"].get("mean") or 0),
                    cell(_mean_rng(dv["unique_valid_mean_given_valid"], 3), dv["unique_valid_mean_given_valid"].get("mean") or 0),
                    cell(_mean_rng(dv["coverage_mean_given_valid"], 3), dv["coverage_mean_given_valid"].get("mean") or 0),
                    cell(_mean_rng(dv["entropy_norm_mean_given_valid"], 3), dv["entropy_norm_mean_given_valid"].get("mean") or 0),
                    cell(flops(dv["mean_flops_per_valid_answer"].get("mean")), dv["mean_flops_per_valid_answer"].get("mean") or 0),
                ],
            }
        )
    div_by_id = {d["row_id"]: d for d in div_view}

    def div_fact(rid: str, key: str, prefix: str, digits: int = 3) -> None:
        d = div_by_id.get(rid)
        if d:
            facts[prefix] = _mean_rng(d["metrics"][key], digits)

    div_fact("looped_r1", "unique_valid_mean_given_valid", "rep_div_l1_unique")
    div_fact("looped_r1", "raw_valid_rate", "rep_div_l1_raw")
    div_fact("looped_r2", "unique_valid_mean_given_valid", "rep_div_l2_unique")
    div_fact("looped_r4", "unique_valid_mean_given_valid", "rep_div_l4_unique")
    div_fact("looped_r8", "unique_valid_mean_given_valid", "rep_div_l8_unique")
    div_fact("std_c_r8", "unique_valid_mean_given_valid", "rep_div_std_c_r8_unique")
    div_fact("std_c_r8", "raw_valid_rate", "rep_div_std_c_r8_raw")
    div_fact("std_p", "unique_valid_mean_given_valid", "rep_div_std_p_unique")
    div_fact("std_p", "raw_valid_rate", "rep_div_std_p_raw")
    div_fact("looped_r1", "frac_graphs_reached_target", "rep_div_l1_reach")
    div_fact("cot_std_c_r8__T0", "unique_valid_mean_given_valid", "rep_div_cot_t0_unique")
    div_fact("cot_std_c_r8__T8", "unique_valid_mean_given_valid", "rep_div_cot_t8_unique")
    div_fact("cot_std_c_r8__T16", "unique_valid_mean_given_valid", "rep_div_cot_t16_unique")
    div_fact("cot_std_c_r8__T32", "unique_valid_mean_given_valid", "rep_div_cot_t32_unique")
    div_fact("cot_std_c_r8__T64", "unique_valid_mean_given_valid", "rep_div_cot_t64_unique")
    div_fact("cot_std_c_r8__T32", "raw_valid_rate", "rep_div_cot_t32_raw")
    div_fact("cot_std_c_r8__T64", "raw_valid_rate", "rep_div_cot_t64_raw")
    div_fact("looped_r1", "entropy_norm_mean_given_valid", "rep_div_l1_entropy")
    div_fact("std_c_r8", "entropy_norm_mean_given_valid", "rep_div_std_c_r8_entropy")
    div_fact("std_p", "entropy_norm_mean_given_valid", "rep_div_std_p_entropy")
    div_fact("cot_std_c_r8__T32", "entropy_norm_mean_given_valid", "rep_div_cot_t32_entropy")

    view["tables"]["phase2_repl_diversity"] = make_table(
        "table-p2-repl-diversity",
        "Table 17",
        "Three-seed graph-colouring diversity under the fixed-valid-sample protocol (3-seed mean with [min, max]; conditional metrics given at least one valid sample).",
        "Protocol: 200 graphs × 64 temperature-1 samples, first K = 8 valid draws per graph (fewer if not enough). Conditional metrics average over graphs with at least one valid sample; normalised entropy depends on how many valid draws were collected. Raw validity and reach-K are not matched across rows; each row uses its own deterministic sampling seed derived from the config seed; graphs have at most 12 canonical colourings. These are not open-ended novelty or creativity measures. Source: replication_summary.json → diversity.",
        [
            hdr("Row", "Colouring row", "left", "text"),
            hdr("Raw valid", "Raw validity rate over all samples"),
            hdr("Reach K=8", "Fraction of graphs that reached K = 8 valid draws"),
            hdr("Unique valid (given valid)", "Mean number of unique valid colourings among collected samples"),
            hdr("Coverage (given valid)", "Mean fraction of canonical colourings covered"),
            hdr("Norm. entropy (given valid)", "Mean normalised entropy of the collected valid-solution distribution"),
            hdr("FLOPs / valid answer", "Mean inference FLOPs per valid answer (no-cache)"),
        ],
        div_table_rows,
        sortable=False,
    )

    # ---- Toy probes (3-seed) ----
    pr_rows_in = {r["row_id"]: r for r in summary["probes"]["rows"]}
    pr_order = summary["probes"].get("row_order") or list(pr_rows_in.keys())
    probe_view: list[dict[str, Any]] = []
    probe_table_rows: list[dict[str, Any]] = []
    for rid in pr_order:
        r = pr_rows_in.get(rid)
        if not r:
            continue
        m = r.get("metrics", {})
        pv = {k: _norm_stats(m.get(k)) for k in ("validity_auroc", "validity_accuracy", "violated_edge_macro_ap", "validity_ap")}
        probe_view.append({"row_id": rid, "kind": r.get("kind"), "budget": r.get("budget"), "metrics": pv})
        probe_table_rows.append(
            {
                "kind": rid,
                "cls": "highlight-row" if rid == "looped_r1" else "",
                "cells": [
                    cell(rid, rid, cls="left", strong=rid == "looped_r1"),
                    cell(_mean_rng(pv["validity_auroc"], 3), pv["validity_auroc"].get("mean") or 0),
                    cell(_mean_rng(pv["validity_accuracy"], 3), pv["validity_accuracy"].get("mean") or 0),
                    cell(_mean_rng(pv["violated_edge_macro_ap"], 3), pv["violated_edge_macro_ap"].get("mean") or 0),
                    cell(_mean_rng(pv["validity_ap"], 3), pv["validity_ap"].get("mean") or 0),
                ],
            }
        )
    probe_by_id = {p["row_id"]: p for p in probe_view}
    for rid, key in (
        ("looped_r1", "l1"),
        ("looped_r2", "l2"),
        ("looped_r4", "l4"),
        ("looped_r8", "l8"),
        ("std_p", "std_p"),
        ("std_c_r8", "std_c_r8"),
        ("cot_std_c_r8__T0", "cot_t0"),
        ("cot_std_c_r8__T8", "cot_t8"),
        ("cot_std_c_r8__T16", "cot_t16"),
        ("cot_std_c_r8__T32", "cot_t32"),
        ("cot_std_c_r8__T64", "cot_t64"),
    ):
        pv = probe_by_id.get(rid)
        if pv:
            facts[f"rep_probe_{key}_auroc"] = _mean_rng(pv["metrics"]["validity_auroc"], 3)
            facts[f"rep_probe_{key}_acc"] = _mean_rng(pv["metrics"]["validity_accuracy"], 3)
            facts[f"rep_probe_{key}_ap"] = _mean_rng(pv["metrics"]["violated_edge_macro_ap"], 3)

    view["tables"]["phase2_repl_probes"] = make_table(
        "table-p2-repl-probes",
        "Table 18",
        "Three-seed toy linear probes on graph colouring — final-layer hidden state after the complete candidate answer (3-seed mean with [min, max]).",
        "Controlled, non-balanced candidates; one final-layer hidden state after the complete candidate answer; graph-level 70/30 split; CoT probes use oracle-trace prefixes, not model-generated traces. These are not internal loop-state probes, online monitors, or misalignment/harm evaluations. Source: replication_summary.json → probes.",
        [
            hdr("Row", "Colouring row", "left", "text"),
            hdr("Validity AUROC", "AUROC for validity prediction"),
            hdr("Validity accuracy", "Accuracy for validity prediction"),
            hdr("Violated-edge macro AP", "Macro average precision for violated edges"),
            hdr("Validity AP", "Average precision for validity"),
        ],
        probe_table_rows,
        sortable=False,
    )

    # ---- KV re-evaluation verification + CoT T32/T64 erratum evidence ----
    ver = kv.get("verification", {})
    kv_meta = kv.get("meta", {})
    facts["rep_verify_n_checkpoints"] = str(ver.get("n_checkpoints", "—"))
    facts["rep_verify_n_conditions"] = str(ver.get("n_conditions", "—"))
    facts["rep_verify_budgets"] = ", ".join(str(b) for b in ver.get("budgets", []))
    facts["rep_verify_n_paths"] = f"{int(ver.get('n_example_paths_checked', 0)):,}"
    facts["rep_verify_n_cached_checks"] = f"{int(ver.get('n_cached_le_checks', 0)):,}"
    facts["rep_verify_min_saving"] = flops(ver.get("min_cached_saving_flops"))
    flags = [(k, v) for k, v in ver.items() if k.endswith("_passed") and isinstance(v, bool)]
    diffs = [(k, v) for k, v in ver.items() if (k.startswith("max_") and isinstance(v, (int, float))) or k == "official_summary_max_abs_diff"]
    all_flags = all(v for _, v in flags)
    all_zero = all(abs(float(v)) < 1e-9 for _, v in diffs if v is not None)
    facts["rep_verify_flags_passed"] = str(sum(1 for _, v in flags if v))
    facts["rep_verify_flags_total"] = str(len(flags))
    facts["rep_verify_diffs_zero"] = str(sum(1 for _, v in diffs if v is not None and abs(float(v)) < 1e-9))
    facts["rep_verify_diffs_total"] = str(len(diffs))
    facts["rep_verify_all_passed"] = all_flags and all_zero
    facts["rep_verify_device"] = str(kv_meta.get("device", {}).get("resolved_device", "—")).upper()
    facts["rep_verify_total_s"] = f"{kv_meta.get('timings_seconds', {}).get('total', 0):.1f}"

    # Seeds -> table facts
    facts["rep_seed_rows"] = "; ".join(
        f"{s['seed']} ({s['label']}, {s['device']}, colouring {s['coloring_s']:.0f}s, diversity {s['diversity_s']:.0f}s, OOM {s['oom_events']})"
        if s.get("coloring_s") is not None and s.get("diversity_s") is not None
        else f"{s['seed']} ({s['label']})"
        for s in seeds
    )
    # Erratum: Phase 1 REPORT claim vs recomputed trace histograms.
    claimed_max = None
    if repo_root is not None:
        report_path = repo_root / "REPORT.md"
        if report_path.exists():
            m = re.search(r"no test trace exceeded\s+(\d+)\s+tokens", report_path.read_text(encoding="utf-8"))
            if m:
                claimed_max = int(m.group(1))
    t32 = k_rows.get("cot_std_c_r8__T32", {})
    t64 = k_rows.get("cot_std_c_r8__T64", {})
    ps32 = t32.get("per_seed", {})
    ps64 = t64.get("per_seed", {})

    def seed_hist_max(ps: dict[str, Any], seed: str) -> tuple[int | None, int]:
        return _hist_max((ps.get(seed) or {}).get("trace_len_histogram"))

    o32max, o32cnt = seed_hist_max(ps32, "20261226")
    o64max, o64cnt = seed_hist_max(ps64, "20261226")
    s27_32max, s27_32cnt = seed_hist_max(ps32, "20261227")
    s27_64max, s27_64cnt = seed_hist_max(ps64, "20261227")
    s28_32max, _ = seed_hist_max(ps32, "20261228")
    s28_64max, _ = seed_hist_max(ps64, "20261228")
    facts["erratum_claimed_max"] = str(claimed_max) if claimed_max is not None else "—"
    facts["erratum_official_max"] = str(o32max) if o32max is not None else "—"
    facts["erratum_official_max_count"] = str(o32cnt)
    facts["erratum_official_mean"] = f"{((ps32.get('20261226') or {}).get('mean_trace_len', 0)):.3f}"
    facts["erratum_official_t32_t64_identical"] = "yes" if (o32max == o64max and ps32.get("20261226", {}).get("valid_rate") == ps64.get("20261226", {}).get("valid_rate") and o32cnt == o64cnt) else "no"
    facts["erratum_seed28_t32_t64_identical"] = "yes" if (s28_32max == s28_64max and ps32.get("20261228", {}).get("valid_rate") == ps64.get("20261228", {}).get("valid_rate")) else "no"
    facts["erratum_seed27_t32_forced"] = str((ps32.get("20261227") or {}).get("forced_count", "—"))
    facts["erratum_seed27_t64_forced"] = str((ps64.get("20261227") or {}).get("forced_count", "—"))
    facts["erratum_seed27_t32_max"] = str(s27_32max) if s27_32max is not None else "—"
    facts["erratum_seed27_t64_max"] = str(s27_64max) if s27_64max is not None else "—"
    facts["erratum_seed28_max"] = str(s28_32max) if s28_32max is not None else "—"
    facts["erratum_seed27_t32_valid"] = f"{(ps32.get('20261227') or {}).get('valid_rate', 0):.3f}"
    facts["erratum_seed27_t64_valid"] = f"{(ps64.get('20261227') or {}).get('valid_rate', 0):.3f}"
    facts["erratum_seed27_t32_mean"] = f"{(ps32.get('20261227') or {}).get('mean_trace_len', 0):.3f}"
    facts["erratum_seed27_t64_mean"] = f"{(ps64.get('20261227') or {}).get('mean_trace_len', 0):.3f}"

    view["replication"] = {
        "seeds": seeds,
        "seed_order": seed_order,
        "coloring": coloring_view,
        "cost": cost_view,
        "diversity": div_view,
        "probes": probe_view,
        "verification": {
            "n_checkpoints": ver.get("n_checkpoints"),
            "n_conditions": ver.get("n_conditions"),
            "budgets": ver.get("budgets"),
            "n_example_paths_checked": ver.get("n_example_paths_checked"),
            "n_cached_le_checks": ver.get("n_cached_le_checks"),
            "min_cached_saving_flops": ver.get("min_cached_saving_flops"),
            "all_passed": all_flags and all_zero,
        },
        "kv_meta": kv_meta,
    }
    _repl_figures(view, cost_view, palette)


def _repl_figures(view: dict[str, Any], cost_view: dict[str, Any], palette: dict[str, str]) -> None:
    # ---- Figure 13: matched-validity ratios, no-cache vs optimistic cached ----
    cats: list[str] = []
    nc_means: list[float] = []
    nc_lo: list[float] = []
    nc_hi: list[float] = []
    kv_means: list[float] = []
    kv_lo: list[float] = []
    kv_hi: list[float] = []
    nc_cd: list[list[Any]] = []
    kv_cd: list[list[Any]] = []
    for tk, tlabel in (("50pct", "50%"), ("80pct", "80%")):
        for rk, rlabel in (("cot_over_looped", "CoT / Looped"), ("cot_over_std_c", "CoT / Std_c")):
            entry = cost_view["targets"].get(tk, {}).get(rk)
            if not entry or entry.get("nocache") is None or entry.get("cached") is None:
                continue
            ncs, kvs = entry["nocache"], entry["cached"]
            cats.append(f"{tlabel} · {rlabel}")
            nc_means.append(ncs["mean"])
            nc_lo.append(ncs["mean"] - ncs["min"])
            nc_hi.append(ncs["max"] - ncs["mean"])
            kv_means.append(kvs["mean"])
            kv_lo.append(kvs["mean"] - kvs["min"])
            kv_hi.append(kvs["max"] - kvs["mean"])
            nc_cd.append([_ratio_rng(ncs), entry.get("nocache_agg"), ", ".join(f"{v:.1f}" for v in ncs.get("per_seed", {}).values())])
            kv_cd.append([_ratio_rng(kvs), entry.get("cached_agg"), ", ".join(f"{v:.1f}" for v in kvs.get("per_seed", {}).values())])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=cats,
            y=nc_means,
            name="No KV cache (implemented accounting)",
            marker={"color": palette["ink2"]},
            meta={"role": "ink2"},
            error_y={"type": "data", "array": nc_hi, "arrayminus": nc_lo, "visible": True, "color": palette["muted"], "thickness": 1, "width": 4},
            text=[f"{v:.1f}×" for v in nc_means],
            textposition="outside",
            textfont={"size": 10, "color": palette["ink2"], "family": SANS},
            customdata=nc_cd,
            hovertemplate="<b>%{x} · no cache</b><br>Per-seed mean: %{customdata[0]}<br>Aggregate mean curve: %{customdata[1]}<br>Per-seed: %{customdata[2]}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=cats,
            y=kv_means,
            name="Optimistic KV cache (analytic hypothetical)",
            marker={"color": palette["std_c"]},
            meta={"role": "std_c"},
            error_y={"type": "data", "array": kv_hi, "arrayminus": kv_lo, "visible": True, "color": palette["muted"], "thickness": 1, "width": 4},
            text=[f"{v:.1f}×" for v in kv_means],
            textposition="outside",
            textfont={"size": 10, "color": palette["std_c"], "family": SANS},
            customdata=kv_cd,
            hovertemplate="<b>%{x} · optimistic cache</b><br>Per-seed mean: %{customdata[0]}<br>Aggregate mean curve: %{customdata[1]}<br>Per-seed: %{customdata[2]}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            palette,
            height=410,
            barmode="group",
            bargap=0.28,
            bargroupgap=0.08,
            margin={"l": 58, "r": 18, "t": 34, "b": 96},
            xaxis=_axis("", palette, gridcolor="rgba(0,0,0,0)", tickangle=-12),
            yaxis=_axis("CoT FLOPs ÷ direct FLOPs at matched validity", palette, range=[0, max(nc_means) * 1.22], dtick=10, ticksuffix="×"),
        )
    )
    view["figures"]["fig-p2-repl-cost"] = fig.to_plotly_json()
    fb_rows = []
    for tk, tlabel in (("50pct", "50%"), ("80pct", "80%")):
        for rk in ("cot_over_looped", "cot_over_std_c", "std_c_over_looped"):
            e = cost_view["targets"].get(tk, {}).get(rk)
            if not e or e.get("nocache") is None or e.get("cached") is None:
                continue
            fb_rows.append(
                [
                    tlabel,
                    e["label"],
                    _ratio_rng(e["nocache"]),
                    _ratio_agg(e.get("nocache_agg")),
                    _ratio_rng(e["cached"]),
                    _ratio_agg(e.get("cached_agg")),
                    _ratio_rng(e.get("change")) if e.get("change") else "—",
                ]
            )
    view["fallbacks"]["fig-p2-repl-cost"] = fb(
        ["Target", "Ratio", "No-cache mean [min, max]", "No-cache aggregate", "Cached mean [min, max]", "Cached aggregate", "Cached / no-cache"], fb_rows
    )

    # ---- Figure 14: colouring validity vs analytic FLOPs, both accounting bases ----
    fig = go.Figure()
    fam_meta = [("looped", "Looped", "looped", palette["looped"]), ("std_c", "Std_c", "std_c", palette["std_c"]), ("cot", "CoT", "cot", palette["cot"])]
    curve_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    fb_rows: list[list[str]] = []
    for fk, flabel, role, color in fam_meta:
        nc_pts = cost_view["curves"]["nocache"].get(fk, [])
        kv_pts = cost_view["curves"]["cached"].get(fk, [])
        if nc_pts:
            xs = [p["mean_inference_flops"] for p in nc_pts]
            ys = [p["valid_rate"] * 100 for p in nc_pts]
            cd = [[p["label"], f"{p['valid_rate'] * 100:.1f}%", flops(p["mean_inference_flops"])] for p in nc_pts]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=f"{flabel} · no cache",
                    legendgroup=fk,
                    meta={"role": role},
                    line={"width": 2.1, "color": color},
                    marker={"size": 6, "color": color, "line": {"width": 1, "color": palette["card"]}},
                    customdata=cd,
                    hovertemplate=f"<b>{flabel} · %{{customdata[0]}} · no cache</b><br>Validity %{{customdata[1]}} · {{{{ }}}}%{{customdata[2]}} FLOPs<extra></extra>".replace("{{{{ }}}}", ""),
                )
            )
        if kv_pts:
            xs = [p["mean_inference_flops"] for p in kv_pts]
            ys = [p["valid_rate"] * 100 for p in kv_pts]
            cd = [[p["label"], f"{p['valid_rate'] * 100:.1f}%", flops(p["mean_inference_flops"])] for p in kv_pts]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=f"{flabel} · optimistic cache",
                    legendgroup=fk,
                    meta={"role": role},
                    line={"width": 1.9, "dash": "dash", "color": color},
                    marker={"size": 5, "symbol": "diamond", "color": color, "line": {"width": 1, "color": palette["card"]}},
                    customdata=cd,
                    hovertemplate=f"<b>{flabel} · %{{customdata[0]}} · optimistic cache</b><br>Validity %{{customdata[1]}} · %{{customdata[2]}} FLOPs<extra></extra>",
                )
            )
        for i in range(max(len(nc_pts), len(kv_pts))):
            a = nc_pts[i] if i < len(nc_pts) else None
            b = kv_pts[i] if i < len(kv_pts) else None
            src = a or b
            fb_rows.append(
                [
                    flabel,
                    src["label"],
                    f"{src['valid_rate'] * 100:.1f}%",
                    flops(a["mean_inference_flops"]) if a else "—",
                    flops(b["mean_inference_flops"]) if b else "—",
                ]
            )
    for yv, lab in ((50, "50% target"), (80, "80% target")):
        fig.add_hline(y=yv, line_dash="dot", line_color=palette["rule_strong"], annotation_text=lab, annotation_position="bottom right", annotation_font_size=10)
    xs_all = [p["mean_inference_flops"] for fam in ("looped", "std_c", "cot") for reg in ("nocache", "cached") for p in cost_view["curves"][reg].get(fam, [])]
    lo, hi = (min(xs_all) * 0.72, max(xs_all) * 1.75) if xs_all else (1e6, 1e9)
    tv, tt = _log_ticks(lo, hi)
    fig.update_layout(
        **_base_layout(
            palette,
            height=440,
            margin={"l": 58, "r": 18, "t": 28, "b": 106},
            xaxis=_axis("3-seed mean inference FLOPs per graph (log scale)", palette, type="log", range=[math.log10(lo), math.log10(hi)], tickmode="array", tickvals=tv, ticktext=tt, minor={"showgrid": False, "ticks": ""}),
            yaxis=_axis("Validity rate (%)", palette, range=[40, 102], dtick=10, ticksuffix="%"),
        )
    )
    view["figures"]["fig-p2-repl-curves"] = fig.to_plotly_json()
    view["fallbacks"]["fig-p2-repl-curves"] = fb(
        ["Family", "Row", "Valid (3-seed mean)", "No-cache FLOPs", "Cached FLOPs*"], fb_rows
    )

    # ---- Figure 15: 3-seed diversity — raw validity vs conditional unique valid ----
    fig = go.Figure()
    kind_order = [("looped", "Looped"), ("std_c", "Std_c"), ("std_p", "Std_p"), ("cot", "CoT")]
    for kind, label in kind_order:
        rows = [d for d in view["replication"]["diversity"] if d["kind"] == kind]
        if not rows:
            continue
        role = KIND_ROLE.get(kind, "neutral")
        color = palette.get(role, palette["ink2"])
        xs = [d["metrics"]["raw_valid_rate"]["mean"] * 100 for d in rows]
        ys = [d["metrics"]["unique_valid_mean_given_valid"]["mean"] for d in rows]
        ex = [d["metrics"]["raw_valid_rate"]["max"] * 100 - d["metrics"]["raw_valid_rate"]["mean"] * 100 for d in rows]
        exm = [d["metrics"]["raw_valid_rate"]["mean"] * 100 - d["metrics"]["raw_valid_rate"]["min"] * 100 for d in rows]
        ey = [d["metrics"]["unique_valid_mean_given_valid"]["max"] - d["metrics"]["unique_valid_mean_given_valid"]["mean"] for d in rows]
        eym = [d["metrics"]["unique_valid_mean_given_valid"]["mean"] - d["metrics"]["unique_valid_mean_given_valid"]["min"] for d in rows]
        texts = [d["row_id"].replace("cot_std_c_r8__", "CoT ") for d in rows]
        cd = [
            [
                d["row_id"],
                _mean_rng(d["metrics"]["raw_valid_rate"], 3),
                _mean_rng(d["metrics"]["unique_valid_mean_given_valid"], 3),
                _mean_rng(d["metrics"]["coverage_mean_given_valid"], 3),
                _mean_rng(d["metrics"]["entropy_norm_mean_given_valid"], 3),
            ]
            for d in rows
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=label,
                text=texts,
                textposition="top center",
                textfont={"size": 9.5, "color": palette["ink2"], "family": SANS},
                meta={"role": role},
                marker={"size": 10, "color": color, "line": {"width": 1.3, "color": palette["card"]}},
                error_x={"type": "data", "array": ex, "arrayminus": exm, "visible": True, "color": palette["muted"], "thickness": 1, "width": 3},
                error_y={"type": "data", "array": ey, "arrayminus": eym, "visible": True, "color": palette["muted"], "thickness": 1, "width": 3},
                customdata=cd,
                hovertemplate="<b>%{customdata[0]}</b><br>Raw validity: %{customdata[1]}<br>Unique valid (given valid): %{customdata[2]}<br>Coverage: %{customdata[3]} · norm. entropy: %{customdata[4]}<extra></extra>",
            )
        )
    fig.update_layout(
        **_base_layout(
            palette,
            height=450,
            margin={"l": 58, "r": 24, "t": 32, "b": 92},
            xaxis=_axis("Raw validity rate (%)", palette, range=[32, 100], dtick=10, ticksuffix="%"),
            yaxis=_axis("Unique valid colourings (given valid)", palette, range=[0.7, 3.15], dtick=0.5),
        )
    )
    view["figures"]["fig-p2-repl-diversity"] = fig.to_plotly_json()
    fb_rows = []
    for d in view["replication"]["diversity"]:
        m = d["metrics"]
        fb_rows.append(
            [
                d["row_id"],
                _mean_rng(m["raw_valid_rate"], 3),
                _mean_rng(m["frac_graphs_reached_target"], 3),
                _mean_rng(m["unique_valid_mean_given_valid"], 3),
                _mean_rng(m["coverage_mean_given_valid"], 3),
                _mean_rng(m["entropy_norm_mean_given_valid"], 3),
            ]
        )
    view["fallbacks"]["fig-p2-repl-diversity"] = fb(
        ["Row", "Raw valid", "Reach K=8", "Unique valid", "Coverage", "Norm. entropy"], fb_rows
    )


# ---------------------------------------------------------------------------
# Exploratory stretch (D4 word reduction, single seed)
# ---------------------------------------------------------------------------


def _process_stretch(view: dict[str, Any], section: dict[str, Any], palette: dict[str, str], repo_root: Path | None = None) -> None:
    summary = section["summary"]
    data_meta = summary.get("data") or section.get("split_meta") or {}
    protocol = summary.get("protocol", {})
    timings = summary.get("timings", {})
    calibration = section.get("calibration") or {}
    notes_text = section.get("notes_text") or ""
    facts = view["facts"]

    conds = summary["conditions"]
    cond_order = ["looped_adaptive", "looped_adaptive_aux", "looped_r8", "std_c_r8", "cot_l2"]
    n_elem = int((data_meta.get("d4_axioms") or {}).get("n_elements", 8))
    facts["stretch_group_order"] = str(n_elem)
    facts["stretch_chance"] = f"{100.0 / n_elem:.1f}%"
    facts["stretch_seed"] = str((summary.get("run_meta") or {}).get("seed", "—"))
    facts["stretch_data_seed"] = str((summary.get("run_meta") or {}).get("data_seed", data_meta.get("data_seed", "—")))
    facts["stretch_device"] = str((summary.get("run_meta") or {}).get("device_selected", "—")).upper()
    facts["stretch_task"] = str(summary.get("task", "d4_word_reduction"))
    facts["stretch_label"] = str(summary.get("label", "exploratory single-seed pilot"))
    wall_s = float(timings.get("total_seconds", 0.0))
    facts["stretch_wall_s"] = f"{wall_s:.1f}"
    facts["stretch_wall_min"] = f"{wall_s / 60.0:.1f}"
    # Notes-derived facts: test counts and total CPU including calibration (read from STRETCH_NOTES.md).
    test_counts = [int(x) for x in re.findall(r"(\d+)\s+passed", notes_text)]
    facts["stretch_tests"] = str(test_counts[0]) if test_counts else "—"
    facts["stretch_combined_tests"] = str(test_counts[1]) if len(test_counts) > 1 else "—"
    m_total = re.search(r"total CPU spent is ~?([\d.]+)\s*min", notes_text)
    facts["stretch_total_incl_min"] = m_total.group(1) if m_total else "—"

    initial = calibration.get("initial_brief_schedule") or {}
    initial_s = float(initial.get("total_seconds", 0.0))
    facts["stretch_initial_total_s"] = f"{initial_s:.1f}" if initial_s else "—"
    facts["stretch_initial_direct_epochs"] = str(initial.get("direct_epochs", "—"))
    facts["stretch_initial_cot_epochs"] = str(initial.get("cot_epochs", "—"))
    init_direct = (initial.get("direct") or {}).get("looped_adaptive") or {}
    init_aux = (initial.get("direct") or {}).get("looped_adaptive_aux") or {}
    facts["stretch_initial_direct_iid"] = pct(init_direct.get("iid_overall"))
    facts["stretch_initial_aux_iid"] = pct(init_aux.get("iid_overall"))
    init_cot = ((initial.get("cot_l2") or {}).get("by_T_split_final_accuracy") or {}).get("8") or {}
    facts["stretch_initial_cot_iid"] = pct(init_cot.get("iid"))
    cal_runs = calibration.get("calibration_runs") or {}
    cal_train_s = sum(float(v.get("train_seconds", 0.0)) for v in cal_runs.values() if isinstance(v, dict))
    facts["stretch_calibration_train_s"] = f"{cal_train_s:.1f}" if cal_runs else "—"
    training = protocol.get("training", {})
    facts["stretch_direct_epochs"] = str(training.get("direct_epochs", conds["looped_adaptive"].get("epochs", "—")))
    facts["stretch_cot_epochs"] = str(training.get("cot_epochs", conds["cot_l2"].get("epochs", "—")))
    model_defaults = protocol.get("model_defaults", {})
    facts["stretch_d_model"] = str(model_defaults.get("d_model", "—"))
    facts["stretch_n_heads"] = str(model_defaults.get("n_heads", "—"))
    facts["stretch_d_ff"] = str(model_defaults.get("d_ff", "—"))
    facts["stretch_loop_enc_scale"] = str(model_defaults.get("loop_enc_scale", "—"))
    facts["stretch_max_seq_len"] = str(model_defaults.get("max_seq_len", "—"))
    facts["stretch_vocab_size"] = str((data_meta.get("vocab") or {}).get("VOCAB_SIZE", "—"))
    facts["stretch_prompt_format"] = str(protocol.get("prompt", "—"))
    facts["stretch_word_convention"] = str(protocol.get("word_convention", "—"))

    sizes = data_meta.get("sizes", {})
    facts["stretch_train_size"] = f"{int(sizes.get('train', 0)):,}"
    facts["stretch_eval_size"] = f"{int(sizes.get('iid', 0)):,}"
    hists = data_meta.get("L_histograms", {})
    facts["stretch_hist_train"] = ", ".join(f"L{k}: {v}" for k, v in (hists.get("train") or {}).items())
    facts["stretch_hist_iid"] = ", ".join(f"L{k}: {v}" for k, v in (hists.get("iid") or {}).items())
    facts["stretch_hist_mid"] = ", ".join(f"L{k}: {v}" for k, v in (hists.get("ood_mid") or {}).items())
    facts["stretch_hist_long"] = ", ".join(f"L{k}: {v}" for k, v in (hists.get("ood_long") or {}).items())
    facts["stretch_iid_L1_n"] = str((hists.get("iid") or {}).get("1", "—"))
    facts["stretch_iid_L2_n"] = str((hists.get("iid") or {}).get("2", "—"))
    facts["stretch_iid_L3_n"] = str((hists.get("iid") or {}).get("3", "—"))
    facts["stretch_iid_L4_n"] = str((hists.get("iid") or {}).get("4", "—"))
    facts["stretch_mid_L5_n"] = str((hists.get("ood_mid") or {}).get("5", "—"))
    facts["stretch_mid_L6_n"] = str((hists.get("ood_mid") or {}).get("6", "—"))
    facts["stretch_long_L7_n"] = str((hists.get("ood_long") or {}).get("7", "—"))
    facts["stretch_long_L8_n"] = str((hists.get("ood_long") or {}).get("8", "—"))
    universe = data_meta.get("universe") or {}
    facts["stretch_universe"] = f"{int(universe.get('L1_L4_total', 0)):,}"
    facts["stretch_universe_used"] = f"{int(universe.get('L1_L4_used', 0)):,}"
    facts["stretch_universe_unused"] = f"{int(universe.get('L1_L4_unused_total', 0)):,}"
    overlaps = data_meta.get("overlap_counts") or {}
    dups = data_meta.get("within_split_duplicates") or {}
    facts["stretch_zero_overlap"] = "yes" if (overlaps and all(v == 0 for v in overlaps.values()) and all(v == 0 for v in dups.values())) else "no"
    axioms = data_meta.get("d4_axioms") or {}
    facts["stretch_d4_pairs"] = str(axioms.get("closure_pairs_checked", "—"))
    facts["stretch_d4_assoc"] = str(axioms.get("associativity_triples_checked", "—"))
    noncomm = axioms.get("noncommuting_example") or {}
    facts["stretch_d4_noncomm"] = ", ".join(f"{k}→{v}" for k, v in noncomm.items()) if noncomm else "—"

    def cond_split(cid: str, split: str, budget: str = "8") -> dict[str, Any]:
        c = conds[cid]
        if cid == "cot_l2":
            return (c.get("cot", {}).get("splits_by_budget", {}).get(budget, {}) or {}).get(split, {}) or {}
        return ((c.get("headline") or {}).get("splits") or {}).get(split, {}) or {}

    def overall(cid: str, split: str) -> float | None:
        return cond_split(cid, split).get("overall_accuracy")

    def overall_cot(cid: str, split: str) -> float | None:
        if cid == "cot_l2":
            return (cond_split(cid, split).get("overall") or {}).get("final_accuracy")
        return overall(cid, split)

    def byL(cid: str, split: str) -> dict[str, Any]:
        if cid == "cot_l2":
            return cond_split(cid, split).get("by_L") or {}
        return cond_split(cid, split).get("by_L") or {}

    # ---- Facts for the narrative ----
    for short, cid in (("ad", "looped_adaptive"), ("aa", "looped_adaptive_aux"), ("l8", "looped_r8"), ("stdc", "std_c_r8")):
        facts[f"stretch_{short}_iid"] = pct(overall(cid, "iid"))
        facts[f"stretch_{short}_iid_macro"] = pct(cond_split(cid, "iid").get("macro_by_L_accuracy"))
        facts[f"stretch_{short}_mid"] = pct(overall(cid, "ood_mid"))
        facts[f"stretch_{short}_long"] = pct(overall(cid, "ood_long"))
        facts[f"stretch_{short}_params"] = f"{int(conds[cid].get('n_parameters', 0)):,}"
        facts[f"stretch_{short}_loss"] = f"{float(conds[cid].get('final_train_loss', 0.0)):.4f}"
    facts["stretch_aa_mid5"] = pct((byL("looped_adaptive_aux", "ood_mid").get("5") or {}).get("accuracy"))
    facts["stretch_aa_mid6"] = pct((byL("looped_adaptive_aux", "ood_mid").get("6") or {}).get("accuracy"))
    facts["stretch_aa_long7"] = pct((byL("looped_adaptive_aux", "ood_long").get("7") or {}).get("accuracy"))
    facts["stretch_aa_long8"] = pct((byL("looped_adaptive_aux", "ood_long").get("8") or {}).get("accuracy"))
    facts["stretch_aa_unseen_L4"] = str((byL("looped_adaptive_aux", "iid").get("4") or {}).get("n", "—"))
    aa_read = ((conds["looped_adaptive_aux"].get("readout") or {}).get("splits") or {})
    aa_read_iid = (aa_read.get("iid") or {}).get("by_t") or {}
    aa_iid_accs = [v.get("acc_vs_xt") for v in aa_read_iid.values() if v.get("acc_vs_xt") is not None]
    facts["stretch_aa_readout_iid"] = pct(min(aa_iid_accs)) if aa_iid_accs and abs(max(aa_iid_accs) - min(aa_iid_accs)) < 1e-12 else (" / ".join(pct(x) for x in aa_iid_accs) if aa_iid_accs else "—")
    aa_read_mid = (aa_read.get("ood_mid") or {}).get("by_t") or {}
    facts["stretch_aa_readout_mid_t4"] = pct((aa_read_mid.get("4") or {}).get("acc_vs_xt"))
    facts["stretch_aa_readout_mid_t5"] = pct((aa_read_mid.get("5") or {}).get("acc_vs_xt"))
    facts["stretch_aa_readout_mid_t6"] = pct((aa_read_mid.get("6") or {}).get("acc_vs_xt"))
    facts["stretch_aa_readout_mid_t1"] = pct((aa_read_mid.get("1") or {}).get("acc_vs_xt"))
    facts["stretch_aa_readout_mid_t2"] = pct((aa_read_mid.get("2") or {}).get("acc_vs_xt"))
    facts["stretch_aa_readout_mid_t3"] = pct((aa_read_mid.get("3") or {}).get("acc_vs_xt"))
    # collapsed looped_r8 output check
    l8_hist = cond_split("looped_r8", "iid").get("pred_histogram_ELEM_0_to_7") or []
    nz = [(i, v) for i, v in enumerate(l8_hist) if v]
    facts["stretch_l8_constant"] = "yes" if len(nz) == 1 else "no"
    facts["stretch_l8_const_elem"] = str(nz[0][0]) if len(nz) == 1 else "—"

    facts["stretch_cot_iid"] = pct(overall_cot("cot_l2", "iid"))
    facts["stretch_cot_mid"] = pct(overall_cot("cot_l2", "ood_mid"))
    facts["stretch_cot_long"] = pct(overall_cot("cot_l2", "ood_long"))
    cot_iid = cond_split("cot_l2", "iid")
    cot_iid_ov = cot_iid.get("overall") or {}
    cot_mid_ov = (cond_split("cot_l2", "ood_mid").get("overall") or {})
    cot_long_ov = (cond_split("cot_l2", "ood_long").get("overall") or {})
    facts["stretch_cot_prefix"] = pct(cot_iid_ov.get("trace_prefix_exact_rate"))
    facts["stretch_cot_full"] = pct(cot_iid_ov.get("trace_full_exact_rate"))
    facts["stretch_cot_step"] = pct(cot_iid_ov.get("trace_step_accuracy_micro"))
    facts["stretch_cot_iid_trace"] = f"{float(cot_iid_ov.get('mean_trace_len', 0.0)):.2f}"
    for L in (1, 2, 3, 4):
        facts[f"stretch_cot_L{L}"] = pct((byL("cot_l2", "iid").get(str(L)) or {}).get("final_accuracy"))
    facts["stretch_cot_L1_n"] = str((byL("cot_l2", "iid").get("1") or {}).get("n", "—"))
    facts["stretch_cot_mid_trace"] = f"{float(cot_mid_ov.get('mean_trace_len', 0.0)):.2f}"
    facts["stretch_cot_long_trace"] = f"{float(cot_long_ov.get('mean_trace_len', 0.0)):.2f}"
    facts["stretch_cot_mid_true_trace"] = f"{sum((int(k) - 1) * int(v.get('n', 1)) for k, v in byL('cot_l2', 'ood_mid').items()) / max(1, sum(int(v.get('n', 1)) for v in byL('cot_l2', 'ood_mid').values())):.1f}" if byL("cot_l2", "ood_mid") else "—"
    facts["stretch_cot_long_true_trace"] = f"{sum((int(k) - 1) * int(v.get('n', 1)) for k, v in byL('cot_l2', 'ood_long').items()) / max(1, sum(int(v.get('n', 1)) for v in byL('cot_l2', 'ood_long').values())):.1f}" if byL("cot_l2", "ood_long") else "—"
    facts["stretch_cot_mid_prefix"] = pct(cot_mid_ov.get("trace_prefix_exact_rate"))
    facts["stretch_cot_long_all_prefix"] = pct(cot_long_ov.get("trace_prefix_exact_rate"))
    facts["stretch_cot_long_nonempty_prefix"] = pct(cot_long_ov.get("trace_prefix_exact_nonempty_rate"))
    facts["stretch_cot_long_full"] = pct(cot_long_ov.get("trace_full_exact_rate"))
    facts["stretch_cot_long_early"] = pct(cot_long_ov.get("early_marker_rate"))
    facts["stretch_cot_long_marker"] = pct(cot_long_ov.get("marker_emitted_rate"))
    facts["stretch_cot_long_forced"] = pct(cot_long_ov.get("forced_marker_rate"))
    facts["stretch_cot_long_step"] = pct(cot_long_ov.get("trace_step_accuracy_micro"))
    cot16_iid = cond_split("cot_l2", "iid", "16").get("overall") or {}
    facts["stretch_cot_t16_iid"] = pct(cot16_iid.get("final_accuracy"))
    facts["stretch_cot_t16_note"] = "T = 16 gives the same final accuracy on every split as T = 8; only tiny trace/forced-marker differences appear."

    # ---- Table 19: headline table ----
    rows = []
    head_specs = [
        ("looped_adaptive", "t = L (oracle horizon)", "looped_adaptive", False),
        ("looped_adaptive_aux", "t = L (oracle horizon) + aux", "looped_adaptive_aux", True),
        ("looped_r8", "t = 8", "looped_r8", False),
        ("std_c_r8", "t = 8", "std_c_r8", False),
        ("cot_l2", "T = 8 / 16", "cot_l2", False),
    ]
    for cid, head_label, dispid, strong in head_specs:
        c = conds[cid]
        if cid == "cot_l2":
            iid, macro, mid, long = overall_cot(cid, "iid"), None, overall_cot(cid, "ood_mid"), overall_cot(cid, "ood_long")
        else:
            iid = overall(cid, "iid")
            macro = cond_split(cid, "iid").get("macro_by_L_accuracy")
            mid, long = overall(cid, "ood_mid"), overall(cid, "ood_long")
        rows.append(
            {
                "kind": cid,
                "cls": "highlight-row" if strong else "",
                "cells": [
                    cell(dispid, dispid, cls="left", strong=strong),
                    cell(head_label, head_label, cls="left"),
                    cell(f"{int(c.get('n_parameters', 0)):,}", int(c.get("n_parameters", 0))),
                    cell(str(c.get("epochs", "—")), int(c.get("epochs", 0))),
                    cell(pct(iid), iid or 0),
                    cell(pct(macro) if macro is not None else "—", macro or 0),
                    cell(pct(mid), mid or 0, sub=f"L5 {pct((byL(cid,'ood_mid').get('5') or {}).get('final_accuracy') if cid=='cot_l2' else (byL(cid,'ood_mid').get('5') or {}).get('accuracy'))} · L6 {pct((byL(cid,'ood_mid').get('6') or {}).get('final_accuracy') if cid=='cot_l2' else (byL(cid,'ood_mid').get('6') or {}).get('accuracy'))}"),
                    cell(pct(long), long or 0, sub=f"L7 {pct((byL(cid,'ood_long').get('7') or {}).get('final_accuracy') if cid=='cot_l2' else (byL(cid,'ood_long').get('7') or {}).get('accuracy'))} · L8 {pct((byL(cid,'ood_long').get('8') or {}).get('final_accuracy') if cid=='cot_l2' else (byL(cid,'ood_long').get('8') or {}).get('accuracy'))}"),
                    cell(f"{float(c.get('final_train_loss', 0.0)):.4f}", float(c.get("final_train_loss", 0.0))),
                ],
            }
        )
    view["tables"]["phase2_stretch_headline"] = make_table(
        "table-p2-stretch-headline",
        "Table 19",
        "Exploratory stretch (single seed 20261226): D4 group-word reduction headline accuracy across five conditions. Not part of the official Phase 2 study; no multi-seed variance estimates.",
        "Chance = 1/8 = 12.5%. Single seed, tiny models, post-hoc calibrated schedule (200 direct epochs / 250 CoT epochs); exploratory only. IID overall is dominated by L=4 (1208 of 1500 examples); macro-by-L is shown alongside. CoT row uses greedy T = 8 (T = 16 gives the same final accuracy; tiny trace differences only). 'Oracle horizon' means the loop count L is supplied by prompt length; no halting is learned. Aux readouts are training-only. Source: results/phase2/stretch/summary.json → conditions.",
        [
            hdr("Condition", "Stretch condition (5 conditions, single seed)", "left", "text"),
            hdr("Headline", "Headline inference depth / budget", "left", "text"),
            hdr("Params", "Parameter count"),
            hdr("Epochs", "Training epochs"),
            hdr("IID overall", "Overall IID accuracy (dominated by L=4)"),
            hdr("IID macro-by-L", "Unweighted mean across L=1..4 (CoT n/a)"),
            hdr("OOD_MID (L5–6)", "OOD_MID overall accuracy with per-L subline"),
            hdr("OOD_LONG (L7–8)", "OOD_LONG overall accuracy with per-L subline"),
            hdr("Final train loss", "Final training loss (CoT total objective for cot_l2)"),
        ],
        rows,
        sortable=False,
    )

    # ---- Table 20: accuracy by L ----
    rows = []
    for cid, dispid in (("looped_adaptive", "looped_adaptive"), ("looped_adaptive_aux", "looped_adaptive_aux"), ("looped_r8", "looped_r8"), ("std_c_r8", "std_c_r8"), ("cot_l2", "cot_l2")):
        for split, label in (("iid", "IID (L1–4)"), ("ood_mid", "OOD_MID (L5–6)"), ("ood_long", "OOD_LONG (L7–8)")):
            d = byL(cid, split)
            cells = [cell(dispid, dispid, cls="left", strong=(cid == "looped_adaptive_aux")), cell(label, label, cls="left")]
            for L in range(1, 9):
                entry = d.get(str(L))
                if entry:
                    acc = entry.get("final_accuracy") if cid == "cot_l2" else entry.get("accuracy")
                    cells.append(cell(pct(acc), float(acc or 0), sub=f"n={entry.get('n', '—')}"))
                else:
                    cells.append(cell("—", -1))
            if cid == "cot_l2":
                ov = (cond_split(cid, split).get("overall") or {}).get("final_accuracy")
            else:
                ov = cond_split(cid, split).get("overall_accuracy")
            cells.append(cell(pct(ov), float(ov or 0)))
            rows.append({"kind": cid, "cls": "highlight-row" if cid == "looped_adaptive_aux" else "", "cells": cells})
    view["tables"]["phase2_stretch_by_length"] = make_table(
        "table-p2-stretch-by-length",
        "Table 20",
        "Exploratory D4 stretch — accuracy by word length L (single seed; chance 12.5%). IID L=1 has n=4 and L=2 has n=32, so those cells are noisy.",
        "Cells show accuracy with n below. Per-L accuracy for cot_l2 is final-answer accuracy after the trace/marker (T = 8; T = 16 final accuracy is identical). The IID split is L=4-dominated; L=1 and L=2 have only 4 and 32 words because the L≤4 universe contains only 8 and 64 words respectively. Exploratory single-seed pilot; differences of a few points are noise. Source: results/phase2/stretch/summary.json → conditions[cid].headline/cot.by_L.",
        [hdr("Condition", "Stretch condition", "left", "text"), hdr("Split", "Length split", "left", "text")] + [hdr(f"L={L}", f"Accuracy at word length {L}") for L in range(1, 9)] + [hdr("Overall", "Overall split accuracy")],
        rows,
        sortable=False,
    )

    # ---- Figure 16: accuracy by L ----
    fig = go.Figure()
    kind_specs = [
        ("looped_adaptive_aux", "looped_adaptive_aux (t=L + aux)", "cot", "#9f4c3c", 2.6),
        ("cot_l2", "cot_l2 (T=8)", "ink2", palette["ink2"], 2.0),
        ("looped_adaptive", "looped_adaptive (t=L)", "std_c", palette["std_c"], 1.9),
        ("std_c_r8", "std_c_r8 (t=8)", "neutral", palette["neutral"], 1.9),
        ("looped_r8", "looped_r8 (t=8)", "looped", palette["looped"], 1.9),
    ]
    fb_rows: list[list[str]] = []
    for cid, label, role, color, width in kind_specs:
        xs, ys, cds = [], [], []
        for L in range(1, 9):
            split = "iid" if L <= 4 else "ood_mid" if L <= 6 else "ood_long"
            entry = byL(cid, split).get(str(L))
            if not entry:
                continue
            acc = entry.get("final_accuracy") if cid == "cot_l2" else entry.get("accuracy")
            xs.append(L)
            ys.append(float(acc) * 100)
            cds.append([label, L, split.upper(), f"{float(acc) * 100:.1f}%", entry.get("n", "—")])
            fb_rows.append([cid, str(L), split.upper(), str(entry.get("n", "—")), f"{float(acc) * 100:.1f}%"])
        if not xs:
            continue
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=label,
                meta={"role": role},
                line={"width": width, "color": color},
                marker={"size": 7 if cid == "looped_adaptive_aux" else 5.5, "color": color, "line": {"width": 1, "color": palette["card"]}},
                customdata=cds,
                hovertemplate="<b>%{customdata[0]} · L=%{customdata[1]} (%{customdata[2]})</b><br>Accuracy: %{customdata[3]} (n=%{customdata[4]})<extra></extra>",
            )
        )
    for xv in (4.5, 6.5):
        fig.add_vline(x=xv, line_dash="dot", line_color=palette["rule_strong"])
    for xc, lab in ((2.5, "IID"), (5.5, "OOD_MID"), (7.5, "OOD_LONG")):
        fig.add_annotation(_anno(lab, xc, 108.5, palette, xanchor="center", yanchor="bottom", font={"size": 9.5, "color": palette["muted"], "family": SANS}))
    fig.add_hline(y=100.0 / n_elem, line_dash="dot", line_color=palette["rule_strong"], annotation_text=f"chance {100.0/n_elem:.1f}%", annotation_position="bottom right", annotation_font_size=10)
    fig.update_layout(
        **_base_layout(
            palette,
            height=430,
            margin={"l": 58, "r": 18, "t": 36, "b": 108},
            xaxis=_axis("Word length L (number of D4 generators)", palette, dtick=1, range=[0.5, 8.5], gridcolor="rgba(0,0,0,0)"),
            yaxis=_axis("Accuracy (%)", palette, range=[0, 112], dtick=20, ticksuffix="%"),
        )
    )
    view["figures"]["fig-p2-stretch"] = fig.to_plotly_json()
    view["fallbacks"]["fig-p2-stretch"] = fb(["Condition", "L", "Split", "n", "Accuracy"], fb_rows)

    view["stretch"] = {
        "summary": summary,
        "split_meta": section.get("split_meta") or data_meta,
        "calibration": calibration,
        "condition_order": cond_order,
        "conditions": {
            cid: {
                "params": conds[cid].get("n_parameters"),
                "epochs": conds[cid].get("epochs"),
                "final_loss": conds[cid].get("final_train_loss"),
                "iid": overall_cot(cid, "iid"),
                "iid_macro": None if cid == "cot_l2" else cond_split(cid, "iid").get("macro_by_L_accuracy"),
                "ood_mid": overall_cot(cid, "ood_mid"),
                "ood_long": overall_cot(cid, "ood_long"),
                "by_L": {sp: byL(cid, sp) for sp in ("iid", "ood_mid", "ood_long")},
            }
            for cid in cond_order
        },
        "tests": {"stretch": facts["stretch_tests"], "combined": facts["stretch_combined_tests"]},
    }


# ---------------------------------------------------------------------------
# Phase 2 status table rows
# ---------------------------------------------------------------------------


def _build_status_table(view: dict[str, Any], bundle: dict[str, Any]) -> None:
    ev = view["evidence"]
    facts = view["facts"]
    theory = bundle.get("theory", {})
    literature = bundle.get("literature", {})
    manifest_name = bundle.get("manifest_name") or "phase2_manifest.json"
    rows: list[dict[str, Any]] = [
        {
            "slot": "theory",
            "title": "Theory & proof atlas",
            "what": (
                f"{theory.get('count', 0)} proof cards with LaTeX statements, assumptions, proofs, exact verification scope, scope caveats and exhibit cross-links; checker {len(theory.get('checker_ids', []))}/{len(theory.get('checker_ids', []))} passed."
                if ev["theory"]
                else "Proof cards with statements, assumptions, proofs, verification records and widget hints."
            ),
            "hook": "phase2/theory/proofs.json",
            "state": "done" if ev["theory"] else "pending",
            "status": "Integrated" if ev["theory"] else "Pending",
        },
        {
            "slot": "literature",
            "title": "Literature & references",
            "what": (
                f"Themed related-work synthesis, {literature.get('count', 0)} numbered verified references, resolved citation links and per-entry verification records."
                if ev["literature"]
                else "Annotated synthesis and verified numbered references."
            ),
            "hook": "phase2/literature/references.json",
            "state": "done" if ev["literature"] else "pending",
            "status": "Integrated" if ev["literature"] else "Pending",
        },
        {
            "slot": "results",
            "title": "Phase 2 empirical results",
            "what": (
                f"{facts.get('p2_n_runs', '—')} pointer-chasing runs ({facts.get('p2_n_conditions', '—')} conditions × {facts.get('p2_n_seeds', '—')} seeds); headline accuracy, per-k curves, HRT sweep, CoT budgets and cost–accuracy trade-off under both accounting bases."
                if ev["results"]
                else "New empirical tables and figures with captions, fallback data and explicit scope notes."
            ),
            "hook": "results/phase2/official/summary.json",
            "state": "done" if ev["results"] else "pending",
            "status": "Integrated" if ev["results"] else "Pending",
        },
        {
            "slot": "replication",
            "title": "Replication",
            "what": (
                f"{facts.get('rep_n_seeds', '3')}-seed graph-colouring replication (seeds {facts.get('rep_seeds', '—')}): validity, matched-validity no-cache and optimistic-cached cost ratios, conditional diversity and final-layer probes."
                if ev["replication"]
                else "Multi-seed rows, intervals and analysis outputs addressing Phase 1's single-seed limitation."
            ),
            "hook": "results/phase2/replication/replication_summary.json + kv_sensitivity.json",
            "state": "done" if ev["replication"] else "pending",
            "status": "Integrated" if ev["replication"] else "Pending",
        },
        {
            "slot": "diagnostics",
            "title": "Diagnostics",
            "what": (
                f"{facts.get('diag_n_targets', '5')} seed-0 diagnostic targets, {facts.get('diag_n_selected', '40')} selected trajectories each: loop-wise logit lens, linear probes, attention lookup, PCA and an interactive trajectory explorer."
                if ev["diagnostics"]
                else "Loop-state / optimisation / probe diagnostics and associated figures, kept distinct from Phase 1's final-layer probes."
            ),
            "hook": "results/phase2/official/diagnostics/<target>/{aggregate,examples}.json",
            "state": "done" if ev["diagnostics"] else "pending",
            "status": "Integrated" if ev["diagnostics"] else "Pending",
        },
        {
            "slot": "lab-notebook",
            "title": "Lab notebook",
            "what": (
                "Chronological research notebook from phase2/LAB_NOTEBOOK.md rendered in §10.3 (dated entries, validation ledger, decisions, reproducibility, limitations); no provisional placeholder remains."
                if ev["lab_notebook"]
                else "Chronological research notes with tags, dates and artifact links; not supplied in this legacy build."
            ),
            "hook": "phase2/LAB_NOTEBOOK.md (manifest key → lab_notebook)",
            "state": "done" if ev["lab_notebook"] else "pending",
            "status": "Integrated" if ev["lab_notebook"] else "Pending",
        },
        {
            "slot": "stretch",
            "title": "Exploratory stretch",
            "what": (
                f"Supplied exploratory single-seed D4 group-word reduction ({facts.get('stretch_seed', '—')}; 5 conditions; not part of the official Phase 2 study)."
                if ev["stretch"] and "stretch_seed" in facts
                else ("Optional stretch payload supplied via the manifest." if ev["stretch"] else "Reserved optional slot for results/phase2/stretch/; no stretch artifact is supplied and no conclusion depends on it.")
            ),
            "hook": "results/phase2/stretch/summary.json (optional manifest key → stretch)",
            "state": "done" if ev["stretch"] else "pending",
            "status": "Supplied" if ev["stretch"] else "Reserved",
        },
    ]
    view["status_rows"] = rows
    view["status_manifest"] = manifest_name
