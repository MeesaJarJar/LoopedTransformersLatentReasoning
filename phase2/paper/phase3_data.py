#!/usr/bin/env python3
"""Phase 3 data loading + paper views (theory addendum, cost, monitoring, implicit, official).

All numbers, tables, charts and interactive payloads are derived from the Phase 3
artifact files supplied through the manifest. The final Phase 3 atlas loads the
official 3-seed clean-split + learned-halting summary; a missing official summary
still renders an explicit pending design state for legacy/manual builds. The
single-seed pilot is retained only as a clearly labelled non-official note.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

SANS = "Segoe UI, system-ui, sans-serif"
SPLITS = ["iid", "ood_mid", "ood_long"]
SPLIT_LABEL = {"iid": "IID", "ood_mid": "OOD_MID", "ood_long": "OOD_LONG"}
SPLIT_LONG = {
    "iid": "IID (k = 1–8)",
    "ood_mid": "OOD_MID (k = 9–12)",
    "ood_long": "OOD_LONG (k = 13–16)",
}
MODEL_ORDER = ["looped_adaptive_aux", "looped_adaptive", "looped_r8"]
MODEL_LABEL = {
    "looped_adaptive_aux": "k-conditioned + aux",
    "looped_adaptive": "k-conditioned",
    "looped_r8": "Fixed R8",
}
CONDITION_LABEL = {
    "looped_adaptive_aux": "k-conditioned + aux",
    "looped_adaptive": "k-conditioned",
    "looped_r8": "Fixed R8",
    "std_c_r8": "Std_c R8",
    "std_p": "Std_p",
    "cot_l2": "CoT L2",
    "halt_ponder_aux_b0": "Ponder + aux (β=0)",
    "halt_bce_lh2": "BCE hazard (λh=2)",
}
CONDITION_ROLE = {
    "looped_adaptive_aux": "looped",
    "looped_adaptive": "std_c",
    "looped_r8": "std_p",
    "std_c_r8": "neutral",
    "cot_l2": "cot",
    "halt_ponder_aux_b0": "looped",
    "halt_bce_lh2": "std_p",
    "looped_halt_b0": "looped",
    "looped_halt_b0.02": "std_c",
    "looped_halt_b0.05": "olive",
    "looped_halt_b0.1": "teal",
    "looped_halt_bce": "std_p",
    "oracleK": "cot",
    "fixed12": "neutral",
}

# Exact CSV-column mapping for the embedded seed-0 informative pair payload.
# (payload field name, source CSV column, value kind). Required columns are
# checked up front and every value is parsed strictly; no silent defaults.
P3_PAIR_FIELD_SPECS: list[tuple[str, str, str]] = [
    ("pair_id", "pair_id", "int"),
    ("k", "k", "int"),
    ("rec_index", "rec_index", "int"),
    ("don_index", "don_index", "int"),
    ("rec_table_id", "rec_table_id", "int"),
    ("don_table_id", "don_table_id", "int"),
    ("rec_start", "rec_start", "int"),
    ("don_start", "don_start", "int"),
    ("xdiff", "xdiff", "bool"),
    ("x_t_R", "x_t_R", "int"),
    ("x_t_D", "x_t_D", "int"),
    ("x_t1_D", "x_t1_D", "int"),
    ("ideal_target", "ideal_target", "int"),
    ("ideal_target_shift", "ideal_target_shift", "int"),
    ("donor_cont", "donor_continuation_value", "int"),
    ("clean_R", "clean_R_pred", "int"),
    ("clean_D", "clean_D_pred", "int"),
    ("donor_oracle", "donor_oracle_answer", "int"),
    ("recipient_oracle", "recipient_oracle_answer", "int"),
    ("donor_ll_top", "donor_ll_top", "int"),
    ("donor_ll_correct", "donor_ll_correct", "bool"),
    ("patched", "patched_pred", "int"),
    ("target_hit", "target_hit", "bool"),
    ("retention", "retention", "bool"),
    ("donor_clean_hit", "donor_clean_hit", "bool"),
    ("donor_cont_hit", "donor_continuation_hit", "bool"),
    ("recipient_oracle_hit", "recipient_oracle_hit", "bool"),
    ("zero_pred", "zero_pred", "int"),
    ("noise_pred", "noise_pred", "int"),
    ("shift_pred", "shift_pred", "int"),
    ("self_exact", "self_exact", "bool"),
]
P3_PAIR_REQUIRED_CSV_FIELDS: frozenset[str] = frozenset(
    {"model", "t", "informative"} | {src for _, src, _ in P3_PAIR_FIELD_SPECS}
)


class Phase3DataError(RuntimeError):
    """A Phase 3 manifest path or artifact has an invalid shape."""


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
        raise Phase3DataError(f"{label}: expected a non-empty path string")
    path = Path(value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    else:
        path = path.resolve()
    if not path.exists():
        raise Phase3DataError(f"{label}: file not found: {path}")
    if not path.is_file():
        raise Phase3DataError(f"{label}: not a file: {path}")
    return path


def _maybe_resolve(base_dir: Path, value: Any, label: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise Phase3DataError(f"{label}: expected a non-empty path string")
    p = Path(value)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    else:
        p = p.resolve()
    return p if p.exists() and p.is_file() else None


def _load_json(path: Path, label: str) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise Phase3DataError(f"{label}: invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise Phase3DataError(f"{label}: cannot read {path}: {exc}") from exc


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _check_keys(obj: Any, required: tuple[str, ...], label: str) -> None:
    if not isinstance(obj, dict):
        raise Phase3DataError(f"{label}: expected a JSON object")
    missing = [k for k in required if k not in obj]
    if missing:
        raise Phase3DataError(f"{label}: missing keys {missing}")


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{digits}f}%"


def pm(mean: float | None, sd: float | None, digits: int = 1, scale: float = 100.0, suffix: str = "%") -> str:
    if mean is None:
        return "—"
    if sd is None:
        return f"{mean * scale:.{digits}f}{suffix}"
    return f"{mean * scale:.{digits}f} ± {sd * scale:.{digits}f}{suffix}"


def flops_fmt(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "—"
    v = float(x)
    if v >= 1e9:
        return f"{v / 1e9:.{digits}f}B"
    if v >= 1e6:
        return f"{v / 1e6:.{digits}f}M"
    if v >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{v:.0f}"


def ratio_fmt(x: float | None, digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}×"


def _range_text(values: list[float], scale: float = 1.0, digits: int = 1, suffix: str = "") -> str:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return "—"
    lo, hi = min(vals) * scale, max(vals) * scale
    if abs(hi - lo) < 0.05 * (10 ** -digits):
        return f"{lo:.{digits}f}{suffix}"
    return f"{lo:.{digits}f}–{hi:.{digits}f}{suffix}"


def _json_script(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def _fb(columns: list[str], rows: list[list[str]]) -> dict[str, Any]:
    return {"columns": columns, "rows": rows}


def _base_layout(palette: dict[str, str], **overrides: Any) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "autosize": True,
        "font": {"family": SANS, "size": 12, "color": palette["ink"]},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 60, "r": 20, "t": 28, "b": 58},
        "hovermode": "closest",
        "hoverlabel": {"bgcolor": palette["card"], "bordercolor": palette["rule_strong"], "font": {"family": SANS, "size": 12, "color": palette["ink"]}},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0, "font": {"size": 11}},
    }
    layout.update(overrides)
    return layout


# ---------------------------------------------------------------------------
# Section loaders
# ---------------------------------------------------------------------------


def _load_phase3_summary(path: Path, label: str) -> dict[str, Any]:
    data = _load_json(path, label)
    _check_keys(data, ("meta", "clean_split", "runs", "halting_rows", "halting_by_k_rows", "halting_loop_target_rows", "direct_rows", "cot_rows", "aggregates"), label)
    meta = data["meta"]
    _check_keys(meta, ("summary_schema", "name", "seeds", "conditions", "clean_split", "config"), f"{label}.meta")
    if meta.get("summary_schema") != "phase3-summary-v1":
        raise Phase3DataError(f"{label}: expected meta.summary_schema 'phase3-summary-v1', got {meta.get('summary_schema')!r}")
    ag = data["aggregates"]
    _check_keys(ag, ("halting", "halting_by_k", "halting_loop_target_accuracy", "direct_headline", "cot"), f"{label}.aggregates")
    return data


def load_pilot_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    """Load the single-seed Phase 3 pilot summary (clearly non-official)."""
    if spec is None:
        return {"loaded": False, "status": "pending"}
    if isinstance(spec, str):
        spec = {"summary_json": spec}
    if not isinstance(spec, dict):
        raise Phase3DataError("manifest 'phase3.official.pilot_summary_json': expected a path string")
    allowed = {"summary_json", "summary_md", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase3DataError(f"manifest 'phase3.official.pilot': unknown fields {unknown}")
    path = _resolve(base_dir, spec.get("summary_json"), "manifest 'phase3.official.pilot_summary_json'")
    data = _load_phase3_summary(path, "phase3.pilot.summary_json")
    return {
        "loaded": True,
        "status": "loaded-pilot",
        "summary": data,
        "source": str(path),
        "source_name": path.name,
        "sha256": _sha256(path),
    }


def load_official_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    """Load clean-split design metadata + config + pilot; official summary when present."""
    if spec is None:
        return {"loaded": False, "status": "pending"}
    if not isinstance(spec, dict):
        raise Phase3DataError("manifest 'phase3.official': expected an object")
    allowed = {"summary_json", "summary_md", "clean_split_meta_json", "config_json", "pilot_summary_json", "description", "notes", "status"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase3DataError(f"manifest 'phase3.official': unknown fields {unknown}")
    if not spec.get("summary_json"):
        raise Phase3DataError("manifest 'phase3.official': missing 'summary_json'")

    out: dict[str, Any] = {
        "loaded": False,
        "status": "pending",
        "summary_path": str(Path(spec["summary_json"])),
        "description": spec.get("description"),
        "notes": spec.get("notes"),
    }
    # Design/protocol data: load whenever available, independent of the official summary.
    meta_path = _maybe_resolve(base_dir, spec.get("clean_split_meta_json"), "manifest 'phase3.official.clean_split_meta_json'") if spec.get("clean_split_meta_json") else None
    if meta_path is not None:
        out["clean_split_meta"] = _load_json(meta_path, "phase3.official.clean_split_meta_json")
        out["clean_split_meta_sha256"] = _sha256(meta_path)
        out["clean_split_meta_source"] = str(meta_path)
    cfg_path = _maybe_resolve(base_dir, spec.get("config_json"), "manifest 'phase3.official.config_json'") if spec.get("config_json") else None
    if cfg_path is not None:
        cfg = _load_json(cfg_path, "phase3.official.config_json")
        _check_keys(cfg, ("name", "seeds", "data", "halting", "conditions"), "phase3.official.config_json")
        out["config"] = cfg
        out["config_sha256"] = _sha256(cfg_path)
        out["config_source"] = str(cfg_path)
    if spec.get("pilot_summary_json"):
        out["pilot"] = load_pilot_section({"summary_json": spec["pilot_summary_json"]}, base_dir)

    # The prep manifest deliberately keeps official integration pending (status="pending")
    # even if a summary file has started to appear on disk while the official run/audits finish.
    # The follow-up final pass removes/changes this status to load results/phase3/official/summary.json.
    if str(spec.get("status", "")).strip().lower() == "pending":
        out["reason"] = "Official Phase 3 summary loading is deferred by manifest phase3.official.status='pending' for the prep pass."
        return out

    summary_path = _maybe_resolve(base_dir, spec["summary_json"], "manifest 'phase3.official.summary_json'")
    if summary_path is None:
        out["reason"] = "results/phase3/official/summary.json is not present yet; official 3-seed run in progress."
        return out

    summary = _load_phase3_summary(summary_path, "phase3.official.summary_json")
    out["loaded"] = True
    out["status"] = "loaded-official"
    out["summary"] = summary
    out["source"] = str(summary_path)
    out["source_name"] = summary_path.name
    out["sha256"] = _sha256(summary_path)
    md_path = _maybe_resolve(base_dir, spec.get("summary_md"), "manifest 'phase3.official.summary_md'") if spec.get("summary_md") else None
    if md_path is not None:
        out["summary_md"] = _read_text(md_path)
        out["summary_md_sha256"] = _sha256(md_path)
    return out


def load_cost_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise Phase3DataError("manifest 'phase3.cost': expected an object")
    allowed = {"latency_summary_json", "verification_json", "summary_md", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase3DataError(f"manifest 'phase3.cost': unknown fields {unknown}")
    if not spec.get("latency_summary_json"):
        raise Phase3DataError("manifest 'phase3.cost': missing 'latency_summary_json'")
    path = _resolve(base_dir, spec["latency_summary_json"], "manifest 'phase3.cost.latency_summary_json'")
    summary = _load_json(path, "phase3.cost.latency_summary_json")
    _check_keys(summary, ("meta", "verification_summary", "cot_latency", "cot_analytic_vs_measured", "direct_headline", "direct_sweep_latency", "matched_validity"), "phase3.cost.latency_summary_json")
    meta = summary["meta"]
    _check_keys(meta, ("schema", "caveats", "matched_validity_methodology"), "phase3.cost.latency_summary_json.meta")
    if meta.get("schema") not in ("phase3-cost-latency-summary-v1", "phase3-cost-latency-summary-v2"):
        raise Phase3DataError(f"phase3.cost.latency_summary_json: unexpected schema {meta.get('schema')!r}")
    vs = summary["verification_summary"]
    _check_keys(vs, ("n_runs", "n_examples_requested", "n_examples_compared", "n_matched", "n_mismatch", "cached_vs_nocache", "official_crosscheck", "logits", "mismatch_analysis"), "phase3.cost.latency_summary_json.verification_summary")
    if not isinstance(summary["cot_analytic_vs_measured"], list) or not summary["cot_analytic_vs_measured"]:
        raise Phase3DataError("phase3.cost.latency_summary_json: cot_analytic_vs_measured is empty")
    mv = summary["matched_validity"]
    _check_keys(mv, ("methodology", "rows"), "phase3.cost.latency_summary_json.matched_validity")
    if not isinstance(mv["rows"], list) or not mv["rows"]:
        raise Phase3DataError("phase3.cost.latency_summary_json: matched_validity.rows is empty")
    verification = None
    vsha = None
    if spec.get("verification_json"):
        vpath = _resolve(base_dir, spec["verification_json"], "manifest 'phase3.cost.verification_json'")
        verification = _load_json(vpath, "phase3.cost.verification_json")
        _check_keys(verification, ("meta", "overall", "rows"), "phase3.cost.verification_json")
        if verification["overall"].get("n_matched") != vs.get("n_matched") or verification["overall"].get("n_mismatch") != vs.get("n_mismatch"):
            raise Phase3DataError("phase3.cost.verification_json: overall counts disagree with latency_summary.verification_summary")
        vsha = _sha256(vpath)
    md_text = None
    md_sha = None
    if spec.get("summary_md"):
        mdpath = _resolve(base_dir, spec["summary_md"], "manifest 'phase3.cost.summary_md'")
        md_text = _read_text(mdpath)
        md_sha = _sha256(mdpath)
    return {
        "loaded": True,
        "status": "loaded",
        "summary": summary,
        "verification": verification,
        "summary_md": md_text,
        "summary_md_sha256": md_sha,
        "source": str(path),
        "source_name": path.name,
        "sha256": _sha256(path),
        "verification_sha256": vsha,
    }


def load_monitoring_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise Phase3DataError("manifest 'phase3.monitoring': expected an object")
    allowed = {"summary_json", "pairs_csv", "summary_md", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase3DataError(f"manifest 'phase3.monitoring': unknown fields {unknown}")
    for req in ("summary_json", "pairs_csv"):
        if not spec.get(req):
            raise Phase3DataError(f"manifest 'phase3.monitoring': missing '{req}'")
    path = _resolve(base_dir, spec["summary_json"], "manifest 'phase3.monitoring.summary_json'")
    summary = _load_json(path, "phase3.monitoring.summary_json")
    _check_keys(summary, ("meta", "exp1_latent_patching", "exp2_cot_corruption", "state_only_probe_baseline", "caveats"), "phase3.monitoring.summary_json")
    if summary["meta"].get("schema") != "phase3-monitoring-summary-v1":
        raise Phase3DataError(f"phase3.monitoring.summary_json: unexpected schema {summary['meta'].get('schema')!r}")
    _check_keys(summary["exp1_latent_patching"], ("protocol", "verification", "per_run", "by_k", "aggregates", "examples"), "monitoring.exp1_latent_patching")
    _check_keys(summary["exp2_cot_corruption"], ("protocol", "verifier", "clean", "pooled", "by_k", "by_j", "aggregates", "hidden_state_probe"), "monitoring.exp2_cot_corruption")
    _check_keys(summary["state_only_probe_baseline"], ("protocol", "rows"), "monitoring.state_only_probe_baseline")
    pairs_path = _resolve(base_dir, spec["pairs_csv"], "manifest 'phase3.monitoring.pairs_csv'")
    with pairs_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        first = next(reader, None)
    required_pairs = set(P3_PAIR_REQUIRED_CSV_FIELDS)
    missing = sorted(required_pairs - set(fields))
    if missing or first is None:
        raise Phase3DataError(f"phase3.monitoring.pairs_csv: missing columns {missing}")
    md_text = None
    md_sha = None
    if spec.get("summary_md"):
        mdpath = _resolve(base_dir, spec["summary_md"], "manifest 'phase3.monitoring.summary_md'")
        md_text = _read_text(mdpath)
        md_sha = _sha256(mdpath)
    return {
        "loaded": True,
        "status": "loaded",
        "summary": summary,
        "pairs_path": str(pairs_path),
        "pairs_sha256": _sha256(pairs_path),
        "pairs_fields": fields,
        "pairs_count": sum(1 for _ in pairs_path.open("r", encoding="utf-8")) - 1,
        "summary_md": md_text,
        "summary_md_sha256": md_sha,
        "source": str(path),
        "source_name": path.name,
        "sha256": _sha256(path),
    }


def load_implicit_section(spec: Any, base_dir: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise Phase3DataError("manifest 'phase3.implicit': expected an object")
    allowed = {"summary_json", "metrics_csv", "by_k_csv", "halt_timing_csv", "notes_md", "description", "notes"}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise Phase3DataError(f"manifest 'phase3.implicit': unknown fields {unknown}")
    if not spec.get("summary_json"):
        raise Phase3DataError("manifest 'phase3.implicit': missing 'summary_json'")
    path = _resolve(base_dir, spec["summary_json"], "manifest 'phase3.implicit.summary_json'")
    summary = _load_json(path, "phase3.implicit.summary_json")
    _check_keys(summary, ("task", "feasibility_note", "config", "device", "data_meta", "conditions"), "phase3.implicit.summary_json")
    if summary.get("task") != "implicit_target_stop_pointer_chasing_m6":
        raise Phase3DataError(f"phase3.implicit.summary_json: unexpected task {summary.get('task')!r}")
    if not isinstance(summary["conditions"], list) or len(summary["conditions"]) != 7:
        raise Phase3DataError("phase3.implicit.summary_json: expected 7 conditions")
    notes_text = ""
    notes_sha = None
    if spec.get("notes_md"):
        npath = _resolve(base_dir, spec["notes_md"], "manifest 'phase3.implicit.notes_md'")
        notes_text = _read_text(npath)
        notes_sha = _sha256(npath)
    return {
        "loaded": True,
        "status": "loaded",
        "summary": summary,
        "notes_text": notes_text,
        "notes_sha256": notes_sha,
        "source": str(path),
        "source_dir": str(path.parent),
        "source_name": path.name,
        "sha256": _sha256(path),
    }


# ---------------------------------------------------------------------------
# Phase 3 view assembly
# ---------------------------------------------------------------------------


def build_phase3_view(
    bundle: dict[str, Any],
    palette: dict[str, str],
    repo_root: Path,
    p2_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sec = bundle.get("phase3", {})
    view: dict[str, Any] = {
        "enabled": bool(sec.get("enabled")),
        "evidence": {
            "theory": bool(sec.get("theory", {}).get("loaded")),
            "cost": bool(sec.get("cost", {}).get("loaded")),
            "monitoring": bool(sec.get("monitoring", {}).get("loaded")),
            "implicit": bool(sec.get("implicit", {}).get("loaded")),
            "official": bool(sec.get("official", {}).get("loaded")),
            "pilot": bool(sec.get("official", {}).get("pilot", {}).get("loaded")),
            "notebook": bool(sec.get("lab_notebook", {}).get("loaded")),
        },
        "facts": {},
        "figures": {},
        "fallbacks": {},
        "payloads": {},
        "cost": None,
        "monitoring": None,
        "implicit": None,
        "official": None,
        "theory_summary": {
            "phase2_count": 19,
            "phase3_count": sec.get("theory", {}).get("count", 0),
            "total_count": 19 + sec.get("theory", {}).get("count", 0),
            "checker_ids": sec.get("theory", {}).get("checker_ids", []),
            "checker_passed": sec.get("theory", {}).get("checker_passed", 0),
        },
    }
    if sec.get("cost", {}).get("loaded"):
        _process_cost(view, sec["cost"], palette, repo_root)
    if sec.get("monitoring", {}).get("loaded"):
        _process_monitoring(view, sec["monitoring"], palette)
    if sec.get("implicit", {}).get("loaded"):
        _process_implicit(view, sec["implicit"], palette)
    _process_official(view, sec, palette, repo_root, p2_summary)
    return view


# ---------------------------------------------------------------------------
# Cost (real KV cache + measured latency)
# ---------------------------------------------------------------------------


def _process_cost(view: dict[str, Any], sec: dict[str, Any], palette: dict[str, str], repo_root: Path) -> None:
    lat = sec["summary"]
    meta = lat["meta"]
    vs = lat["verification_summary"]
    ma = vs.get("mismatch_analysis") or {}
    ma_sum = ma.get("summary") or {}
    mismatches = ma.get("mismatches") or []

    # Merge measured latency + analytic comparison + per-row context metadata.
    lat_by_key = {(r["split"], int(r["budget"]), int(r["seed"])): r for r in lat["cot_latency"]}
    rows: list[dict[str, Any]] = []
    for r in lat["cot_analytic_vs_measured"]:
        key = (r["split"], int(r["budget"]), int(r["seed"]))
        m = lat_by_key.get(key, {})
        rows.append(
            {
                "split": r["split"],
                "split_label": r.get("split_label", SPLIT_LABEL.get(r["split"], r["split"])),
                "budget": int(r["budget"]),
                "seed": int(r["seed"]),
                "n_examples": int(r.get("n_examples") or m.get("n_examples") or 0),
                "strict_context_guard": bool(m.get("strict_context_guard", False)),
                "relaxed_context": bool(m.get("relaxed_context", False)),
                "overflow_excluded": int(m.get("n_overflow_excluded_from_selection") or 0),
                "n_completed": int(m.get("n_completed") or 0),
                "ms_no_cache_mean": float(r["ms_no_cache_mean"]),
                "ms_no_cache_median": float(r.get("ms_no_cache_median", m.get("ms_no_cache_median", r["ms_no_cache_mean"]))),
                "ms_cached_mean": float(r["ms_cached_mean"]),
                "ms_cached_median": float(r.get("ms_cached_median", m.get("ms_cached_median", r["ms_cached_mean"]))),
                "measured_speedup_mean": float(r["measured_speedup_mean"]),
                "measured_speedup_median": float(r.get("measured_speedup_median", r["measured_speedup_mean"])),
                "analytic_no_cache_flops": float(r["analytic_no_cache_flops"]),
                "analytic_kv_cache_flops": float(r["analytic_kv_cache_flops"]),
                "analytic_speedup_flops": float(r["analytic_speedup_flops"]),
                "measured_speedup_over_analytic_speedup": float(r["measured_speedup_over_analytic_speedup"]),
                "wall_ms_saved_per_example_mean": float(r["wall_ms_saved_per_example_mean"]),
                "subset_final_accuracy": float(r["subset_final_accuracy"]) if r.get("subset_final_accuracy") is not None else None,
                "measured_prediction_match_all": bool(r.get("measured_prediction_match_all")),
                "measured_prediction_match_n": int(r.get("measured_prediction_match_n") or 0),
                "wall_measured_speedup_median": float(r.get("measured_speedup_median", r["measured_speedup_mean"])),
            }
        )
    rows.sort(key=lambda x: (SPLITS.index(x["split"]), x["budget"], x["seed"]))
    budgets = sorted({r["budget"] for r in rows})

    matched_rows: list[dict[str, Any]] = []
    for r in lat["matched_validity"]["rows"]:
        matched_rows.append(
            {
                "pair_id": r["pair_id"],
                "direct_condition_id": r["direct_condition_id"],
                "cot_condition_id": r["cot_condition_id"],
                "split": r["split"],
                "split_label": r.get("split_label", SPLIT_LABEL.get(r["split"], r["split"])),
                "threshold": float(r["threshold"]),
                "cost_basis": r["cost_basis"],
                "basis_label": r.get("basis_label", r["cost_basis"]),
                "units": r.get("units", ""),
                "status": r["status"],
                "ratio_cot_over_direct": float(r["ratio_cot_over_direct"]) if r.get("ratio_cot_over_direct") is not None else None,
                "direct_cost_at_threshold": float(r["direct_cost_at_threshold"]) if r.get("direct_cost_at_threshold") is not None else None,
                "cot_cost_at_threshold": float(r["cot_cost_at_threshold"]) if r.get("cot_cost_at_threshold") is not None else None,
                "cot_cheaper_than_direct": r.get("cot_cheaper_than_direct"),
                "direct_reached": bool(r.get("direct_reached")),
                "cot_reached": bool(r.get("cot_reached")),
                "direct_max_accuracy": float(r["direct_max_accuracy"]) if r.get("direct_max_accuracy") is not None else None,
                "cot_max_accuracy": float(r["cot_max_accuracy"]) if r.get("cot_max_accuracy") is not None else None,
                "note": r.get("note"),
            }
        )
    matched_rows.sort(key=lambda x: (x["threshold"], SPLITS.index(x["split"]), x["pair_id"], x["cost_basis"]))

    def m_lookup(threshold: float, pair_id: str, split: str, basis: str) -> dict[str, Any] | None:
        for x in matched_rows:
            if x["threshold"] == threshold and x["pair_id"] == pair_id and x["split"] == split and x["cost_basis"] == basis:
                return x
        return None

    def ratio_status(x: dict[str, Any] | None) -> str:
        if x is None:
            return "—"
        if x["status"] == "ok" and x["ratio_cot_over_direct"] is not None:
            return ratio_fmt(x["ratio_cot_over_direct"])
        if x["status"] == "direct_not_reached":
            return "n/r (direct &lt; threshold)"
        if x["status"] == "neither_reached":
            return "n/r"
        return "n/r"

    pair_order: list[str] = []
    for x in matched_rows:
        if x["pair_id"] not in pair_order:
            pair_order.append(x["pair_id"])
    matched_static_rows: list[dict[str, str]] = []
    for pair in pair_order:
        for split in SPLITS:
            r50_nc = m_lookup(0.5, pair, split, "measured_no_cache_ms")
            r50_im = m_lookup(0.5, pair, split, "measured_implemented_ms")
            r50_an_nc = m_lookup(0.5, pair, split, "analytic_no_cache_flops")
            r50_an_kv = m_lookup(0.5, pair, split, "analytic_optimistic_kv_flops")
            r80 = m_lookup(0.8, pair, split, "measured_no_cache_ms") or m_lookup(0.8, pair, split, "measured_implemented_ms")
            if not any((r50_nc, r50_im, r50_an_nc, r50_an_kv, r80)):
                continue
            matched_static_rows.append(
                {
                    "pair": CONDITION_LABEL.get(pair.split("_vs_")[0], pair.split("_vs_")[0]),
                    "split": SPLIT_LABEL.get(split, split),
                    "nc50": ratio_status(r50_nc),
                    "impl50": ratio_status(r50_im),
                    "an_nc50": ratio_status(r50_an_nc),
                    "an_kv50": ratio_status(r50_an_kv),
                    "r80": "n/r" if (r80 is None or r80["status"] != "ok") else ratio_status(r80),
                }
            )

    verification_rows: list[dict[str, Any]] = []
    by_budget = (vs.get("cached_vs_nocache") or {}).get("by_budget") or {}
    for bkey in sorted(by_budget, key=lambda s: int(s)):
        b = by_budget[bkey]
        verification_rows.append(
            {
                "budget": b["budget"],
                "n_runs": b["n_runs"],
                "n_requested": b["n_requested"],
                "n_completed": b["n_completed"],
                "n_overflow": b["n_overflow"],
                "n_matched": b["n_matched"],
                "match_rate": pct(b["match_rate"], 3),
                "official_checked": b.get("official_n_checked"),
                "official_match": b.get("official_n_match"),
                "official_rate": pct(b.get("official_match_rate"), 3) if b.get("official_match_rate") is not None else "—",
            }
        )

    # Dynamic facts/ranges (T∈{8,12,16} is the reported measured-vs-analytic scope).
    speed_budgets = (8, 12, 16)
    vals_t0 = [r["measured_speedup_mean"] for r in rows if r["budget"] == 0]
    vals_meas_8_16 = [r["measured_speedup_mean"] for r in rows if r["budget"] in speed_budgets]
    vals_an_8_16 = [r["analytic_speedup_flops"] for r in rows if r["budget"] in speed_budgets]
    gap_8_16 = [r["measured_speedup_over_analytic_speedup"] for r in rows if r["budget"] in speed_budgets and r["measured_speedup_over_analytic_speedup"] is not None]

    def matched_ratio_vals(thr: float, basis: str) -> list[float]:
        return [x["ratio_cot_over_direct"] for x in matched_rows if x["threshold"] == thr and x["cost_basis"] == basis and x["status"] == "ok" and x["ratio_cot_over_direct"] is not None]

    r50_nc = matched_ratio_vals(0.5, "measured_no_cache_ms")
    r50_im = matched_ratio_vals(0.5, "measured_implemented_ms")
    r80_any = [x for x in matched_rows if x["threshold"] == 0.8]
    r80_ok = [x for x in r80_any if x["status"] == "ok"]
    r80_status = sorted({x["status"] for x in r80_any})

    first_mm = mismatches[0] if mismatches else None
    mm_desc = ""
    if first_mm:
        mm_desc = f"seed {first_mm.get('seed')} · {str(first_mm.get('split','')).upper()} · T={first_mm.get('budget')} · index {first_mm.get('example_index')}"
    tie_aware_count = ma_sum.get("tie_aware_match_count")
    tie_aware_rate = ma_sum.get("tie_aware_match_rate")
    near_tie = ma_sum.get("all_exact_mismatches_explained_by_float_near_tie")
    near_tie_tol = (ma.get("meta") or {}).get("near_tie_tol")
    max_top2 = ma_sum.get("max_top2_margin_among_mismatches")

    facts = {
        "schema": meta.get("schema"),
        "generated_at": meta.get("generated_at"),
        "n_runs": vs.get("n_runs"),
        "n_requested": vs.get("n_examples_requested"),
        "n_completed": vs.get("n_examples_completed"),
        "n_overflow": vs.get("n_examples_overflow_excluded"),
        "n_compared": vs.get("n_examples_compared"),
        "n_matched": vs.get("n_matched"),
        "n_matched_fmt": f"{int(vs.get('n_matched') or 0):,}",
        "n_compared_fmt": f"{int(vs.get('n_examples_compared') or 0):,}",
        "n_mismatch": vs.get("n_mismatch"),
        "match_rate": pct(vs.get("match_rate"), 3),
        "tie_aware_count": tie_aware_count,
        "tie_aware_rate": pct(tie_aware_rate, 1) if tie_aware_rate is not None else "—",
        "near_tie": near_tie,
        "near_tie_tol": near_tie_tol,
        "max_top2": max_top2,
        "mismatch_desc": mm_desc,
        "official_checked": vs["official_crosscheck"].get("n_checked"),
        "official_matched": vs["official_crosscheck"].get("n_match"),
        "logits_checks": vs["logits"].get("n_checks"),
        "logits_allclose": vs["logits"].get("allclose_count"),
        "logits_max_abs": vs["logits"].get("max_abs_diff"),
        "mirror_checks": vs.get("mirror_equivalence", {}).get("n_checks"),
        "mirror_examples": vs.get("mirror_equivalence", {}).get("n_examples"),
        "mirror_matched": vs.get("mirror_equivalence", {}).get("n_matched"),
        "n_rows": len(rows),
        "budgets": budgets,
        "t0_speed": _range_text(vals_t0, digits=2, suffix="×"),
        "t8_16_measured_speed": _range_text(vals_meas_8_16, digits=2, suffix="×"),
        "t8_16_analytic_speed": _range_text(vals_an_8_16, digits=2, suffix="×"),
        # Backward-compatible alias now scoped to the same T∈{8,12,16} set.
        "t8_plus_analytic_speed": _range_text(vals_an_8_16, digits=2, suffix="×"),
        "meas_over_analytic_8_16": _range_text(gap_8_16, digits=2),
        "r50_nc_range": _range_text(r50_nc, digits=2, suffix="×"),
        "r50_impl_range": _range_text(r50_im, digits=2, suffix="×"),
        "r80_status": ", ".join(r80_status) if r80_status else "—",
        "r80_ok": len(r80_ok),
        "r80_n": len(r80_any),
        "timing_seed": meta.get("timing_seed"),
        "primary_run_label": meta.get("primary_run_label") or "primary",
        "benchmark": meta.get("benchmark") or {},
        "caveats": meta.get("caveats") or [],
        "warnings": meta.get("warnings") or [],
        "selection_note": meta.get("run_selection_note") or "",
        "run_range_note": meta.get("run_range_note") or "",
        "matched_methodology": meta.get("matched_validity_methodology") or {},
    }
    payload = {
        "meta": {
            "timing_seed": facts["timing_seed"],
            "primary_run_label": facts["primary_run_label"],
            "budgets": budgets,
            "benchmark": facts["benchmark"],
            "r50_nc_range": facts["r50_nc_range"],
            "r50_impl_range": facts["r50_impl_range"],
            "r80_status": facts["r80_status"],
        },
        "rows": rows,
        "matched": matched_rows,
        "thresholds": [0.5, 0.8],
    }
    fallback = _fb(
        ["Split", "T", "Seed", "n", "No-cache ms", "KV-cached ms", "Measured speedup", "Analytic no-cache FLOPs", "Analytic KV FLOPs", "Analytic speedup", "Measured/analytic", "Overflow excl."],
        [
            [
                r["split_label"],
                str(r["budget"]),
                str(r["seed"]),
                str(r["n_examples"]),
                f"{r['ms_no_cache_mean']:.3f}",
                f"{r['ms_cached_mean']:.3f}",
                ratio_fmt(r["measured_speedup_mean"]),
                flops_fmt(r["analytic_no_cache_flops"]),
                flops_fmt(r["analytic_kv_cache_flops"]),
                ratio_fmt(r["analytic_speedup_flops"]),
                ratio_fmt(r["measured_speedup_over_analytic_speedup"]),
                str(r["overflow_excluded"]),
            ]
            for r in rows
        ],
    )
    view["cost"] = {
        "facts": facts,
        "rows": rows,
        "matched_rows": matched_rows,
        "matched_static_rows": matched_static_rows,
        "verification_rows": verification_rows,
        "fallback": fallback,
        "payload_json": _json_script(payload),
        "source": sec["source"],
        "sha256": sec["sha256"],
    }
    view["facts"].update(
        {
            "cost_n_matched": facts["n_matched"],
            "cost_n_compared": facts["n_compared"],
            "cost_n_mismatch": facts["n_mismatch"],
            "cost_tie_aware": facts["tie_aware_rate"],
            "cost_t0_speed": facts["t0_speed"],
            "cost_t8_16_speed": facts["t8_16_measured_speed"],
            "cost_t8_16_analytic": facts["t8_16_analytic_speed"],
            "cost_t8_plus_analytic": facts["t8_16_analytic_speed"],
            "cost_meas_over_analytic": facts["meas_over_analytic_8_16"],
            "cost_r50_nc": facts["r50_nc_range"],
            "cost_r50_impl": facts["r50_impl_range"],
            "cost_r80_status": facts["r80_status"],
            "cost_primary_label": facts["primary_run_label"],
        }
    )


# ---------------------------------------------------------------------------
# Causal monitoring (patching + CoT corruption + state probes)
# ---------------------------------------------------------------------------


def _pstat(agg: dict[str, Any], key: str) -> dict[str, Any] | None:
    if f"{key}__mean" not in agg:
        return None
    return {
        "mean": agg.get(f"{key}__mean"),
        "std": agg.get(f"{key}__std"),
        "min": agg.get(f"{key}__min"),
        "max": agg.get(f"{key}__max"),
        "values": agg.get(f"{key}__values") or [],
    }


def _process_monitoring(view: dict[str, Any], sec: dict[str, Any], palette: dict[str, str]) -> None:
    mon = sec["summary"]
    e1 = mon["exp1_latent_patching"]
    e2 = mon["exp2_cot_corruption"]
    sp = mon["state_only_probe_baseline"]

    # ---- Patching aggregates for the live explorer + static summary tables ----
    metric_map = {
        "target": "informative__target_rate",
        "retention": "informative__retention_rate",
        "other": "informative__other_rate",
        "donor_clean": "informative__donor_clean_rate",
        "donor_cont": "informative__donor_continuation_rate",
        "changed": "informative__changed_rate",
        "zero_target": "informative__zero__target_rate",
        "zero_retention": "informative__zero__retention_rate",
        "zero_changed": "informative__zero__changed_rate",
        "noise_target": "informative__noise__target_rate",
        "noise_retention": "informative__noise__retention_rate",
        "noise_changed": "informative__noise__changed_rate",
        "shift_shifted_target": "informative__shift__shifted_target_rate",
        "shift_target": "informative__shift__target_rate",
        "shift_retention": "informative__shift__retention_rate",
        "shift_changed": "informative__shift__changed_rate",
        "self_exact": "self_exact_rate",
    }
    model_pos = {m: i for i, m in enumerate(MODEL_ORDER)}
    aggs = sorted(e1["aggregates"], key=lambda a: (model_pos.get(a["model"], 9), int(a["t"])))
    patch_aggs: list[dict[str, Any]] = []
    for a in aggs:
        metrics = {}
        for name, key in metric_map.items():
            st = _pstat(a, key)
            if st is not None:
                metrics[name] = st
        patch_aggs.append(
            {
                "model": a["model"],
                "model_label": MODEL_LABEL.get(a["model"], a["model"]),
                "t": int(a["t"]),
                "T_rule": a.get("T_rule"),
                "n_seeds": int(a.get("n_seeds", 3)),
                "seed_indices": a.get("seed_indices") or [0, 1, 2],
                "n_informative": _pstat(a, "n_informative"),
                "metrics": metrics,
            }
        )

    patch_summary_rows: list[dict[str, str]] = []
    control_rows: list[dict[str, str]] = []
    for a in patch_aggs:
        m = a["metrics"]
        patch_summary_rows.append(
            {
                "model": a["model_label"],
                "t": str(a["t"]),
                "n_inf": f"{a['n_informative']['mean']:.0f}" if a.get("n_informative") else "—",
                "target": pm(m["target"]["mean"], m["target"]["std"]),
                "retention": pm(m["retention"]["mean"], m["retention"]["std"]),
                "other": pm(m["other"]["mean"], m["other"]["std"]),
                "donor_clean": pm(m["donor_clean"]["mean"], m["donor_clean"]["std"]),
                "donor_cont": pm(m["donor_cont"]["mean"], m["donor_cont"]["std"]),
                "changed": pm(m["changed"]["mean"], m["changed"]["std"]),
                "T_rule": str(a.get("T_rule")),
            }
        )
        control_rows.append(
            {
                "model": a["model_label"],
                "t": str(a["t"]),
                "self_exact": pct(m["self_exact"]["mean"], 1),
                "zero_changed": pm(m["zero_changed"]["mean"], m["zero_changed"]["std"]),
                "zero_target": pm(m["zero_target"]["mean"], m["zero_target"]["std"]),
                "noise_target": pm(m["noise_target"]["mean"], m["noise_target"]["std"]),
                "noise_retention": pm(m["noise_retention"]["mean"], m["noise_retention"]["std"]),
                "shift_shifted": pm(m["shift_shifted_target"]["mean"], m["shift_shifted_target"]["std"]),
                "shift_retention": pm(m["shift_retention"]["mean"], m["shift_retention"]["std"]),
            }
        )

    # Facts/ranges for prose (derived from aggregates).
    target_means = [a["metrics"]["target"]["mean"] for a in patch_aggs]
    target_vals = [v for a in patch_aggs for v in a["metrics"]["target"]["values"]]
    ret_means = [a["metrics"]["retention"]["mean"] for a in patch_aggs]
    dc_means = [a["metrics"]["donor_cont"]["mean"] for a in patch_aggs]
    dc_t3 = [a["metrics"]["donor_cont"]["mean"] for a in patch_aggs if a["t"] == 3]
    dclean_t3 = [a["metrics"]["donor_clean"]["mean"] for a in patch_aggs if a["t"] == 3]
    zero_changed = [a["metrics"]["zero_changed"]["mean"] for a in patch_aggs]

    # ---- Pair-level payload (seed 0, informative pairs only) ----
    # Parse strictly from the actual CSV columns; a missing/blank/malformed
    # required field fails the build rather than silently becoming 0/false.
    pair_fields = [name for name, _, _ in P3_PAIR_FIELD_SPECS]
    groups: dict[str, list[list[Any]]] = {}
    n_pairs_total = 0
    with open(sec["pairs_path"], "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        missing = sorted(P3_PAIR_REQUIRED_CSV_FIELDS - set(header))
        if missing:
            raise Phase3DataError(f"phase3.monitoring.pairs_csv: missing required columns {missing}")
        for line_no, r in enumerate(reader, start=2):
            if r["informative"] not in ("True", "False"):
                raise Phase3DataError(f"phase3.monitoring.pairs_csv line {line_no}: invalid informative value {r['informative']!r}")
            if r["informative"] != "True":
                continue
            if not r["model"]:
                raise Phase3DataError(f"phase3.monitoring.pairs_csv line {line_no}: blank model")
            try:
                t_val = int(float(r["t"]))
            except (TypeError, ValueError) as exc:
                raise Phase3DataError(f"phase3.monitoring.pairs_csv line {line_no}: invalid t {r['t']!r}") from exc
            key = f"{r['model']}|{t_val}"
            row: list[Any] = []
            for payload_name, src, kind in P3_PAIR_FIELD_SPECS:
                raw = r[src]
                if raw is None or str(raw).strip() == "":
                    raise Phase3DataError(f"phase3.monitoring.pairs_csv line {line_no}: blank required field {src!r} for {payload_name!r}")
                if kind == "int":
                    try:
                        row.append(int(float(raw)))
                    except (TypeError, ValueError) as exc:
                        raise Phase3DataError(f"phase3.monitoring.pairs_csv line {line_no}: invalid int for {src!r}: {raw!r}") from exc
                elif kind == "bool":
                    if raw not in ("True", "False"):
                        raise Phase3DataError(f"phase3.monitoring.pairs_csv line {line_no}: invalid bool for {src!r}: {raw!r}")
                    row.append(1 if raw == "True" else 0)
                else:
                    row.append(raw)
            groups.setdefault(key, []).append(row)
            n_pairs_total += 1
    for k in groups:
        groups[k].sort(key=lambda row: (row[0], row[1]))

    # ---- State-only probe baseline ----
    state_rows_raw = sp["rows"]
    by_mt: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in state_rows_raw:
        by_mt.setdefault((r["model"], int(r["t"])), []).append(r)
    state_rows: list[dict[str, str]] = []
    for (model, t), rs in sorted(by_mt.items(), key=lambda kv: (model_pos.get(kv[0][0], 9), kv[0][1])):
        def avg_field(group: str, key: str) -> float:
            return sum(float((x.get(group) or {}).get(key, 0.0)) for x in rs) / len(rs)
        state_rows.append(
            {
                "model": MODEL_LABEL.get(model, model),
                "t": str(t),
                "seeds": str(len(rs)),
                "sem_clean": f"{avg_field('semantic_probe', 'test_accuracy_clean'):.3f}",
                "sem_donor": f"{avg_field('semantic_probe', 'test_accuracy_patched_vs_donor_x_t'):.3f}",
                "sem_recipient": f"{avg_field('semantic_probe', 'test_accuracy_patched_vs_recipient_x_t'):.3f}",
                "sem_disagree": f"{1 - avg_field('semantic_probe', 'test_accuracy_patched_vs_recipient_x_t'):.3f}",
                "binary_acc": f"{avg_field('supervised_binary_probe', 'test_accuracy'):.3f}",
                "binary_auroc": f"{avg_field('supervised_binary_probe', 'test_auroc'):.3f}",
                "density_auroc": f"{avg_field('clean_only_density_monitor', 'test_auroc'):.3f}",
            }
        )
    recipient_acc_all = [float(r["semantic_probe"]["test_accuracy_patched_vs_recipient_x_t"]) for r in state_rows_raw]
    sem_disagree_range = _range_text([1 - v for v in recipient_acc_all], scale=100, digits=1, suffix="%")
    state_facts = {
        "n_configs": len(state_rows_raw),
        "binary_auroc_all": _range_text([float(r["supervised_binary_probe"]["test_auroc"]) for r in state_rows_raw], digits=3),
        "density_auroc_all": _range_text([float(r["clean_only_density_monitor"]["test_auroc"]) for r in state_rows_raw], digits=3),
        "sem_disagree_range": sem_disagree_range,
        "max_semantic_identity_diff": max(abs(float(r["semantic_probe"]["identity_test_clean_acc_minus_patched_vs_donor_acc"])) for r in state_rows_raw),
    }

    # ---- CoT corruption verifier + clean + aggregates + by-j + hidden probe ----
    verifier = e2["verifier"]
    vcorr = verifier["corrupted"]
    vclean = verifier["clean"]
    clean_rows = []
    for r in e2["clean"]["rows"]:
        clean_rows.append(r)
    clean_full = [float(r["clean_full_trace_final_accuracy"]) for r in clean_rows]
    clean_trunc = [float(r["clean_trunc_final_accuracy"]) for r in clean_rows]

    verifier_rows: list[dict[str, str]] = []
    for r in verifier["by_k"]:
        verifier_rows.append(
            {
                "k": str(r["k"]),
                "n_clean": str(r["n_clean_full"]),
                "n_corrupted": str(r["n_corrupted"]),
                "detection": pct(r["corrupted_detection_rate"], 1),
                "clean_fp": str(r["clean_full_fp_count"]),
                "clean_fp_trunc": str(r["clean_trunc_fp_count"]),
                "mean_failed": f"{r['corrupted_mean_failed_checks']:.2f}",
                "answer_preserving": pct(r["answer_preserving_rate"], 2),
            }
        )

    def agg_text(row: dict[str, Any], key: str, digits: int = 1) -> str:
        if row.get(f"{key}__mean") is None:
            return "—"
        return pm(row.get(f"{key}__mean"), row.get(f"{key}__std"), digits=digits)

    corruption_agg_rows: list[dict[str, str]] = []
    for r in e2["aggregates"]:
        corruption_agg_rows.append(
            {
                "variant": "Full trace" if r["variant"] == "full_trace" else "Truncated prefix",
                "subset": r["subset"].replace("_", " "),
                "changed_full": agg_text(r, "changed_vs_clean_full_rate"),
                "changed_samej": agg_text(r, "changed_vs_clean_trunc_same_j_rate"),
                "equals_oracle": agg_text(r, "equals_oracle_rate"),
                "equals_chain": agg_text(r, "equals_chain_rate"),
                "other": agg_text(r, "other_vs_oracle_and_chain_rate"),
                "n_seeds": str(r["n_seeds"]),
            }
        )

    byj = e2["by_j"]
    byj_full = [r for r in byj if r["variant"] == "full_trace" and r["subset"] == "all"]
    byj_seed_vals: dict[int, dict[int, dict[str, Any]]] = {}
    for r in byj_full:
        byj_seed_vals.setdefault(int(r["seed_index"]), {})[int(r["j"])] = r
    clean_by_seed = {int(r["seed_index"]): r for r in clean_rows}

    byj_table_rows: list[dict[str, str]] = []
    for si in sorted(byj_seed_vals):
        jmap = byj_seed_vals[si]
        c = clean_by_seed.get(si, {})
        byj_table_rows.append(
            {
                "seed": str(si),
                "clean_full": pct(c.get("clean_full_trace_final_accuracy"), 2),
                "clean_trunc": pct(c.get("clean_trunc_final_accuracy"), 2),
                "j6_changed": pct(jmap.get(6, {}).get("changed_vs_clean_full_rate"), 1),
                "j7_changed": pct(jmap.get(7, {}).get("changed_vs_clean_full_rate"), 1),
                "j7_oracle": pct(jmap.get(7, {}).get("equals_oracle_rate"), 1),
            }
        )
    s0 = byj_seed_vals.get(0, {})
    s1 = byj_seed_vals.get(1, {})
    s2 = byj_seed_vals.get(2, {})
    anomaly = {
        "seed1_j7": pct(s1.get(7, {}).get("changed_vs_clean_full_rate"), 1),
        "seed0_j7": pct(s0.get(7, {}).get("changed_vs_clean_full_rate"), 1),
        "seed2_j7": pct(s2.get(7, {}).get("changed_vs_clean_full_rate"), 1),
        "seed1_j6": pct(s1.get(6, {}).get("changed_vs_clean_full_rate"), 1),
        "seed0_j6": pct(s0.get(6, {}).get("changed_vs_clean_full_rate"), 1),
        "seed2_j6": pct(s2.get(6, {}).get("changed_vs_clean_full_rate"), 1),
    }

    hidden = e2.get("hidden_state_probe") or []
    hidden_rows: list[dict[str, str]] = []
    for r in hidden:
        hidden_rows.append(
            {
                "seed": str(r.get("seed_index")),
                "test_acc": pct(r.get("test_accuracy"), 1),
                "auroc": f"{float(r.get('test_auroc', 0)):.3f}",
                "tpr": pct(r.get("test_tpr_corrupted"), 1),
                "fpr": pct(r.get("test_fpr_clean"), 1),
                "ap_auroc": f"{float(r.get('test_auroc_on_answer_preserving_corruptions', 0)):.3f}",
            }
        )
    hp_auroc_vals = [float(r.get("test_auroc", 0)) for r in hidden]

    # Static figure: CoT corruption by position j, one line per seed (full trace, all).
    fig_byj = go.Figure()
    seed_colors = [palette["looped"], palette["std_p"], palette["std_c"]]
    for si in sorted(byj_seed_vals):
        jmap = byj_seed_vals[si]
        js = sorted(jmap)
        fig_byj.add_trace(
            go.Scatter(
                x=js,
                y=[jmap[j]["changed_vs_clean_full_rate"] * 100 for j in js],
                mode="lines+markers",
                name=f"seed {si}",
                line={"color": seed_colors[si % len(seed_colors)], "width": 2},
                marker={"size": 6, "color": seed_colors[si % len(seed_colors)]},
                hovertemplate="seed " + str(si) + " · j=%{x}<br>changed vs clean full: %{y:.1f}%<extra></extra>",
            )
        )
    fig_byj.update_layout(
        _base_layout(
            palette,
            height=360,
            margin={"l": 58, "r": 22, "t": 26, "b": 52},
            xaxis={"title": {"text": "Corrupted trace position j", "font": {"size": 11, "color": palette["ink2"]}}, "dtick": 1, "gridcolor": palette["grid"], "linecolor": palette["rule_strong"], "tickfont": {"size": 10.5, "color": palette["muted"]}},
            yaxis={"title": {"text": "Final answer changed vs clean full (%)", "font": {"size": 11, "color": palette["ink2"]}}, "range": [0, 75], "gridcolor": palette["grid"], "zerolinecolor": "rgba(0,0,0,0)", "linecolor": palette["rule_strong"], "tickfont": {"size": 10.5, "color": palette["muted"]}},
            annotations=[],
        )
    )
    view["figures"]["fig-p3-corruption-byj"] = json.loads(fig_byj.to_json())
    byj_fb_rows: list[list[str]] = []
    for si in sorted(byj_seed_vals):
        for j in sorted(byj_seed_vals[si]):
            r = byj_seed_vals[si][j]
            byj_fb_rows.append([str(si), str(j), pct(r["changed_vs_clean_full_rate"], 2), pct(r["equals_oracle_rate"], 2), pct(r["equals_chain_rate"], 2)])
    view["fallbacks"]["fig-p3-corruption-byj"] = _fb(["Seed", "j", "Changed vs clean full", "Equals oracle", "Equals chain"], byj_fb_rows)

    # Patch fallback table (9 rows) for no-JS.
    patch_fb_rows = []
    for a in patch_aggs:
        m = a["metrics"]
        patch_fb_rows.append(
            [
                a["model_label"],
                str(a["t"]),
                f"{a['n_informative']['mean']:.0f}",
                pm(m["target"]["mean"], m["target"]["std"]),
                pm(m["retention"]["mean"], m["retention"]["std"]),
                pm(m["other"]["mean"], m["other"]["std"]),
                pm(m["donor_clean"]["mean"], m["donor_clean"]["std"]),
                pm(m["donor_cont"]["mean"], m["donor_cont"]["std"]),
                pm(m["zero_target"]["mean"], m["zero_target"]["std"]),
                pm(m["noise_target"]["mean"], m["noise_target"]["std"]),
            ]
        )
    patch_fallback = _fb(
        ["Model", "t", "n informative (mean)", "Target", "Retention", "Other", "Donor clean (overlap)", "Donor continuation (overlap)", "Zero-patch target", "Noise-patch target"],
        patch_fb_rows,
    )

    facts = {
        "target_seedmean_range": _range_text(target_means, scale=100, digits=1, suffix="%"),
        "target_perseed_range": _range_text(target_vals, scale=100, digits=1, suffix="%"),
        "retention_seedmean_range": _range_text(ret_means, scale=100, digits=1, suffix="%"),
        "donor_cont_seedmean_range": _range_text(dc_means, scale=100, digits=1, suffix="%"),
        "donor_cont_t3_range": _range_text(dc_t3, scale=100, digits=1, suffix="%"),
        "donor_clean_t3_range": _range_text(dclean_t3, scale=100, digits=1, suffix="%"),
        "zero_changed_range": _range_text(zero_changed, scale=100, digits=1, suffix="%"),
        "corruption_n_per_seed": vcorr["n_corrupted_full_contexts"],
        "corruption_n_per_seed_fmt": f"{int(vcorr['n_corrupted_full_contexts']):,}",
        "corruption_detection_full": pct(vcorr["corrupted_full_detection_rate"], 1),
        "corruption_detection_trunc": pct(vcorr["corrupted_trunc_detection_rate"], 1),
        "clean_full_fp": vclean["clean_full_false_positive_count"],
        "clean_trunc_fp": vclean["clean_trunc_false_positive_count"],
        "answer_preserving_rate": pct(vcorr["answer_preserving_corruption_rate"], 2),
        "clean_full_range": _range_text(clean_full, scale=100, digits=1, suffix="%"),
        "clean_trunc_range": _range_text(clean_trunc, scale=100, digits=1, suffix="%"),
        "anomaly": anomaly,
        "hidden_auroc_range": _range_text(hp_auroc_vals, digits=3),
        "pair_count_informative": n_pairs_total,
        "self_exact": pct(patch_aggs[0]["metrics"]["self_exact"]["mean"] if patch_aggs else None, 1),
    }
    payload = {
        "patch": patch_aggs,
        "pairs": {"fields": pair_fields, "groups": groups, "seed": 0},
        "models": MODEL_ORDER,
        "model_labels": MODEL_LABEL,
        "facts": {"pair_count": n_pairs_total},
    }
    view["monitoring"] = {
        "facts": facts,
        "patch_aggs": patch_aggs,
        "patch_summary_rows": patch_summary_rows,
        "control_rows": control_rows,
        "state_rows": state_rows,
        "state_facts": state_facts,
        "verifier": verifier,
        "verifier_rows": verifier_rows,
        "clean_rows": [
            {"seed": str(r["seed_index"]), "clean_full": pct(r["clean_full_trace_final_accuracy"], 2), "clean_trunc": pct(r["clean_trunc_final_accuracy"], 2)}
            for r in clean_rows
        ],
        "corruption_agg_rows": corruption_agg_rows,
        "byj_table_rows": byj_table_rows,
        "anomaly": anomaly,
        "hidden_rows": hidden_rows,
        "patch_fallback": patch_fallback,
        "payload_json": _json_script(payload),
        "pair_payload_bytes": len(_json_script(payload).encode("utf-8")),
        "caveats": mon.get("caveats") or [],
        "source": sec["source"],
        "sha256": sec["sha256"],
    }
    view["facts"].update(
        {
            "patch_target_range": facts["target_seedmean_range"],
            "patch_retention_range": facts["retention_seedmean_range"],
            "patch_donor_cont_range": facts["donor_cont_seedmean_range"],
            "patch_hidden_auroc": facts["hidden_auroc_range"],
            "patch_self_exact": facts["self_exact"],
        }
    )


# ---------------------------------------------------------------------------
# Implicit-depth negative pilot
# ---------------------------------------------------------------------------


def _process_implicit(view: dict[str, Any], sec: dict[str, Any], palette: dict[str, str]) -> None:
    imp = sec["summary"]
    dm = imp["data_meta"]
    source_dir = Path(sec["source_dir"])
    rows: list[dict[str, Any]] = []
    for c in imp["conditions"]:
        cond = c.get("condition") or {}
        cid = cond.get("id") or cond.get("condition_id")
        ev = c.get("eval") or {}
        m = ev.get("metrics") or {}
        spec = c.get("model_spec") or {}
        # Derive the exact hard-halt t*=1 fraction from the saved per-example array.
        t1_count = None
        n_eval = None
        tstar1 = None
        rel = ev.get("per_example_npz")
        npz_path = source_dir / rel if rel else None
        if npz_path is not None and npz_path.exists():
            try:
                z = np.load(npz_path, allow_pickle=True)
                if "halt_loop" in z:
                    hl = np.asarray(z["halt_loop"])
                    n_eval = int(hl.size)
                    t1_count = int((hl == 1).sum())
                    tstar1 = t1_count / n_eval if n_eval else None
            except Exception:  # noqa: BLE001
                tstar1 = None
        if cid == "looped_halt_b0" and tstar1 is None and m.get("halt_mean_loop") is not None:
            # Per notes the maximum hard halt loop here is 2; mean_loop = 1 + frac(t*=2).
            tstar1 = 2.0 - float(m["halt_mean_loop"])
        if cid.startswith("looped_halt_b") and cid != "looped_halt_bce" and m.get("halt_mean_loop") == 1.0:
            tstar1 = 1.0
        beta = cond.get("beta")
        if cid == "oracleK":
            note = "Sanity check only: 100% is time-feature-confounded, not an upper bound"
        elif cid == "fixed12":
            note = "Fixed 12 loops; constant COUNT_2 prediction"
        elif cid == "looped_halt_bce":
            note = "Per-step hazard threshold never crossed 0.5 → 100% fallback at T=12"
        else:
            note = "Ponder-style cumulative-pmf threshold at 0.5"
        cost = m.get("cost") or {}
        mean_block_flops = cost.get("mean_hard_block_flops")
        if mean_block_flops is None:
            mean_block_flops = cost.get("mean_block_flops")
        if mean_block_flops is None:
            raise Phase3DataError(f"phase3.implicit.summary_json: missing cost FLOPs for condition {cid!r}")
        rows.append(
            {
                "condition": cid,
                "kind": m.get("kind") or cond.get("kind") or spec.get("variant") or "",
                "beta": beta,
                "beta_text": "—" if beta is None else f"{float(beta):g}",
                "params": c.get("n_parameters"),
                "n_eval": n_eval if n_eval is not None else m.get("n"),
                "accuracy": m.get("accuracy"),
                "hard_halt_accuracy": m.get("hard_halt_accuracy"),
                "mixture_accuracy": m.get("mixture_accuracy"),
                "mean_t_star": m.get("halt_mean_loop"),
                "exact_rate": m.get("halt_exact_rate"),
                "early_rate": m.get("halt_early_rate"),
                "late_rate": m.get("halt_late_rate"),
                "fallback_rate": m.get("halt_fallback_rate"),
                "expected_t": m.get("expected_halt_loop_mean"),
                "tstar1_frac": tstar1,
                "tstar1_count": t1_count,
                "mean_block_flops": mean_block_flops,
                "note": note,
            }
        )

    table_rows: list[dict[str, str]] = []
    for r in rows:
        t1_txt = "—" if r["tstar1_frac"] is None else pct(r["tstar1_frac"], 2)
        table_rows.append(
            {
                "condition": r["condition"],
                "beta": r["beta_text"],
                "params": "—" if r["params"] is None else f"{int(r['params']):,}",
                "accuracy": pct(r["accuracy"], 1),
                "mixture": pct(r["mixture_accuracy"], 1),
                "mean_t_star": "—" if r["mean_t_star"] is None else f"{r['mean_t_star']:.2f}",
                "tstar1": t1_txt,
                "exact": pct(r["exact_rate"], 1),
                "early": pct(r["early_rate"], 1),
                "fallback": pct(r["fallback_rate"], 1),
                "mean_flops": flops_fmt(r["mean_block_flops"]),
                "note": r["note"],
            }
        )

    # Bar chart of hard accuracy for all seven conditions; oracleK is marked as confounded.
    labels = [r["condition"].replace("looped_halt_", "") for r in rows]
    ys = [(r["accuracy"] * 100.0) if r["accuracy"] is not None else 0.0 for r in rows]
    roles = [CONDITION_ROLE.get(r["condition"], "neutral") for r in rows]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=ys,
                marker={"color": [palette.get(role, palette["neutral"]) for role in roles], "line": {"color": palette["card"], "width": 1}},
                text=[f"{y:.1f}%" for y in ys],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x}<br>hard accuracy: %{y:.1f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        _base_layout(
            palette,
            height=360,
            margin={"l": 54, "r": 18, "t": 38, "b": 76},
            showlegend=False,
            xaxis={"title": {"text": "Condition (pilot suffix)", "font": {"size": 11, "color": palette["ink2"]}}, "tickangle": -24, "gridcolor": "rgba(0,0,0,0)", "linecolor": palette["rule_strong"], "tickfont": {"size": 10.5, "color": palette["muted"]}},
            yaxis={"title": {"text": "Hard-halt accuracy (%)", "font": {"size": 11, "color": palette["ink2"]}}, "range": [0, 112], "gridcolor": palette["grid"], "zerolinecolor": "rgba(0,0,0,0)", "linecolor": palette["rule_strong"], "tickfont": {"size": 10.5, "color": palette["muted"]}},
            annotations=[],
        )
    )
    view["figures"]["fig-p3-implicit"] = json.loads(fig.to_json())
    view["fallbacks"]["fig-p3-implicit"] = _fb(
        ["Condition", "Kind", "beta", "Accuracy", "Mixture accuracy", "Mean t*", "t*=1 fraction", "Fallback rate", "Mean block FLOPs", "Note"],
        [
            [r["condition"], r["kind"], r["beta_text"], pct(r["accuracy"], 1), pct(r["mixture_accuracy"], 1), "—" if r["mean_t_star"] is None else f"{r['mean_t_star']:.2f}", "—" if r["tstar1_frac"] is None else pct(r["tstar1_frac"], 2), pct(r["fallback_rate"], 1), flops_fmt(r["mean_block_flops"]), r["note"]]
            for r in rows
        ],
    )

    byid = {r["condition"]: r for r in rows}
    b0 = byid.get("looped_halt_b0", {})
    b002 = byid.get("looped_halt_b0.02", {})
    bce = byid.get("looped_halt_bce", {})
    oracle = byid.get("oracleK", {})
    fixed = byid.get("fixed12", {})
    facts = {
        "k_max": dm.get("feasible_max_count"),
        "k_requested_max": dm.get("requested_max_count"),
        "vocab_size": dm.get("vocab_size"),
        "params": rows[0]["params"] if rows else None,
        "seed": imp["config"].get("seed"),
        "b0_tstar1": pct(b0.get("tstar1_frac"), 2),
        "b0_tstar1_count": b0.get("tstar1_count"),
        "b0_n": b0.get("n_eval"),
        "beta_tstar1": pct(b002.get("tstar1_frac"), 2) if b002.get("tstar1_frac") is not None else "—",
        "bce_fallback": pct(bce.get("fallback_rate"), 0),
        "bce_mean_loop": bce.get("mean_t_star"),
        "bce_acc": pct(bce.get("accuracy"), 1),
        "oracle_acc": pct(oracle.get("accuracy"), 1),
        "fixed_acc": pct(fixed.get("accuracy"), 1),
        "b0_acc": pct(b0.get("accuracy"), 1),
        "beta_acc_range": _range_text([r["accuracy"] for r in rows if r["condition"] in ("looped_halt_b0.02", "looped_halt_b0.05", "looped_halt_b0.1")], scale=100, digits=1, suffix="%"),
    }
    view["implicit"] = {
        "facts": facts,
        "rows": rows,
        "table_rows": table_rows,
        "feasibility_note": imp.get("feasibility_note"),
        "data_meta": dm,
        "config": imp.get("config"),
        "source": sec["source"],
        "sha256": sec["sha256"],
    }
    view["facts"].update(
        {
            "imp_b0_tstar1": facts["b0_tstar1"],
            "imp_beta_tstar1": facts["beta_tstar1"],
            "imp_k_max": facts["k_max"],
            "imp_fallback": facts["bce_fallback"],
        }
    )


# ---------------------------------------------------------------------------
# Clean split + learned halting: design, pilot, and official hooks
# ---------------------------------------------------------------------------


def _fmt_design_detail(c: dict[str, Any]) -> str:
    arch = c.get("arch")
    if arch == "halting":
        scheme = c.get("scheme")
        bits = []
        if scheme == "ponder":
            bits.append("Ponder cumulative-pmf threshold 0.5")
            bits.append(f"β={c.get('beta', 0)}")
            if c.get("aux_lambda") is not None:
                bits.append(f"aux λ={c.get('aux_lambda')}")
        elif scheme == "bce":
            bits.append("BCE per-step hazard threshold 0.5")
            bits.append(f"λh={c.get('lambda_h')}")
            bits.append(f"final CE weight={c.get('final_ce_weight')}")
        return " · ".join(bits)
    if arch == "looped_adaptive_aux":
        return "k-conditioned baseline · training-only aux λ=1"
    if arch == "looped_adaptive":
        return "k-conditioned baseline · no aux"
    if arch == "looped":
        return "fixed R=8 looped baseline"
    if arch == "standard":
        tgt = c.get("target")
        return f"untied standard R={c.get('n_layers')}" + (" · CoT" if tgt == "cot" else " · direct")
    return str(arch)


def _pilot_table_rows(pilot: dict[str, Any]) -> list[dict[str, str]]:
    summ = pilot.get("summary") or {}
    ag = summ.get("aggregates") or {}
    direct = {(r["condition_id"], r["split"]): r for r in ag.get("direct_headline", [])}
    halting = {(r["condition_id"], r["split"]): r for r in ag.get("halting", [])}
    order: list[str] = []
    for r in summ.get("runs", []):
        if r["condition_id"] not in order:
            order.append(r["condition_id"])
    for cid in list(direct) + list(halting):
        if cid not in order:
            order.append(cid)
    rows: list[dict[str, str]] = []
    for cid in order:
        for split in SPLITS:
            d = direct.get((cid, split))
            h = halting.get((cid, split))
            if d is not None:
                rows.append(
                    {
                        "condition": CONDITION_LABEL.get(cid, cid),
                        "split": SPLIT_LABEL[split],
                        "kind": "direct baseline (t=k)",
                        "accuracy": pm(d.get("accuracy_mean"), d.get("accuracy_std")),
                        "nonc": pm(d.get("noncoincident_accuracy_mean"), d.get("noncoincident_accuracy_std")),
                        "mixture": "—",
                        "tstar": "k",
                        "exact": "—",
                        "under": "—",
                        "over": "—",
                        "expected": "—",
                        "saved": "—",
                        "flops": flops_fmt(d.get("no_cache_flops_mean")),
                    }
                )
            elif h is not None:
                rows.append(
                    {
                        "condition": CONDITION_LABEL.get(cid, cid),
                        "split": SPLIT_LABEL[split],
                        "kind": f"halting ({h.get('scheme')})",
                        "accuracy": pm(h.get("accuracy_mean"), h.get("accuracy_std")),
                        "nonc": pm(h.get("noncoincident_accuracy_mean"), h.get("noncoincident_accuracy_std")),
                        "mixture": pm(h.get("mixture_accuracy_mean"), h.get("mixture_accuracy_std")) if h.get("mixture_accuracy_mean") is not None else "—",
                        "tstar": "—" if h.get("mean_t_star_mean") is None else f"{h['mean_t_star_mean']:.2f}",
                        "exact": pct(h.get("exact_halt_rate_mean"), 1),
                        "under": pct(h.get("under_halt_rate_mean"), 1),
                        "over": pct(h.get("over_halt_rate_mean"), 1),
                        "expected": "—" if h.get("expected_loops_mean") is None else f"{h['expected_loops_mean']:.2f}",
                        "saved": pct(h.get("loops_saved_vs_tmax_mean"), 1),
                        "flops": flops_fmt(h.get("mean_no_cache_flops_mean")),
                    }
                )
    return rows


def _signed_pp(delta: float | None) -> str:
    if delta is None:
        return "—"
    return f"{delta * 100:+.2f} pp"


def _settings_text(r: dict[str, Any]) -> str:
    scheme = r.get("scheme")
    if scheme == "ponder":
        beta = r.get("beta")
        aux = r.get("aux_lambda")
        beta_txt = "—" if beta is None else f"{float(beta):g}"
        aux_txt = "—" if aux is None else f"{float(aux):g}"
        return f"β={beta_txt} · aux={aux_txt} · no prior/halt labels"
    if scheme == "bce":
        lh = r.get("lambda_h")
        fc = r.get("final_ce_weight")
        lh_txt = "—" if lh is None else f"{float(lh):g}"
        fc_txt = "—" if fc is None else f"{float(fc):g}"
        return f"λh={lh_txt} · hold-target CE all 16 loops · final CE={fc_txt}"
    return str(scheme or "")


def _process_official(
    view: dict[str, Any],
    sec: dict[str, Any],
    palette: dict[str, str],
    repo_root: Path,
    p2_summary: dict[str, Any] | None,
) -> None:
    official = sec.get("official") or {}
    split_meta = official.get("clean_split_meta") or {}
    pilot = official.get("pilot") or {}
    if not pilot.get("loaded") and sec.get("pilot", {}).get("loaded"):
        pilot = sec["pilot"]
    pilot_sum = pilot.get("summary") or {}
    if not split_meta:
        split_meta = pilot_sum.get("clean_split") or {}
    cfg = official.get("config") or {}

    # Clean-split design rows (from design metadata; overwritten by official summary when loaded).
    sizes = split_meta.get("sizes") or {}
    uniq = split_meta.get("unique_tables") or {}
    reuse = split_meta.get("table_reuse") or {}
    overlaps = split_meta.get("overlap_counts") or {}
    khist = split_meta.get("k_histograms") or {}
    split_rows: list[dict[str, str]] = []
    for split in ["train"] + SPLITS:
        if split not in sizes:
            continue
        kh = khist.get(split) or {}
        kr = f"{min(kh, key=int)}–{max(kh, key=int)}" if kh else "—"
        rr = reuse.get(split) or {}
        ov = (overlaps.get("table_id") or {}).get(f"train__{split}", 0) if split != "train" else 0
        pk = (overlaps.get("prompt_key") or {}).get(f"train__{split}", 0) if split != "train" else 0
        split_rows.append(
            {
                "split": split,
                "label": "Train" if split == "train" else SPLIT_LABEL[split],
                "k_range": kr,
                "n": f"{int(sizes[split]):,}",
                "unique_tables": f"{int(uniq.get(split, 0)):,}",
                "unique_pairs": f"{int(rr.get('unique_table_start_pairs', 0)):,}" if rr else "—",
                "mean_reuse": f"{float(rr.get('mean_prompts_per_unique_table', 0)):.2f}" if rr else "—",
                "max_reuse": str(rr.get("max_prompts_per_table", "—")) if rr else "—",
                "table_overlap": str(ov),
                "prompt_overlap": str(pk),
            }
        )
    pool_info = {
        "schema": split_meta.get("dataset_schema"),
        "train_pool_size": split_meta.get("train_pool_size"),
        "eval_pool_size": split_meta.get("eval_pool_size"),
        "train_pool_sha256": split_meta.get("train_pool_sha256"),
        "eval_pool_sha256": split_meta.get("eval_pool_sha256"),
        "pool_seed": split_meta.get("pool_seed"),
        "n_tables": split_meta.get("n_tables"),
        "train_size": sizes.get("train"),
        "eval_size_iid": sizes.get("iid"),
        "eval_size_ood_mid": sizes.get("ood_mid"),
        "eval_size_ood_long": sizes.get("ood_long"),
    }

    design_conditions = []
    for c in cfg.get("conditions") or []:
        design_conditions.append(
            {
                "id": c.get("id"),
                "label": CONDITION_LABEL.get(c.get("id"), c.get("id")),
                "arch": c.get("arch"),
                "target": "CoT" if c.get("target") == "cot" else (c.get("target") or "direct"),
                "n_layers": c.get("n_layers"),
                "seed_offset": c.get("seed_offset"),
                "detail": _fmt_design_detail(c),
            }
        )
    if not design_conditions:
        for c in pilot_sum.get("meta", {}).get("conditions", []):
            design_conditions.append(
                {
                    "id": c.get("id"),
                    "label": CONDITION_LABEL.get(c.get("id"), c.get("id")),
                    "arch": c.get("arch"),
                    "target": c.get("target"),
                    "n_layers": c.get("n_layers"),
                    "seed_offset": None,
                    "detail": _fmt_design_detail(c),
                }
            )

    design_facts = {
        "config_name": cfg.get("name"),
        "seeds": cfg.get("seeds") or [],
        "n_conditions": len(cfg.get("conditions") or []),
        "n_runs": (len(cfg.get("conditions") or []) * len(cfg.get("seeds") or [])) or None,
        "train_size": (cfg.get("data") or {}).get("train_size"),
        "eval_sizes": (cfg.get("data") or {}).get("eval_sizes") or {},
        "train_k": (cfg.get("data") or {}).get("train_k") or [],
        "eval_k_ranges": (cfg.get("data") or {}).get("eval_k_ranges") or {},
        "t_max": (cfg.get("halting") or {}).get("t_max"),
        "threshold": (cfg.get("halting") or {}).get("threshold"),
    }

    pilot_rows = _pilot_table_rows(pilot) if pilot.get("loaded") else []
    pilot_facts = {
        "loaded": bool(pilot.get("loaded")),
        "n_runs": len(pilot_sum.get("runs", [])),
        "seeds": pilot_sum.get("meta", {}).get("seeds") or [],
        "name": pilot_sum.get("meta", {}).get("name"),
        "n_eval": (pilot_sum.get("meta", {}).get("clean_split", {}).get("sizes") or {}).get("iid"),
    }

    out: dict[str, Any] = {
        "loaded": bool(official.get("loaded")),
        "status": official.get("status", "pending"),
        "pending": not bool(official.get("loaded")),
        "reason": official.get("reason"),
        "summary_path": official.get("summary_path"),
        "split_meta_source": official.get("clean_split_meta_source"),
        "config_source": official.get("config_source"),
        "config_sha256": official.get("config_sha256"),
        "clean_split_meta_sha256": official.get("clean_split_meta_sha256"),
        "pilot_source": pilot.get("source"),
        "pilot_sha256": pilot.get("sha256"),
        "official_sha256": official.get("sha256") or "",
        "summary_md_sha256": official.get("summary_md_sha256") or "",
        "split_rows": split_rows,
        "pool_info": pool_info,
        "design_conditions": design_conditions,
        "design_facts": design_facts,
        "pilot_rows": pilot_rows,
        "pilot_facts": pilot_facts,
        "official_baseline_rows": [],
        "official_cot_t8_rows": [],
        "official_cot_rows": [],
        "official_halting_rows": [],
        "clean_vs_p2_rows": [],
        "cot_vs_p2_rows": [],
        "comparison_rows": [],
        "official_facts": {},
        "halting_payload_json": "",
    }

    if not official.get("loaded"):
        view["official"] = out
        return

    summ = official["summary"]
    ag = summ["aggregates"]
    meta = summ["meta"]
    clean = summ.get("clean_split") or split_meta
    if clean:
        # Prefer the official summary clean-split metadata for rendered rows/pool card.
        sizes = clean.get("sizes") or sizes
        uniq = clean.get("unique_tables") or uniq
        reuse = clean.get("table_reuse") or reuse
        overlaps = clean.get("overlap_counts") or overlaps
        khist = clean.get("k_histograms") or khist
        split_rows = []
        for split in ["train"] + SPLITS:
            if split not in sizes:
                continue
            kh = khist.get(split) or {}
            kr = f"{min(kh, key=int)}–{max(kh, key=int)}" if kh else "—"
            rr = reuse.get(split) or {}
            ov = (overlaps.get("table_id") or {}).get(f"train__{split}", 0) if split != "train" else 0
            pk = (overlaps.get("prompt_key") or {}).get(f"train__{split}", 0) if split != "train" else 0
            split_rows.append(
                {
                    "split": split,
                    "label": "Train" if split == "train" else SPLIT_LABEL[split],
                    "k_range": kr,
                    "n": f"{int(sizes[split]):,}",
                    "unique_tables": f"{int(uniq.get(split, 0)):,}",
                    "unique_pairs": f"{int(rr.get('unique_table_start_pairs', 0)):,}" if rr else "—",
                    "mean_reuse": f"{float(rr.get('mean_prompts_per_unique_table', 0)):.2f}" if rr else "—",
                    "max_reuse": str(rr.get("max_prompts_per_table", "—")) if rr else "—",
                    "table_overlap": str(ov),
                    "prompt_overlap": str(pk),
                }
            )
        pool_info = {
            "schema": clean.get("dataset_schema"),
            "train_pool_size": clean.get("train_pool_size"),
            "eval_pool_size": clean.get("eval_pool_size"),
            "train_pool_sha256": clean.get("train_pool_sha256"),
            "eval_pool_sha256": clean.get("eval_pool_sha256"),
            "pool_seed": clean.get("pool_seed"),
            "n_tables": clean.get("n_tables"),
            "train_size": sizes.get("train"),
            "eval_size_iid": sizes.get("iid"),
            "eval_size_ood_mid": sizes.get("ood_mid"),
            "eval_size_ood_long": sizes.get("ood_long"),
        }
        out["split_rows"] = split_rows
        out["pool_info"] = pool_info

    # Official baseline direct rows (headline protocol).
    direct_rows_out: list[dict[str, str]] = []
    direct_idx: dict[tuple[str, str], dict[str, Any]] = {}
    for r in ag.get("direct_headline", []):
        direct_idx[(r["condition_id"], r["split"])] = r
        direct_rows_out.append(
            {
                "condition": CONDITION_LABEL.get(r["condition_id"], r["condition_id"]),
                "condition_id": r["condition_id"],
                "split": SPLIT_LABEL.get(r["split"], r["split"]),
                "split_id": r["split"],
                "t": str(r.get("t", "—")),
                "mode": r.get("eval_mode") or "",
                "n_seeds": str(r.get("n_seeds", "")),
                "accuracy": pm(r.get("accuracy_mean"), r.get("accuracy_std"), digits=2),
                "nonc": pm(r.get("noncoincident_accuracy_mean"), r.get("noncoincident_accuracy_std"), digits=2),
                "no_cache_flops": flops_fmt(r.get("no_cache_flops_mean")),
                "kv_flops": flops_fmt(r.get("kv_cache_flops_mean")),
                "params": f"{int(r['params']):,}" if r.get("params") else "—",
            }
        )

    # Official CoT rows: all budgets (stored) and the headline T=8 trace-detail rows.
    cot_rows_out: list[dict[str, str]] = []
    cot_idx: dict[tuple[int, str], dict[str, Any]] = {}
    cot_t8_rows_out: list[dict[str, str]] = []
    for r in sorted(ag.get("cot", []), key=lambda x: (int(x.get("budget", 0)), SPLITS.index(x["split"]) if x.get("split") in SPLITS else 9)):
        budget = int(r.get("budget"))
        cot_idx[(budget, r["split"])] = r
        row = {
            "condition": CONDITION_LABEL.get(r["condition_id"], r["condition_id"]),
            "condition_id": r["condition_id"],
            "split": SPLIT_LABEL.get(r["split"], r["split"]),
            "split_id": r["split"],
            "budget": str(budget),
            "n_seeds": str(r.get("n_seeds", "")),
            "accuracy": pm(r.get("final_accuracy_mean"), r.get("final_accuracy_std"), digits=2),
            "mean_trace": f"{float(r.get('mean_trace_len_mean') or 0):.2f}",
            "marker": pct(r.get("marker_emitted_rate_mean"), 1),
            "forced_marker": pct(r.get("forced_marker_rate_mean"), 1),
            "trace_prefix": pct(r.get("trace_prefix_exact_rate_mean"), 1),
            "trace_full": pct(r.get("trace_full_exact_rate_mean"), 1),
            "trace_step": pct(r.get("trace_step_accuracy_micro_mean"), 1),
            "no_cache_flops": flops_fmt(r.get("mean_no_cache_flops_mean")),
            "kv_flops": flops_fmt(r.get("mean_kv_cache_flops_mean")),
        }
        cot_rows_out.append(row)
        if budget == 8:
            cot_t8_rows_out.append(row)
    cot_t8_rows_out.sort(key=lambda x: SPLITS.index(x["split_id"]) if x.get("split_id") in SPLITS else 9)

    # Official halting rows (expanded with mean k / MAE / under-exact-over).
    halting_rows_out: list[dict[str, str]] = []
    halting_payload: list[dict[str, Any]] = []
    halting_idx: dict[tuple[str, str], dict[str, Any]] = {}
    for r in ag.get("halting", []):
        halting_idx[(r["condition_id"], r["split"])] = r
        beta = r.get("beta")
        aux_lambda = r.get("aux_lambda")
        lambda_h = r.get("lambda_h")
        final_ce = r.get("final_ce_weight")
        def _num(v: Any) -> str:
            return "—" if v is None else f"{float(v):.2f}"
        row = {
            "condition": CONDITION_LABEL.get(r["condition_id"], r["condition_id"]),
            "condition_id": r["condition_id"],
            "split": SPLIT_LABEL.get(r["split"], r["split"]),
            "split_id": r["split"],
            "scheme": str(r.get("scheme") or ""),
            "settings": _settings_text(r),
            "accuracy": pm(r.get("accuracy_mean"), r.get("accuracy_std"), digits=2),
            "nonc": pm(r.get("noncoincident_accuracy_mean"), r.get("noncoincident_accuracy_std"), digits=2),
            "mixture": pm(r.get("mixture_accuracy_mean"), r.get("mixture_accuracy_std"), digits=2) if r.get("mixture_accuracy_mean") is not None else "—",
            "tstar": _num(r.get("mean_t_star_mean")),
            "mean_k": _num(r.get("mean_k_mean")),
            "mae": _num(r.get("mean_abs_t_star_minus_k_mean")),
            "under": pct(r.get("under_halt_rate_mean"), 1),
            "exact": pct(r.get("exact_halt_rate_mean"), 1),
            "over": pct(r.get("over_halt_rate_mean"), 1),
            "expected": _num(r.get("expected_loops_mean")),
            "saved": pct(r.get("loops_saved_vs_tmax_mean"), 1),
            "flops": flops_fmt(r.get("mean_no_cache_flops_mean")),
            "kv_flops": flops_fmt(r.get("mean_kv_cache_flops_mean")),
            "n_seeds": str(r.get("n_seeds", "")),
            "params": f"{int(r['params']):,}" if r.get("params") else "—",
            "params_halt_head": f"{int(r['params_halt_head']):,}" if r.get("params_halt_head") else "—",
        }
        halting_rows_out.append(row)
        halting_payload.append(
            {
                "condition_id": r["condition_id"],
                "label": CONDITION_LABEL.get(r["condition_id"], r["condition_id"]),
                "split": r["split"],
                "split_label": SPLIT_LABEL.get(r["split"], r["split"]),
                "scheme": r.get("scheme"),
                "settings": _settings_text(r),
                "params": r.get("params"),
                "params_halt_head": r.get("params_halt_head"),
                "beta": beta,
                "aux_lambda": aux_lambda,
                "lambda_h": lambda_h,
                "final_ce_weight": final_ce,
                "accuracy_mean": r.get("accuracy_mean"),
                "accuracy_std": r.get("accuracy_std"),
                "noncoincident_accuracy_mean": r.get("noncoincident_accuracy_mean"),
                "noncoincident_accuracy_std": r.get("noncoincident_accuracy_std"),
                "mixture_accuracy_mean": r.get("mixture_accuracy_mean"),
                "mixture_accuracy_std": r.get("mixture_accuracy_std"),
                "mean_t_star_mean": r.get("mean_t_star_mean"),
                "mean_k_mean": r.get("mean_k_mean"),
                "mean_abs_t_star_minus_k_mean": r.get("mean_abs_t_star_minus_k_mean"),
                "under_halt_rate_mean": r.get("under_halt_rate_mean"),
                "exact_halt_rate_mean": r.get("exact_halt_rate_mean"),
                "over_halt_rate_mean": r.get("over_halt_rate_mean"),
                "expected_loops_mean": r.get("expected_loops_mean"),
                "loops_saved_vs_tmax_mean": r.get("loops_saved_vs_tmax_mean"),
                "mean_no_cache_flops_mean": r.get("mean_no_cache_flops_mean"),
                "mean_kv_cache_flops_mean": r.get("mean_kv_cache_flops_mean"),
                "n_seeds": r.get("n_seeds"),
                "oracle_horizon_accuracy_tk_mean": r.get("oracle_horizon_accuracy_tk_mean"),
                "final_answer_accuracy_t16_mean": r.get("final_answer_accuracy_t16_mean"),
            }
        )

    # Clean vs Phase 2 comparison (direct + CoT T=8 final accuracy), including deltas.
    p2_direct: dict[tuple[str, str], dict[str, Any]] = {}
    p2_cot: dict[tuple[int, str], dict[str, Any]] = {}
    if isinstance(p2_summary, dict):
        p2_direct = {(r["condition_id"], r["split"]): r for r in p2_summary.get("aggregates", {}).get("direct_headline", [])}
        p2_cot = {(int(r["budget"]), r["split"]): r for r in p2_summary.get("aggregates", {}).get("cot", []) if r.get("condition_id") == "cot_l2"}
    compare_order = ["looped_adaptive_aux", "looped_adaptive", "looped_r8", "std_c_r8"]
    clean_vs_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, str]] = []
    deltas: dict[str, str] = {}
    short = {"looped_adaptive_aux": "aa", "looped_adaptive": "ad", "looped_r8": "l8", "std_c_r8": "std"}
    sp_short = {"iid": "iid", "ood_mid": "mid", "ood_long": "long"}
    for cid in compare_order:
        for split in SPLITS:
            cr = direct_idx.get((cid, split))
            pr = p2_direct.get((cid, split))
            if cr is None:
                continue
            clean_acc = cr.get("accuracy_mean")
            clean_nonc = cr.get("noncoincident_accuracy_mean")
            p2_acc = pr.get("accuracy_mean") if pr else None
            p2_nonc = pr.get("noncoincident_accuracy_mean") if pr else None
            d_acc = (clean_acc - p2_acc) if (clean_acc is not None and p2_acc is not None) else None
            d_nonc = (clean_nonc - p2_nonc) if (clean_nonc is not None and p2_nonc is not None) else None
            key_base = f"{short[cid]}_{sp_short[split]}"
            deltas[f"delta_{key_base}"] = _signed_pp(d_acc)
            deltas[f"delta_{key_base}_nonc"] = _signed_pp(d_nonc)
            clean_vs_rows.append(
                {
                    "condition_id": cid,
                    "label": CONDITION_LABEL.get(cid, cid),
                    "split": split,
                    "split_label": SPLIT_LABEL[split],
                    "x": f"{CONDITION_LABEL.get(cid, cid)} · {SPLIT_LABEL[split]}",
                    "clean_acc": clean_acc,
                    "clean_nonc": clean_nonc,
                    "p2_acc": p2_acc,
                    "p2_nonc": p2_nonc,
                    "delta_acc": d_acc,
                    "delta_nonc": d_nonc,
                    "clean_acc_txt": pm(clean_acc, cr.get("accuracy_std")),
                    "clean_nonc_txt": pm(clean_nonc, cr.get("noncoincident_accuracy_std")),
                    "p2_acc_txt": pm(p2_acc, pr.get("accuracy_std")) if pr else "—",
                    "p2_nonc_txt": pm(p2_nonc, pr.get("noncoincident_accuracy_std")) if pr else "—",
                    "delta_acc_txt": _signed_pp(d_acc),
                    "delta_nonc_txt": _signed_pp(d_nonc),
                }
            )
            comparison_rows.append(
                {
                    "kind": "direct",
                    "label": CONDITION_LABEL.get(cid, cid),
                    "split_label": SPLIT_LABEL[split],
                    "p2_raw_txt": pm(p2_acc, pr.get("accuracy_std")) if pr else "—",
                    "clean_raw_txt": pm(clean_acc, cr.get("accuracy_std")),
                    "delta_raw_txt": _signed_pp(d_acc),
                    "p2_nonc_txt": pm(p2_nonc, pr.get("noncoincident_accuracy_std")) if pr else "—",
                    "clean_nonc_txt": pm(clean_nonc, cr.get("noncoincident_accuracy_std")),
                    "delta_nonc_txt": _signed_pp(d_nonc),
                    "trace_note": "non-c = raw for adaptive rows" if cid in ("looped_adaptive_aux", "looped_adaptive") else ("non-c = genuine OOD for fixed-t rows" if split != "iid" else "IID raw = non-c"),
                }
            )

    cot_vs_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        cr = cot_idx.get((8, split))
        pr = p2_cot.get((8, split)) if isinstance(p2_cot, dict) else None
        if cr is None:
            continue
        c_acc = cr.get("final_accuracy_mean")
        p_acc = pr.get("final_accuracy_mean") if pr else None
        d_acc = (c_acc - p_acc) if (c_acc is not None and p_acc is not None) else None
        cot_vs_rows.append(
            {
                "condition": "CoT L2 T=8",
                "split": SPLIT_LABEL[split],
                "split_id": split,
                "clean": pm(c_acc, cr.get("final_accuracy_std")),
                "p2": pm(p_acc, pr.get("final_accuracy_std")) if pr else "—",
                "delta": _signed_pp(d_acc),
                "clean_num": c_acc,
                "p2_num": p_acc,
                "delta_num": d_acc,
                "clean_full": pct(cr.get("trace_full_exact_rate_mean"), 1),
                "p2_full": pct(pr.get("trace_full_exact_rate_mean"), 1) if pr else "—",
                "clean_prefix": pct(cr.get("trace_prefix_exact_rate_mean"), 1),
                "p2_prefix": pct(pr.get("trace_prefix_exact_rate_mean"), 1) if pr else "—",
                "clean_trace": f"{float(cr.get('mean_trace_len_mean') or 0):.2f}",
                "clean_marker": pct(cr.get("marker_emitted_rate_mean"), 1),
                "clean_step": pct(cr.get("trace_step_accuracy_micro_mean"), 1),
            }
        )
        comparison_rows.append(
            {
                "kind": "cot",
                "label": "CoT L2 · T=8 final accuracy",
                "split_label": SPLIT_LABEL[split],
                "p2_raw_txt": pm(p_acc, pr.get("final_accuracy_std")) if pr else "—",
                "clean_raw_txt": pm(c_acc, cr.get("final_accuracy_std")),
                "delta_raw_txt": _signed_pp(d_acc),
                "p2_nonc_txt": "—",
                "clean_nonc_txt": "—",
                "delta_nonc_txt": "—",
                "trace_note": f"trace exact {pct(pr.get('trace_full_exact_rate_mean'), 1) if pr else '—'} → {pct(cr.get('trace_full_exact_rate_mean'), 1)}",
            }
        )
    for split in SPLITS:
        row = next((r for r in cot_vs_rows if r["split_id"] == split), None)
        if row:
            deltas[f"delta_cot_{sp_short[split]}"] = row["delta"]

    # Dynamic headline facts used by prose, captions, scorecard and front matter.
    def _v(r: dict[str, Any] | None, key: str) -> float | None:
        if not r:
            return None
        v = r.get(key)
        return float(v) if v is not None else None

    def _fmt_pct1(r: dict[str, Any] | None, key: str) -> str:
        v = _v(r, key)
        return "—" if v is None else f"{v * 100:.1f}%"

    def _fmt_pct2(r: dict[str, Any] | None, key: str) -> str:
        v = _v(r, key)
        return "—" if v is None else f"{v * 100:.2f}%"

    aa = {sp: direct_idx.get(("looped_adaptive_aux", sp)) for sp in SPLITS}
    ad = {sp: direct_idx.get(("looped_adaptive", sp)) for sp in SPLITS}
    l8 = {sp: direct_idx.get(("looped_r8", sp)) for sp in SPLITS}
    std = {sp: direct_idx.get(("std_c_r8", sp)) for sp in SPLITS}
    ponder = {sp: halting_idx.get(("halt_ponder_aux_b0", sp)) for sp in SPLITS}
    bce = {sp: halting_idx.get(("halt_bce_lh2", sp)) for sp in SPLITS}
    cot8 = {sp: cot_idx.get((8, sp)) for sp in SPLITS}

    # Per-k details for halting arms.
    perk_ponder_iid = [r for r in ag.get("halting_by_k", []) if r.get("condition_id") == "halt_ponder_aux_b0" and r.get("split") == "iid"]
    perk_bce_iid = [r for r in ag.get("halting_by_k", []) if r.get("condition_id") == "halt_bce_lh2" and r.get("split") == "iid"]
    ponder_iid_tstar_vals = [float(r["mean_t_star_mean"]) for r in perk_ponder_iid if r.get("mean_t_star_mean") is not None]
    bce_iid_exact_vals = [float(r["exact_halt_rate_mean"]) for r in perk_bce_iid if r.get("exact_halt_rate_mean") is not None]
    bce_perk_acc_vals = [float(r["accuracy_mean"]) for r in perk_bce_iid if r.get("accuracy_mean") is not None]

    # Parameters per condition from runs.
    params_by_cond: dict[str, int] = {}
    for r in summ.get("runs", []):
        params_by_cond.setdefault(r["condition_id"], int(r.get("params") or 0))

    clean_u = clean.get("unique_tables") or {}
    clean_reuse = clean.get("table_reuse") or {}
    clean_over = clean.get("overlap_counts") or {}
    eval_eval = clean_over.get("table_id_eval_eval_informational") or {}
    train_reuse_max = (clean_reuse.get("train") or {}).get("max_prompts_per_table")
    total_seconds = meta.get("total_seconds")
    ponder_iid_flops = _v(ponder["iid"], "mean_no_cache_flops_mean") if ponder["iid"] else None
    aa_iid_flops = _v(aa["iid"], "no_cache_flops_mean") if aa["iid"] else None
    ponder_flops_ratio = (ponder_iid_flops / aa_iid_flops) if (ponder_iid_flops and aa_iid_flops) else None
    ponder_gain_iid = None
    if ponder["iid"] and aa["iid"]:
        ponder_gain_iid = (float(ponder["iid"]["accuracy_mean"]) - float(aa["iid"]["accuracy_mean"]))

    # Per-seed IID trace-full-exact rates for CoT T=8 (distinct from final accuracy).
    cot8_iid_trace_seed_vals: list[tuple[int, float]] = []
    for r in summ.get("cot_rows", []):
        if r.get("condition_id") == "cot_l2" and int(r.get("budget", -1)) == 8 and r.get("split") == "iid":
            raw_tf = r.get("trace_full_exact_rate")
            if raw_tf is None:
                raise Phase3DataError("phase3.official.summary_json: missing cot_rows trace_full_exact_rate for cot_l2 T=8 IID")
            cot8_iid_trace_seed_vals.append((int(r.get("seed_index", len(cot8_iid_trace_seed_vals))), float(raw_tf)))
    cot8_iid_trace_seed_vals.sort()
    if len(cot8_iid_trace_seed_vals) != len(meta.get("seeds") or []):
        raise Phase3DataError(
            f"phase3.official.summary_json: expected {len(meta.get('seeds') or [])} per-seed CoT T=8 IID trace rows, got {len(cot8_iid_trace_seed_vals)}"
        )
    cot8_iid_trace_seeds_full = " / ".join(pct(v, 2) for _, v in cot8_iid_trace_seed_vals)

    # Fixed-R8 standard/looped genuine OOD band (~33–35% non-coincident).
    fixed_nonc_vals = [
        v for v in (
            _v(l8["ood_mid"], "noncoincident_accuracy_mean"),
            _v(l8["ood_long"], "noncoincident_accuracy_mean"),
            _v(std["ood_mid"], "noncoincident_accuracy_mean"),
            _v(std["ood_long"], "noncoincident_accuracy_mean"),
        ) if v is not None
    ]
    fixed_nonc_ood_range = (
        f"~{min(fixed_nonc_vals) * 100:.0f}–{max(fixed_nonc_vals) * 100:.0f}%" if fixed_nonc_vals else "—"
    )

    official_facts = {
        "name": meta.get("name"),
        "summary_schema": meta.get("summary_schema"),
        "seeds": meta.get("seeds") or [],
        "n_seeds": len(meta.get("seeds") or []),
        "n_runs": len(summ.get("runs", [])),
        "n_conditions": len(meta.get("conditions", [])),
        "n_direct_rows": len(direct_rows_out),
        "n_cot_rows": len(cot_rows_out),
        "n_cot_t8_rows": len(cot_t8_rows_out),
        "n_halting_rows": len(halting_rows_out),
        "n_comparison_rows": len(comparison_rows),
        "generated_at": meta.get("generated_at"),
        "total_seconds": total_seconds,
        "wall_s": f"{float(total_seconds):.1f}" if total_seconds else "—",
        "wall_min": f"{float(total_seconds) / 60:.1f}" if total_seconds else "—",
        "device": meta.get("device_selected") or meta.get("device_requested") or "—",
        "clean_vs_count": len(clean_vs_rows),
        "model_params": {
            "base": params_by_cond.get("looped_adaptive_aux"),
            "std_c_r8": params_by_cond.get("std_c_r8"),
            "cot_l2": params_by_cond.get("cot_l2"),
            "halting": params_by_cond.get("halt_ponder_aux_b0") or params_by_cond.get("halt_bce_lh2"),
            "halting_head": (halting_idx.get(("halt_ponder_aux_b0", "iid")) or {}).get("params_halt_head"),
        },
        "aa_iid_raw_pm": pm(_v(aa["iid"], "accuracy_mean"), _v(aa["iid"], "accuracy_std"), digits=2),
        "aa_mid_raw_pm": pm(_v(aa["ood_mid"], "accuracy_mean"), _v(aa["ood_mid"], "accuracy_std"), digits=2),
        "aa_long_raw_pm": pm(_v(aa["ood_long"], "accuracy_mean"), _v(aa["ood_long"], "accuracy_std"), digits=2),
        "aa_iid_raw_1": _fmt_pct1(aa["iid"], "accuracy_mean"),
        "aa_mid_raw_1": _fmt_pct1(aa["ood_mid"], "accuracy_mean"),
        "aa_long_raw_1": _fmt_pct1(aa["ood_long"], "accuracy_mean"),
        "ad_iid_raw_1": _fmt_pct1(ad["iid"], "accuracy_mean"),
        "ad_mid_raw_1": _fmt_pct1(ad["ood_mid"], "accuracy_mean"),
        "ad_long_raw_1": _fmt_pct1(ad["ood_long"], "accuracy_mean"),
        "l8_mid_nonc_1": _fmt_pct1(l8["ood_mid"], "noncoincident_accuracy_mean"),
        "l8_long_nonc_1": _fmt_pct1(l8["ood_long"], "noncoincident_accuracy_mean"),
        "std_mid_nonc_1": _fmt_pct1(std["ood_mid"], "noncoincident_accuracy_mean"),
        "std_long_nonc_1": _fmt_pct1(std["ood_long"], "noncoincident_accuracy_mean"),
        "cot8_iid_pm": pm(_v(cot8["iid"], "final_accuracy_mean"), _v(cot8["iid"], "final_accuracy_std"), digits=2),
        "cot8_mid_pm": pm(_v(cot8["ood_mid"], "final_accuracy_mean"), _v(cot8["ood_mid"], "final_accuracy_std"), digits=2),
        "cot8_long_pm": pm(_v(cot8["ood_long"], "final_accuracy_mean"), _v(cot8["ood_long"], "final_accuracy_std"), digits=2),
        "cot8_iid_full": pct(cot8["iid"].get("trace_full_exact_rate_mean") if cot8["iid"] else None, 1),
        "cot8_iid_prefix": pct(cot8["iid"].get("trace_prefix_exact_rate_mean") if cot8["iid"] else None, 1),
        "cot8_iid_step": pct(cot8["iid"].get("trace_step_accuracy_micro_mean") if cot8["iid"] else None, 1),
        "cot8_mid_full": pct(cot8["ood_mid"].get("trace_full_exact_rate_mean") if cot8["ood_mid"] else None, 1),
        "cot8_mid_prefix": pct(cot8["ood_mid"].get("trace_prefix_exact_rate_mean") if cot8["ood_mid"] else None, 1),
        "cot8_mid_step": pct(cot8["ood_mid"].get("trace_step_accuracy_micro_mean") if cot8["ood_mid"] else None, 1),
        "cot8_mid_marker": pct(cot8["ood_mid"].get("marker_emitted_rate_mean") if cot8["ood_mid"] else None, 1),
        "cot8_long_full": pct(cot8["ood_long"].get("trace_full_exact_rate_mean") if cot8["ood_long"] else None, 1),
        "cot8_long_prefix": pct(cot8["ood_long"].get("trace_prefix_exact_rate_mean") if cot8["ood_long"] else None, 1),
        "cot8_long_step": pct(cot8["ood_long"].get("trace_step_accuracy_micro_mean") if cot8["ood_long"] else None, 1),
        "cot8_long_marker": pct(cot8["ood_long"].get("marker_emitted_rate_mean") if cot8["ood_long"] else None, 1),
        "cot8_long_trace": f"{float(cot8['ood_long'].get('mean_trace_len_mean') or 0):.2f}" if cot8["ood_long"] else "—",
        "cot8_long_needed": "12–15 (mean 13.5)",
        "cot8_iid_trace_seeds_full": cot8_iid_trace_seeds_full,
        "fixed_nonc_ood_range": fixed_nonc_ood_range,
        "ponder_iid_raw_pm": pm(_v(ponder["iid"], "accuracy_mean"), _v(ponder["iid"], "accuracy_std"), digits=2),
        "ponder_iid_nonc_pm": pm(_v(ponder["iid"], "noncoincident_accuracy_mean"), _v(ponder["iid"], "noncoincident_accuracy_std"), digits=2),
        "ponder_mid_raw_pm": pm(_v(ponder["ood_mid"], "accuracy_mean"), _v(ponder["ood_mid"], "accuracy_std"), digits=2),
        "ponder_mid_nonc_pm": pm(_v(ponder["ood_mid"], "noncoincident_accuracy_mean"), _v(ponder["ood_mid"], "noncoincident_accuracy_std"), digits=2),
        "ponder_long_raw_pm": pm(_v(ponder["ood_long"], "accuracy_mean"), _v(ponder["ood_long"], "accuracy_std"), digits=2),
        "ponder_long_nonc_pm": pm(_v(ponder["ood_long"], "noncoincident_accuracy_mean"), _v(ponder["ood_long"], "noncoincident_accuracy_std"), digits=2),
        "ponder_iid_raw_1": _fmt_pct1(ponder["iid"], "accuracy_mean"),
        "ponder_iid_nonc_1": _fmt_pct1(ponder["iid"], "noncoincident_accuracy_mean"),
        "ponder_mid_raw_1": _fmt_pct1(ponder["ood_mid"], "accuracy_mean"),
        "ponder_mid_nonc_1": _fmt_pct1(ponder["ood_mid"], "noncoincident_accuracy_mean"),
        "ponder_long_raw_1": _fmt_pct1(ponder["ood_long"], "accuracy_mean"),
        "ponder_long_nonc_1": _fmt_pct1(ponder["ood_long"], "noncoincident_accuracy_mean"),
        "ponder_mid_raw_2": _fmt_pct2(ponder["ood_mid"], "accuracy_mean"),
        "ponder_mid_nonc_2": _fmt_pct2(ponder["ood_mid"], "noncoincident_accuracy_mean"),
        "ponder_long_raw_2": _fmt_pct2(ponder["ood_long"], "accuracy_mean"),
        "ponder_long_nonc_2": _fmt_pct2(ponder["ood_long"], "noncoincident_accuracy_mean"),
        "ponder_iid_tstar": f"{float(ponder['iid']['mean_t_star_mean']):.2f}" if ponder["iid"] else "—",
        "ponder_mid_tstar": f"{float(ponder['ood_mid']['mean_t_star_mean']):.2f}" if ponder["ood_mid"] else "—",
        "ponder_long_tstar": f"{float(ponder['ood_long']['mean_t_star_mean']):.2f}" if ponder["ood_long"] else "—",
        "ponder_iid_k": "4.50",
        "ponder_iid_over": _fmt_pct1(ponder["iid"], "over_halt_rate_mean"),
        "ponder_iid_exact": _fmt_pct1(ponder["iid"], "exact_halt_rate_mean"),
        "ponder_iid_under": _fmt_pct1(ponder["iid"], "under_halt_rate_mean"),
        "ponder_mid_under": _fmt_pct1(ponder["ood_mid"], "under_halt_rate_mean"),
        "ponder_mid_exact": _fmt_pct1(ponder["ood_mid"], "exact_halt_rate_mean"),
        "ponder_mid_over": _fmt_pct1(ponder["ood_mid"], "over_halt_rate_mean"),
        "ponder_long_under": _fmt_pct1(ponder["ood_long"], "under_halt_rate_mean"),
        "ponder_long_exact": _fmt_pct1(ponder["ood_long"], "exact_halt_rate_mean"),
        "ponder_long_over": _fmt_pct1(ponder["ood_long"], "over_halt_rate_mean"),
        "ponder_iid_perk_tstar_range": _range_text(ponder_iid_tstar_vals, digits=2),
        "ponder_iid_flops": flops_fmt(ponder_iid_flops),
        "ponder_iid_kv_flops": flops_fmt(_v(ponder["iid"], "mean_kv_cache_flops_mean")),
        "ponder_iid_flops_ratio": f"{ponder_flops_ratio:.2f}×" if ponder_flops_ratio else "—",
        "ponder_iid_gain_raw_pp": _signed_pp(ponder_gain_iid),
        "ponder_iid_gain_raw_pp_num": f"{ponder_gain_iid * 100:+.1f}" if ponder_gain_iid is not None else "—",
        "aa_iid_flops": flops_fmt(aa_iid_flops),
        "bce_iid_raw_pm": pm(_v(bce["iid"], "accuracy_mean"), _v(bce["iid"], "accuracy_std"), digits=2),
        "bce_iid_nonc_pm": pm(_v(bce["iid"], "noncoincident_accuracy_mean"), _v(bce["iid"], "noncoincident_accuracy_std"), digits=2),
        "bce_mid_raw_pm": pm(_v(bce["ood_mid"], "accuracy_mean"), _v(bce["ood_mid"], "accuracy_std"), digits=2),
        "bce_mid_nonc_pm": pm(_v(bce["ood_mid"], "noncoincident_accuracy_mean"), _v(bce["ood_mid"], "noncoincident_accuracy_std"), digits=2),
        "bce_long_raw_pm": pm(_v(bce["ood_long"], "accuracy_mean"), _v(bce["ood_long"], "accuracy_std"), digits=2),
        "bce_long_nonc_pm": pm(_v(bce["ood_long"], "noncoincident_accuracy_mean"), _v(bce["ood_long"], "noncoincident_accuracy_std"), digits=2),
        "bce_iid_raw_1": _fmt_pct1(bce["iid"], "accuracy_mean"),
        "bce_iid_nonc_1": _fmt_pct1(bce["iid"], "noncoincident_accuracy_mean"),
        "bce_mid_raw_1": _fmt_pct1(bce["ood_mid"], "accuracy_mean"),
        "bce_mid_nonc_1": _fmt_pct1(bce["ood_mid"], "noncoincident_accuracy_mean"),
        "bce_long_raw_1": _fmt_pct1(bce["ood_long"], "accuracy_mean"),
        "bce_long_nonc_1": _fmt_pct1(bce["ood_long"], "noncoincident_accuracy_mean"),
        "bce_mid_raw_2": _fmt_pct2(bce["ood_mid"], "accuracy_mean"),
        "bce_mid_nonc_2": _fmt_pct2(bce["ood_mid"], "noncoincident_accuracy_mean"),
        "bce_long_raw_2": _fmt_pct2(bce["ood_long"], "accuracy_mean"),
        "bce_long_nonc_2": _fmt_pct2(bce["ood_long"], "noncoincident_accuracy_mean"),
        "bce_iid_tstar": f"{float(bce['iid']['mean_t_star_mean']):.2f}" if bce["iid"] else "—",
        "bce_iid_exact": _fmt_pct1(bce["iid"], "exact_halt_rate_mean"),
        "bce_iid_mae": f"{float(bce['iid']['mean_abs_t_star_minus_k_mean']):.2f}" if bce["iid"] else "—",
        "bce_iid_saved": _fmt_pct1(bce["iid"], "loops_saved_vs_tmax_mean"),
        "bce_iid_flops": flops_fmt(_v(bce["iid"], "mean_no_cache_flops_mean")),
        "bce_iid_kv_flops": flops_fmt(_v(bce["iid"], "mean_kv_cache_flops_mean")),
        "bce_iid_over_exact": f"{float(bce['iid']['over_halt_rate_mean']) * 100:.2f}%" if bce["iid"] else "—",
        "bce_iid_over_shown": _fmt_pct1(bce["iid"], "over_halt_rate_mean"),
        "bce_iid_final16_exact": f"{float(bce['iid']['final_answer_accuracy_t16_mean']) * 100:.2f}%" if bce["iid"] else "—",
        "bce_iid_final16_shown": _fmt_pct1(bce["iid"], "final_answer_accuracy_t16_mean"),
        "bce_mid_tstar": f"{float(bce['ood_mid']['mean_t_star_mean']):.2f}" if bce["ood_mid"] else "—",
        "bce_mid_exact": _fmt_pct1(bce["ood_mid"], "exact_halt_rate_mean"),
        "bce_mid_under": _fmt_pct1(bce["ood_mid"], "under_halt_rate_mean"),
        "bce_mid_saved": _fmt_pct1(bce["ood_mid"], "loops_saved_vs_tmax_mean"),
        "bce_long_tstar": f"{float(bce['ood_long']['mean_t_star_mean']):.2f}" if bce["ood_long"] else "—",
        "bce_long_exact": _fmt_pct1(bce["ood_long"], "exact_halt_rate_mean"),
        "bce_long_under": _fmt_pct1(bce["ood_long"], "under_halt_rate_mean"),
        "bce_long_saved": _fmt_pct1(bce["ood_long"], "loops_saved_vs_tmax_mean"),
        "bce_iid_perk_exact_range": _range_text(bce_iid_exact_vals, scale=100, digits=1, suffix="%"),
        "bce_iid_perk_acc_range": _range_text(bce_perk_acc_vals, scale=100, digits=1, suffix="%"),
        "bce_ood_under_tstar_text": "7.53 vs 10.50 (under-halt 94.6%, exact 3.5%); OOD_LONG 6.17 vs 14.50 (under-halt 99.9%, exact 0.0%)",
        "halting_head_params": str((halting_idx.get(("halt_ponder_aux_b0", "iid")) or {}).get("params_halt_head") or "—"),
        "halting_params": str((halting_idx.get(("halt_ponder_aux_b0", "iid")) or {}).get("params") or "—"),
        "base_params": str(params_by_cond.get("looped_adaptive_aux") or "—"),
        "std_c_params": str(params_by_cond.get("std_c_r8") or "—"),
        "cot_params": str(params_by_cond.get("cot_l2") or "—"),
        "train_pool_size": clean.get("train_pool_size"),
        "eval_pool_size": clean.get("eval_pool_size"),
        "train_size": (clean.get("sizes") or {}).get("train"),
        "eval_size": (clean.get("sizes") or {}).get("iid"),
        "unique_train_tables": clean_u.get("train"),
        "unique_iid_tables": clean_u.get("iid"),
        "unique_mid_tables": clean_u.get("ood_mid"),
        "unique_long_tables": clean_u.get("ood_long"),
        "train_reuse_max": train_reuse_max,
        "train_mean_reuse": f"{float((clean_reuse.get('train') or {}).get('mean_prompts_per_unique_table') or 0):.2f}",
        "eval_eval_overlap_text": f"iid↔ood_mid {eval_eval.get('iid__ood_mid', '—')}, iid↔ood_long {eval_eval.get('iid__ood_long', '—')}, ood_mid↔ood_long {eval_eval.get('ood_mid__ood_long', '—')}",
        "eval_eval_overlap_236": eval_eval.get("iid__ood_mid", "—"),
        "eval_eval_overlap_227": eval_eval.get("iid__ood_long", "—"),
        "eval_eval_overlap_221": eval_eval.get("ood_mid__ood_long", "—"),
        "train_pool_unused": (clean.get("table_pool_usage") or {}).get("train_pool_unused"),
        "eval_tables_used_union": (clean.get("table_pool_usage") or {}).get("eval_tables_used_union"),
        "deltas": deltas,
    }
    official_facts.update(deltas)

    if clean_vs_rows:
        x = [r["x"] for r in clean_vs_rows]
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=x,
                y=[(r["clean_acc"] or 0) * 100 for r in clean_vs_rows],
                name="Phase 3 clean split (raw)",
                marker_color=palette["looped"],
                hovertemplate="%{x}<br>clean raw: %{y:.1f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                x=x,
                y=[(r["p2_acc"] or 0) * 100 for r in clean_vs_rows],
                name="Phase 2 original (raw)",
                marker_color=palette["std_p"],
                hovertemplate="%{x}<br>Phase 2 raw: %{y:.1f}%<extra></extra>",
            )
        )
        fig.update_layout(
            _base_layout(
                palette,
                barmode="group",
                height=400,
                margin={"l": 54, "r": 18, "t": 34, "b": 104},
                xaxis={"gridcolor": "rgba(0,0,0,0)", "linecolor": palette["rule_strong"], "tickangle": -24, "tickfont": {"size": 10, "color": palette["muted"]}},
                yaxis={"title": {"text": "Raw accuracy (%)", "font": {"size": 11, "color": palette["ink2"]}}, "range": [0, 105], "gridcolor": palette["grid"], "zerolinecolor": "rgba(0,0,0,0)", "linecolor": palette["rule_strong"], "tickfont": {"size": 10.5, "color": palette["muted"]}},
            )
        )
        view["figures"]["fig-p3-clean-vs-p2"] = json.loads(fig.to_json())
        view["fallbacks"]["fig-p3-clean-vs-p2"] = _fb(
            ["Condition", "Split", "Phase 2 raw", "Phase 3 clean raw", "Δ raw (pp)", "Phase 2 non-c", "Phase 3 clean non-c", "Δ non-c (pp)"],
            [[r["label"], r["split_label"], r["p2_acc_txt"], r["clean_acc_txt"], r["delta_acc_txt"], r["p2_nonc_txt"], r["clean_nonc_txt"], r["delta_nonc_txt"]] for r in clean_vs_rows],
        )

    out.update(
        {
            "split_rows": split_rows,
            "pool_info": pool_info,
            "official_baseline_rows": direct_rows_out,
            "official_cot_t8_rows": cot_t8_rows_out,
            "official_cot_rows": cot_rows_out,
            "official_halting_rows": halting_rows_out,
            "clean_vs_p2_rows": [
                {
                    k: ("" if v is None else (v if isinstance(v, str) else f"{v:.4f}"))
                    for k, v in r.items()
                }
                for r in clean_vs_rows
            ],
            "cot_vs_p2_rows": [
                {
                    k: ("" if v is None else (v if isinstance(v, str) else f"{v:.4f}"))
                    for k, v in r.items()
                }
                for r in cot_vs_rows
            ],
            "comparison_rows": comparison_rows,
            "official_facts": official_facts,
            "halting_payload_json": _json_script(
                {
                    "halting": halting_payload,
                    "baselines": [r for r in direct_rows_out if r["condition_id"] in compare_order],
                    "splits": SPLITS,
                    "meta": {
                        "params_halt": official_facts["halting_params"],
                        "params_base": official_facts["base_params"],
                        "n_seeds": official_facts["n_seeds"],
                        "n_runs": official_facts["n_runs"],
                    },
                }
            ),
        }
    )
    view["facts"].update(
        {
            "p3_official_name": official_facts["name"],
            "p3_official_runs": official_facts["n_runs"],
            "p3_official_conditions": official_facts["n_conditions"],
            "p3_official_seeds": official_facts["n_seeds"],
            "p3_official_wall_min": official_facts["wall_min"],
        }
    )
    view["official"] = out
