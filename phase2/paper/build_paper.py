#!/usr/bin/env python3
"""Build the interactive research paper for the Looped-Latent Reasoning Atlas.

Phase 3 final integration pass (root delivery)
----------------------------------------------
* Always reads verified Phase 1 artifacts: configs/default.json,
  results/default/summary.json and narrative facts from REPORT.md / README.md.
* Reads the full manifest (--phase2-manifest phase2/paper/phase2_manifest.json):
  finalized Phase 2 theory, literature, empirical results, diagnostics,
  replication, stretch and lab notebook PLUS the Phase 3 theory addendum,
  real-cost lab, causal monitoring, implicit-depth pilot, official 3-seed
  clean-split + learned-halting results and Phase 3 continuation notebook.
* The legacy partial manifest phase2_static_manifest.json supplies theory +
  literature only; absent sections stay honestly pending.
* Renders the single self-contained offline HTML preview/root. All CSS/JS,
  Plotly, MathJax, figure JSON, payloads and notebooks are inlined.

Usage
-----
    D:\\python312\\python.exe phase2\\paper\\build_paper.py --phase2-manifest phase2\\paper\\phase2_manifest.json
    D:\\python312\\python.exe phase2\\paper\\build_paper.py --out LATENT_REASONING_ATLAS.html --phase2-manifest phase2\\paper\\phase2_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plotly
import plotly.graph_objects as go
from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markdown_it import MarkdownIt

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]  # .../looped-latent-poc

if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))
import phase2_data as p2data  # noqa: E402  (local sibling module)
import phase3_data as p3data  # noqa: E402  (local sibling module)

DEFAULT_OUT = PAPER_DIR / "preview.html"
FULL_MANIFEST = PAPER_DIR / "phase2_manifest.json"
DEFAULT_MANIFEST = PAPER_DIR / "phase2_static_manifest.json"
DEFAULT_SUMMARY = REPO_ROOT / "results" / "default" / "summary.json"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.json"
TEMPLATE_DIR = PAPER_DIR / "templates"
STATIC_DIR = PAPER_DIR / "static"
VENDOR_DIR = PAPER_DIR / "vendor"

PLOTLY_JS = VENDOR_DIR / "plotly" / "plotly.min.js"
MATHJAX_JS = VENDOR_DIR / "mathjax" / "tex-svg.js"

TITLE = "Latent Loops, Written Thoughts, and the Geometry of Reasoning: A Mathematical & Mechanistic Atlas"
SUBTITLE = (
    "An interactive proof-of-concept monograph on weight-looped Transformers, "
    "explicit chain-of-thought, and the geometry of reasoning"
)
PAPER_DATE = "26 December 2026"
EDITION = "Phase 3 Final Atlas · 26 Proof Cards + Official Clean Split + Real Costs + Monitoring"
MATHJAX_VERSION = "3.2.2"

PALETTE = {
    "paper": "#f5f0e6",
    "card": "#fbf8f1",
    "ink": "#1d2427",
    "ink2": "#3a4143",
    "muted": "#6d6a62",
    "rule": "#d9d0bf",
    "rule_strong": "#b8ad98",
    "grid": "#e6ded0",
    "looped": "#3d5a98",
    "std_c": "#117873",
    "std_p": "#b4761c",
    "cot": "#9f4c3c",
    "neutral": "#7c776e",
    "olive": "#6f7d3f",
    "teal": "#0f7772",
}

KIND_LABEL = {"looped": "Looped", "std_c": "Std_c", "std_p": "Std_p", "cot": "CoT"}
KIND_ROLE = {"looped": "looped", "std_c": "std_c", "std_p": "std_p", "cot": "cot"}
KIND_SYMBOL = {"looped": "circle", "std_c": "square", "std_p": "diamond", "cot": "triangle-up"}

TOC: list[dict[str, Any]] = [
    {"id": "sec-1", "num": "1", "title": "Introduction: The Loop Behind the Chart"},
    {"id": "sec-2", "num": "2", "title": "Background and Related Work"},
    {"id": "sec-3", "num": "3", "title": "Experimental System and Methods"},
    {"id": "sec-4", "num": "4", "title": "Phase 1 Official Results"},
    {
        "id": "sec-5",
        "num": "5",
        "title": "Mathematical Interlude: Five Exhibits",
        "subs": [
            {"id": "exhibit-unroll", "num": "5.1", "title": "Unrolling & compute calculator"},
            {"id": "exhibit-d4", "num": "5.2", "title": "D4 geometry explorer"},
            {"id": "exhibit-pointer", "num": "5.3", "title": "Pointer-chasing lab"},
            {"id": "exhibit-contraction", "num": "5.4", "title": "Contraction lab"},
            {"id": "exhibit-diversity", "num": "5.5", "title": "Conditional-diversity simulator"},
        ],
    },
    {
        "id": "sec-6",
        "num": "6",
        "title": "Phase 2: Theory, Diagnostics & Replication",
        "subs": [
            {"id": "sec-6-1", "num": "6.1", "title": "Theory & proof atlas (19 items)"},
            {"id": "sec-6-2", "num": "6.2", "title": "Pointer-chasing results (3 seeds)"},
            {"id": "sec-6-3", "num": "6.3", "title": "Mechanistic diagnostics & trajectory explorer"},
            {"id": "sec-6-4", "num": "6.4", "title": "Replication & cache-aware cost"},
            {"id": "sec-6-5", "num": "6.5", "title": "Erratum"},
            {"id": "sec-6-6", "num": "6.6", "title": "Exploratory stretch: D4 word reduction"},
        ],
    },
    {
        "id": "sec-7",
        "num": "7",
        "title": "Phase 3 — Learned Halting, Real Costs & Monitoring",
        "subs": [
            {"id": "sec-7-1", "num": "7.1", "title": "Phase 3 theory addendum (7 items)"},
            {"id": "sec-7-2", "num": "7.2", "title": "Clean split & learned halting (official 3-seed)"},
            {"id": "sec-7-3", "num": "7.3", "title": "Real-cost lab: KV cache & measured latency"},
            {"id": "sec-7-4", "num": "7.4", "title": "Causal monitoring: patching, corruption & probes"},
            {"id": "sec-7-5", "num": "7.5", "title": "Exploratory implicit-depth negative pilot"},
        ],
    },
    {"id": "sec-8", "num": "8", "title": "Discussion and Limitations"},
    {"id": "sec-9", "num": "9", "title": "References"},
    {"id": "sec-10", "num": "10", "title": "Appendix and Lab Notebook"},
]

# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------


def fmt_pct(x: float | None, digits: int = 1) -> str:
    """Half-up-ish percentage formatting that matches the Phase 1 report tables."""
    if x is None:
        return "—"
    return f"{100.0 * x + 1e-9:.{digits}f}%"


def fmt_flops(x: float | None, decimals: int = 3) -> str:
    if x is None:
        return "—"
    if x >= 1e9:
        return f"{x / 1e9:.{max(2, decimals - 1)}f}B"
    if x >= 1e6:
        return f"{x / 1e6:.{decimals}f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}K"
    return f"{x:,.0f}"


def fmt_int(x: int | float) -> str:
    return f"{int(x):,}"


def fmt_ratio(x: float) -> str:
    return f"{x:.2f}×"


def fmt_trace(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:.1f}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 1 data ingestion and labels
# ---------------------------------------------------------------------------


def geom_row_label(row: dict[str, Any]) -> str:
    kind = row["kind"]
    if kind == "looped":
        return f"Looped R{row['loops']}"
    if kind == "std_c":
        return f"Std_c R{row['num_blocks']}"
    if kind == "std_p":
        return "Std_p (param-matched)"
    if kind == "cot":
        return "CoT Std_c R8"
    return str(row["condition"])


def colour_row_label(row: dict[str, Any]) -> str:
    kind = row["kind"]
    if kind == "looped":
        return f"Looped R{row['loops']}"
    if kind == "std_c":
        return f"Std_c R{row['num_blocks']}"
    if kind == "std_p":
        return "Std_p (param-matched)"
    if kind == "cot":
        return f"CoT T={row['budget']}"
    return str(row["condition"])


def colour_kind_label(row: dict[str, Any]) -> str:
    kind = row["kind"]
    if kind == "looped":
        return f"direct · R={row['loops']}"
    if kind == "std_c":
        return f"direct · R={row['num_blocks']}"
    if kind == "std_p":
        return "direct · width-matched"
    if kind == "cot":
        return f"budget T={row['budget']}"
    return str(row["condition"])


def side_layers(row: dict[str, Any]) -> int:
    """Side-test std_c rows store effective depth under 'loops' rather than 'num_blocks'."""
    value = row.get("loops")
    if value is None:
        value = row.get("num_blocks")
    return int(value)


def side_row_label(row: dict[str, Any]) -> str:
    kind = row["kind"]
    if kind == "looped":
        return f"Looped R{row['loops']}"
    if kind == "std_c":
        return f"Std_c R{side_layers(row)}"
    if kind == "std_p":
        return "Std_p"
    if kind == "cot":
        return f"CoT T={row['budget']}"
    return str(row["row_id"])


def side_row_label_with_kind(row: dict[str, Any]) -> str:
    kind = row["kind"]
    if kind == "looped":
        return f"Looped R{row['loops']}"
    if kind == "std_c":
        return f"Std_c (direct · R={side_layers(row)})"
    if kind == "std_p":
        return "Std_p (param-matched)"
    if kind == "cot":
        return f"CoT T={row['budget']}"
    return str(row["row_id"])


def side_short_code(row: dict[str, Any]) -> str:
    kind = row["kind"]
    if kind == "looped":
        return f"L{row['loops']}"
    if kind == "std_c":
        return f"C{side_layers(row)}"
    if kind == "std_p":
        return "P"
    if kind == "cot":
        return f"T{row['budget']}"
    return "?"


# ---------------------------------------------------------------------------
# Build data tables (cells carry sort keys for the optional sortable tables)
# ---------------------------------------------------------------------------


def cell(text: str, sort: Any, *, cls: str = "", strong: bool = False) -> dict[str, Any]:
    return {"text": text, "sort": sort, "cls": cls, "strong": strong}


def table_headers(*specs: tuple[str, str, str, str]) -> list[dict[str, str]]:
    """specs: (label, align, sort_type, tooltip)"""
    return [
        {"label": label, "align": align, "sort_type": sort_type, "tip": tip}
        for label, align, sort_type, tip in specs
    ]


def build_scorecard(p2: dict[str, Any] | None = None, p3: dict[str, Any] | None = None) -> list[dict[str, str]]:
    rows = [
        {
            "claim": "A. Looped latent computation improves reasoning that is hard to serialise (geometry analogy) without CoT.",
            "verdict": "Not supported as a comparative claim",
            "vclass": "no",
            "reason": (
                "Phase 1, single seed: Looped R2/R4 solve IID geometry without CoT (100.0% / 99.9%) and beat the parameter-matched single block "
                "Std_p (41.2%). But compute-matched Std_c is comparable or better (R8: 99.7% vs 73.6%), and OOD zero-shot "
                "composition is 0.1–1.9% exact for every model."
            ),
        },
        {
            "claim": "B. Latent reasoning is orders of magnitude cheaper than CoT for exploring many candidates.",
            "verdict": "Partly supported; “orders of magnitude” not supported",
            "vclass": "partial",
            "reason": (
                "Phase 1, single seed: on graph colouring, CoT cost 10.91× more FLOPs than Looped at 50% validity and 23.81× (25.57× vs Std_c) "
                "at 80% under no-KV-cache accounting — finite tens-of-times ratios, and CoT reaches a higher ceiling "
                "(99.3% vs 85.0% best looped; 91.4% best direct Std_c). Phase 2 3-seed replication: 9.58× [8.73, 10.91] at 50% and "
                "35.81× [23.81, 44.43] at 80% (CoT/Looped, no cache), falling to 8.44× and 11.52× under optimistic KV caching."
            ),
        },
        {
            "claim": "C. Latent reasoning yields greater diversity / more novel ideas than written CoT.",
            "verdict": "Partly supported as a narrow toy signal; novelty untested",
            "vclass": "partial",
            "reason": (
                "Phase 1, single seed: among collected valid samples, looped rows averaged 1.96–2.40 unique valid colourings; CoT T≥8 gave 1.01–1.35, "
                "but raw validity differed and Std_p reached 2.505 (displayed 2.50). Phase 2 3-seed replication: looped_r1 2.68 [2.40, 2.86] unique vs "
                "CoT T32 1.09 [1.02, 1.13], yet Std_p reaches 2.64 [2.50, 2.86] and raw validity is unmatched; no open-ended novelty test."
            ),
        },
        {
            "claim": "D. More internal reasoning makes monitoring or harmful-action detection harder.",
            "verdict": "Not tested (toy probes only)",
            "vclass": "untested",
            "reason": (
                "Phase 1 final-layer linear probes gave validity AUROC 0.62–0.76 and macro AP 0.22–0.33 with no consistent loop trend. "
                "Phase 2 adds seed-0 loop-state logit-lens/probe diagnostics and a 3-seed colouring probe replication "
                "(AUROC 0.68–0.71 across loop counts) — still not online monitors, safety tests, or evidence about harmful actions."
            ),
        },
        {
            "claim": "E. The motivating capability chart shows a durable acceleration / intelligence explosion.",
            "verdict": "Not tested; not supported by this POC",
            "vclass": "untested",
            "reason": (
                "No trend fitting, curve extrapolation or date forecasting was performed. Evidence comes from one 20.9-minute "
                "Phase 1 run (single seed) and Phase 2 synthetic pointer-chasing/colouring runs with tiny models; Phase 2 seeds share one dataset."
            ),
        },
    ]
    if p2 and p2.get("evidence", {}).get("results") and p2.get("evidence", {}).get("replication") and p2.get("evidence", {}).get("diagnostics"):
        f = p2.get("facts", {})

        def g(key: str) -> str:
            return str(f.get(key, "—"))

        rows.extend(
            [
                {
                    "claim": "F. Looped latent computation can genuinely extrapolate pointer chasing beyond its training horizon without CoT.",
                    "verdict": "Partly supported: k-conditioned depth yes; fixed R8 no",
                    "vclass": "partial",
                    "reason": (
                        f"Phase 2, 3 seeds: oracle-horizon k-conditioned + aux at t = k reaches {g('aa_iid_nonc')} IID, {g('aa_mid_nonc')} OOD_MID and "
                        f"{g('aa_long_nonc')} OOD_LONG (genuine; t = k, no cycle-coincidence inflation; still {g('aa_long_err')} OOD_LONG errors). "
                        f"Fixed looped_r8 at t = 8 has raw OOD_LONG {g('l8_long_raw')} but non-coincident {g('l8_long_nonc')}. "
                        f"HRT reaches {g('hrt_t16_long_nonc')} OOD_LONG only at extrapolated t = 16."
                    ),
                },
                {
                    "claim": "G. Training-only auxiliary loop supervision teaches the loop state to track the pointer and improves OOD accuracy.",
                    "verdict": "IID/state-readability gain; OOD gain not distinguishable at n=3",
                    "vclass": "partial",
                    "reason": (
                        f"Phase 2, 3 seeds: paired IID gain {g('aa_gain_iid')} (per-seed {g('aa_gain_iid_perseed')}); OOD_MID {g('aa_gain_mid')} and "
                        f"OOD_LONG {g('aa_gain_long')} are within n = 3 noise. Loop-1 logit-lens accuracy is {g('aa_ll_t1')} for k-conditioned+aux vs "
                        f"{g('ad_ll_t1')} for k-conditioned alone, but this readability advantage is partly by construction (the aux readout is trained to predict x_t). "
                        "Fixed-R8 aux gives no OOD_LONG transfer."
                    ),
                },
                {
                    "claim": "H. Explicit CoT dominates latent loops on pointer chasing at acceptable cost.",
                    "verdict": "IID accuracy yes; OOD fragile; cost depends on cache accounting",
                    "vclass": "partial",
                    "reason": (
                        f"Phase 2, 3 seeds: cot_l2 at T = 8 reaches {g('cot2_t8_iid')} IID with 100% trace exact, but OOD_MID {g('cot2_t8_mid')} "
                        f"({g('cot2_t8_mid_rng')}) and OOD_LONG raw {g('cot2_t8_long')} with early markers (mean trace {g('cot2_t8_long_trace')}, "
                        f"prefix exact {g('cot2_t8_long_prefix_nonempty')}, full chain 0.0%). CoT/k-conditioned+aux cost ratio is {g('ratio_cot_aa_iid_nc')} "
                        f"(IID) and {g('ratio_cot_aa_long_nc')} (OOD_LONG) no-cache; optimistic KV makes it {g('ratio_cot_aa_iid_kv')} (IID) and "
                        f"{g('ratio_cot_aa_long_kv')} (OOD_LONG), where CoT is cheaper on OOD_LONG only because it emits early."
                    ),
                },
                {
                    "claim": "I. The Phase 1 single-seed colouring cost and diversity results replicate across seeds.",
                    "verdict": "Partly: ranking replicates; magnitudes widen and are cache-sensitive",
                    "vclass": "partial",
                    "reason": (
                        f"Phase 2, 3 seeds (colouring replication): no-cache CoT/direct {g('rep_nc_50pct_loop_rng')} at 50% (aggregate {g('rep_nc_50pct_loop_agg')}) "
                        f"and {g('rep_nc_80pct_loop_rng')} at 80% (aggregate {g('rep_nc_80pct_loop_agg')}); optimistic cached 80% falls to "
                        f"{g('rep_kv_80pct_loop_rng')}. Conditional unique valid: looped_r1 {g('rep_div_l1_unique')} vs CoT T32 {g('rep_div_cot_t32_unique')}, "
                        f"but Std_p {g('rep_div_std_p_unique')} and raw validity is unmatched. Each seed also changes the colouring split."
                    ),
                },
            ]
        )
    if p3 and p3.get("enabled"):
        ef = p3.get("facts", {})
        if p3.get("evidence", {}).get("official"):
            off = p3.get("official", {}).get("official_facts", {})
            rows.append(
                {
                    "claim": "J. Phase 3 learned halting matches oracle-horizon looping on a clean table-disjoint split.",
                    "verdict": "No — clean split holds qualitatively; learned halting not solved",
                    "vclass": "no",
                    "reason": (
                        f"Official clean-split 3-seed run ({off.get('n_runs', '—')} runs, {off.get('n_conditions', '—')} conditions, CPU {off.get('wall_min', '—')} min): "
                        f"adaptive-aux reaches {off.get('aa_iid_raw_pm', '—')} IID, {off.get('aa_mid_raw_pm', '—')} OOD_MID, {off.get('aa_long_raw_pm', '—')} OOD_LONG at t=k; "
                        f"fixed looped R8 non-coincident OOD is {off.get('l8_mid_nonc_1', '—')}/{off.get('l8_long_nonc_1', '—')}; CoT T=8 reaches {off.get('cot8_iid_pm', '—')} IID "
                        f"(trace exact {off.get('cot8_iid_full', '—')}) but only {off.get('cot8_long_pm', '—')} raw OOD_LONG. "
                        f"Ponder-style + aux reaches {off.get('ponder_iid_raw_pm', '—')} raw IID ({off.get('ponder_iid_nonc_pm', '—')} non-c) at t*={off.get('ponder_iid_tstar', '—')} vs k=4.50 "
                        f"and {off.get('ponder_iid_flops_ratio', '—')} IID no-cache FLOPs, with worse genuine OOD ({off.get('ponder_mid_nonc_1', '—')}/{off.get('ponder_long_nonc_1', '—')}); "
                        f"Halt-BCE learns {off.get('bce_iid_exact', '—')} exact IID halting but answers only {off.get('bce_iid_raw_pm', '—')} and under-halts OOD_LONG at t*={off.get('bce_long_tstar', '—')} vs 14.50. "
                        "No halting arm dominates the oracle-horizon baseline; no efficient-halting claim."
                    ),
                }
            )
        else:
            rows.append(
                {
                    "claim": "J. Phase 3 learned halting matches oracle-horizon looping on a clean table-disjoint split.",
                    "verdict": "Official 3-seed run in progress — pending",
                    "vclass": "untested",
                    "reason": (
                        "No official Phase 3 numbers are claimed in this edition. §7.2 shows the clean table-disjoint design, "
                        "the 7-condition × 3-seed plan, and a clearly labelled single-seed pilot box; results/phase3/official/summary.json "
                        "is loaded automatically by the final pass."
                    ),
                }
            )
        if p3.get("evidence", {}).get("cost"):
            rows.append(
                {
                    "claim": "K. Analytic KV-cache savings translate into large measured wall-clock savings.",
                    "verdict": "Partly: real cache verified; measured speedup much smaller; T=0 slower",
                    "vclass": "partial",
                    "reason": (
                        f"Phase 3 real-cost lab: cached vs no-cache outputs matched {ef.get('cost_n_matched', '—')}/{ef.get('cost_n_compared', '—')} exactly, "
                        f"with 1 diagnosed float near-tie (tie-aware {ef.get('cost_tie_aware', '—')}); measured T∈{{8,12,16}} speedup {ef.get('cost_t8_16_speed', '—')} "
                        f"vs analytic {ef.get('cost_t8_16_analytic', '—')} on the same budgets (measured/analytic ratio {ef.get('cost_meas_over_analytic', '—')}); T=0 cached is slower ({ef.get('cost_t0_speed', '—')}). Single-stream CPU "
                        f"batch=1; primary benchmark run '{ef.get('cost_primary_label', 'quiet')}' (shared-load robustness runs retained). Matched-50% measured CoT/direct ratios are "
                        f"{ef.get('cost_r50_nc', '—')} (no-cache ms) and {ef.get('cost_r50_impl', '—')} (cached CoT vs direct forward); 80% is n/r."
                    ),
                }
            )
        if p3.get("evidence", {}).get("monitoring"):
            rows.append(
                {
                    "claim": "L. Latent monitoring can reliably read or control which computation a model performs.",
                    "verdict": "Toy methodology only; partial readability; no safety claim",
                    "vclass": "untested",
                    "reason": (
                        "Phase 3 causal patching (3 models × t=1..3 × 3 seeds, 1,000 same-k IID pairs each): self-patch is exact 100%; "
                        f"informative ideal patched-target rate is {ef.get('patch_target_range', '—')} (seed-mean across cells), retention "
                        f"{ef.get('patch_retention_range', '—')}, donor continuation {ef.get('patch_donor_cont_range', '—')}; donor references "
                        f"overlap categories. CoT corruption is detected 100% with 0 clean false positives; state-only monitors have AUROC 0.5 "
                        f"by construction, and exploratory hidden probes are only {ef.get('patch_hidden_auroc', '—')} AUROC. No real misalignment or safety claim is tested."
                    ),
                }
            )
        if p3.get("evidence", {}).get("implicit"):
            rows.append(
                {
                    "claim": "M. Implicit-depth halting learns when to stop without being told k.",
                    "verdict": "Negative in this single-seed exploratory pilot",
                    "vclass": "no",
                    "reason": (
                        f"Phase 3 implicit-depth pilot (single seed, 6k train, K∈1..{ef.get('imp_k_max', '—')} only): Ponder-style t*=1 for "
                        f"{ef.get('imp_b0_tstar1', '—')} (β=0) and {ef.get('imp_beta_tstar1', '—')} (β≥0.02); BCE never crosses threshold "
                        f"({ef.get('imp_fallback', '—')} fallback at T=12). oracleK is time-feature-confounded, not an upper bound; simplified "
                        "objective (not canonical PonderNet) and no std_c/CoT baselines."
                    ),
                }
            )
    return rows


def build_geometry_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_iid = max(r["iid_exact"] for r in rows)
    best_ood = max(r["ood_exact"] for r in rows)
    trs = []
    for r in rows:
        trs.append(
            {
                "kind": r["kind"],
                "cells": [
                    cell(geom_row_label(r), geom_row_label(r), cls="left"),
                    cell(fmt_int(r["params"]), r["params"]),
                    cell(fmt_flops(r["iid_mean_flops"]), r["iid_mean_flops"]),
                    cell(fmt_pct(r["iid_exact"]), r["iid_exact"], strong=(r["iid_exact"] == best_iid)),
                    cell(fmt_pct(r["ood_exact"]), r["ood_exact"], strong=(r["ood_exact"] == best_ood)),
                    cell(fmt_pct(r["iid_cell_acc"]), r["iid_cell_acc"]),
                    cell(fmt_pct(r["ood_cell_acc"]), r["ood_cell_acc"]),
                    cell(fmt_pct(r["iid_d4_only_exact"]), r["iid_d4_only_exact"]),
                    cell(fmt_pct(r["iid_translation_exact"]), r["iid_translation_exact"]),
                ],
            }
        )
    return {
        "id": "table-geometry",
        "number": "Table 3",
        "caption": "Experiment 1 — geometry analogy, official Phase 1 test results (2,000 IID and 2,000 OOD examples).",
        "note": (
            "Mean inference FLOPs are analytic matmul counts under the no-KV-cache decoding path (M = 10⁶; see Methods). "
            "IID D4-only and IID pure-translation subsets are 1,000 examples each. Best IID and best OOD exact-match values "
            "are bold. Source: results/default/summary.json → geometry.rows."
        ),
        "sortable": True,
        "headers": table_headers(
            ("Condition", "left", "text", "Model condition"),
            ("Params", "right", "number", "Parameter count"),
            ("Mean inf. FLOPs", "right", "number", "Mean analytic inference FLOPs per example"),
            ("IID exact", "right", "number", "Exact match on the IID test set"),
            ("OOD exact", "right", "number", "Exact match on held-out composition classes"),
            ("IID cell", "right", "number", "Per-cell accuracy, IID"),
            ("OOD cell", "right", "number", "Per-cell accuracy, OOD; cell chance = 4%"),
            ("IID D4 only", "right", "number", "Exact match on D4-only IID subset"),
            ("IID pure trans.", "right", "number", "Exact match on pure-translation IID subset"),
        ),
        "rows": trs,
    }


def build_colouring_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_valid = max(r["valid_rate"] for r in rows)
    trs = []
    for r in rows:
        trs.append(
            {
                "kind": r["kind"],
                "cells": [
                    cell(colour_row_label(r), colour_row_label(r), cls="left"),
                    cell(colour_kind_label(r), colour_kind_label(r), cls="left muted-cell"),
                    cell(fmt_int(r["params"]), r["params"]),
                    cell(fmt_pct(r["valid_rate"]), r["valid_rate"], strong=(r["valid_rate"] == best_valid)),
                    cell(fmt_flops(r["mean_inference_flops"]), r["mean_inference_flops"]),
                    cell(fmt_trace(r["mean_trace_len"]), (r["mean_trace_len"] if r["mean_trace_len"] is not None else -1.0)),
                ],
            }
        )
    return {
        "id": "table-colouring",
        "number": "Table 4",
        "caption": "Experiment 2 — graph-colouring validity and mean inference cost (n = 1,000 test graphs; 10 trained conditions, 14 evaluation rows).",
        "note": (
            "CoT T=32 and T=64 are identical because the model emits its answer marker before the budget binds (mean trace "
            "length 22.8 tokens). Direct conditions emit six colour tokens with no trace. Source: results/default/summary.json → coloring.rows."
        ),
        "sortable": True,
        "headers": table_headers(
            ("Condition", "left", "text", "Model condition and budget"),
            ("Kind / budget", "left", "text", "Training kind and evaluation budget"),
            ("Params", "right", "number", "Parameter count"),
            ("Validity", "right", "number", "Greedy constrained validity rate"),
            ("Mean inf. FLOPs", "right", "number", "Mean analytic inference FLOPs per graph"),
            ("Mean trace len", "right", "number", "Mean generated CoT trace tokens; — for direct models"),
        ),
        "rows": trs,
    }


def build_cost_table(targets: dict[str, Any]) -> dict[str, Any]:
    trs = []
    for key, label in (("50pct", "50%"), ("80pct", "80%")):
        t = targets[key]
        looped = t["looped"]
        std_c = t["std_c"]
        cot = t["cot"]
        ratios = t["ratios"]
        trs.append(
            {
                "kind": "mixed",
                "cells": [
                    cell(label, t["target"], cls="left"),
                    cell(fmt_flops(looped["flops"]), looped["flops"]),
                    cell(fmt_flops(std_c["flops"]), std_c["flops"]),
                    cell(fmt_flops(cot["flops"]), cot["flops"]),
                    cell(fmt_ratio(ratios["cot_over_looped_flops_ratio"]), ratios["cot_over_looped_flops_ratio"], strong=True),
                    cell(fmt_ratio(ratios["cot_over_std_c_flops_ratio"]), ratios["cot_over_std_c_flops_ratio"], strong=True),
                ],
            }
        )
    return {
        "id": "table-cost",
        "number": "Table 5",
        "caption": "Experiment 2 — analytic inference FLOPs required to reach a target validity, with CoT-to-direct cost ratios.",
        "note": (
            "Interpolation uses linear validity against log₁₀(FLOPs) between evaluated configurations; nothing is extrapolated. "
            "At 50%, direct methods already exceed the target at their lowest evaluated compute, so 8.691M is a boundary value. "
            "At 80%, all three values are interpolated (Looped R1→R2, Std_c R1→R2, CoT T=8→T=16). Ratios > 1 mean CoT used more "
            "FLOPs. Analytic matmul counts, no KV cache; not wall-clock or energy. Source: summary.json → coloring.cost_interpolation."
        ),
        "sortable": False,
        "headers": table_headers(
            ("Target validity", "left", "text", "Target greedy validity rate"),
            ("Looped FLOPs", "right", "number", "Interpolated Looped inference FLOPs"),
            ("Std_c FLOPs", "right", "number", "Interpolated compute-matched Std_c inference FLOPs"),
            ("CoT FLOPs", "right", "number", "Interpolated CoT inference FLOPs"),
            ("CoT / Looped", "right", "number", "CoT FLOPs divided by Looped FLOPs"),
            ("CoT / Std_c", "right", "number", "CoT FLOPs divided by Std_c FLOPs"),
        ),
        "rows": trs,
    }


def build_diversity_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_unique = max(r["unique_valid_mean_given_valid"] for r in rows)
    trs = []
    for r in rows:
        trs.append(
            {
                "kind": r["kind"],
                "cells": [
                    cell(side_row_label(r), side_row_label(r), cls="left"),
                    cell(f"{r['raw_valid_rate']:.3f}", r["raw_valid_rate"]),
                    cell(fmt_pct(r["frac_graphs_reached_target"]), r["frac_graphs_reached_target"]),
                    cell(
                        f"{r['unique_valid_mean_given_valid']:.2f}",
                        r["unique_valid_mean_given_valid"],
                        strong=(r["unique_valid_mean_given_valid"] == best_unique),
                    ),
                    cell(f"{r['coverage_mean_given_valid']:.3f}", r["coverage_mean_given_valid"]),
                    cell(f"{r['entropy_norm_mean_given_valid']:.3f}", r["entropy_norm_mean_given_valid"]),
                    cell(fmt_flops(r["mean_inference_flops"]), r["mean_inference_flops"]),
                ],
            }
        )
    return {
        "id": "table-diversity",
        "number": "Table 6",
        "caption": "Experiment 3 — sampling diversity under the fixed-valid-sample protocol (200 graphs × 64 samples, T = 1.0, K = 8).",
        "note": (
            "Raw validity is measured over all 64 draws. Reach-K is the fraction of graphs with at least K = 8 valid samples. "
            "Unique valid, coverage and normalised entropy are conditional means over graphs with at least one valid sample; "
            "graphs with fewer than K valid draws contribute fewer samples. Each row uses its own deterministic sampling seed. "
            "Source: results/default/summary.json → side_tests.diversity_rows."
        ),
        "sortable": True,
        "headers": table_headers(
            ("Row", "left", "text", "Condition or CoT budget"),
            ("Raw valid", "right", "number", "Raw valid rate over all 64 samples"),
            ("Reach K=8", "right", "number", "Fraction of graphs collecting K=8 valid samples"),
            ("Unique valid", "right", "number", "Mean distinct valid colourings among collected valid samples (≤K)"),
            ("Coverage", "right", "number", "Mean fraction of the graph's canonical solutions covered"),
            ("Norm. entropy", "right", "number", "Mean Shannon entropy normalised by log(min(K, canonical total))"),
            ("Mean inf. FLOPs", "right", "number", "Mean analytic inference FLOPs per graph"),
        ),
        "rows": trs,
    }


def build_probe_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_auroc = max(r["validity_auroc"] for r in rows)
    trs = []
    for r in rows:
        trs.append(
            {
                "kind": r["kind"],
                "cells": [
                    cell(side_row_label(r), side_row_label(r), cls="left"),
                    cell(
                        f"{r['validity_auroc']:.3f}",
                        r["validity_auroc"],
                        strong=(abs(r["validity_auroc"] - best_auroc) < 1e-12),
                    ),
                    cell(f"{r['validity_accuracy']:.3f}", r["validity_accuracy"]),
                    cell(f"{r['violated_edge_macro_ap']:.3f}", r["violated_edge_macro_ap"]),
                ],
            }
        )
    return {
        "id": "table-probes",
        "number": "Table 7",
        "caption": "Experiment 3 — toy linear probes on controlled candidate colourings (3,223 candidates: 2,249 train / 974 test; graph-level split).",
        "note": (
            "Candidates are six valid colour permutations plus invalid single-vertex recolorings; classes are not balanced "
            "(about 37% valid). Features are final-layer hidden states after the complete candidate answer. CoT probes use "
            "oracle-trace prefixes, not model-generated traces. These are not internal loop-state probes, online monitors or "
            "safety evaluations. Source: results/default/summary.json → side_tests.probe_rows."
        ),
        "sortable": True,
        "headers": table_headers(
            ("Row", "left", "text", "Condition or CoT budget"),
            ("Validity AUROC", "right", "number", "AUROC for predicting candidate validity"),
            ("Validity accuracy", "right", "number", "Accuracy for predicting candidate validity"),
            ("Violated-edge macro AP", "right", "number", "Macro average precision across violated-edge probes (15 edges)"),
        ),
        "rows": trs,
    }


# ---------------------------------------------------------------------------
# Plotly figure builders (Python side). JS re-themes colours for dark mode.
# ---------------------------------------------------------------------------


def axis(title: str, **extra: Any) -> dict[str, Any]:
    d = {
        "title": {"text": title, "font": {"size": 11.5, "color": PALETTE["ink2"]}},
        "gridcolor": PALETTE["grid"],
        "zerolinecolor": PALETTE["grid"],
        "linecolor": PALETTE["rule_strong"],
        "tickfont": {"size": 10.5, "color": PALETTE["muted"]},
        "automargin": True,
    }
    d.update(extra)
    return d


def log_axis(title: str, lo: float, hi: float, tickvals: list[float], ticktext: list[str]) -> dict[str, Any]:
    """A tidy log x-axis: explicit ticks, no minor-tick label clutter.

    Note: annotations and shapes on a Plotly log axis use data coordinates for shapes,
    while annotation x positions must be supplied in log10 space (see callers).
    """
    return axis(
        title,
        type="log",
        range=[math.log10(lo), math.log10(hi)],
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        minor={"showgrid": False, "ticks": ""},
    )


def base_layout(**overrides: Any) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "autosize": True,
        "font": {"family": "Segoe UI, system-ui, sans-serif", "size": 12, "color": PALETTE["ink"]},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 64, "r": 22, "t": 18, "b": 72},
        "hovermode": "closest",
        "hoverlabel": {
            "bgcolor": PALETTE["card"],
            "bordercolor": PALETTE["rule_strong"],
            "font": {"family": "Segoe UI, system-ui, sans-serif", "size": 12, "color": PALETTE["ink"]},
        },
        "legend": {
            "orientation": "h",
            "x": 0.0,
            "y": -0.24,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 11, "color": PALETTE["ink2"]},
            "bgcolor": "rgba(0,0,0,0)",
        },
        "colorway": [PALETTE["looped"], PALETTE["std_c"], PALETTE["std_p"], PALETTE["cot"]],
    }
    layout.update(overrides)
    return layout


def annotation(text: str, x: Any, y: Any, **extra: Any) -> dict[str, Any]:
    d = {
        "x": x,
        "y": y,
        "text": text,
        "showarrow": False,
        "font": {"size": 10.8, "color": PALETTE["muted"], "family": "Segoe UI, system-ui, sans-serif"},
        "bgcolor": "rgba(0,0,0,0)",
    }
    d.update(extra)
    return d


def theme_marker(size: int = 9, symbol: str = "circle") -> dict[str, Any]:
    return {"size": size, "symbol": symbol, "line": {"width": 1.5, "color": PALETTE["card"]}}


def fig_geometry(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """metric: 'iid_exact' or 'ood_exact'."""
    is_iid = metric == "iid_exact"
    fig = go.Figure()
    for kind in ("looped", "std_c"):
        pts = sorted(
            [r for r in rows if r["kind"] == kind],
            key=lambda r: r["iid_mean_flops"],
        )
        xs = [r["iid_mean_flops"] for r in pts]
        ys = [100.0 * r[metric] for r in pts]
        cd = [
            [
                geom_row_label(r),
                fmt_flops(r["iid_mean_flops"]),
                fmt_pct(r["iid_exact"]),
                fmt_pct(r["ood_exact"]),
            ]
            for r in pts
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=KIND_LABEL[kind],
                meta={"role": kind},
                line={"width": 2.2, "color": PALETTE[kind]},
                marker=theme_marker(9, KIND_SYMBOL[kind]),
                customdata=cd,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Mean inf. FLOPs: %{customdata[1]}"
                    "<br>IID exact: %{customdata[2]}<br>OOD exact: %{customdata[3]}<extra></extra>"
                ),
            )
        )
    for kind in ("std_p", "cot"):
        pts = [r for r in rows if r["kind"] == kind]
        xs = [r["iid_mean_flops"] for r in pts]
        ys = [100.0 * r[metric] for r in pts]
        cd = [
            [geom_row_label(r), fmt_flops(r["iid_mean_flops"]), fmt_pct(r["iid_exact"]), fmt_pct(r["ood_exact"])]
            for r in pts
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name=KIND_LABEL[kind],
                meta={"role": kind},
                marker=theme_marker(11, KIND_SYMBOL[kind]),
                customdata=cd,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Mean inf. FLOPs: %{customdata[1]}"
                    "<br>IID exact: %{customdata[2]}<br>OOD exact: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    y_title = "IID exact match (%)" if is_iid else "OOD exact match (%)"
    yaxis_extra: dict[str, Any] = {"range": [0, 104] if is_iid else [0, 2.35], "dtick": 20 if is_iid else 0.5}
    if not is_iid:
        yaxis_extra["ticksuffix"] = "%"
    if is_iid:
        # Label the outlier and the two single points; the full table carries every value.
        # Annotations on a log axis are positioned in log10(x) (see log_axis docstring).
        lookup_iid = {geom_row_label(r): r for r in rows}
        r8 = lookup_iid["Looped R8"]
        fig.add_annotation(
            annotation(
                "Looped R8 (underfit)",
                math_log10(r8["iid_mean_flops"]),
                100.0 * r8["iid_exact"],
                xshift=11,
                yshift=-5,
                xanchor="left",
            )
        )
        sp = lookup_iid["Std_p (param-matched)"]
        fig.add_annotation(annotation("Std_p", math_log10(sp["iid_mean_flops"]), 100.0 * sp["iid_exact"], yshift=20))
        ct = lookup_iid["CoT Std_c R8"]
        fig.add_annotation(annotation("CoT", math_log10(ct["iid_mean_flops"]), 100.0 * ct["iid_exact"], xshift=-6, yshift=-22))
    else:
        r4 = [r for r in rows if r["kind"] == "looped" and r["loops"] == 4][0]
        fig.add_annotation(
            annotation(
                "Looped R4",
                math_log10(r4["iid_mean_flops"]),
                100.0 * r4["ood_exact"],
                yshift=18,
            )
        )
    fig.update_layout(
        **base_layout(
            height=405,
            margin={"l": 62, "r": 22, "t": 24, "b": 78},
            xaxis=log_axis(
                "Mean inference FLOPs per example (log scale)",
                3.2e6,
                1.5e8,
                [4e6, 1e7, 2.5e7, 7e7, 1.4e8],
                ["4M", "10M", "25M", "70M", "140M"],
            ),
            yaxis=axis(y_title, **yaxis_extra),
        )
    )
    return fig.to_plotly_json()


def math_log10(x: float) -> float:
    return math.log10(x)


def fig_colouring(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fig = go.Figure()
    for kind in ("looped", "std_c"):
        pts = sorted([r for r in rows if r["kind"] == kind], key=lambda r: r["mean_inference_flops"])
        xs = [r["mean_inference_flops"] for r in pts]
        ys = [100.0 * r["valid_rate"] for r in pts]
        cd = [
            [colour_row_label(r), fmt_flops(r["mean_inference_flops"]), fmt_pct(r["valid_rate"]), "—"]
            for r in pts
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=KIND_LABEL[kind],
                meta={"role": kind},
                line={"width": 2.2, "color": PALETTE[kind]},
                marker=theme_marker(9, KIND_SYMBOL[kind]),
                customdata=cd,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Mean inf. FLOPs: %{customdata[1]}"
                    "<br>Validity: %{customdata[2]}<br>Mean trace len: %{customdata[3]}<extra></extra>"
                ),
            )
        )
    for kind in ("std_p", "cot"):
        pts = [r for r in rows if r["kind"] == kind and (r["budget"] in (None, 0, 8, 16, 32))]
        pts = sorted(pts, key=lambda r: (r["budget"] if r["budget"] is not None else -1))
        xs = [r["mean_inference_flops"] for r in pts]
        ys = [100.0 * r["valid_rate"] for r in pts]
        cd = [
            [
                colour_row_label(r),
                fmt_flops(r["mean_inference_flops"]),
                fmt_pct(r["valid_rate"]),
                fmt_trace(r["mean_trace_len"]),
            ]
            for r in pts
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers" if kind == "std_p" else "lines+markers",
                name=KIND_LABEL[kind],
                meta={"role": kind},
                line={"width": 2.0, "color": PALETTE[kind], "dash": "dot"},
                marker=theme_marker(11 if kind == "std_p" else 10, KIND_SYMBOL[kind]),
                customdata=cd,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Mean inf. FLOPs: %{customdata[1]}"
                    "<br>Validity: %{customdata[2]}<br>Mean trace len: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    # Validity targets (shapes use data coordinates on log axes) and annotations
    # (which are positioned in log10(x) for Plotly's log axis; see log_axis).
    for yv, label in ((50, "50% target"), (80, "80% target")):
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=6.3e6,
            x1=9.2e8,
            y0=yv,
            y1=yv,
            line={"color": PALETTE["rule_strong"], "width": 1.2, "dash": "dash"},
        )
        fig.add_annotation(annotation(label, math_log10(8.9e8), yv + 2.4, xanchor="right"))
    cot_lookup = {r["budget"]: r for r in rows if r["kind"] == "cot"}
    offsets = {0: (-12, -20), 8: (12, -20), 16: (-16, 14), 32: (-28, 14)}
    for budget, (dx, dy) in offsets.items():
        r = cot_lookup[budget]
        fig.add_annotation(
            annotation(
                f"T={budget}",
                math_log10(r["mean_inference_flops"]),
                100.0 * r["valid_rate"],
                xshift=dx,
                yshift=dy,
                xanchor="left" if dx > 0 else "right",
            )
        )
    fig.update_layout(
        **base_layout(
            height=455,
            margin={"l": 62, "r": 26, "t": 24, "b": 78},
            xaxis=log_axis(
                "Mean inference FLOPs per graph (log scale)",
                6.0e6,
                1.05e9,
                [7e6, 1e7, 3e7, 1e8, 3e8, 6e8, 1e9],
                ["7M", "10M", "30M", "100M", "300M", "600M", "1B"],
            ),
            yaxis=axis("Validity (%)", range=[40, 104], dtick=10, ticksuffix="%"),
        )
    )
    return fig.to_plotly_json()


def fig_cost(targets: dict[str, Any]) -> dict[str, Any]:
    order = [
        ("50pct", "50%", "Looped", "looped"),
        ("50pct", "50%", "Std_c", "std_c"),
        ("50pct", "50%", "CoT", "cot"),
        ("80pct", "80%", "Looped", "looped"),
        ("80pct", "80%", "Std_c", "std_c"),
        ("80pct", "80%", "CoT", "cot"),
    ]
    xs, ys, roles, colors, texts, custom = [], [], [], [], [], []
    for key, target, model, role in order:
        t = targets[key]
        bucket = {"Looped": t["looped"], "Std_c": t["std_c"], "CoT": t["cot"]}[model]
        fl = bucket["flops"]
        ratio_loop = t["ratios"]["cot_over_looped_flops_ratio"]
        ratio_std = t["ratios"]["cot_over_std_c_flops_ratio"]
        xs.append(fl)
        ys.append(f"{target} · {model}")
        roles.append(role)
        colors.append(PALETTE[role])
        texts.append(fmt_flops(fl, 2))
        method = {
            "lowest_compute_point": "lowest evaluated compute boundary",
            "linear_validity_vs_log10_flops": "interpolated in validity vs log₁₀(FLOPs)",
        }.get(bucket.get("method", ""), "")
        note = f"{method} · CoT/Looped {ratio_loop:.2f}× · CoT/Std_c {ratio_std:.2f}×"
        custom.append([target, model, fmt_flops(fl), note])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            meta={"point_roles": roles},
            marker={"size": 14, "color": colors, "line": {"width": 1.5, "color": PALETTE["card"]}},
            text=texts,
            textposition="middle right",
            textfont={"size": 11.5, "color": PALETTE["ink2"], "family": "Segoe UI, system-ui, sans-serif"},
            customdata=custom,
            hovertemplate="<b>%{customdata[0]} validity · %{customdata[1]}</b><br>%{customdata[2]} FLOPs<br>%{customdata[3]}<extra></extra>",
            showlegend=False,
        )
    )
    # Legend proxies for the three model kinds.
    for role in ("looped", "std_c", "cot"):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name={"looped": "Looped", "std_c": "Std_c", "cot": "CoT"}[role],
                meta={"role": role},
                marker=theme_marker(10, "circle"),
                hoverinfo="skip",
            )
        )
    fig.add_shape(
        type="line",
        xref="paper",
        yref="y",
        x0=0,
        x1=1,
        y0=2.5,
        y1=2.5,
        line={"color": PALETTE["grid"], "width": 1.2},
    )
    fig.update_layout(
        **base_layout(
            height=350,
            margin={"l": 118, "r": 30, "t": 16, "b": 66},
            showlegend=True,
            legend={"orientation": "h", "x": 0.0, "y": -0.24, "xanchor": "left", "yanchor": "top", "font": {"size": 11}},
            xaxis=log_axis(
                "Analytic inference FLOPs at matched validity (log scale)",
                5.8e6,
                4.0e9,
                [1e7, 1e8, 1e9],
                ["10M", "100M", "1B"],
            ),
            yaxis=axis("", type="category", gridcolor="rgba(0,0,0,0)", automargin=True),
        )
    )
    return fig.to_plotly_json()


def fig_diversity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fig = go.Figure()
    positions = {
        "L1": "top center",
        "L2": "bottom center",
        "L4": "top center",
        "L8": "middle right",
        "P": "top center",
        "C8": "bottom center",
        "T0": "top center",
        "T8": "bottom center",
        "T16": "bottom center",
        "T32": "top center",
        "T64": None,
    }
    for kind in ("looped", "std_c", "std_p", "cot"):
        pts = [r for r in rows if r["kind"] == kind]
        xs = [100.0 * r["raw_valid_rate"] for r in pts]
        ys = [r["unique_valid_mean_given_valid"] for r in pts]
        sizes = [10.0 + (r["coverage_mean_given_valid"] - 0.28) / (0.66 - 0.28) * 15.0 for r in pts]
        codes = [side_short_code(r) for r in pts]
        texts = [code if positions.get(code) else "" for code in codes]
        tpos = [positions.get(code) or "top center" for code in codes]
        cd = [
            [
                side_row_label(r),
                f"{r['raw_valid_rate']:.3f}",
                f"{r['unique_valid_mean_given_valid']:.2f}",
                f"{r['coverage_mean_given_valid']:.3f}",
                f"{r['entropy_norm_mean_given_valid']:.3f}",
                fmt_pct(r["frac_graphs_reached_target"]),
            ]
            for r in pts
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=KIND_LABEL[kind],
                meta={"role": kind},
                marker={"size": sizes, "color": PALETTE[kind], "line": {"width": 1.5, "color": PALETTE["card"]}, "opacity": 0.92},
                text=texts,
                textposition=tpos,
                textfont={"size": 10.5, "color": PALETTE["ink2"], "family": "Segoe UI, system-ui, sans-serif"},
                customdata=cd,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Raw validity: %{customdata[1]}"
                    "<br>Reach K=8: %{customdata[5]}<br>Conditional unique valid: %{customdata[2]}"
                    "<br>Coverage: %{customdata[3]}<br>Norm. entropy: %{customdata[4]}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        **base_layout(
            height=465,
            margin={"l": 64, "r": 24, "t": 22, "b": 82},
            xaxis=axis("Raw validity rate (%)", range=[28, 105], dtick=10, ticksuffix="%"),
            yaxis=axis("Conditional unique valid colourings (mean, given ≥1 valid)", range=[0.9, 2.72], dtick=0.25),
        )
    )
    return fig.to_plotly_json()


def fig_probes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fig = go.Figure()
    order_labels = [side_row_label(r) for r in rows]
    for kind in ("looped", "std_p", "std_c", "cot"):
        pts = [r for r in rows if r["kind"] == kind]
        ys = [side_row_label(r) for r in pts]
        xs = [r["validity_auroc"] for r in pts]
        cd = [
            [
                side_row_label_with_kind(r),
                f"{r['validity_auroc']:.3f}",
                f"{r['validity_accuracy']:.3f}",
                f"{r['violated_edge_macro_ap']:.3f}",
            ]
            for r in pts
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=KIND_LABEL[kind],
                meta={"role": kind},
                marker=theme_marker(11, KIND_SYMBOL[kind]),
                text=[f"{x:.3f}" for x in xs],
                textposition="middle right",
                textfont={"size": 10.5, "color": PALETTE["muted"], "family": "Segoe UI, system-ui, sans-serif"},
                customdata=cd,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Validity AUROC: %{customdata[1]}"
                    "<br>Validity accuracy: %{customdata[2]}<br>Violated-edge macro AP: %{customdata[3]}<extra></extra>"
                ),
            )
        )
    fig.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=0.5,
        x1=0.5,
        y0=0,
        y1=1,
        line={"color": PALETTE["rule_strong"], "width": 1.3, "dash": "dash"},
    )
    fig.add_annotation(annotation("chance (AUROC 0.5)", 0.503, 1.0, xanchor="left", yanchor="bottom", yref="paper"))
    fig.update_layout(
        **base_layout(
            height=450,
            margin={"l": 118, "r": 56, "t": 20, "b": 76},
            xaxis=axis("Validity AUROC", range=[0.45, 0.82], dtick=0.05),
            yaxis=axis("", type="category", categoryorder="array", categoryarray=list(reversed(order_labels)), gridcolor="rgba(0,0,0,0)"),
        )
    )
    return fig.to_plotly_json()


# ---------------------------------------------------------------------------
# Fallback tables (accessible data behind every Plotly figure)
# ---------------------------------------------------------------------------


def fallback_table(columns: list[str], rows: list[list[str]]) -> dict[str, Any]:
    return {"columns": columns, "rows": rows}


def build_fallbacks(summary: dict[str, Any]) -> dict[str, Any]:
    geo = summary["geometry"]["rows"]
    col = summary["coloring"]["rows"]
    div = summary["side_tests"]["diversity_rows"]
    prb = summary["side_tests"]["probe_rows"]
    targets = summary["coloring"]["cost_interpolation"]["targets"]

    geo_rows = [
        [
            geom_row_label(r),
            fmt_int(r["params"]),
            fmt_flops(r["iid_mean_flops"]),
            fmt_pct(r["iid_exact"]),
            fmt_pct(r["ood_exact"]),
        ]
        for r in geo
    ]
    col_rows = [
        [
            colour_row_label(r),
            colour_kind_label(r),
            fmt_pct(r["valid_rate"]),
            fmt_flops(r["mean_inference_flops"]),
            fmt_trace(r["mean_trace_len"]),
        ]
        for r in col
    ]
    cost_rows = []
    for key, label in (("50pct", "50%"), ("80pct", "80%")):
        t = targets[key]
        cost_rows.append(
            [
                label,
                fmt_flops(t["looped"]["flops"]),
                fmt_flops(t["std_c"]["flops"]),
                fmt_flops(t["cot"]["flops"]),
                fmt_ratio(t["ratios"]["cot_over_looped_flops_ratio"]),
                fmt_ratio(t["ratios"]["cot_over_std_c_flops_ratio"]),
            ]
        )
    div_rows = [
        [
            side_row_label(r),
            f"{r['raw_valid_rate']:.3f}",
            fmt_pct(r["frac_graphs_reached_target"]),
            f"{r['unique_valid_mean_given_valid']:.2f}",
            f"{r['coverage_mean_given_valid']:.3f}",
            f"{r['entropy_norm_mean_given_valid']:.3f}",
        ]
        for r in div
    ]
    prb_rows = [
        [
            side_row_label(r),
            f"{r['validity_auroc']:.3f}",
            f"{r['validity_accuracy']:.3f}",
            f"{r['violated_edge_macro_ap']:.3f}",
        ]
        for r in prb
    ]
    return {
        "fig-geometry-iid": fallback_table(
            ["Condition", "Params", "Mean inf. FLOPs", "IID exact", "OOD exact"], geo_rows
        ),
        "fig-geometry-ood": fallback_table(
            ["Condition", "Params", "Mean inf. FLOPs", "IID exact", "OOD exact"], geo_rows
        ),
        "fig-coloring": fallback_table(
            ["Condition", "Kind / budget", "Validity", "Mean inf. FLOPs", "Mean trace len"], col_rows
        ),
        "fig-cost": fallback_table(
            ["Target", "Looped FLOPs", "Std_c FLOPs", "CoT FLOPs", "CoT / Looped", "CoT / Std_c"], cost_rows
        ),
        "fig-diversity": fallback_table(
            ["Row", "Raw valid", "Reach K=8", "Unique valid", "Coverage", "Norm. entropy"], div_rows
        ),
        "fig-probes": fallback_table(
            ["Row", "Validity AUROC", "Validity accuracy", "Violated-edge macro AP"], prb_rows
        ),
    }


# ---------------------------------------------------------------------------
# Phase 2 integration: proof atlas and verified literature (partial pass)
# ---------------------------------------------------------------------------


class ManifestError(RuntimeError):
    """Raised when a supplied Phase 2 manifest or artifact is missing or malformed."""


class BuildError(RuntimeError):
    """Raised when the rendered paper fails an internal consistency check."""


PHASE2_HOOKS: dict[str, dict[str, str]] = {
    "theory": {
        "path": "phase2/theory/proofs.json",
        "status": "integrated",
        "description": "List of proof cards: id, kind, title, statement_latex, plain_summary, assumptions, proof_markdown, verification, widget_hint.",
    },
    "literature": {
        "path": "phase2/literature/references.json",
        "status": "integrated",
        "description": "20 verified reference entries with key, title, authors, year, venue, arxiv, url, relevance, verified.",
    },
    "results": {
        "path": "results/phase2/official/summary.json",
        "status": "integrated",
        "description": "Official 3-seed pointer-chasing results (summary.json + optional summary.md): headline/table data, per-k curves, HRT sweep, CoT budgets and costs.",
    },
    "replication": {
        "path": "results/phase2/replication/{replication_summary,kv_sensitivity}.json",
        "status": "integrated",
        "description": "3-seed colouring replication, diversity, toy probes and optimistic KV-cache cost sensitivity.",
    },
    "diagnostics": {
        "path": "results/phase2/official/diagnostics/<target>/{aggregate,examples}.json",
        "status": "integrated",
        "description": "Seed-0 loop-state diagnostics for five targets plus the processed trajectory-explorer payload.",
    },
    "lab_notebook": {
        "path": "phase2/LAB_NOTEBOOK.md",
        "status": "integrated",
        "description": "Chronological Phase 2 lab notebook rendered in §9.3 from manifest key lab_notebook.",
    },
    "stretch": {
        "path": "results/phase2/stretch/summary.json",
        "status": "exploratory",
        "description": "Supplied optional exploratory D4 group-word reduction stretch (single seed; not part of the official Phase 2 study).",
    },
}

OPTIONAL_PHASE2_KEYS = ("results", "replication", "diagnostics", "lab_notebook", "stretch")

PHASE3_HOOKS: dict[str, dict[str, str]] = {
    "theory": {
        "path": "phase3/theory/proofs_phase3.json",
        "status": "integrated-addendum",
        "description": "7-item Phase 3 theory addendum (same 9-field schema); checker D01–D08 8/8 passed.",
    },
    "cost": {
        "path": "results/phase3/cost/latency_summary.json + verification.json",
        "status": "integrated",
        "description": "Verified real KV-cached CoT decoding parity, single-stream CPU measured no-cache vs real KV-cached latency, analytic-vs-measured comparison, matched-validity ratios (quiet CPU rerun primary; schema v2).",
    },
    "monitoring": {
        "path": "results/phase3/monitoring/monitoring_summary.json + exp1_patching_pairs_s0.csv",
        "status": "integrated",
        "description": "Toy causal latent-state patching (3 models × t=1..3 × 3 seeds), CoT trace-corruption verifier and hidden probe, state-only probe baseline.",
    },
    "implicit": {
        "path": "results/phase3/implicit/summary.json",
        "status": "exploratory-negative",
        "description": "Single-seed exploratory implicit-depth (learned halting without k) pilot with mandatory scope caveats.",
    },
    "official": {
        "path": "results/phase3/official/summary.json",
        "status": "integrated",
        "description": "Official 3-seed clean-split + learned-halting run (7 conditions × 3 seeds; 21 runs; audited 0 issues); baseline, halting, compute, clean-vs-Phase-2 and explorer.",
    },
    "lab_notebook": {
        "path": "phase3/LAB_NOTEBOOK_PHASE3.md",
        "status": "integrated",
        "description": "Phase 3 continuation lab notebook rendered alongside the Phase 2 notebook in §10.3.",
    },
}

# Phase 3 theory addendum (7 items) uses the same schema/style, with its own groups,
# scope labels, caveats and widget cross-links.
THEORY3_GROUPS: list[dict[str, Any]] = [
    {
        "key": "p3-halting",
        "title": "Halting distributions & stopping rules",
        "dek": "Exact soft-halting algebra, the distinction between cumulative-pmf (Ponder-style) and per-step raw-hazard (BCE-style) threshold rules, and idealised target-stop halting.",
        "ids": ["P3-HALT-DIST", "P3-HALT-THRESHOLD", "P3-HAZARD-THRESHOLD", "P3-TARGET-STOP"],
    },
    {
        "key": "p3-cache-patch",
        "title": "Caching & latent patching",
        "dek": "Exact KV-cache equivalence for an untied causal decoder, and the idealised conditions under which a donor loop-state patch carries a target value.",
        "ids": ["P3-KV-EQUIV", "P3-PATCH"],
    },
    {
        "key": "p3-clean-split",
        "title": "Clean table-disjoint evaluation",
        "dek": "Universe/pool counts for unseen tables and the table-keyed memoriser baseline, including its conditional-label-balance caveat.",
        "ids": ["P3-CLEAN-SPLIT"],
    },
]

THEORY3_SCOPES: dict[str, tuple[str, str]] = {
    "P3-HALT-DIST": ("proof-only", "Proof-only general · finite instances D02, D03"),
    "P3-HALT-THRESHOLD": ("proof-only", "Proof-only general · rational checks D03"),
    "P3-HAZARD-THRESHOLD": ("proof-only", "Proof-only general · rational checks D08"),
    "P3-TARGET-STOP": ("exhaustive", "Exhaustive finite check D07 (m=3,4)"),
    "P3-KV-EQUIV": ("numerical", "Numerical spot checks D04 (not a proof)"),
    "P3-PATCH": ("abstract", "Abstract finite simulation D05"),
    "P3-CLEAN-SPLIT": ("exact", "Exact finite checks D06"),
}

THEORY3_CAVEATS: dict[str, str] = {
    "P3-HALT-DIST": (
        "Part (v) is a stylised linear expected-loop penalty LP, not the empirical Ponder objective "
        "(mixture_CE + βE_p[t] + aux·loop_CE, whose mixture CE is nonlinear in p), so no β-monotonicity "
        "is guaranteed for empirical Ponder runs. Shared τ gives a mixture of products; only independent "
        "τ_i per observation gives a product of mixtures. Strict positivity excludes zero hazards and "
        "K=0 lies outside positive-horizon halting laws."
    ),
    "P3-HALT-THRESHOLD": (
        "This is cumulative-pmf thresholding (Ponder-style), τ = min{t : F_t ≥ θ}, not per-step raw-hazard "
        "thresholding (P3-HAZARD-THRESHOLD). Hard-halt and mixture predictions have no universal accuracy "
        "ordering; the theorem proves identities and exact counterexamples, not empirical calibration."
    ),
    "P3-HAZARD-THRESHOLD": (
        "Raw sigmoid hazards q_t are not an implied pmf; the rule halts at the first q_t ≥ θ with fallback T. "
        "It is not equivalent to cumulative-pmf thresholding (e.g. q=(0.3,0.3,0.3), θ=0.5 gives hazard "
        "fallback 3 vs cumulative-pmf 2). Do not apply cumulative-pmf identities to the BCE arm."
    ),
    "P3-TARGET-STOP": (
        "Idealised first-hitting oracle on a finite orbit, not an empirical halting law. K=0 (s=y) is a "
        "zero-loop convention with no representation in P3-HALT-DIST (T≥1); K=1 is the allowed boundary "
        "case (T=1, λ1=1), whereas K>1 boundary zeros violate strict positivity. D07 checks m=3,4 only; "
        "learned heads may stop early, late or never."
    ),
    "P3-KV-EQUIV": (
        "Lossless per-layer, per-head KV equivalence for an untied causal decoder-only Transformer with "
        "fixed absolute positions. D04 is a numerical spot check on a custom tiny NumPy model (no biases/"
        "dropout, unbatched, logits only), not the repository PyTorch model. It does not remove weight-shared "
        "loop passes per token; loop-aware caching, batched padding, compressed caches and approximate "
        "attention are out of scope."
    ),
    "P3-PATCH": (
        "Idealised latent patching requires the recipient transition to hold for every state z in Z at "
        "loops u≥t (including donor and patched-reachable states). A real Transformer re-attends to prompt "
        "tokens, recomputes K/V every loop and patches only the query residual, so empirical mismatch is "
        "informative about carry/context, not a contradiction; D05 enumerates abstract maps only."
    ),
    "P3-CLEAN-SPLIT": (
        "The 1/6 chance bound for a table-keyed memoriser requires targets uniform conditional on (s,k); "
        "the actual Phase 3 split is uniform-table + k-balanced, not conditionally label-balanced, so 1/6 "
        "is not exact chance for actual k≥2 splits. 46,656 tables and 279,936K are universe/product counts, "
        "not sampled 12k/2k dataset sizes; disjointness removes table recall but neither guarantees nor "
        "forbids learning an algorithm."
    ),
}

WIDGET_LINKS_P3: dict[str, dict[str, str | None]] = {
    "halting-hazard-explorer": {
        "href": None,
        "title": None,
        "note": "No standalone hazard-algebra widget is built in this atlas; the halting identities are stated here and checked in D02/D03. §7.2 reports official learned-halting results and the interactive halting/compute explorer.",
    },
    "halting-threshold-slider": {
        "href": None,
        "title": None,
        "note": "No standalone cumulative-pmf threshold slider is built in this atlas; the monotonicity identities and exact counterexamples are checked in D03.",
    },
    "hazard-threshold-vs-cumulative": {
        "href": None,
        "title": None,
        "note": "No dedicated hazard-vs-cumulative comparator is built in this atlas; the non-equivalence example is stated here and checked in D08.",
    },
    "target-stop-orbit": {
        "href": "#exhibit-pointer",
        "title": "Exhibit 3 · Pointer-chasing lab",
        "note": "Edit a 6-node map and step through its orbit; the lab illustrates first hitting times that motivate P3-TARGET-STOP (not a learned halting model).",
    },
    "kv-cache-step-through": {
        "href": "#p3-cost-explorer",
        "title": "§7.3 Real-cost lab · measured vs analytic KV cache",
        "note": "Compare verified real KV-cached decoding latency with no-cache and analytic FLOPs across budgets; P3-KV-EQUIV's own scope is an untied causal model verified numerically in D04.",
    },
    "latent-patch-orbit": {
        "href": "#p3-patch-explorer",
        "title": "§7.4 Causal monitoring · latent-patch explorer",
        "note": "Inspect empirical donor-patch outcomes and seed-0 informative pair examples; P3-PATCH is the idealised all-states condition, not a claim that real Transformer patching satisfies it.",
    },
    "clean-split-counters": {
        "href": "#sec-7-2",
        "title": "§7.2 Clean-split design & learned halting",
        "note": "Table pools, split counts, official tables and the interactive halting/compute explorer; the clean-split caveat explains why 1/6 is not exact chance for actual k≥2 splits.",
    },
}

# Theme grouping for the 19 theory items. Order follows phase2/theory/proofs.json.
THEORY_GROUPS: list[dict[str, Any]] = [
    {
        "key": "unroll",
        "title": "Unrolling, parameters & compute",
        "dek": "What weight tying changes and what it leaves unchanged: the computation graph, the parameter budget, and the forward block-pass FLOPs.",
        "ids": ["THM-UNROLL", "COR-UNROLL-PARAMS", "PROP-UNROLL-FLOPS"],
    },
    {
        "key": "dynamics",
        "title": "Finite dynamics & pointer chasing",
        "dek": "Orbits of finite self-maps, permutation cycle structure, and the gap between an idealised lookup register and a finite-weight softmax Transformer.",
        "ids": ["THM-FINITE-ORBIT", "COR-FINITE-PERM", "PROP-LOOKUP", "LEM-SOFTMAX-LOOKUP"],
    },
    {
        "key": "contraction",
        "title": "Contraction & fixed points",
        "dek": "When a step-independent map shrinks distances: unique fixed points, geometric error bounds, tolerance and perturbation estimates, and the finite-state collapse.",
        "ids": ["LEM-CONTRACTION", "COR-CONTRACTION-BOUNDS", "COR-CONTRACTION-FINITE"],
    },
    {
        "key": "cost",
        "title": "Cost accounting",
        "dek": "Analytic no-cache and optimistic cached FLOPs, plus block-pass counts comparing latent loops with explicit chain-of-thought tokens.",
        "ids": ["PROP-COST-FORWARD", "PROP-COST-KV", "PROP-COST-BLOCKPASS"],
    },
    {
        "key": "diversity",
        "title": "Diversity & entropy",
        "dek": "Finite-sample occupancy under the fixed-valid protocol, normalisation bounds, and an exact counterexample showing how conditional diversity can rank models oppositely to valid-solution production.",
        "ids": ["PROP-OCCUPANCY", "PROP-ENTROPY-NORM", "PROP-DIVERSITY-RANKING"],
    },
    {
        "key": "geometry",
        "title": "Geometry & the D4 group",
        "dek": "The dihedral group and its semidirect product with translations, uniqueness of a transform from three coloured non-collinear points, and the 7 / 28 / 196 class count behind the IID and OOD splits.",
        "ids": ["THM-D4-GROUP", "LEM-ISO-UNIQUE", "PROP-GEOMETRY-CLASSES"],
    },
]

# Short, explicit verification-scope labels. The full exact `verification` text is
# always shown verbatim in each card. These labels only aid scanning and never upgrade
# a general (proof-only) statement to "machine-checked".
THEORY_SCOPES: dict[str, tuple[str, str]] = {
    "THM-UNROLL": ("proof-only", "Proof-only general · finite instance C02"),
    "COR-UNROLL-PARAMS": ("exact", "Exact finite checks C03"),
    "PROP-UNROLL-FLOPS": ("exact", "Exact finite checks C04"),
    "THM-FINITE-ORBIT": ("exhaustive", "Exhaustive finite check C05"),
    "COR-FINITE-PERM": ("exhaustive", "Exhaustive finite check C06"),
    "PROP-LOOKUP": ("abstract", "Abstract finite simulation C07"),
    "LEM-SOFTMAX-LOOKUP": ("numerical", "Numerical spot checks C08 (not a proof)"),
    "LEM-CONTRACTION": ("numerical", "Numerical spot checks C09 (not a proof)"),
    "COR-CONTRACTION-BOUNDS": ("numerical", "Numerical spot checks C09 (not a proof)"),
    "COR-CONTRACTION-FINITE": ("exhaustive", "Exhaustive finite check C10"),
    "PROP-COST-FORWARD": ("exact", "Exact finite checks C11"),
    "PROP-COST-KV": ("exact", "Exact finite checks C12"),
    "PROP-COST-BLOCKPASS": ("exact", "Exact finite checks C13"),
    "PROP-OCCUPANCY": ("exact", "Exact finite-protocol checks C14"),
    "PROP-ENTROPY-NORM": ("exact", "Exact finite checks C15"),
    "PROP-DIVERSITY-RANKING": ("exact", "Exact-rational counterexample check C16"),
    "THM-D4-GROUP": ("exhaustive", "Exhaustive finite check C17"),
    "LEM-ISO-UNIQUE": ("exhaustive", "Exhaustive finite check C18"),
    "PROP-GEOMETRY-CLASSES": ("exhaustive", "Exhaustive finite check C19"),
}

SCOPE_KEY_LABEL = {
    "proof-only": "Proof-only general (+ finite instance)",
    "exhaustive": "Exhaustive finite check",
    "exact": "Exact / arithmetic finite checks",
    "abstract": "Abstract finite simulation",
    "numerical": "Numerical spot checks (not proofs)",
}

# Visible caveats distilled from THEORY.md ("What this does not imply") and the
# word-carefully notes in phase2/theory/README.md. Kept next to the cards so a reader
# cannot mistake a proved finite/idealised statement for a claim about trained models.
THEORY_CAVEATS: dict[str, str] = {
    "THM-UNROLL": (
        "Equality is an identity of computation graphs for tied block weights. It does not claim looping improves "
        "accuracy, and the repository's Std_c baseline differs once loop embeddings are non-zero because it has no "
        "x + U_t input injection. Training dynamics and halting are untouched."
    ),
    "COR-UNROLL-PARAMS": (
        "The saving (R−1)P_blk − R·d is relative to the repository's untied baseline; relative to a step-conditioned "
        "untied unrolling it is (R−1)P_blk. The counting argument gives containment and an upper bound, not strict "
        "separation of function classes or a generalisation claim."
    ),
    "PROP-UNROLL-FLOPS": (
        "At equal width and loop count, block-pass FLOPs are identical to compute-matched untied depth. Looping buys no "
        "forward FLOP discount over Std_c; any accuracy benefit over compute-matched depth is an empirical or "
        "optimisation question, not a consequence of this proposition."
    ),
    "THM-FINITE-ORBIT": (
        "Applies to deterministic autonomous finite-state updates. Learned loop embeddings make the update "
        "time-dependent unless the step counter is included in the state, and a hidden-state cycle is not by itself a "
        "failure: the target f^t(s) is itself eventually periodic."
    ),
    "COR-FINITE-PERM": (
        "Only bijections have no tails (μ = 0 everywhere); general finite maps can have transients. The corollary does "
        "not say a trained Transformer learns a permutation or represents one in any particular basis."
    ),
    "PROP-LOOKUP": (
        "This is an idealised exact-lookup register machine, NOT a finite-weight softmax Transformer construction. "
        "The bound μ* ≤ m−1 puts every orbit on its own cycle by t ≥ m−1; it does not say every orbit visits every "
        "cycle. Trained pointer-chasing behaviour is not proved."
    ),
    "LEM-SOFTMAX-LOOKUP": (
        "A one-head readout bound conditional on an already-supplied scaled-logit margin Δ. With the repository's "
        "1/√d_h scaling, a raw inner-product gap β gives Δ = β/√d_h. It does not construct a full block, keep table "
        "rows readable across loops, overwrite the residual register, or bound multi-step error accumulation."
    ),
    "LEM-CONTRACTION": (
        "A step-independent contraction is a sufficient condition for convergence, not a description of trained "
        "loopers. Step embeddings make updates non-autonomous; residual streams, attention, LayerNorm and GELU can "
        "expand distances, and training does not constrain the block's Lipschitz constant."
    ),
    "COR-CONTRACTION-BOUNDS": (
        "The perturbation bound needs a uniform one-step defect and a step-independent contraction. Step-dependent "
        "blocks require a time-varying or explicit defect formulation; the bound is only as useful as the assumed "
        "L < 1 and defect size."
    ),
    "COR-CONTRACTION-FINITE": (
        "A strict contraction on a finite state space collapses to a single point. Non-contraction is necessary for a "
        "nonconstant finite-state update but does not force cycles: a non-contractive finite map can still have a "
        "unique attracting fixed point."
    ),
    "PROP-COST-FORWARD": (
        "Analytic matmul counts only—not wall-clock, energy, or production-LLM cost. The repository convention applies "
        "the LM head to all S positions; a last-position-only head would be cheaper, and the formula describes the "
        "implemented no-cache path, not every inference engine."
    ),
    "PROP-COST-KV": (
        "An optimistic arithmetic lower bound, not a measured speed-up: cache memory, bandwidth and kernel overhead are "
        "ignored, and the closed form covers consecutive tokens. Forced-marker CoT paths need their own token-feed "
        "accounting, and the illustrative cached ratio is not a universal ordering."
    ),
    "PROP-COST-BLOCKPASS": (
        "Block-pass parity is not FLOP parity: CoT calls run on longer contexts, and block-pass counts ignore "
        "attention's quadratic context term and the LM head's linear context term. No training-cost or wall-clock "
        "claim is made."
    ),
    "PROP-OCCUPANCY": (
        "Per-instance i.i.d. model; conditional metrics are conditioned on M ≥ 1, and Phase 1 averages over selected "
        "graphs with at least one valid sample rather than pooling draws or averaging zero-valid graphs as zero. The "
        "formulas do not assume uniform p or matched raw validity across rows."
    ),
    "PROP-ENTROPY-NORM": (
        "ln min(m, C) is a universal upper bound, not always attained: equality needs equal counts on the occupied "
        "categories (for full support, C | m). Normalised entropy depends on collected count m and C, so it is not "
        "directly comparable across rows with different collection profiles; the K = 1 or C = 1 convention is 0."
    ),
    "PROP-DIVERSITY-RANKING": (
        "An exact two-solution counterexample at N = 64, K = 8 (A, A′, B), NOT a claim that the actual Phase 1 rows "
        "have these (v, p). It shows conditional metrics and valid-solution production can rank models oppositely when "
        "raw validity differs; actual model diversity is the empirical Phase 1 result, not this toy."
    ),
    "THM-D4-GROUP": (
        "The theorem describes the task's label group D4 ⋉ Z², not what a Transformer represents internally. It does "
        "not imply models infer or compose the group; near-floor Phase 1 OOD accuracy is an empirical finding."
    ),
    "LEM-ISO-UNIQUE": (
        "Uniqueness is a property of the task definition when A is non-collinear and colour-indexed. It does not say a "
        "model can infer the transform from tokens, nor that non-collinearity is necessary for every restricted grid "
        "configuration."
    ),
    "PROP-GEOMETRY-CLASSES": (
        "Counts are specific to the 5×5 grid, the ≥ 9 feasible-cell filter and the stated translation range. OOD is "
        "zero-shot at the level of mixed net transforms, not necessarily every trace token; the theorem does not "
        "predict that models fail—near-floor Phase 1 OOD accuracy is empirical."
    ),
}

# Cross-links from proofs.json widget_hint tags to the five exhibits that actually exist.
# None of these links implies that an exhibit implements every feature a future widget might.
WIDGET_LINKS: dict[str, dict[str, str | None]] = {
    "unroll-toggle": {
        "href": "#exhibit-unroll",
        "title": "Exhibit 1 · Unrolling & compute calculator",
        "note": "Compare Looped-R, compute-matched Std_c-R and parameter-matched Std_p live. The exhibit shows the accounting consequences of unrolling; it is not a weight-tying toggle.",
    },
    "parameter-budget-bars": {
        "href": "#exhibit-unroll",
        "title": "Exhibit 1 · Parameter bars",
        "note": "Live parameter bars for Looped-R, Std_c-R and the searched Std_p width, with the exact Phase 1 formulas.",
    },
    "block-pass-flops": {
        "href": "#exhibit-unroll",
        "title": "Exhibit 1 · Block-pass FLOPs",
        "note": "Compare forward FLOPs at equal width and loop budget; presets reproduce the official geometry and colouring counts.",
    },
    "functional-graph-orbit": {
        "href": "#exhibit-pointer",
        "title": "Exhibit 3 · Pointer-chasing lab",
        "note": "Edit a 6-node map, reveal the orbit and read off tail length μ and cycle length λ.",
    },
    "permutation-cycles": {
        "href": "#exhibit-pointer",
        "title": "Exhibit 3 · Permutation cycle type",
        "note": "Switch the lab to permutation mode to see the cycle type, cycle notation and order behaviour.",
    },
    "pointer-chase-simulator": {
        "href": "#exhibit-pointer",
        "title": "Exhibit 3 · Pointer-chasing orbit",
        "note": "Choose s and k, evaluate f^k(s) and step through the orbit; the lab is an illustrative toy, not a trained model.",
    },
    "softmax-margin-explorer": {
        "href": None,
        "title": None,
        "note": "No interactive softmax-margin widget is built in this atlas; the one-head bound is stated here and checked numerically in C08.",
    },
    "contraction-cobweb": {
        "href": "#exhibit-contraction",
        "title": "Exhibit 4 · Contraction & fixed-point lab",
        "note": "Cobweb plot, log-scale error and the a priori bound for a 1-D affine contraction, including |a| ≥ 1 warnings.",
    },
    "contraction-perturbation": {
        "href": "#exhibit-contraction",
        "title": "Exhibit 4 · Related: contraction lab",
        "note": "The lab visualises the unperturbed orbit and bound; the uniform-defect perturbation bound and tolerance count are not separate interactive controls.",
    },
    "finite-contraction-collapse": {
        "href": None,
        "title": None,
        "note": "No dedicated finite-collapse widget is built in this atlas; the finite-state claim is checked exhaustively in C10.",
    },
    "flops-call-length-bars": {
        "href": "#exhibit-unroll",
        "title": "Exhibit 1 · Call-length FLOP accounting",
        "note": "The calculator sums forward calls over growing contexts and exposes the per-model figures in its accessible readout.",
    },
    "kv-cache-comparator": {
        "href": "#exhibit-unroll",
        "title": "Exhibit 1 · No-cache vs optimistic KV cache",
        "note": "Switch between no-cache and optimistic cached FLOPs in the live chart (idealised arithmetic, not a measured speed-up).",
    },
    "block-pass-vs-tokens": {
        "href": "#exhibit-unroll",
        "title": "Exhibit 1 · Related: CoT trace-budget comparison",
        "note": "The CoT trace-budget slider and FLOP chart give the cost intuition; explicit block-pass counts are stated in this card.",
    },
    "occupancy-coupon-grid": {
        "href": "#exhibit-diversity",
        "title": "Exhibit 5 · Occupancy & valid-sample collection",
        "note": "Simulate valid-sample collection with exact raw validity and reach-K alongside conditional unique/coverage/entropy metrics.",
    },
    "entropy-normalisation-grid": {
        "href": "#exhibit-diversity",
        "title": "Exhibit 5 · Normalised conditional entropy",
        "note": "Inspect normalised entropy as validity, K and the draw budget change; K = 1 yields 0 by convention.",
    },
    "conditional-vs-raw-validity": {
        "href": "#exhibit-diversity",
        "title": "Exhibit 5 · Conditional vs raw validity",
        "note": "Two toy models share one conditional law q at different validity rates, making the ranking reversal tangible.",
    },
    "d4-cayley-table": {
        "href": "#exhibit-d4",
        "title": "Exhibit 2 · D4 geometry explorer",
        "note": "Clickable Cayley table: hover to read g∘h and click a cell to compose.",
    },
    "three-point-isometry": {
        "href": "#exhibit-d4",
        "title": "Exhibit 2 · D4 geometry explorer",
        "note": "Choose A, C and g; the four boards show A : B :: C : D, with non-collinearity making D = g(C) unique.",
    },
    "geometry-class-grid": {
        "href": "#exhibit-d4",
        "title": "Exhibit 2 · D4 + translation explorer",
        "note": "Move a 5×5 coloured triple under D4 and small translations; the 7 / 28 / 196 class split is explained inside the exhibit.",
    },
}

LIT_THEMES: list[dict[str, Any]] = [
    {
        "letter": "A",
        "key": "foundations",
        "title": "Foundations: weight-tied / recurrent depth and Transformer algorithmic expressivity",
        "ids": [
            "dehghani2019universal",
            "bai2019deep",
            "weiss2021thinking",
            "giannou2023looped",
            "yang2024looped",
        ],
    },
    {
        "letter": "B",
        "key": "cot-theory",
        "title": "Chain-of-thought theory and iterative / algorithmic reasoning",
        "ids": ["li2024chain", "merrill2024expressive", "huang2025transformers"],
    },
    {
        "letter": "C",
        "key": "length-test-time",
        "title": "Length generalization and test-time compute",
        "ids": ["fan2025looped", "snell2025scaling"],
    },
    {
        "letter": "D",
        "key": "latent-looped-lms",
        "title": "Latent reasoning and looped / recurrent-depth language models",
        "ids": [
            "saunshi2025reasoning",
            "hao2025coconut",
            "geiping2025huginn",
            "zhu2025ouro",
            "xu2026formal",
            "kohli2026loop",
            "liang2026beyond",
            "yang2026stars",
        ],
    },
    {
        "letter": "E",
        "key": "interpretability",
        "title": "Interpretability, probing, and CoT faithfulness",
        "ids": ["lu2025latentcot", "turpin2023language"],
    },
]

_MD = MarkdownIt("commonmark", {"html": False, "linkify": False, "typographer": False}).enable("table")

THEORY_REQUIRED_FIELDS = (
    "id",
    "kind",
    "title",
    "statement_latex",
    "plain_summary",
    "assumptions",
    "proof_markdown",
    "verification",
    "widget_hint",
)
LIT_REQUIRED_FIELDS = ("key", "title", "authors", "year", "venue", "arxiv", "url", "relevance", "verified")


def _pending_section() -> dict[str, Any]:
    return {"loaded": False, "status": "pending"}


def _resolve_manifest_path(base_dir: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{label}: expected a non-empty path string, got {value!r}")
    path = (base_dir / value).resolve()
    if not path.exists():
        raise ManifestError(f"{label}: file not found: {path}")
    if not path.is_file():
        raise ManifestError(f"{label}: not a file: {path}")
    return path


def _load_json_checked(path: Path, label: str) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{label}: invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise ManifestError(f"{label}: cannot read {path}: {exc}") from exc


def render_markdown_math(text: str) -> str:
    """Render a Markdown+LaTeX string safely to HTML for MathJax v3.

    Math is protected before Markdown runs (so underscores and asterisks inside TeX are
    never treated as emphasis), HTML is escaped, and display math becomes a scrollable
    block. MathJax then typesets the `\\(...\\)` / `\\[...\\]` delimiters already in the
    page configuration.
    """
    if not isinstance(text, str):
        raise BuildError("render_markdown_math expects a string")
    math_items: list[tuple[str, str, str]] = []

    def block_repl(match: re.Match[str]) -> str:
        token = f"ZQMATHB{len(math_items)}QZ"
        math_items.append(("block", match.group(1).strip(), token))
        return "\n\n" + token + "\n\n"

    protected = re.sub(r"\$\$(.+?)\$\$", block_repl, text, flags=re.S)

    def inline_repl(match: re.Match[str]) -> str:
        token = f"ZQMATHI{len(math_items)}QZ"
        math_items.append(("inline", match.group(1), token))
        return token

    protected = re.sub(r"(?<!\\)\$(?!\$)([^\n$]+?)(?<!\\)\$", inline_repl, protected)
    rendered = _MD.render(protected)
    for kind, tex, token in math_items:
        escaped = html_lib.escape(tex, quote=False)
        if kind == "block":
            wrapped = f'<div class="math-display">\\[{escaped}\\]</div>'
            paragraph = f"<p>{token}</p>"
            if paragraph in rendered:
                rendered = rendered.replace(paragraph, wrapped)
            else:
                rendered = rendered.replace(token, f'<span class="math-display math-display--inline">\\[{escaped}\\]</span>')
        else:
            rendered = rendered.replace(token, f'<span class="math-inline">\\({escaped}\\)</span>')
    if re.search(r"ZQMATH[BI]\d+QZ", rendered):
        raise BuildError("Markdown/math rendering left an unresolved placeholder")
    rendered = rendered.replace("<table>", '<div class="theory-table-wrap"><table>').replace("</table>", "</table></div>")
    return rendered.strip()


def _checker_ids(text: str, prefix: str = "C") -> list[str]:
    return sorted(set(re.findall(rf"\b{re.escape(prefix)}\d{{2}}\b", text)))


def _classify_scope(item_id: str, verification: str, *, scopes: dict[str, tuple[str, str]] | None = None, prefix: str = "C") -> tuple[str, str]:
    scopes = scopes if scopes is not None else THEORY_SCOPES
    if item_id in scopes:
        return scopes[item_id]
    low = verification.strip().lower()
    ids = _checker_ids(verification, prefix)
    id_text = ", ".join(ids) if ids else "unlabelled"
    if low.startswith("proof-only"):
        return "proof-only", f"Proof-only general · finite instance {id_text}"
    if "exhaustively" in low or "over all permutations" in low:
        return "exhaustive", f"Exhaustive finite check {id_text}"
    if "abstract simulation" in low:
        return "abstract", f"Abstract finite simulation {id_text}"
    if "numerically" in low:
        return "numerical", f"Numerical spot checks {id_text} (not a proof)"
    return "exact", f"Exact finite checks {id_text}"


def load_theory_section(
    path: Path,
    manifest_label: str = "theory",
    *,
    groups_spec: list[dict[str, Any]] | None = None,
    scopes: dict[str, tuple[str, str]] | None = None,
    caveats: dict[str, str] | None = None,
    widget_links: dict[str, dict[str, str | None]] | None = None,
    checker_ids: list[str] | None = None,
    checker_prefix: str = "C",
) -> dict[str, Any]:
    groups_spec = groups_spec if groups_spec is not None else THEORY_GROUPS
    caveats = caveats if caveats is not None else THEORY_CAVEATS
    widget_links = widget_links if widget_links is not None else WIDGET_LINKS
    raw = _load_json_checked(path, manifest_label)
    if not isinstance(raw, list) or not raw:
        raise ManifestError(f"{manifest_label}: expected a non-empty JSON array of proof cards in {path}")
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ManifestError(f"{manifest_label}: item {index} is not a JSON object")
        missing = [field for field in THEORY_REQUIRED_FIELDS if field not in entry]
        if missing:
            raise ManifestError(f"{manifest_label}: item {index} missing fields {missing}")
        item_id = entry["id"]
        if not isinstance(item_id, str) or not item_id.strip():
            raise ManifestError(f"{manifest_label}: item {index} has an invalid id")
        if item_id in seen_ids:
            raise ManifestError(f"{manifest_label}: duplicate proof id {item_id!r}")
        seen_ids.add(item_id)
        for field in ("kind", "title", "statement_latex", "plain_summary", "proof_markdown", "verification", "widget_hint"):
            value = entry[field]
            if not isinstance(value, str) or not value.strip():
                raise ManifestError(f"{manifest_label}: {item_id}.{field} must be a non-empty string")
        kind = entry["kind"].strip().lower()
        if kind not in {"theorem", "lemma", "proposition", "corollary", "finite_claim"}:
            raise ManifestError(f"{manifest_label}: {item_id} has unsupported kind {entry['kind']!r}")
        assumptions = entry["assumptions"]
        if not isinstance(assumptions, list) or not assumptions or not all(isinstance(a, str) and a.strip() for a in assumptions):
            raise ManifestError(f"{manifest_label}: {item_id}.assumptions must be a non-empty list of non-empty strings")

        scope_key, scope_label = _classify_scope(item_id, entry["verification"], scopes=scopes, prefix=checker_prefix)
        hint = entry["widget_hint"].strip()
        widget_map = widget_links.get(hint)
        if widget_map is not None:
            widget = {
                "hint": hint,
                "href": widget_map["href"],
                "title": widget_map["title"],
                "note": widget_map["note"],
            }
        else:
            widget = {
                "hint": hint,
                "href": None,
                "title": None,
                "note": "No matching exhibit is built in this atlas; this widget_hint is not implemented.",
            }
        items.append(
            {
                "id": item_id,
                "kind": kind,
                "kind_label": kind.capitalize(),
                "title": entry["title"].strip(),
                "plain_summary": entry["plain_summary"].strip(),
                "assumptions": [a.strip() for a in assumptions],
                "statement_html": render_markdown_math(entry["statement_latex"]),
                "proof_html": render_markdown_math(entry["proof_markdown"]),
                "proof_chars": len(entry["proof_markdown"]),
                "proof_open": len(entry["proof_markdown"]) <= 1000,
                "verification": entry["verification"].strip(),
                "checker_ids": _checker_ids(entry["verification"], checker_prefix),
                "scope_key": scope_key,
                "scope_label": scope_label,
                "caveat": caveats.get(
                    item_id,
                    "Read the verification scope above: the result is proved under its assumptions, and finite checks do not verify universal quantifiers.",
                ),
                "widget": widget,
            }
        )

    by_id = {it["id"]: it for it in items}
    assigned: set[str] = set()
    groups: list[dict[str, Any]] = []
    for index, grp in enumerate(groups_spec, start=1):
        group_items = []
        for item_id in grp["ids"]:
            if item_id in by_id:
                group_items.append(by_id[item_id])
                assigned.add(item_id)
        if group_items:
            groups.append(
                {
                    "key": grp["key"],
                    "id": f"theory-group-{grp['key']}",
                    "part": len(groups) + 1,
                    "title": grp["title"],
                    "dek": grp["dek"],
                    "cards": group_items,
                }
            )
    leftovers = [it for it in items if it["id"] not in assigned]
    if leftovers:
        groups.append(
            {
                "key": "additional",
                "id": "theory-group-additional",
                "part": len(groups) + 1,
                "title": "Additional proof cards",
                "dek": "Items not assigned to a theme group by the paper generator.",
                "cards": leftovers,
            }
        )

    kind_counts = dict(Counter(it["kind"] for it in items))
    scope_counts = dict(Counter(it["scope_key"] for it in items))
    return {
        "loaded": True,
        "status": "loaded",
        "source": str(path),
        "source_name": path.name,
        "sha256": sha256_file(path),
        "items": items,
        "groups": groups,
        "count": len(items),
        "kind_counts": kind_counts,
        "scope_counts": scope_counts,
        "scope_labels": SCOPE_KEY_LABEL,
        # check_theory.py defines 19 top-level checks C01-C19 (Phase 2) or
        # check_phase3_theory.py defines D01-D08 (Phase 3); C01/D01 are proof-text
        # consistency checks not referenced inside individual verification strings.
        "checker_ids": checker_ids or [f"{checker_prefix}{i:02d}" for i in range(1, 20)],
        "checker_passed": len(checker_ids) if checker_ids is not None else 19,
        "open_proofs": sum(1 for it in items if it["proof_open"]),
        "collapsed_proofs": sum(1 for it in items if not it["proof_open"]),
    }


def load_literature_section(path: Path, manifest_label: str = "literature") -> dict[str, Any]:
    raw = _load_json_checked(path, manifest_label)
    if not isinstance(raw, list) or not raw:
        raise ManifestError(f"{manifest_label}: expected a non-empty JSON array of reference entries in {path}")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ManifestError(f"{manifest_label}: reference {index} is not a JSON object")
        missing = [field for field in LIT_REQUIRED_FIELDS if field not in entry]
        if missing:
            raise ManifestError(f"{manifest_label}: reference {index} missing fields {missing}")
        key = entry["key"]
        if not isinstance(key, str) or not key.strip() or not re.fullmatch(r"[A-Za-z0-9_\-]+", key):
            raise ManifestError(f"{manifest_label}: reference {index} has an invalid key {key!r}")
        if key in seen:
            raise ManifestError(f"{manifest_label}: duplicate reference key {key!r}")
        seen.add(key)
        for field in ("title", "authors", "venue", "arxiv", "url", "relevance", "verified"):
            if not isinstance(entry[field], str) or not entry[field].strip():
                raise ManifestError(f"{manifest_label}: reference {key}.{field} must be a non-empty string")
        if not isinstance(entry["year"], int) or entry["year"] < 1900 or entry["year"] > 2100:
            raise ManifestError(f"{manifest_label}: reference {key}.year must be a plausible integer year")
        if not entry["url"].strip().startswith("https://"):
            raise ManifestError(f"{manifest_label}: reference {key}.url must be an https:// URL")
        entries.append({k: (v.strip() if isinstance(v, str) else v) for k, v in entry.items()})

    by_key = {e["key"]: e for e in entries}
    used_themes: set[str] = set()
    groups: list[dict[str, Any]] = []
    numbers: dict[str, int] = {}
    ordered: list[dict[str, Any]] = []
    for theme in LIT_THEMES:
        theme_entries = []
        for key in theme["ids"]:
            if key in by_key and key not in used_themes:
                entry = dict(by_key[key])
                entry["number"] = len(ordered) + 1
                entry["theme_letter"] = theme["letter"]
                entry["theme_key"] = theme["key"]
                numbers[key] = entry["number"]
                ordered.append(entry)
                theme_entries.append(entry)
                used_themes.add(key)
        if theme_entries:
            groups.append(
                {
                    "letter": theme["letter"],
                    "key": theme["key"],
                    "title": theme["title"],
                    "entries": theme_entries,
                }
            )
    extras = [dict(by_key[k]) for k in by_key if k not in used_themes]
    if extras:
        extra_entries = []
        for entry in extras:
            entry["number"] = len(ordered) + 1
            entry["theme_letter"] = "+"
            entry["theme_key"] = "additional"
            numbers[entry["key"]] = entry["number"]
            ordered.append(entry)
            extra_entries.append(entry)
        groups.append({"letter": "+", "key": "additional", "title": "Additional verified references", "entries": extra_entries})

    tips = {e["key"]: f"{e['authors']} ({e['year']}) · {e['title']}" for e in entries}
    return {
        "loaded": True,
        "status": "loaded",
        "source": str(path),
        "source_name": path.name,
        "sha256": sha256_file(path),
        "entries": ordered,
        "by_key": by_key,
        "groups": groups,
        "count": len(ordered),
        "numbers": numbers,
        "tips": tips,
        "verified_date": "2026-12-26",
    }


def _load_optional_section(key: str, spec: Any, base_dir: Path) -> dict[str, Any]:
    """Load optional empirical/lab-notebook payloads if a manifest supplies them.

    Rendering of empirical Phase 2 tables/figures is reserved for the final integration
    pass; this function still resolves and validates provided paths so a broken manifest
    fails visibly rather than silently.
    """
    if spec is None:
        return _pending_section()
    if isinstance(spec, str):
        spec = {"path": spec}
    if not isinstance(spec, dict):
        raise ManifestError(f"manifest '{key}': expected an object or path string, got {type(spec).__name__}")
    path_fields = {"json", "summary_json", "summary_md", "markdown", "path", "files", "csv", "figures", "jsonl"}
    files: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}

    def add_file(field: str, value: Any) -> None:
        path = _resolve_manifest_path(base_dir, value, f"manifest '{key}.{field}'")
        suffix = path.suffix.lower()
        loaded: Any = None
        if suffix == ".json":
            loaded = _load_json_checked(path, f"manifest '{key}.{field}'")
        elif suffix in {".md", ".txt"}:
            loaded = read_text(path)
        files.append(
            {
                "field": field,
                "path": str(path),
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "data": loaded,
            }
        )

    for field, value in spec.items():
        if field in {"description", "notes"}:
            if not isinstance(value, str):
                raise ManifestError(f"manifest '{key}.{field}': expected a string")
            meta[field] = value
            continue
        if field not in path_fields:
            raise ManifestError(f"manifest '{key}': unknown field {field!r}; expected one of {sorted(path_fields)} or description/notes")
        if isinstance(value, list):
            if not value:
                raise ManifestError(f"manifest '{key}.{field}': path list is empty")
            for entry in value:
                add_file(field, entry)
        elif isinstance(value, str):
            add_file(field, value)
        else:
            raise ManifestError(f"manifest '{key}.{field}': expected a path string or list of paths")
    if not files:
        raise ManifestError(f"manifest '{key}': section present but supplies no file paths")
    return {"loaded": True, "status": "loaded-optional", "file_count": len(files), "files": files, "meta": meta}


def load_phase2_bundle(manifest_path: Path | None) -> dict[str, Any]:
    """Load the Phase 2 bundle through an explicit manifest.

    A partial manifest is valid: theory and literature load independently if present;
    missing optional sections (results, replication, diagnostics, lab_notebook) stay
    pending. With manifest_path=None (legacy preview development) every Phase 2 section
    is pending. Malformed JSON, missing provided paths, and schema violations raise a
    visible ManifestError.
    """
    bundle: dict[str, Any] = {
        "enabled": False,
        "manifest": None,
        "manifest_name": None,
        "manifest_sha": None,
        "hooks": PHASE2_HOOKS,
        "theory": _pending_section(),
        "literature": _pending_section(),
        "results": _pending_section(),
        "replication": _pending_section(),
        "diagnostics": _pending_section(),
        "lab_notebook": _pending_section(),
        "stretch": _pending_section(),
        "phase3": {
            "enabled": False,
            "hooks": PHASE3_HOOKS,
            "theory": _pending_section(),
            "cost": _pending_section(),
            "monitoring": _pending_section(),
            "implicit": _pending_section(),
            "lab_notebook": _pending_section(),
            "official": {"loaded": False, "status": "pending"},
        },
    }
    bundle["optional"] = {key: bundle[key] for key in OPTIONAL_PHASE2_KEYS}
    if manifest_path is None:
        return bundle

    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.exists():
        raise ManifestError(f"Phase 2 manifest not found: {manifest_file}")
    if not manifest_file.is_file():
        raise ManifestError(f"Phase 2 manifest is not a file: {manifest_file}")
    manifest = _load_json_checked(manifest_file, "manifest")
    if not isinstance(manifest, dict):
        raise ManifestError(f"manifest {manifest_file}: top-level value must be a JSON object")
    allowed_top = {"theory", "literature", "phase3", *OPTIONAL_PHASE2_KEYS, "description", "notes", "version", "$schema"}
    unknown_top = sorted(set(manifest) - allowed_top)
    if unknown_top:
        raise ManifestError(f"manifest {manifest_file}: unknown top-level keys {unknown_top}")
    base_dir = manifest_file.parent

    bundle["enabled"] = True
    bundle["manifest"] = str(manifest_file)
    bundle["manifest_name"] = manifest_file.name
    bundle["manifest_sha"] = sha256_file(manifest_file)

    if manifest.get("theory") is not None:
        theory_spec = manifest["theory"]
        if not isinstance(theory_spec, dict) or not theory_spec.get("proofs_json"):
            raise ManifestError("manifest 'theory': expected an object with a 'proofs_json' path")
        theory_path = _resolve_manifest_path(base_dir, theory_spec["proofs_json"], "manifest 'theory.proofs_json'")
        bundle["theory"] = load_theory_section(theory_path, "theory")

    if manifest.get("literature") is not None:
        lit_spec = manifest["literature"]
        if not isinstance(lit_spec, dict):
            raise ManifestError("manifest 'literature': expected an object")
        lit_path_value = lit_spec.get("references_json") or lit_spec.get("references") or lit_spec.get("path")
        if not lit_path_value:
            raise ManifestError("manifest 'literature': expected a 'references_json' path")
        lit_path = _resolve_manifest_path(base_dir, lit_path_value, "manifest 'literature.references_json'")
        bundle["literature"] = load_literature_section(lit_path, "literature")

    for key in OPTIONAL_PHASE2_KEYS:
        if key not in manifest or manifest[key] is None:
            continue
        spec = manifest[key]
        try:
            if key == "results":
                if isinstance(spec, str):
                    spec = {"summary_json": spec}
                bundle[key] = p2data.load_results_section(spec, base_dir)
            elif key == "replication":
                if isinstance(spec, str):
                    raise ManifestError("manifest 'replication': expected an object with summary_json and kv_sensitivity_json")
                bundle[key] = p2data.load_replication_section(spec, base_dir)
            elif key == "diagnostics":
                if isinstance(spec, str):
                    spec = {"dir": spec}
                bundle[key] = p2data.load_diagnostics_section(spec, base_dir)
            elif key == "stretch":
                bundle[key] = p2data.load_stretch_section(spec, base_dir)
            else:
                bundle[key] = _load_optional_section(key, spec, base_dir)
        except p2data.Phase2DataError as exc:
            raise ManifestError(f"manifest '{key}': {exc}") from exc
        bundle["optional"][key] = bundle[key]

    if manifest.get("phase3") is not None:
        p3_spec = manifest["phase3"]
        if not isinstance(p3_spec, dict):
            raise ManifestError("manifest 'phase3': expected an object")
        p3_allowed = {"theory", "cost", "monitoring", "implicit", "official", "lab_notebook", "description", "notes"}
        p3_unknown = sorted(set(p3_spec) - p3_allowed)
        if p3_unknown:
            raise ManifestError(f"manifest 'phase3': unknown keys {p3_unknown}")
        p3 = {
            "enabled": True,
            "hooks": PHASE3_HOOKS,
            "theory": _pending_section(),
            "cost": _pending_section(),
            "monitoring": _pending_section(),
            "implicit": _pending_section(),
            "lab_notebook": _pending_section(),
            "official": {"loaded": False, "status": "pending"},
        }
        if p3_spec.get("theory") is not None:
            th_spec = p3_spec["theory"]
            if not isinstance(th_spec, dict) or not th_spec.get("proofs_json"):
                raise ManifestError("manifest 'phase3.theory': expected an object with a 'proofs_json' path")
            th_path = _resolve_manifest_path(base_dir, th_spec["proofs_json"], "manifest 'phase3.theory.proofs_json'")
            p3["theory"] = load_theory_section(
                th_path,
                "phase3.theory",
                groups_spec=THEORY3_GROUPS,
                scopes=THEORY3_SCOPES,
                caveats=THEORY3_CAVEATS,
                widget_links=WIDGET_LINKS_P3,
                checker_ids=[f"D{i:02d}" for i in range(1, 9)],
                checker_prefix="D",
            )
        try:
            if p3_spec.get("cost") is not None:
                p3["cost"] = p3data.load_cost_section(p3_spec["cost"], base_dir)
            if p3_spec.get("monitoring") is not None:
                p3["monitoring"] = p3data.load_monitoring_section(p3_spec["monitoring"], base_dir)
            if p3_spec.get("implicit") is not None:
                p3["implicit"] = p3data.load_implicit_section(p3_spec["implicit"], base_dir)
            if p3_spec.get("official") is not None:
                p3["official"] = p3data.load_official_section(p3_spec["official"], base_dir)
            if p3_spec.get("lab_notebook") is not None:
                p3["lab_notebook"] = _load_optional_section("phase3.lab_notebook", p3_spec["lab_notebook"], base_dir)
        except p3data.Phase3DataError as exc:
            raise ManifestError(f"manifest 'phase3': {exc}") from exc
        bundle["phase3"] = p3

    return bundle


def validate_rendered_html(html: str, phase2_bundle: dict[str, Any]) -> None:
    """Internal consistency checks that fail the build visibly on broken citations/theory."""
    soup = BeautifulSoup(html, "html.parser")
    theory = phase2_bundle.get("theory", {})
    if theory.get("loaded"):
        cards = soup.select("#sec-6 .theory-card")
        if len(cards) != theory["count"]:
            raise BuildError(f"theory: rendered {len(cards)} cards but loaded {theory['count']}")
        for card in cards:
            if not card.select_one(".theory-statement .math-inline, .theory-statement .math-display"):
                raise BuildError(f"theory: card {card.get('id')} has no rendered math statement")
    phase3 = phase2_bundle.get("phase3", {})
    if phase3.get("enabled"):
        p3_theory = phase3.get("theory", {})
        if p3_theory.get("loaded"):
            p3_cards = soup.select("#p3-theory-cards .theory-card")
            if len(p3_cards) != p3_theory["count"]:
                raise BuildError(f"phase3 theory: rendered {len(p3_cards)} cards but loaded {p3_theory['count']}")
            for card in p3_cards:
                if not card.select_one(".theory-statement .math-inline, .theory-statement .math-display"):
                    raise BuildError(f"phase3 theory: card {card.get('id')} has no rendered math statement")
        if phase3.get("cost", {}).get("loaded"):
            for sel in ("#p3-cost-explorer", "#p3-cost-plot", "#p3-cost-speedup-plot", "#p3-cost-data", "#p3-cost-fallback", "#table-p3-cost-verification", "#table-p3-matched-validity"):
                if soup.select_one(sel) is None:
                    raise BuildError(f"phase3 cost: missing rendered surface {sel}")
        if phase3.get("monitoring", {}).get("loaded"):
            for sel in ("#p3-patch-explorer", "#p3-patch-plot", "#p3-patch-fallback", "#p3-monitoring-data", "#fig-p3-corruption-byj", "#table-p3-patch-summary", "#table-p3-corruption"):
                if soup.select_one(sel) is None:
                    raise BuildError(f"phase3 monitoring: missing rendered surface {sel}")
        if phase3.get("implicit", {}).get("loaded"):
            for sel in ("#fig-p3-implicit", "#table-p3-implicit", "#p3-implicit-caveats"):
                if soup.select_one(sel) is None:
                    raise BuildError(f"phase3 implicit: missing rendered surface {sel}")
        if phase3.get("official", {}).get("loaded"):
            for sel in (
                "#p3-official-results", "#table-p3-official-baseline", "#table-p3-official-cot-t8",
                "#table-p3-official-halting", "#p3-official-caveats", "#table-p3-clean-vs-p2",
                "#p3-halting-explorer", "#p3-halting-plot", "#p3-halting-data",
                '[data-figure="fig-p3-clean-vs-p2"]',
            ):
                if soup.select_one(sel) is None:
                    raise BuildError(f"phase3 official: missing rendered surface {sel}")
            if soup.select_one("#p3-official-pending") is not None:
                raise BuildError("phase3 official: stale official-pending card rendered while official results are loaded")
        else:
            if soup.select_one("#p3-official-pending") is None:
                raise BuildError("phase3 official: pending-official card missing while summary is absent")
            if soup.select_one("#p3-official-results") is not None:
                raise BuildError("phase3 official: official results rendered while summary is pending")
        if phase3.get("lab_notebook", {}).get("loaded") and soup.select_one("#lab-notebook-phase3") is None:
            raise BuildError("phase3 lab notebook: loaded but rendered container #lab-notebook-phase3 missing")
    literature = phase2_bundle.get("literature", {})
    if literature.get("loaded"):
        if soup.select_one("a.cite--pending"):
            raise BuildError("literature: pending citation marker found in a build with verified references")
        target_ids = {tag["id"] for tag in soup.find_all(attrs={"id": True})}
        cite_links = soup.select("a.cite")
        bad = []
        for a in cite_links:
            href = a.get("href", "")
            if not href.startswith("#ref-") or href[1:] not in target_ids:
                bad.append(href)
        if bad:
            raise BuildError(f"literature: unresolved citation targets {sorted(set(bad))[:5]}")
        refs = soup.select("li.reference")
        if len(refs) != literature["count"]:
            raise BuildError(f"literature: rendered {len(refs)} references but loaded {literature['count']}")
        ref_ids = {r.get("id", "") for r in refs}
        expected_ids = {f"ref-{e['key']}" for e in literature["entries"]}
        if ref_ids != expected_ids:
            raise BuildError("literature: rendered reference anchors do not match loaded reference keys")
    # Empirical section consistency: when a section loads, its required rendered surfaces must exist.
    if phase2_bundle.get("results", {}).get("loaded"):
        for sel in ("#table-p2-arms", "#table-p2-headline", "#table-p2-hrt", "#table-p2-cot", "#table-p2-cost-compare", "#comparison-explorer", "#p2-compare-plot", "#p2-compare-table", "#p2-comparison-fallback"):
            if soup.select_one(sel) is None:
                raise BuildError(f"results: missing rendered table/component {sel}")
        if soup.select_one("#p2-comparison-data") is None:
            raise BuildError("results: comparison explorer payload missing")
        for key in ("fig-p2-headline", "fig-p2-byk", "fig-p2-hrt", "fig-p2-cost-iid-nc", "fig-p2-cost-iid-kv", "fig-p2-cost-long-nc", "fig-p2-cost-long-kv"):
            if soup.select_one(f'[data-figure="{key}"]') is None:
                raise BuildError(f"results: missing rendered figure node {key}")
    if phase2_bundle.get("diagnostics", {}).get("loaded"):
        if soup.select_one("#p2-trajectory-data") is None or soup.select_one("#traj-explorer") is None:
            raise BuildError("diagnostics: trajectory explorer or embedded payload missing")
        if soup.select_one("#table-p2-diag-summary") is None or soup.select_one('[data-figure="fig-p2-diag-readability"]') is None:
            raise BuildError("diagnostics: required diagnostics tables/figures missing")
    if phase2_bundle.get("replication", {}).get("loaded"):
        for sel in ("#table-p2-repl-coloring", "#table-p2-repl-cost", "#table-p2-repl-diversity", "#table-p2-repl-probes"):
            if soup.select_one(sel) is None:
                raise BuildError(f"replication: missing rendered table {sel}")
        for key in ("fig-p2-repl-cost", "fig-p2-repl-curves", "fig-p2-repl-diversity"):
            if soup.select_one(f'[data-figure="{key}"]') is None:
                raise BuildError(f"replication: missing rendered figure node {key}")
    if phase2_bundle.get("stretch", {}).get("loaded"):
        for sel in ("#sec-6-6", "#table-p2-stretch-headline", "#table-p2-stretch-by-length", '[data-figure="fig-p2-stretch"]', "#stretch-slot"):
            if soup.select_one(sel) is None:
                raise BuildError(f"stretch: missing rendered surface {sel}")
    if phase2_bundle.get("lab_notebook", {}).get("loaded"):
        if soup.select_one("#lab-notebook") is None:
            raise BuildError("lab notebook: rendered notebook container missing")
        if soup.select_one("#p2-labnotes-empty") is not None:
            raise BuildError("lab notebook: stale pending placeholder found in a build with the notebook loaded")
    elif soup.select_one("#p2-labnotes-empty") is None:
        raise BuildError("lab notebook: legacy pending placeholder missing")


def _all_refs_cited(soup: BeautifulSoup, literature: dict[str, Any]) -> set[str]:
    cited = set()
    for a in soup.select("a.cite"):
        href = a.get("href", "")
        if href.startswith("#ref-"):
            cited.add(href[len("#ref-"):])
    return cited


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------


def render_lab_notebook(nb: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Render a manifest-supplied Markdown+TeX notebook, normalising relative links and tables."""
    if not (isinstance(nb, dict) and nb.get("loaded")):
        return "", {}
    nb_files = nb.get("files") or []
    nb_file = next((f for f in nb_files if str(f.get("name", "")).lower().endswith((".md", ".markdown", ".txt"))), nb_files[0] if nb_files else None)
    if not (nb_file and isinstance(nb_file.get("data"), str)):
        return "", {}
    nb_raw = nb_file["data"]
    nb_rendered = render_markdown_math(nb_raw)
    nb_soup = BeautifulSoup(nb_rendered, "html.parser")
    nb_dir = Path(nb_file.get("path", "")).resolve().parent
    for a in nb_soup.find_all("a", href=True):
        href = a.get("href", "")
        if href.startswith(("#", "http://", "https://", "mailto:")):
            a["class"] = a.get("class", []) + ["nb-external-link"]
            continue
        target = (nb_dir / href).resolve()
        try:
            rel_href = target.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel_href = href
        a["href"] = rel_href
        a["class"] = a.get("class", []) + ["nb-ref-link"]
        a["title"] = f"Repository source: {rel_href}"
    for table in nb_soup.find_all("table"):
        wrap = nb_soup.new_tag("div", **{"class": "lab-table-wrap"})
        table.wrap(wrap)
    abs_path = Path(nb_file.get("path") or "")
    try:
        rel_path = abs_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_path = abs_path.name
    meta = {
        "name": nb_file.get("name") or "LAB_NOTEBOOK.md",
        "path": str(nb_file.get("path") or ""),
        "rel_path": rel_path,
        "bytes": nb_file.get("bytes") or len(nb_raw.encode("utf-8")),
        "sha256": nb_file.get("sha256") or "",
        "words": len(nb_raw.split()),
        "headings": len(nb_soup.select("h2, h3")),
    }
    return str(nb_soup), meta


def build_context(
    summary: dict[str, Any],
    config: dict[str, Any],
    *,
    summary_path: Path,
    config_path: Path,
    phase2_bundle: dict[str, Any],
    build_time: str,
) -> dict[str, Any]:
    geometry_rows = summary["geometry"]["rows"]
    colouring_rows = summary["coloring"]["rows"]
    targets = summary["coloring"]["cost_interpolation"]["targets"]
    diversity_rows = summary["side_tests"]["diversity_rows"]
    probe_rows = summary["side_tests"]["probe_rows"]

    figures = {
        "fig-geometry-iid": fig_geometry(geometry_rows, "iid_exact"),
        "fig-geometry-ood": fig_geometry(geometry_rows, "ood_exact"),
        "fig-coloring": fig_colouring(colouring_rows),
        "fig-cost": fig_cost(targets),
        "fig-diversity": fig_diversity(diversity_rows),
        "fig-probes": fig_probes(probe_rows),
    }
    fallbacks = build_fallbacks(summary)
    try:
        p2_view = p2data.build_phase2_view(phase2_bundle, PALETTE, REPO_ROOT)
    except p2data.Phase2DataError as exc:
        raise BuildError(f"Phase 2 data: {exc}") from exc
    try:
        p3_view = p3data.build_phase3_view(
            phase2_bundle,
            PALETTE,
            REPO_ROOT,
            p2_summary=(phase2_bundle.get("results") or {}).get("summary"),
        )
    except p3data.Phase3DataError as exc:
        raise BuildError(f"Phase 3 data: {exc}") from exc
    p3_raw = phase2_bundle.get("phase3") or {}
    p3_theory = p3_raw.get("theory") or _pending_section()
    p3_view["theory"] = p3_theory
    p3_view["lab_notebook"] = p3_raw.get("lab_notebook") or _pending_section()
    p3_view["hooks"] = PHASE3_HOOKS
    figures.update(p2_view["figures"])
    figures.update(p3_view.get("figures", {}))
    fallbacks.update(p2_view["fallbacks"])
    fallbacks.update(p3_view.get("fallbacks", {}))
    figures_json = json.dumps(figures, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    plotly_js_text = read_text(PLOTLY_JS)
    m = re.search(r"plotly\.js v([0-9.]+)", plotly_js_text[:3000])
    plotly_js_version = m.group(1) if m else "unknown"

    def inline_js(text: str) -> str:
        """Prevent an inlined JS string literal from prematurely closing its <script> tag."""
        return re.sub(r"</script", r"<\\/script", text, flags=re.IGNORECASE)

    assets = {
        "css": read_text(STATIC_DIR / "paper.css").replace("</style", "<\\/style"),
        "charts_js": inline_js(read_text(STATIC_DIR / "charts.js")),
        "exhibits_js": inline_js(read_text(STATIC_DIR / "exhibits.js")),
        "trajectory_js": inline_js(read_text(STATIC_DIR / "trajectory.js")),
        "comparison_js": inline_js(read_text(STATIC_DIR / "comparison.js")),
        "phase3_js": inline_js(read_text(STATIC_DIR / "phase3.js")),
        "paper_js": inline_js(read_text(STATIC_DIR / "paper.js")),
        "plotly_js": inline_js(plotly_js_text),
        "mathjax_js": inline_js(read_text(MATHJAX_JS)),
    }

    theory = phase2_bundle.get("theory", _pending_section())
    literature = phase2_bundle.get("literature", _pending_section())
    # ---- Lab notebooks (§10.3): render Markdown+TeX at build time, normalise links ---- 
    lab_notebook_html, lab_notebook_meta = render_lab_notebook(phase2_bundle.get("lab_notebook", {}))
    p3_lab_notebook_html, p3_lab_notebook_meta = render_lab_notebook(p3_raw.get("lab_notebook", {}))

    manifest_rel = None
    manifest_sha = ""
    manifest_display = ""
    if phase2_bundle.get("manifest"):
        manifest_path_obj = Path(phase2_bundle["manifest"])
        try:
            manifest_rel = manifest_path_obj.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            manifest_rel = manifest_path_obj.name
        manifest_sha = phase2_bundle.get("manifest_sha") or ""
        try:
            manifest_display = manifest_path_obj.read_text(encoding="utf-8").strip()
        except OSError:
            manifest_display = ""
    elif DEFAULT_MANIFEST.exists():
        manifest_display = read_text(DEFAULT_MANIFEST).strip()

    # Key headline numbers come from summary.json, so the narrative stays tied to data.
    t50 = targets["50pct"]["ratios"]
    t80 = targets["80pct"]["ratios"]
    facts = {
        "r50_loop": f"{t50['cot_over_looped_flops_ratio']:.2f}×",
        "r50_std": f"{t50['cot_over_std_c_flops_ratio']:.2f}×",
        "r80_loop": f"{t80['cot_over_looped_flops_ratio']:.2f}×",
        "r80_std": f"{t80['cot_over_std_c_flops_ratio']:.2f}×",
        "plotly_py_version": plotly.__version__,
        "plotly_js_version": plotly_js_version,
        "mathjax_version": MATHJAX_VERSION,
        "summary_sha": sha256_file(summary_path)[:12],
        "config_sha": sha256_file(config_path)[:12],
        "geometry_rows": len(geometry_rows),
        "colouring_rows": len(colouring_rows),
        "diversity_rows": len(diversity_rows),
        "probe_rows": len(probe_rows),
        "seed": config.get("seed"),
        "model_default": config.get("model", {}),
        "theory_count": theory.get("count", 0) if theory.get("loaded") else 0,
        "p3_theory_count": p3_theory.get("count", 0) if p3_theory.get("loaded") else 0,
        "theory_total_count": (theory.get("count", 0) if theory.get("loaded") else 0) + (p3_theory.get("count", 0) if p3_theory.get("loaded") else 0),
        "p3_theory_sha": (p3_theory.get("sha256") or "")[:12],
        "theory_sha": (theory.get("sha256") or "")[:12],
        "p3_enabled": bool(p3_raw.get("enabled")),
        "p3_official_pending": not bool((p3_raw.get("official") or {}).get("loaded")),
        "reference_count": literature.get("count", 0) if literature.get("loaded") else 0,
        "literature_sha": (literature.get("sha256") or "")[:12],
        "manifest_rel": manifest_rel,
        "manifest_name": phase2_bundle.get("manifest_name"),
        "manifest_sha": manifest_sha[:12],
    }

    return {
        "title": TITLE,
        "subtitle": SUBTITLE,
        "paper_date": PAPER_DATE,
        "edition": EDITION,
        "build_time": build_time,
        "toc": TOC,
        "scorecard": build_scorecard(p2_view, p3_view),
        "tables": {
            "geometry": build_geometry_table(geometry_rows),
            "colouring": build_colouring_table(colouring_rows),
            "cost": build_cost_table(targets),
            "diversity": build_diversity_table(diversity_rows),
            "probes": build_probe_table(probe_rows),
        },
        "fallbacks": fallbacks,
        "figures_json": figures_json,
        "assets": assets,
        "phase2": phase2_bundle,
        "phase3": p3_raw,
        "p2": p2_view,
        "p3": p3_view,
        "theory": theory,
        "literature": literature,
        "lab_notebook_html": lab_notebook_html,
        "lab_notebook_meta": lab_notebook_meta,
        "p3_lab_notebook_html": p3_lab_notebook_html,
        "p3_lab_notebook_meta": p3_lab_notebook_meta,
        "ref_numbers": literature.get("numbers", {}) if literature.get("loaded") else {},
        "ref_tips": literature.get("tips", {}) if literature.get("loaded") else {},
        "hooks": PHASE2_HOOKS,
        "facts": facts,
        "manifest_display": manifest_display,
    }


def render_html(out_path: Path, phase2_bundle: dict[str, Any] | None = None) -> Path:
    summary_path = DEFAULT_SUMMARY
    config_path = DEFAULT_CONFIG
    summary = load_json(summary_path)
    config = load_json(config_path)

    if phase2_bundle is None:
        phase2_bundle = load_phase2_bundle(None)

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals["fmt_pct"] = fmt_pct
    env.globals["fmt_flops"] = fmt_flops
    env.globals["fmt_int"] = fmt_int
    env.globals["fmt_ratio"] = fmt_ratio
    template = env.get_template("paper.html.j2")

    build_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ctx = build_context(
        summary,
        config,
        summary_path=summary_path,
        config_path=config_path,
        phase2_bundle=phase2_bundle,
        build_time=build_time,
    )
    html = template.render(**ctx)
    validate_rendered_html(html, phase2_bundle)

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[atlas] wrote {out_path} ({size_mb:.2f} MiB)")
    print(
        "[atlas] inlined: Plotly {pv} (JS {jv}) + MathJax {mj}; manifest: {mf}; theory: {th}; literature: {lit}; optional empirical keys: {opt}".format(
            pv=ctx["facts"]["plotly_py_version"],
            jv=ctx["facts"]["plotly_js_version"],
            mj=ctx["facts"]["mathjax_version"],
            mf=ctx["facts"]["manifest_name"] or "none (legacy Phase 1-only preview)",
            th=f"{ctx['facts']['theory_count']} cards" if ctx["theory"].get("loaded") else "pending",
            lit=f"{ctx['facts']['reference_count']} refs" if ctx["literature"].get("loaded") else "pending",
            opt=", ".join(f"{k}={'loaded' if ctx['phase2'][k].get('loaded') else 'pending'}" for k in OPTIONAL_PHASE2_KEYS),
        )
    )
    if ctx["p3"].get("enabled"):
        print(
            "[atlas] phase3: theory={th}, cost={co}, monitoring={mo}, implicit={im}, official={of}".format(
                th=f"{ctx['facts']['p3_theory_count']} cards" if ctx["p3"]["theory"].get("loaded") else "pending",
                co="loaded" if ctx["p3"]["evidence"]["cost"] else "pending",
                mo="loaded" if ctx["p3"]["evidence"]["monitoring"] else "pending",
                im="loaded" if ctx["p3"]["evidence"]["implicit"] else "pending",
                of="loaded" if ctx["p3"]["evidence"]["official"] else "pending",
            )
        )
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output HTML path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--phase2-manifest",
        type=Path,
        default=None,
        help="Optional Phase 2 manifest JSON. Use phase2/paper/phase2_manifest.json for the "
        "empirical integration build (theory + literature + official results + diagnostics + replication); "
        "omit for a Phase 1-only pending build.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        bundle = load_phase2_bundle(args.phase2_manifest)
        render_html(args.out, bundle)
    except (ManifestError, FileNotFoundError, BuildError, KeyError) as exc:
        print(f"[atlas] error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
