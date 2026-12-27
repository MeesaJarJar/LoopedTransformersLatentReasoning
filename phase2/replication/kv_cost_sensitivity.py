"""Re-evaluate saved coloring checkpoints and compute KV-cache-aware analytic costs.

For every seed (20261226 official, 20261227/20261228 replication):
  * rebuild the seed's deterministic coloring test split with
    src.tasks_coloring.build_coloring_datasets(cfg, seed);
  * load each saved coloring checkpoint (9 direct conditions + 1 CoT model);
  * run greedy decoding with the existing root generators
    (generate_coloring_direct / generate_coloring_cot) for every direct
    condition and every CoT budget T in {0, 8, 16, 32, 64};
  * verify per-condition validity and no-KV-cache mean FLOPs (and CoT trace /
    marker rates) match the saved official JSON for that seed; fail loudly on
    any mismatch;
  * compute an optimistic KV-cache-aware analytic FLOP count for every example
    from its actual generation path (trace length, voluntary vs forced marker),
    and recompute matched-validity (50% / 80%) cost ratios under both the
    no-cache and cached conventions.

KV-cache convention (optimistic, analytic, NOT implemented / not measured)
--------------------------------------------------------------------------
Same matmul-only FLOP convention as src/flops.py and THEORY.md
PROP-COST-FORWARD / PROP-COST-KV:
  one multiply-add = 2 FLOPs; embeddings, LayerNorm, softmax, GELU, dropout,
  bias adds, residual/loop-embedding adds and sampling are excluded; no cache
  memory/bandwidth/kernel overhead is counted.
For width d, FFN width h, vocab V, L block applications per forward call:
  full pass over S tokens (prefill):   F(S; L)   = L*(8*S*d^2 + 4*S^2*d + 4*S*d*h) + 2*S*d*V
  one cached decode token at total context length S (attends to S keys incl. itself):
      F_dec(S; L) = L*(8*d^2 + 4*S*d + 4*d*h) + 2*d*V
Here total context length S = number of cached tokens + the new token.

Per-example cached path (P = PROMPT_LEN = 17, G = N_NODES = 6 answer tokens):
  * Direct: prefill P (LM head over all P positions, matching F(P;L)); then
    G-1 = 5 single-token decode steps for answer tokens 1..5 at total context
    lengths P+1..P+G-1, each with a one-position head; the final answer token
    is emitted from those logits and not fed back. This equals the closed form
    C_kv(P,G;L) of PROP-COST-KV.
  * CoT forced marker at budget T = 0: the forced ANSWER_MARK is appended to
    the prompt before any decoding, so prefill covers P+1 tokens (F(P+1;L),
    head over all P+1 positions); then 5 decode steps for answer tokens 1..5
    at total lengths P+2..P+6, each with a one-position head.
  * CoT forced marker at budget T > 0 (trace_len = T): prefill P (F(P;L));
    then T single-token trace feeds at total lengths P+1..P+T. Feeds
    s=1..T-1 also pay a one-position head (they sample trace tokens 2..T);
    the T-th trace feed only populates the cache for the forced marker and
    pays no head. Then the forced marker is fed as a single-token decode at
    S = P+T+1 with a one-position head (it samples colour 1), followed by 5
    colour feeds at S = P+T+2..P+T+6, each with a one-position head.
  * CoT voluntary marker at trace length m (< budget; m can be 0): prefill P;
    then m trace feeds at S = P+1..P+m (each with a one-position head, the
    last one sampling ANSWER_MARK), the marker feed at S=P+m+1 (one-position
    head samples colour 1), and 5 colour feeds at S=P+m+2..P+m+6 (each with a
    one-position head). Total decode steps = m+6, all with a one-position head.

The path of every example is known exactly from the generator outputs
(trace_len, marker_emitted, forced_marker), so cached cost is averaged over
exact per-example paths, not a mean-trace-length approximation.

Run from the project root:
  D:\\python312\\python.exe -m phase2.replication.kv_cost_sensitivity
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config  # noqa: E402
from src.exp_coloring import coloring_conditions, EXP_DIR as EXP2_DIR  # noqa: E402
from src.flops import block_forward_flops, forward_flops  # noqa: E402
from src.models import ModelSpec, spec_from_dict  # noqa: E402
from src.summarize import TARGETS, interpolate_flops_at_validity  # noqa: E402
from src.tasks_coloring import (  # noqa: E402
    N_NODES,
    PROMPT_LEN,
    build_coloring_datasets,
    evaluate_colorings,
    generate_coloring_cot,
    generate_coloring_direct,
    mask_to_prompt,
)
from src.train import load_checkpoint  # noqa: E402
from src.utils import resolve_device  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "results" / "phase2" / "replication"
DEFAULT_JSON = DEFAULT_OUT_DIR / "kv_sensitivity.json"
DEFAULT_MD = DEFAULT_OUT_DIR / "kv_sensitivity.md"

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

ROW_ORDER = [
    "looped_r1", "looped_r2", "looped_r4", "looped_r8",
    "std_c_r1", "std_c_r2", "std_c_r4", "std_c_r8",
    "std_p",
    "cot_std_c_r8__T0", "cot_std_c_r8__T8", "cot_std_c_r8__T16",
    "cot_std_c_r8__T32", "cot_std_c_r8__T64",
]

CAVEATS = [
    "Cached FLOPs are an optimistic analytic hypothetical, not an implemented decoder, runtime, wall-clock, latency, energy or production-LLM cost. They assume an exact KV cache, one prefill, single-token decode passes, and ignore cache memory/bandwidth, kernel overhead and sampling.",
    "Both no-cache and cached counts are analytic matmul-only counts under the src/flops.py + THEORY.md PROP-COST-FORWARD/PROP-COST-KV convention (1 multiply-add = 2 FLOPs; embeddings, LayerNorm, softmax, GELU, dropout, biases, residual/loop-embedding adds and sampling excluded).",
    "Pre-fill applies the LM head over all prefill positions (matching F(S;L) in src/flops.py and THEORY.md); decode steps pay a one-position head only when a token is sampled. A last-position-only prefill head would reduce direct costs slightly.",
    "Phase 1 no-KV-cache ratios are inflated relative to cached decoding because they re-run the whole growing prefix for every generated token; the cached sensitivity shows how much of the CoT/direct gap is due to that implementation detail. Ratios remain implementation- and baseline-specific even after caching.",
    "The CoT baseline is an 8-layer standard model trained with oracle DFS traces; at T=0 it is already 8 layers while Looped-R1 is 1 layer, so part of the cost gap reflects the baseline depth choice and oracle supervision, not latent looping per se.",
    "n=3 training seeds; per-seed values, means, ranges and SDs are descriptive (SD is sample SD across seeds, ddof=1), not high-powered confidence intervals. Each seed also has its own coloring train/test split (build_coloring_datasets uses seed+22000).",
    "Matched-validity costs use the same interpolation as src/summarize.py: sort evaluated points by FLOPs ascending, take the first point with validity >= target (boundary value if it is the lowest point), otherwise linear validity vs log10(FLOPs) between bracketing points. No extrapolation. At 50% the direct curves hit the lowest-point boundary.",
    "Validity-authoritative checks: every seed's checkpoints were re-evaluated greedily on that seed's test split; validity and no-cache mean FLOPs match the saved official JSONs exactly (within 1e-9 relative tolerance).",
]


# ---------------------------------------------------------------------------
# Analytic cost helpers
# ---------------------------------------------------------------------------
def _dims(spec: ModelSpec | dict[str, Any]) -> tuple[int, int, int]:
    if isinstance(spec, ModelSpec):
        return int(spec.d_model), int(spec.d_ff), int(spec.vocab_size)
    return int(spec["d_model"]), int(spec["d_ff"]), int(spec["vocab_size"])


def prefill_flops(seq_len: int, num_blocks: int, spec: ModelSpec | dict[str, Any]) -> int:
    """Full causal pass over seq_len tokens, LM head over all positions (= src.flops.forward_flops)."""
    return int(forward_flops(int(seq_len), int(num_blocks), spec))


def cached_decode_step_flops(total_context_len: int, num_blocks: int, spec: ModelSpec | dict[str, Any], with_head: bool = True) -> int:
    """One token through all blocks with a KV cache of total length S (cached + current).

    b_dec(S) = 8*d^2 + 4*S*d + 4*d*h; optional one-position LM head 2*d*V.
    """
    s = int(total_context_len)
    if s < 1:
        raise ValueError("total_context_len must be >= 1")
    d, ff, vocab = _dims(spec)
    blocks = int(num_blocks)
    val = blocks * (8 * d * d + 4 * s * d + 4 * d * ff)
    if with_head:
        val += 2 * d * vocab
    return int(val)


def kv_closed_form_consecutive(prompt_len: int, n_generated: int, num_blocks: int, spec: ModelSpec | dict[str, Any]) -> int:
    """Closed form C_kv(P,G;L) from THEORY.md PROP-COST-KV (consecutive generation)."""
    p, g, L = int(prompt_len), int(n_generated), int(num_blocks)
    d, ff, vocab = _dims(spec)
    b_p = block_forward_flops(p, d, ff)
    return int(
        L * (b_p + (g - 1) * (8 * d * d + 4 * d * ff) + 4 * d * ((g - 1) * p + g * (g - 1) // 2))
        + 2 * d * vocab * (p + g - 1)
    )


def cached_direct_flops(prompt_len: int, n_generated: int, num_blocks: int, spec: ModelSpec | dict[str, Any]) -> int:
    """Cached cost for consecutive direct generation: prefill P + G-1 decode steps at S=P+1..P+G-1."""
    p, g, L = int(prompt_len), int(n_generated), int(num_blocks)
    total = prefill_flops(p, L, spec)
    for i in range(1, g):
        total += cached_decode_step_flops(p + i, L, spec, with_head=True)
    # Cross-check against the PROP-COST-KV closed form.
    closed = kv_closed_form_consecutive(p, g, L, spec)
    if total != closed:
        raise AssertionError(f"direct cached sum {total} != PROP-COST-KV closed form {closed}")
    return int(total)


def cached_cot_flops(
    prompt_len: int,
    num_blocks: int,
    spec: ModelSpec | dict[str, Any],
    *,
    budget: int,
    trace_len: int,
    marker_emitted: bool,
    forced_marker: bool,
) -> int:
    """Optimistic KV-cache FLOPs for one realized CoT example path."""
    p = int(prompt_len)
    L = int(num_blocks)
    t = int(trace_len)
    b = int(budget)
    if p < 1 or b < 0:
        raise ValueError("invalid prompt_len/budget")
    if marker_emitted and forced_marker:
        raise ValueError("marker cannot be both emitted and forced")
    if not marker_emitted and not forced_marker:
        raise ValueError("either marker_emitted or forced_marker must be true")
    if marker_emitted:
        if b == 0 or t >= b:
            raise ValueError(f"emitted marker requires 0 <= trace_len < budget: t={t}, budget={b}")
        # prefill P -> trace token 1 (head in prefill); then spans S=P+1..P+t+6:
        #   t trace feeds (last samples marker? no: feed s=t samples marker),
        #   marker feed (samples colour 1), 5 colour feeds (sample colours 2..6).
        # Every one of these t+6 decode steps samples a token -> with_head=True.
        total = prefill_flops(p, L, spec)
        for i in range(1, t + 6 + 1):
            total += cached_decode_step_flops(p + i, L, spec, with_head=True)
        return int(total)
    # Forced marker.
    if t != b:
        raise ValueError(f"forced marker requires trace_len == budget: t={t}, budget={b}")
    if b == 0:
        # ANSWER_MARK is appended to the prompt before any decoding: prefill covers P+1 tokens
        # (head over all P+1 positions, matching F(P+1;L)); then 5 colour feeds P+2..P+6 with head.
        total = prefill_flops(p + 1, L, spec)
        for i in range(2, 6 + 1):
            total += cached_decode_step_flops(p + i, L, spec, with_head=True)
        return int(total)
    # Forced marker after T > 0 generated trace tokens.
    total = prefill_flops(p, L, spec)
    for s in range(1, t + 1):
        # Feed trace token s at total context length P+s. Feeds 1..T-1 sample trace tokens 2..T (head);
        # feed T only populates the cache for the forced marker (no head).
        total += cached_decode_step_flops(p + s, L, spec, with_head=(s < t))
    # Marker feed at S=P+T+1 samples colour 1; then 5 colour feeds at S=P+T+2..P+T+6.
    for i in range(1, 6 + 1):
        total += cached_decode_step_flops(p + t + i, L, spec, with_head=True)
    return int(total)


def no_cache_cot_path_flops(
    prompt_len: int,
    num_blocks: int,
    spec: ModelSpec | dict[str, Any],
    *,
    trace_len: int,
    marker_emitted: bool,
    forced_marker: bool,
) -> int:
    """Independent per-example no-cache path count, to cross-check generator flops."""
    p, L, t = int(prompt_len), int(num_blocks), int(trace_len)
    if marker_emitted:
        call_lengths = [p + s for s in range(t + 1)]  # last call samples ANSWER_MARK at context p+t
    else:
        call_lengths = [p + s for s in range(t)]  # forced marker triggers no call
    call_lengths += [p + t + 1 + j for j in range(N_NODES)]  # 6 answer calls at p+t+1 .. p+t+6
    return int(sum(forward_flops(s, L, spec) for s in call_lengths))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _stats(values: list[float], seed_order: list[int] | None = None) -> dict[str, Any]:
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
    if seed_order is not None:
        out["per_seed"] = {str(k): v for k, v in zip(seed_order, vals)}
    return out


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    tmp.replace(path)


def _curve_from_rows(rows: list[dict[str, Any]], cost_key: str) -> dict[str, list[dict[str, Any]]]:
    curves: dict[str, list[dict[str, Any]]] = {"looped": [], "std_c": [], "cot": []}
    for row in rows:
        if row["kind"] == "looped":
            curves["looped"].append(
                {"label": f"looped_r{row['loops']}", "mean_inference_flops": row[cost_key], "valid_rate": row["valid_rate"]}
            )
        elif row["kind"] == "std_c":
            curves["std_c"].append(
                {"label": f"std_c_r{row['num_blocks']}", "mean_inference_flops": row[cost_key], "valid_rate": row["valid_rate"]}
            )
        elif row["kind"] == "cot":
            curves["cot"].append(
                {"label": f"cot_T{row['budget']}", "mean_inference_flops": row[cost_key], "valid_rate": row["valid_rate"]}
            )
    return curves


def _interp_targets(curves: dict[str, list[dict[str, Any]]], targets: tuple[float, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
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
        out[tkey] = {"target": t, "looped": looped, "std_c": std_c, "cot": cot, "ratios": ratios}
    return out


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return "—"
        return f"{float(x):.{nd}f}"
    return str(x)


def _fe(x: Any) -> str:
    return "—" if x is None else f"{float(x):.3e}"


def _markdown(summary: dict[str, Any]) -> str:
    seed_order = [str(s) for s in summary["meta"]["seeds"]]
    L: list[str] = []
    L.append("# KV-cache-aware analytic cost sensitivity — coloring (3 seeds)")
    L.append("")
    L.append(f"_Generated: {summary['meta']['generated_utc']}_")
    L.append("")
    L.append("## What this is")
    L.append("")
    L.append(
        "Every saved coloring checkpoint from the official run (`results/default`) and the two replication seeds "
        "(`seed_20261227`, `seed_20261228`) was re-evaluated greedily on that seed's deterministic test split. "
        "Validity and no-cache FLOPs reproduce the saved JSONs; cached FLOPs are then computed analytically from each "
        "example's realized generation path (trace length and voluntary/forced marker)."
    )
    L.append("")
    L.append(f"Device for re-evaluation: `{summary['meta']['device']['resolved_device']}` ({summary['meta']['device']['info'].get('reason')}).")
    L.append("")
    L.append("### Conventions (optimistic KV cache; analytic, not implemented)")
    L.append("")
    L.append("- FLOP convention identical to `src/flops.py` and `THEORY.md` PROP-COST-FORWARD / PROP-COST-KV: 1 multiply-add = 2 FLOPs; matmuls only. Embeddings, LayerNorm, softmax, GELU, dropout, biases, residual/loop-embedding adds, sampling, cache memory and memory bandwidth are excluded.")
    L.append("- Prefill over S tokens: `F(S;L) = L*(8*S*d^2 + 4*S^2*d + 4*S*d*h) + 2*S*d*V` (LM head over all prefill positions, matching the no-cache counter).")
    L.append("- One cached decode token at total context length S: `F_dec(S;L) = L*(8*d^2 + 4*S*d + 4*d*h) + 2*d*V` (`2*d*V` only when a token is sampled from that step).")
    L.append("- **Direct (6 answer tokens, prompt P=17):** prefill P, then 5 decode feeds for answer tokens 1–5 at S=18..22, each with a one-position head; answer token 6 is emitted and not fed back. Equals the PROP-COST-KV closed form `C_kv(P,G;L)`.")
    L.append("- **CoT forced at T=0:** forced `ANSWER_MARK` is appended to the prompt before decoding, so prefill covers P+1=18 tokens (`F(18;L)`, head over all 18 positions), then 5 colour feeds at S=19..23 with a one-position head.")
    L.append("- **CoT forced at T>0 (trace length = T):** prefill P; T trace feeds at S=P+1..P+T (the first T−1 pay a one-position head to sample trace tokens 2..T; the T-th only populates the cache, no head); forced marker feed at S=P+T+1 (samples colour 1); 5 colour feeds at S=P+T+2..P+T+6. All colour-feeding steps pay a one-position head.")
    L.append("- **CoT voluntary marker at trace length m (< T; m may be 0):** prefill P; m trace feeds at S=P+1..P+m (the last samples the marker); marker feed at S=P+m+1 (samples colour 1); 5 colour feeds at S=P+m+2..P+m+6. Every decode step carries a one-position head; total m+6 decode steps.")
    L.append("- Cached cost is averaged over exact per-example realized paths, not a mean-trace-length approximation. All conditions run `L=R` loops (Looped-R) or `L=R` untied blocks (Std_c-R), and CoT uses `L=8` untied blocks.")
    L.append("")
    L.append("## Caveats")
    L.append("")
    for c in summary["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append("## Verification and sanity checks")
    L.append("")
    v = summary["verification"]
    L.append(f"- Saved checkpoints re-evaluated: **{v['n_checkpoints']}** across {len(seed_order)} seeds × {v['n_conditions']} conditions; CoT budgets evaluated: {v['budgets']}.")
    L.append(f"- Validity and no-cache mean FLOPs match saved per-seed JSONs for every condition/budget/seed: **{'PASS' if v['json_match_passed'] else 'FAIL'}** (max validity abs diff {v['max_validity_abs_diff']:.3e}; max no-cache FLOPs rel diff {v['max_no_cache_rel_diff']:.3e}; tolerance 1e-9).")
    L.append(f"- Per-example no-cache path cross-check (recomputed call lengths vs generator `flops`): **{'PASS' if v['path_no_cache_passed'] else 'FAIL'}** ({v['n_example_paths_checked']} example-paths, max abs diff {v['max_path_no_cache_abs_diff']:.3e}).")
    L.append(f"- Cached ≤ no-cache for every example-path: **{'PASS' if v['cached_le_no_cache_passed'] else 'FAIL'}** ({v['n_cached_le_checks']} comparisons; minimum saving {v['min_cached_saving_flops']:.3e} FLOPs; equality only where expected, e.g. none here).")
    L.append(f"- Budget monotonicity of mean no-cache and mean cached FLOPs (T=0≤8≤16≤32≤64) per seed: **{'PASS' if v['budget_monotonicity_passed'] else 'FAIL'}**.")
    L.append(f"- Direct cost monotonicity in R (R1<R2<R4<R8 for Looped and Std_c, both regimes): **{'PASS' if v['direct_monotonicity_passed'] else 'FAIL'}**.")
    L.append(f"- Official-seed no-cache interpolation matches `results/default/summary.json` exactly: **{'PASS' if v['official_summary_match_passed'] else 'FAIL'}** (max abs diff {v['official_summary_max_abs_diff']:.3e}).")
    L.append(f"- Theory worked checks (Looped-R2 direct no-cache 16,946,816 / cached 3,164,416; CoT R8 T=0 no-cache 70,143,872 / cached 13,022,592): **{'PASS' if v['theory_worked_checks_passed'] else 'FAIL'}**.")
    if v.get("replication_summary_cross_check"):
        rc = v["replication_summary_cross_check"]
        L.append(f"- Cross-check against `replication_summary.json` no-cache interpolation: **{'PASS' if rc.get('passed') else 'n/a'}** (max abs diff {rc.get('max_abs_diff', 0.0):.3e}).")
    L.append("")
    L.append("## Per-row validity, no-cache FLOPs and cached FLOPs (3-seed mean [min, max])")
    L.append("")
    L.append("Seeds: " + ", ".join(seed_order) + ". No-cache/cached ratio < 1 is the cached fraction of no-cache cost.")
    L.append("")
    L.append("| Row | Kind | Budget | Valid rate | No-cache FLOPs | Cached FLOPs | Cached / no-cache | Mean trace len | Forced marker rate |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary["rows"]:
        m = row["metrics"]
        b = "—" if row["budget"] is None else str(row["budget"])
        vv = m["valid_rate"]
        nc = m["mean_no_cache_flops"]
        cc = m["mean_cached_flops"]
        rat = m["cached_over_no_cache"]
        tl = m.get("mean_trace_len") or {}
        fm = m.get("forced_marker_rate") or {}
        L.append(
            f"| {row['row_id']} | {row['kind']} | {b} | {_fmt(vv['mean'], 3)} [{_fmt(vv['min'], 3)}, {_fmt(vv['max'], 3)}] | "
            f"{_fe(nc['mean'])} [{_fe(nc['min'])}, {_fe(nc['max'])}] | {_fe(cc['mean'])} [{_fe(cc['min'])}, {_fe(cc['max'])}] | "
            f"{_fmt(rat['mean'], 3)} [{_fmt(rat['min'], 3)}, {_fmt(rat['max'], 3)}] | "
            f"{_fmt(tl.get('mean'), 2) if tl.get('n', 0) else '—'} | {_fmt(fm.get('mean'), 3) if fm.get('n', 0) else '—'} |"
        )
    L.append("")
    L.append("Per-seed cached FLOPs (no-cache FLOPs are identical across seeds for direct rows and budget-determined for CoT):")
    L.append("")
    L.append("| Row | " + " | ".join(f"Cached seed {s}" for s in seed_order) + " | " + " | ".join(f"Valid seed {s}" for s in seed_order) + " |")
    L.append("|---|" + "---:|" * (2 * len(seed_order)))
    for row in summary["rows"]:
        m = row["metrics"]
        cc = m["mean_cached_flops"]["per_seed"]
        vv = m["valid_rate"]["per_seed"]
        L.append(
            f"| {row['row_id']} | " + " | ".join(_fe(cc[s]) for s in seed_order) + " | " + " | ".join(_fmt(vv[s], 3) for s in seed_order) + " |"
        )
    L.append("")

    cost = summary["cost_interpolation"]
    L.append("## Cost at matched validity: no-cache vs optimistic cached")
    L.append("")
    L.append("Same interpolation as `src/summarize.py` (lowest compute reaching target, else linear validity vs log10 FLOPs; no extrapolation). `Aggregate` interpolates the 3-seed mean curves. Ratio > 1 means CoT used more FLOPs than the direct reference.")
    L.append("")
    L.append("### Per-seed ratios and mean [min, max]")
    L.append("")
    header = "| Target | Regime | Ratio | " + " | ".join(f"Seed {s}" for s in seed_order) + " | Mean [min, max] | SD | Aggregate |"
    L.append(header)
    L.append("|---:|---|---|" + "---:|" * (len(seed_order) + 3))
    for tkey in cost["no_cache"]["targets"]:
        for regime in ("no_cache", "cached"):
            entry = cost[regime]["targets"][tkey]
            for rname in ("cot_over_looped", "cot_over_std_c"):
                st = entry["ratios_summary"][rname]
                per = " | ".join(_fmt(st["per_seed"][s], 2) for s in seed_order)
                L.append(
                    f"| {tkey} | {regime} | {rname} | {per} | {_fmt(st['mean'], 2)} [{_fmt(st['min'], 2)}, {_fmt(st['max'], 2)}] | "
                    f"{_fmt(st['sd'], 2)} | {_fmt(entry['aggregate_curve']['ratios'].get(rname), 2)} |"
                )
    L.append("")
    L.append("### Matched-validity FLOPs by regime (3-seed mean curve and per-seed mean [min, max])")
    L.append("")
    L.append("| Target | Regime | Looped FLOPs (aggregate) | Std_c FLOPs (aggregate) | CoT FLOPs (aggregate) | CoT FLOPs per-seed mean [min, max] |")
    L.append("|---:|---|---:|---:|---:|---:|")
    for tkey in cost["no_cache"]["targets"]:
        for regime in ("no_cache", "cached"):
            entry = cost[regime]["targets"][tkey]
            ag = entry["aggregate_curve"]
            cot_st = _stats([entry["per_seed"][s]["cot_flops"] for s in seed_order])
            L.append(
                f"| {tkey} | {regime} | {_fe(ag['looped'].get('flops'))} | {_fe(ag['std_c'].get('flops'))} | {_fe(ag['cot'].get('flops'))} | "
                f"{_fe(cot_st['mean'])} [{_fe(cot_st['min'])}, {_fe(cot_st['max'])}] |"
            )
    L.append("")
    L.append("### How much caching changes the ratio (per-seed mean [min, max])")
    L.append("")
    L.append("| Target | Ratio | No-cache mean [min, max] | Cached mean [min, max] | Cached / no-cache ratio | Bracketing rows (no-cache, official seed) | Bracketing rows (cached, official seed) |")
    L.append("|---:|---|---:|---:|---:|---|---|")
    for tkey in cost["no_cache"]["targets"]:
        for rname in ("cot_over_looped", "cot_over_std_c"):
            sn = cost["no_cache"]["targets"][tkey]["ratios_summary"][rname]
            sc = cost["cached"]["targets"][tkey]["ratios_summary"][rname]
            cmp_st = cost["comparison"][tkey][rname]["summary"]
            br_nc = cost["no_cache"]["targets"][tkey]["per_seed"][seed_order[0]]
            br_c = cost["cached"]["targets"][tkey]["per_seed"][seed_order[0]]
            if rname == "cot_over_looped":
                b_nc = f"{br_nc['cot_bracketing_labels'][0]}→{br_nc['cot_bracketing_labels'][1]} / {br_nc['looped_bracketing_labels'][0]}→{br_nc['looped_bracketing_labels'][1]}"
                b_c = f"{br_c['cot_bracketing_labels'][0]}→{br_c['cot_bracketing_labels'][1]} / {br_c['looped_bracketing_labels'][0]}→{br_c['looped_bracketing_labels'][1]}"
            else:
                b_nc = f"{br_nc['cot_bracketing_labels'][0]}→{br_nc['cot_bracketing_labels'][1]} / {br_nc['std_c_bracketing_labels'][0]}→{br_nc['std_c_bracketing_labels'][1]}"
                b_c = f"{br_c['cot_bracketing_labels'][0]}→{br_c['cot_bracketing_labels'][1]} / {br_c['std_c_bracketing_labels'][0]}→{br_c['std_c_bracketing_labels'][1]}"
            L.append(
                f"| {tkey} | {rname} | {_fmt(sn['mean'], 2)} [{_fmt(sn['min'], 2)}, {_fmt(sn['max'], 2)}] | "
                f"{_fmt(sc['mean'], 2)} [{_fmt(sc['min'], 2)}, {_fmt(sc['max'], 2)}] | {_fmt(cmp_st['mean'], 3)} [{_fmt(cmp_st['min'], 3)}, {_fmt(cmp_st['max'], 3)}] | {b_nc} | {b_c} |"
            )
    L.append("")
    L.append("## Per-seed matched-validity detail")
    L.append("")
    L.append("| Target | Regime | Seed | Looped FLOPs | Std_c FLOPs | CoT FLOPs | CoT / Looped | CoT / Std_c | CoT bracketing |")
    L.append("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for tkey in cost["no_cache"]["targets"]:
        for regime in ("no_cache", "cached"):
            entry = cost[regime]["targets"][tkey]
            for s in seed_order:
                ps = entry["per_seed"][s]
                L.append(
                    f"| {tkey} | {regime} | {s} | {_fe(ps['looped_flops'])} | {_fe(ps['std_c_flops'])} | {_fe(ps['cot_flops'])} | "
                    f"{_fmt(ps['ratios'].get('cot_over_looped'), 2)} | {_fmt(ps['ratios'].get('cot_over_std_c'), 2)} | "
                    f"{ps['cot_bracketing_labels'][0]}→{ps['cot_bracketing_labels'][1]} |"
                )
    L.append("")
    L.append("Files: `results/phase2/replication/kv_sensitivity.json` (full per-row, per-seed data and checks), `results/phase2/replication/kv_sensitivity.md` (this file).")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _evaluate_seed(spec_cfg: dict[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Re-evaluate every coloring checkpoint for one seed and compute cached/no-cache costs."""
    seed = int(spec_cfg["seed"])
    seed_dir = Path(spec_cfg["dir"])
    cfg = load_config(spec_cfg["config"])
    if int(cfg["seed"]) != seed:
        raise ValueError(f"Config seed {cfg['seed']} != expected {seed}")
    ccfg = cfg["coloring"]
    data = build_coloring_datasets(cfg, seed)
    test_examples = data["test"]
    prompts = np.asarray([mask_to_prompt(ex["mask"]) for ex in test_examples], dtype=np.int64)
    test_masks_hash = hashlib.sha256(
        ",".join(str(int(ex["mask"])) for ex in test_examples).encode("ascii")
    ).hexdigest()
    n_test = len(test_examples)

    seed_checks: dict[str, Any] = {
        "seed": seed,
        "n_test": n_test,
        "test_masks_sha256": test_masks_hash,
        "conditions_checked": 0,
        "budget_rows_checked": 0,
        "max_validity_abs_diff": 0.0,
        "max_no_cache_rel_diff": 0.0,
        "max_no_cache_abs_diff": 0.0,
        "max_trace_len_abs_diff": 0.0,
        "max_marker_rate_abs_diff": 0.0,
        "max_forced_rate_abs_diff": 0.0,
        "n_example_paths_checked": 0,
        "max_path_no_cache_abs_diff": 0.0,
        "n_cached_le_checks": 0,
        "min_cached_saving_flops": None,
        "cached_le_no_cache_passed": True,
        "json_match_passed": True,
        "path_no_cache_passed": True,
    }

    conds = coloring_conditions(cfg)
    exp_dir = seed_dir / EXP2_DIR
    ckpt_dir = seed_dir / "checkpoints" / EXP2_DIR

    rows: list[dict[str, Any]] = []
    # Expected official no-cache interpolation for cross-check later.
    for cond in conds:
        cond_id = cond["id"]
        official = _read_json(exp_dir / f"{cond_id}.json")
        ckpt_path = ckpt_dir / f"{cond_id}.pt"
        model, payload = load_checkpoint(ckpt_path, device=device)
        if str(payload.get("condition_id")) != cond_id:
            raise ValueError(f"Checkpoint condition id mismatch: {payload.get('condition_id')} vs {cond_id}")
        spec = model.spec
        blocks = int(model.num_blocks)
        if spec.to_dict() != official["model_spec"]:
            raise ValueError(f"Model spec mismatch vs JSON for {seed}/{cond_id}")
        seed_checks["conditions_checked"] += 1

        if cond["mode"] == "direct":
            out = generate_coloring_direct(
                model, prompts, batch_size=int(ccfg.get("eval_batch_size", 512)), device=device, temperature=0.0
            )
            ev = evaluate_colorings(test_examples, out["answers"])
            d = official["eval"]["direct"]
            valid_rate = float(ev["valid_rate"])
            n_valid = int(ev["n_valid"])
            mean_nc = float(np.mean(out["flops"]))
            vdiff = abs(valid_rate - float(d["valid_rate"]))
            fdiff = abs(mean_nc - float(d["mean_inference_flops"]))
            frel = fdiff / max(1e-30, abs(float(d["mean_inference_flops"])))
            seed_checks["max_validity_abs_diff"] = max(seed_checks["max_validity_abs_diff"], vdiff)
            seed_checks["max_no_cache_abs_diff"] = max(seed_checks["max_no_cache_abs_diff"], fdiff)
            seed_checks["max_no_cache_rel_diff"] = max(seed_checks["max_no_cache_rel_diff"], frel)
            if n_valid != int(d["n_valid"]) or vdiff > 1e-12 or frel > 1e-9 or int(ev["n"]) != int(d["n"]):
                seed_checks["json_match_passed"] = False
                raise AssertionError(
                    f"No-cache re-evaluation mismatch for seed {seed}, {cond_id}: "
                    f"valid {valid_rate} vs {d['valid_rate']} (n_valid {n_valid} vs {d['n_valid']}), "
                    f"flops {mean_nc} vs {d['mean_inference_flops']}"
                )
            cached_const = cached_direct_flops(PROMPT_LEN, N_NODES, blocks, spec)
            cached_arr = np.full(n_test, float(cached_const), dtype=np.float64)
            nc_arr = np.asarray(out["flops"], dtype=np.float64)
            if nc_arr.shape != (n_test,) or not np.allclose(nc_arr, mean_nc, rtol=0, atol=1e-6):
                raise AssertionError(f"Unexpected direct flops array for {seed}/{cond_id}")
            # Path cross-check (6 calls at P..P+G-1).
            path_nc = int(sum(forward_flops(PROMPT_LEN + j, blocks, spec) for j in range(N_NODES)))
            pdiff = abs(path_nc - float(nc_arr[0]))
            seed_checks["max_path_no_cache_abs_diff"] = max(seed_checks["max_path_no_cache_abs_diff"], pdiff)
            if pdiff > 1e-6:
                seed_checks["path_no_cache_passed"] = False
                raise AssertionError(f"Direct path no-cache mismatch {seed}/{cond_id}: {path_nc} vs {nc_arr[0]}")
            # cached <= no-cache per example
            savings = nc_arr - cached_arr
            if not bool(np.all(savings >= 0)):
                seed_checks["cached_le_no_cache_passed"] = False
                raise AssertionError(f"cached > no-cache for {seed}/{cond_id}")
            seed_checks["n_example_paths_checked"] += int(nc_arr.size)
            seed_checks["n_cached_le_checks"] += int(nc_arr.size)
            min_sav = float(savings.min())
            seed_checks["min_cached_saving_flops"] = (
                min_sav if seed_checks["min_cached_saving_flops"] is None else min(seed_checks["min_cached_saving_flops"], min_sav)
            )
            rows.append(
                {
                    "row_id": cond_id,
                    "condition": cond_id,
                    "kind": cond["kind"],
                    "mode": "direct",
                    "budget": None,
                    "loops": cond.get("loops"),
                    "num_blocks": blocks,
                    "params": int(official["params"]),
                    "n": n_test,
                    "valid_rate": valid_rate,
                    "n_valid": n_valid,
                    "mean_no_cache_flops": mean_nc,
                    "mean_cached_flops": float(np.mean(cached_arr)),
                    "cached_over_no_cache": float(np.mean(cached_arr) / mean_nc),
                    "mean_trace_len": None,
                    "marker_emitted_rate": None,
                    "forced_marker_rate": None,
                    "voluntary_count": None,
                    "forced_count": None,
                    "trace_len_histogram": None,
                    "no_cache_flops_min": float(nc_arr.min()),
                    "no_cache_flops_max": float(nc_arr.max()),
                    "cached_flops_min": float(cached_arr.min()),
                    "cached_flops_max": float(cached_arr.max()),
                }
            )
        else:
            for T in [int(b) for b in ccfg["cot_budgets"]]:
                bkey = str(T)
                ref = official["eval"]["budgets"][bkey]
                out = generate_coloring_cot(
                    model, prompts, budget=T, batch_size=int(ccfg.get("cot_eval_batch_size", 256)), device=device, temperature=0.0
                )
                ev = evaluate_colorings(test_examples, out["answers"])
                valid_rate = float(ev["valid_rate"])
                n_valid = int(ev["n_valid"])
                nc_arr = np.asarray(out["flops"], dtype=np.float64)
                mean_nc = float(np.mean(nc_arr))
                trace_len = np.asarray(out["trace_len"], dtype=np.int64)
                marker_emitted = np.asarray(out["marker_emitted"], dtype=bool)
                forced_marker = np.asarray(out["forced_marker"], dtype=bool)

                vdiff = abs(valid_rate - float(ref["valid_rate"]))
                fdiff = abs(mean_nc - float(ref["mean_inference_flops"]))
                frel = fdiff / max(1e-30, abs(float(ref["mean_inference_flops"])))
                tldiff = abs(float(np.mean(trace_len)) - float(ref["mean_trace_len"]))
                mdiff = abs(float(np.mean(marker_emitted)) - float(ref["marker_emitted_rate"]))
                frdiff = abs(float(np.mean(forced_marker)) - float(ref["forced_marker_rate"]))
                seed_checks["max_validity_abs_diff"] = max(seed_checks["max_validity_abs_diff"], vdiff)
                seed_checks["max_no_cache_abs_diff"] = max(seed_checks["max_no_cache_abs_diff"], fdiff)
                seed_checks["max_no_cache_rel_diff"] = max(seed_checks["max_no_cache_rel_diff"], frel)
                seed_checks["max_trace_len_abs_diff"] = max(seed_checks["max_trace_len_abs_diff"], tldiff)
                seed_checks["max_marker_rate_abs_diff"] = max(seed_checks["max_marker_rate_abs_diff"], mdiff)
                seed_checks["max_forced_rate_abs_diff"] = max(seed_checks["max_forced_rate_abs_diff"], frdiff)
                if (
                    n_valid != int(ref["n_valid"]) or vdiff > 1e-12 or frel > 1e-9 or int(ev["n"]) != int(ref["n"])
                    or tldiff > 1e-12 or mdiff > 1e-12 or frdiff > 1e-12
                ):
                    seed_checks["json_match_passed"] = False
                    raise AssertionError(
                        f"No-cache re-evaluation mismatch for seed {seed}, {cond_id} T={T}: "
                        f"valid {valid_rate} vs {ref['valid_rate']}, n_valid {n_valid} vs {ref['n_valid']}, "
                        f"flops {mean_nc} vs {ref['mean_inference_flops']}, trace {np.mean(trace_len)} vs {ref['mean_trace_len']}, "
                        f"marker {np.mean(marker_emitted)} vs {ref['marker_emitted_rate']}, forced {np.mean(forced_marker)} vs {ref['forced_marker_rate']}"
                    )

                cached_arr = np.zeros(n_test, dtype=np.float64)
                hist: dict[str, int] = {}
                for i in range(n_test):
                    tlen = int(trace_len[i])
                    me = bool(marker_emitted[i])
                    fm = bool(forced_marker[i])
                    # Consistency of realized path flags.
                    if T == 0:
                        if not (fm and not me and tlen == 0):
                            raise AssertionError(f"T=0 path flags invalid seed {seed} idx {i}: t={tlen} me={me} fm={fm}")
                    elif me:
                        if fm or not (0 <= tlen < T):
                            raise AssertionError(f"voluntary path flags invalid seed {seed} T={T} idx {i}: t={tlen} me={me} fm={fm}")
                    elif fm:
                        if not (tlen == T):
                            raise AssertionError(f"forced path requires trace_len==T seed {seed} T={T} idx {i}: t={tlen}")
                    else:
                        raise AssertionError(f"neither marker flag set seed {seed} T={T} idx {i}")
                    cached_arr[i] = float(
                        cached_cot_flops(
                            PROMPT_LEN, blocks, spec, budget=T, trace_len=tlen, marker_emitted=me, forced_marker=fm
                        )
                    )
                    pnc = no_cache_cot_path_flops(
                        PROMPT_LEN, blocks, spec, trace_len=tlen, marker_emitted=me, forced_marker=fm
                    )
                    pdiff = abs(float(pnc) - float(nc_arr[i]))
                    seed_checks["max_path_no_cache_abs_diff"] = max(seed_checks["max_path_no_cache_abs_diff"], pdiff)
                    if pdiff > 1e-6:
                        seed_checks["path_no_cache_passed"] = False
                        raise AssertionError(
                            f"CoT per-example no-cache path mismatch seed {seed} {cond_id} T={T} idx {i}: {pnc} vs {nc_arr[i]} (t={tlen} me={me} fm={fm})"
                        )
                    hist[str(tlen)] = hist.get(str(tlen), 0) + 1
                savings = nc_arr - cached_arr
                if not bool(np.all(savings >= 0)):
                    seed_checks["cached_le_no_cache_passed"] = False
                    raise AssertionError(f"cached > no-cache for {seed}/{cond_id} T={T}")
                seed_checks["n_example_paths_checked"] += int(nc_arr.size)
                seed_checks["n_cached_le_checks"] += int(nc_arr.size)
                min_sav = float(savings.min())
                seed_checks["min_cached_saving_flops"] = (
                    min_sav if seed_checks["min_cached_saving_flops"] is None else min(seed_checks["min_cached_saving_flops"], min_sav)
                )
                seed_checks["budget_rows_checked"] += 1
                rows.append(
                    {
                        "row_id": f"{cond_id}__T{T}",
                        "condition": cond_id,
                        "kind": cond["kind"],
                        "mode": "cot",
                        "budget": T,
                        "loops": None,
                        "num_blocks": blocks,
                        "params": int(official["params"]),
                        "n": n_test,
                        "valid_rate": valid_rate,
                        "n_valid": n_valid,
                        "mean_no_cache_flops": mean_nc,
                        "mean_cached_flops": float(np.mean(cached_arr)),
                        "cached_over_no_cache": float(np.mean(cached_arr) / mean_nc),
                        "mean_trace_len": float(np.mean(trace_len)),
                        "marker_emitted_rate": float(np.mean(marker_emitted)),
                        "forced_marker_rate": float(np.mean(forced_marker)),
                        "voluntary_count": int(marker_emitted.sum()),
                        "forced_count": int(forced_marker.sum()),
                        "trace_len_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
                        "no_cache_flops_min": float(nc_arr.min()),
                        "no_cache_flops_max": float(nc_arr.max()),
                        "cached_flops_min": float(cached_arr.min()),
                        "cached_flops_max": float(cached_arr.max()),
                    }
                )
    return rows, seed_checks


def _sanity_checks(
    rows_by_seed: dict[int, list[dict[str, Any]]],
    seed_order: list[int],
    seed_checks: dict[int, dict[str, Any]],
    cost_no_cache: dict[str, Any],
    cost_cached: dict[str, Any],
) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # 1. Budget monotonicity per seed (mean no-cache and mean cached nondecreasing in T).
    budget_mono = True
    budget_details: dict[str, Any] = {}
    for seed in seed_order:
        cot_rows = sorted([r for r in rows_by_seed[seed] if r["kind"] == "cot"], key=lambda r: r["budget"])
        nc_means = [r["mean_no_cache_flops"] for r in cot_rows]
        cc_means = [r["mean_cached_flops"] for r in cot_rows]
        tol = 1e-6
        ok = all(nc_means[i] <= nc_means[i + 1] + tol for i in range(len(nc_means) - 1)) and all(
            cc_means[i] <= cc_means[i + 1] + tol for i in range(len(cc_means) - 1)
        )
        budget_mono = budget_mono and ok
        budget_details[str(seed)] = {
            "budgets": [r["budget"] for r in cot_rows],
            "mean_no_cache_flops": nc_means,
            "mean_cached_flops": cc_means,
            "nondecreasing": ok,
            "T32_equals_T64": bool(
                cot_rows[-1]["budget"] == 64 and cot_rows[-2]["budget"] == 32
                and abs(cot_rows[-1]["mean_no_cache_flops"] - cot_rows[-2]["mean_no_cache_flops"]) < 1e-6
                and abs(cot_rows[-1]["mean_cached_flops"] - cot_rows[-2]["mean_cached_flops"]) < 1e-6
                and abs(cot_rows[-1]["valid_rate"] - cot_rows[-2]["valid_rate"]) < 1e-12
            ),
        }
    checks["budget_monotonicity"] = {"passed": bool(budget_mono), "per_seed": budget_details}

    # 2. Direct monotonicity in R for Looped and Std_c in both regimes.
    direct_mono = True
    direct_details: dict[str, Any] = {}
    for seed in seed_order:
        for kind in ("looped", "std_c"):
            sub = sorted([r for r in rows_by_seed[seed] if r["kind"] == kind], key=lambda r: r["loops"])
            nc = [r["mean_no_cache_flops"] for r in sub]
            cc = [r["mean_cached_flops"] for r in sub]
            loops = [r["loops"] for r in sub]
            ok = loops == [1, 2, 4, 8] and all(nc[i] < nc[i + 1] for i in range(len(nc) - 1)) and all(
                cc[i] < cc[i + 1] for i in range(len(cc) - 1)
            )
            direct_mono = direct_mono and ok
            direct_details[f"{seed}/{kind}"] = {"loops": loops, "no_cache": nc, "cached": cc, "strictly_increasing": ok}
    checks["direct_monotonicity"] = {"passed": bool(direct_mono), "per_seed_kind": direct_details}

    # 3. Theory worked examples.
    theory = {
        "looped_r2_direct_no_cache": {"expected": 16946816, "got": next(r["mean_no_cache_flops"] for r in rows_by_seed[seed_order[0]] if r["row_id"] == "looped_r2")},
        "looped_r2_direct_cached": {"expected": 3164416, "got": next(r["mean_cached_flops"] for r in rows_by_seed[seed_order[0]] if r["row_id"] == "looped_r2")},
        "cot_r8_T0_no_cache": {"expected": 70143872, "got": next(r["mean_no_cache_flops"] for r in rows_by_seed[seed_order[0]] if r["row_id"] == "cot_std_c_r8__T0")},
        "cot_r8_T0_cached": {"expected": 13022592, "got": next(r["mean_cached_flops"] for r in rows_by_seed[seed_order[0]] if r["row_id"] == "cot_std_c_r8__T0")},
    }
    for k, v in theory.items():
        v["ok"] = abs(float(v["expected"]) - float(v["got"])) < 1e-6
    checks["theory_worked_examples"] = {"passed": all(v["ok"] for v in theory.values()), "items": theory}

    # 4. Official no-cache interpolation matches results/default/summary.json.
    official_summary_p = REPO_ROOT / "results" / "default" / "summary.json"
    official_summary = _read_json(official_summary_p)
    ref_targets = official_summary["coloring"]["cost_interpolation"]["targets"]
    max_diff = 0.0
    ok = True
    for t in TARGETS:
        tkey = f"{int(round(t * 100))}pct"
        got = cost_no_cache["targets"][tkey]
        ref = ref_targets[tkey]
        for cname in ("looped", "std_c", "cot"):
            for field in ("reached", "flops", "method"):
                rv = ref[cname].get(field)
                gv = got["aggregate_curve"][cname].get(field) if field != "flops" else got["per_seed"][str(seed_order[0])][f"{cname}_flops"]
                if field == "flops":
                    if rv is None or gv is None:
                        good = rv is None and gv is None
                    else:
                        diff = abs(float(rv) - float(gv))
                        max_diff = max(max_diff, diff)
                        good = math.isclose(float(rv), float(gv), rel_tol=1e-12, abs_tol=1e-9)
                elif field == "reached":
                    good = bool(rv) == bool(gv)
                else:
                    # per_seed dict stores method under <curve>_method
                    got_m = got["per_seed"][str(seed_order[0])][f"{cname}_method"]
                    good = rv == got_m
                if not good:
                    ok = False
        ref_ratios = ref.get("ratios", {})
        got_ratios = got["per_seed"][str(seed_order[0])]["ratios"]
        key_map = {
            "cot_over_looped_flops_ratio": "cot_over_looped",
            "cot_over_std_c_flops_ratio": "cot_over_std_c",
            "std_c_over_looped_flops_ratio": "std_c_over_looped",
        }
        if set(key_map.get(k, k) for k in ref_ratios) != set(got_ratios):
            ok = False
        for rkey, rv in ref_ratios.items():
            if rkey not in key_map:
                ok = False
                continue
            gv = got_ratios[key_map[rkey]]
            diff = abs(float(rv) - float(gv))
            max_diff = max(max_diff, diff)
            if not math.isclose(float(rv), float(gv), rel_tol=1e-12, abs_tol=1e-9):
                ok = False
    if not ok:
        raise AssertionError("Official no-cache interpolation does not match results/default/summary.json")
    checks["official_summary_match"] = {"passed": True, "max_abs_diff": max_diff, "reference": "results/default/summary.json"}

    # 5. Cross-check against replication_summary.json if it exists.
    rep_p = DEFAULT_OUT_DIR / "replication_summary.json"
    cross: dict[str, Any] = {"present": rep_p.exists()}
    if rep_p.exists():
        rep = _read_json(rep_p)
        rep_cost = rep["cost_interpolation_no_cache"]["targets"]
        cmax = 0.0
        cok = True
        for tkey in cost_no_cache["targets"]:
            for s in seed_order:
                for cname in ("looped", "std_c", "cot"):
                    a = rep_cost[tkey]["per_seed"][str(s)][f"{cname}_flops"]
                    b = cost_no_cache["targets"][tkey]["per_seed"][str(s)][f"{cname}_flops"]
                    if (a is None) != (b is None):
                        cok = False
                    elif a is not None:
                        d = abs(float(a) - float(b))
                        cmax = max(cmax, d)
                        if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9):
                            cok = False
                for rname, a in rep_cost[tkey]["per_seed"][str(s)]["ratios"].items():
                    b = cost_no_cache["targets"][tkey]["per_seed"][str(s)]["ratios"][rname]
                    d = abs(float(a) - float(b))
                    cmax = max(cmax, d)
                    if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9):
                        cok = False
            for cname in ("looped", "std_c", "cot"):
                a = rep_cost[tkey]["aggregate_curve"][cname]["flops"]
                b = cost_no_cache["targets"][tkey]["aggregate_curve"][cname]["flops"]
                if (a is None) != (b is None):
                    cok = False
                elif a is not None:
                    d = abs(float(a) - float(b))
                    cmax = max(cmax, d)
                    if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9):
                        cok = False
        cross.update({"passed": bool(cok), "max_abs_diff": cmax})
        checks["replication_summary_cross_check"] = cross
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    seed_order = [int(s["seed"]) for s in SEED_SPECS]
    cfg0 = load_config(SEED_SPECS[0]["config"])
    device, dev_info = resolve_device(args.device, float(cfg0.get("cuda_min_free_gb", 2.0)))
    print(f"[kv] device={device} requested={dev_info['requested']} reason={dev_info['reason']} cuda_free_gb={dev_info.get('cuda_free_gb')}", flush=True)

    rows_by_seed: dict[int, list[dict[str, Any]]] = {}
    seed_checks: dict[int, dict[str, Any]] = {}
    seed_timings: dict[str, Any] = {}
    for spec in SEED_SPECS:
        seed = int(spec["seed"])
        t0 = time.perf_counter()
        rows, checks = _evaluate_seed(spec, device)
        secs = time.perf_counter() - t0
        rows_by_seed[seed] = rows
        seed_checks[seed] = checks
        seed_timings[str(seed)] = {"eval_seconds": secs, "rows": len(rows)}
        print(
            f"[kv] seed {seed}: {len(rows)} rows, {checks['conditions_checked']} checkpoints, "
            f"json_match={checks['json_match_passed']} max_nc_rel_diff={checks['max_no_cache_rel_diff']:.2e} "
            f"max_valid_diff={checks['max_validity_abs_diff']:.2e} cached<=nc={checks['cached_le_no_cache_passed']} "
            f"time={secs:.1f}s",
            flush=True,
        )

    # Aggregate rows across seeds.
    rows_out: list[dict[str, Any]] = []
    for row_id in ROW_ORDER:
        per_seed_rows = {seed: next(r for r in rows_by_seed[seed] if r["row_id"] == row_id) for seed in seed_order}
        first = per_seed_rows[seed_order[0]]
        metrics: dict[str, Any] = {}
        for mname in (
            "valid_rate", "n_valid", "mean_no_cache_flops", "mean_cached_flops", "cached_over_no_cache",
            "mean_trace_len", "marker_emitted_rate", "forced_marker_rate",
        ):
            vals = [per_seed_rows[s].get(mname) for s in seed_order]
            if all(v is None for v in vals):
                metrics[mname] = {"per_seed": {}, "mean": None, "min": None, "max": None, "range": None, "sd": None, "n": 0}
                continue
            st = _stats([float(v) for v in vals], seed_order)
            if mname in {"n_valid", "valid_rate", "mean_no_cache_flops", "mean_cached_flops", "cached_over_no_cache", "mean_trace_len", "marker_emitted_rate", "forced_marker_rate"}:
                pass
            metrics[mname] = st
        rows_out.append(
            {
                "row_id": row_id,
                "condition": first["condition"],
                "kind": first["kind"],
                "mode": first["mode"],
                "budget": first["budget"],
                "loops": first["loops"],
                "num_blocks": first["num_blocks"],
                "params": first["params"],
                "n": first["n"],
                "metrics": metrics,
                "per_seed": {str(s): per_seed_rows[s] for s in seed_order},
            }
        )

    # Matched-validity cost interpolation under both regimes, per seed and 3-seed mean curves.
    cost_interp: dict[str, Any] = {}
    for regime, cost_key in (("no_cache", "mean_no_cache_flops"), ("cached", "mean_cached_flops")):
        targets_out: dict[str, Any] = {}
        for t in TARGETS:
            tkey = f"{int(round(t * 100))}pct"
            per_seed: dict[str, Any] = {}
            for seed in seed_order:
                curves = _curve_from_rows(rows_by_seed[seed], cost_key)
                # Full cost interpolation targets (all TARGETS) for this seed/regime.
                full = _interp_targets(curves, TARGETS)
                c = full[tkey]
                per_seed[str(seed)] = {
                    "looped_flops": c["looped"].get("flops"),
                    "looped_reached": c["looped"].get("reached"),
                    "looped_method": c["looped"].get("method"),
                    "looped_bracketing_labels": c["looped"].get("bracketing_labels"),
                    "std_c_flops": c["std_c"].get("flops"),
                    "std_c_reached": c["std_c"].get("reached"),
                    "std_c_method": c["std_c"].get("method"),
                    "std_c_bracketing_labels": c["std_c"].get("bracketing_labels"),
                    "cot_flops": c["cot"].get("flops"),
                    "cot_reached": c["cot"].get("reached"),
                    "cot_method": c["cot"].get("method"),
                    "cot_bracketing_labels": c["cot"].get("bracketing_labels"),
                    "cot_bracketing_validity": c["cot"].get("bracketing_validity"),
                    "ratios": c["ratios"],
                }
            mean_rows = []
            for row_id in ROW_ORDER:
                rs = [next(r for r in rows_by_seed[seed] if r["row_id"] == row_id) for seed in seed_order]
                mean_rows.append(
                    {
                        "row_id": row_id,
                        "condition": rs[0]["condition"],
                        "kind": rs[0]["kind"],
                        "mode": rs[0]["mode"],
                        "budget": rs[0]["budget"],
                        "loops": rs[0]["loops"],
                        "num_blocks": rs[0]["num_blocks"],
                        "valid_rate": float(np.mean([r["valid_rate"] for r in rs])),
                        "mean_cached_flops": float(np.mean([r["mean_cached_flops"] for r in rs])),
                        "mean_no_cache_flops": float(np.mean([r["mean_no_cache_flops"] for r in rs])),
                    }
                )
            mean_curves = _curve_from_rows(mean_rows, cost_key)
            agg = _interp_targets(mean_curves, (t,))[tkey]
            ratios_summary: dict[str, Any] = {}
            for rname in ("cot_over_looped", "cot_over_std_c", "std_c_over_looped"):
                vals = [per_seed[str(s)]["ratios"].get(rname) for s in seed_order]
                if any(v is None for v in vals):
                    ratios_summary[rname] = {"per_seed": {str(s): v for s, v in zip(seed_order, vals)}, "mean": None, "min": None, "max": None, "range": None, "sd": None, "n": sum(v is not None for v in vals)}
                else:
                    ratios_summary[rname] = _stats([float(v) for v in vals], seed_order)
            targets_out[tkey] = {
                "target": t,
                "per_seed": per_seed,
                "ratios_summary": ratios_summary,
                "aggregate_curve": {
                    "curve_points": mean_curves,
                    "looped": agg["looped"],
                    "std_c": agg["std_c"],
                    "cot": agg["cot"],
                    "ratios": agg["ratios"],
                },
            }
        cost_interp[regime] = {
            "targets": targets_out,
            "cost_key": cost_key,
            "note": (
                "Same interpolation as src/summarize.py (interpolate_flops_at_validity); per-seed curves are each seed's own "
                "validity/FLOPs points; aggregate curve interpolates the 3-seed mean validity and mean FLOPs curves; no extrapolation."
            ),
        }

    # Comparison: cached ratio vs no-cache ratio.
    comparison: dict[str, Any] = {}
    for t in TARGETS:
        tkey = f"{int(round(t * 100))}pct"
        comparison[tkey] = {}
        for rname in ("cot_over_looped", "cot_over_std_c"):
            per: dict[str, Any] = {}
            for seed in seed_order:
                nc = cost_interp["no_cache"]["targets"][tkey]["per_seed"][str(seed)]["ratios"][rname]
                cc = cost_interp["cached"]["targets"][tkey]["per_seed"][str(seed)]["ratios"][rname]
                per[str(seed)] = {"no_cache": nc, "cached": cc, "cached_over_no_cache": cc / nc}
            comparison[tkey][rname] = {
                "per_seed": per,
                "summary": _stats([per[str(s)]["cached_over_no_cache"] for s in seed_order], seed_order),
            }

    # Aggregate verification + sanity checks.
    verification: dict[str, Any] = {
        "n_checkpoints": int(sum(c["conditions_checked"] for c in seed_checks.values())),
        "n_conditions": len(coloring_conditions(cfg0)),
        "budgets": [int(b) for b in cfg0["coloring"]["cot_budgets"]],
        "json_match_passed": all(c["json_match_passed"] for c in seed_checks.values()),
        "path_no_cache_passed": all(c["path_no_cache_passed"] for c in seed_checks.values()),
        "cached_le_no_cache_passed": all(c["cached_le_no_cache_passed"] for c in seed_checks.values()),
        "max_validity_abs_diff": max(c["max_validity_abs_diff"] for c in seed_checks.values()),
        "max_no_cache_rel_diff": max(c["max_no_cache_rel_diff"] for c in seed_checks.values()),
        "max_no_cache_abs_diff": max(c["max_no_cache_abs_diff"] for c in seed_checks.values()),
        "max_trace_len_abs_diff": max(c["max_trace_len_abs_diff"] for c in seed_checks.values()),
        "max_marker_rate_abs_diff": max(c["max_marker_rate_abs_diff"] for c in seed_checks.values()),
        "max_forced_rate_abs_diff": max(c["max_forced_rate_abs_diff"] for c in seed_checks.values()),
        "n_example_paths_checked": int(sum(c["n_example_paths_checked"] for c in seed_checks.values())),
        "max_path_no_cache_abs_diff": max(c["max_path_no_cache_abs_diff"] for c in seed_checks.values()),
        "n_cached_le_checks": int(sum(c["n_cached_le_checks"] for c in seed_checks.values())),
        "min_cached_saving_flops": min(c["min_cached_saving_flops"] for c in seed_checks.values() if c["min_cached_saving_flops"] is not None),
        "per_seed": {str(s): seed_checks[s] for s in seed_order},
    }
    consistency_checks = _sanity_checks(rows_by_seed, seed_order, seed_checks, cost_interp["no_cache"], cost_interp["cached"])
    verification["budget_monotonicity_passed"] = consistency_checks["budget_monotonicity"]["passed"]
    verification["direct_monotonicity_passed"] = consistency_checks["direct_monotonicity"]["passed"]
    verification["theory_worked_checks_passed"] = consistency_checks["theory_worked_examples"]["passed"]
    verification["official_summary_match_passed"] = consistency_checks["official_summary_match"]["passed"]
    verification["official_summary_max_abs_diff"] = consistency_checks["official_summary_match"]["max_abs_diff"]
    if "replication_summary_cross_check" in consistency_checks:
        verification["replication_summary_cross_check"] = consistency_checks["replication_summary_cross_check"]

    for key in ("json_match_passed", "path_no_cache_passed", "cached_le_no_cache_passed", "budget_monotonicity_passed", "direct_monotonicity_passed", "theory_worked_checks_passed", "official_summary_match_passed"):
        if not verification[key]:
            raise AssertionError(f"Sanity check failed: {key}")
    if "replication_summary_cross_check" in consistency_checks and consistency_checks["replication_summary_cross_check"].get("present") and not consistency_checks["replication_summary_cross_check"].get("passed", False):
        raise AssertionError("Cross-check against replication_summary.json failed")

    summary = {
        "meta": {
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "seeds": seed_order,
            "n_seeds": len(seed_order),
            "device": {"resolved_device": str(device), "info": dev_info},
            "timings_seconds": {"per_seed": seed_timings, "total": time.perf_counter() - t_start},
            "sd_definition": "sample standard deviation across seeds (ddof=1)",
            "conventions": {
                "flop_convention": "1 multiply-add = 2 FLOPs; matmuls only (QKV, attention scores, attention weighted sum, output proj, FFN, LM head); embeddings, LayerNorm, softmax, GELU, dropout, biases, residual/loop-embedding adds, sampling excluded; no cache memory/bandwidth.",
                "prefill": "F(S;L) = L*(8*S*d^2 + 4*S^2*d + 4*S*d*h) + 2*S*d*V (LM head over all prefill positions, matching src/flops.py).",
                "cached_decode_step": "F_dec(S;L) = L*(8*d^2 + 4*S*d + 4*d*h) + 2*d*V when a token is sampled from the step (S = total context length including the new token); head omitted when the step only populates the cache for a forced token.",
                "prompt_len": PROMPT_LEN,
                "answer_tokens": N_NODES,
                "direct": "prefill P (F(P;L)) + decode feeds for answer tokens 1..5 at S=P+1..P+5, each with one-position head; answer token 6 not fed back; equals PROP-COST-KV closed form.",
                "cot_forced_T0": "forced ANSWER_MARK appended to prompt before decoding: prefill P+1 (F(P+1;L)) + 5 colour feeds at S=P+2..P+6 with one-position head.",
                "cot_forced_T_gt_0": "prefill P + T trace feeds at S=P+1..P+T (heads on feeds 1..T-1 only) + marker feed at S=P+T+1 with head + 5 colour feeds at S=P+T+2..P+T+6 with head.",
                "cot_voluntary_trace_len_m": "prefill P + m+6 decode feeds at S=P+1..P+m+6, each with one-position head (feeds cover m trace tokens, the emitted marker, and 5 colour tokens).",
                "path_handling": "exact per-example realized path from generator outputs (trace_len, marker_emitted, forced_marker), not mean-trace-length approximation.",
                "caveat": "optimistic analytic hypothetical; not implemented, not measured wall-clock/runtime/energy.",
            },
        },
        "caveats": CAVEATS,
        "verification": verification,
        "sanity_checks": consistency_checks,
        "rows": rows_out,
        "cost_interpolation": {
            "no_cache": cost_interp["no_cache"],
            "cached": cost_interp["cached"],
            "comparison": comparison,
            "note": "Both regimes use the same interpolation method and targets as src/summarize.py; no extrapolation.",
        },
    }

    json_path = Path(args.json_out)
    md_path = Path(args.md_out)
    _write_json(json_path, summary)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_markdown(summary), encoding="utf-8")
    print(f"[kv] wrote {json_path} and {md_path} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
