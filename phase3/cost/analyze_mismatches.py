"""Diagnose any cached-vs-no-cache mismatches found by verify_kv_cache.py.

For each verification row with n_mismatch > 0, re-runs that row to locate the
mismatching examples, then compares cached vs no-cache decision logits at the
first divergent decision (max abs logit difference, allclose at tolerance,
allowed-set top-2 margins, chosen tokens, official saved prediction).  This
distinguishes genuine protocol/cache bugs from float32 near-tie argmax flips
where two allowed logits are within rounding error of each other.

Outputs (in --output-dir):
  verification_mismatch_analysis.json
  verification_mismatches.csv

Usage (from repository root):
  python -m phase3.cost.analyze_mismatches --output-dir results/phase3/cost
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase2.core.generate import generate_cot
from phase2.core.tasks import ANSWER_MARK, TRACE_ALLOWED, VALUE_IDS
from phase2.core.train import load_checkpoint
from phase3.cost.common import (
    DEFAULT_OFFICIAL_DIR,
    DEFAULT_OUTPUT_DIR,
    configure_torch_threads,
    ensure_dir,
    load_eval_splits,
    load_json,
    save_json,
    stratified_subset_indices,
    to_jsonable,
    utc_now_iso,
    write_csv,
)
from phase3.cost.kv_cache import (
    KVCachedStandardTransformer,
    choose_tokens_greedy,
    decode_cot_example_cached,
    decode_cot_example_nocache,
    generate_cot_cached,
    generate_cot_nocache_relaxed,
)

STRICT_CONTEXT_BUDGET_MAX = 16


def _mismatch_local_indices(out_a: dict[str, Any], out_b: dict[str, Any], n: int) -> list[int]:
    bad: list[int] = []
    comp_a = np.asarray(out_a.get("completed", np.ones(n, dtype=bool)), dtype=bool)
    comp_b = np.asarray(out_b.get("completed", np.ones(n, dtype=bool)), dtype=bool)
    for i in range(n):
        if bool(comp_a[i]) != bool(comp_b[i]):
            bad.append(i)
            continue
        if not (bool(comp_a[i]) and bool(comp_b[i])):
            continue
        ok = (
            int(out_a["final_tokens"][i]) == int(out_b["final_tokens"][i])
            and int(out_a["predictions"][i]) == int(out_b["predictions"][i])
            and list(out_a["trace_tokens"][i]) == list(out_b["trace_tokens"][i])
            and int(out_a["trace_len"][i]) == int(out_b["trace_len"][i])
            and bool(out_a["marker_emitted"][i]) == bool(out_b["marker_emitted"][i])
            and bool(out_a["forced_marker"][i]) == bool(out_b["forced_marker"][i])
        )
        if not ok:
            bad.append(i)
    return bad


def _masked_top2(logits: torch.Tensor, allowed: tuple[int, ...] | list[int]) -> dict[str, Any]:
    allowed_t = torch.as_tensor(list(allowed), dtype=torch.long, device=logits.device)
    masked = torch.full_like(logits, float("-inf"))
    masked[allowed_t] = logits[allowed_t]
    topv, topi = torch.topk(masked, 2)
    return {
        "top1_token": int(topi[0].item()),
        "top1_logit": float(topv[0].item()),
        "top2_token": int(topi[1].item()),
        "top2_logit": float(topv[1].item()),
        "margin": float(topv[0].item() - topv[1].item()),
    }


def _diagnose_example(
    model: torch.nn.Module,
    ex: dict[str, Any],
    budget: int,
    *,
    atol: float,
    rtol: float,
    near_tie_tol: float,
) -> dict[str, Any]:
    prompt = list(ex["prompt"])
    cached = decode_cot_example_cached(KVCachedStandardTransformer(model), prompt, budget, record_logits=True)
    ref = decode_cot_example_nocache(model, prompt, budget, record_logits=True)
    c_logits = cached["decision_logits"]
    r_logits = ref["decision_logits"]
    n_dec = min(len(c_logits), len(r_logits))
    divergence: dict[str, Any] | None = None
    for j in range(n_dec):
        # Last recorded decision is always the final-answer VALUE decision;
        # earlier decisions are trace decisions.
        is_final_c = j == len(c_logits) - 1
        is_final_r = j == len(r_logits) - 1
        if is_final_c != is_final_r:
            divergence = {
                "decision_index": j,
                "stage": "structural_length_mismatch",
                "cached_decisions": len(c_logits),
                "nocache_decisions": len(r_logits),
            }
            break
        stage = "final_answer" if is_final_c else "trace_step"
        allowed = VALUE_IDS if is_final_c else TRACE_ALLOWED
        cc = int(choose_tokens_greedy(c_logits[j].unsqueeze(0), allowed)[0].item())
        rr = int(choose_tokens_greedy(r_logits[j].unsqueeze(0), allowed)[0].item())
        if cc != rr:
            cl = c_logits[j].float()
            rl = r_logits[j].float()
            diff = (cl - rl).abs()
            c_top = _masked_top2(cl, allowed)
            r_top = _masked_top2(rl, allowed)
            max_margin = max(c_top["margin"], r_top["margin"])
            allclose_full = bool(torch.allclose(cl, rl, atol=atol, rtol=rtol))
            allowed_t = torch.as_tensor(list(allowed), dtype=torch.long)
            allclose_allowed = bool(torch.allclose(cl[allowed_t], rl[allowed_t], atol=atol, rtol=rtol))
            near_tie = bool(allclose_full and allclose_allowed and max_margin <= near_tie_tol)
            divergence = {
                "decision_index": int(j),
                "stage": stage,
                "cached_choice": cc,
                "nocache_choice": rr,
                "cached_choice_is_answer_mark": bool(cc == ANSWER_MARK),
                "nocache_choice_is_answer_mark": bool(rr == ANSWER_MARK),
                "allowed_tokens": list(allowed),
                "max_abs_logit_diff": float(diff.max().item()),
                "mean_abs_logit_diff": float(diff.mean().item()),
                "max_abs_logit_diff_allowed": float(diff[allowed_t].max().item()),
                "allclose_full_vocab": allclose_full,
                "allclose_allowed": allclose_allowed,
                "cached_top1_token": c_top["top1_token"],
                "cached_top1_logit": c_top["top1_logit"],
                "cached_top2_token": c_top["top2_token"],
                "cached_top2_logit": c_top["top2_logit"],
                "cached_margin": c_top["margin"],
                "nocache_top1_token": r_top["top1_token"],
                "nocache_top1_logit": r_top["top1_logit"],
                "nocache_top2_token": r_top["top2_token"],
                "nocache_top2_logit": r_top["top2_logit"],
                "nocache_margin": r_top["margin"],
                "max_top2_margin": float(max_margin),
                "near_tie_tol": float(near_tie_tol),
                "classification": "near_tie_float_rounding" if near_tie else "no_near_tie_explanation",
            }
            break
    if divergence is None:
        divergence = {
            "decision_index": None,
            "stage": "choices_identical" if len(c_logits) == len(r_logits) else "structural_length_mismatch",
            "cached_decisions": len(c_logits),
            "nocache_decisions": len(r_logits),
            "classification": "no_divergent_decision_found",
        }
    return {
        "cached": {
            "prediction": int(cached["prediction"]),
            "final_token": int(cached["final_token"]),
            "trace_tokens": list(cached["trace_tokens"]),
            "trace_len": int(cached["trace_len"]),
            "marker_emitted": bool(cached["marker_emitted"]),
            "forced_marker": bool(cached["forced_marker"]),
            "n_decisions": len(c_logits),
        },
        "nocache": {
            "prediction": int(ref["prediction"]),
            "final_token": int(ref["final_token"]),
            "trace_tokens": list(ref["trace_tokens"]),
            "trace_len": int(ref["trace_len"]),
            "marker_emitted": bool(ref["marker_emitted"]),
            "forced_marker": bool(ref["forced_marker"]),
            "n_decisions": len(r_logits),
        },
        "divergence": divergence,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analyze cached-vs-no-cache verification mismatches.")
    p.add_argument("--official-dir", default=str(DEFAULT_OFFICIAL_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--verification-json", default=None)
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--near-tie-tol", type=float, default=1e-4, help="Max allowed-set top-2 logit margin to classify float near-tie")
    p.add_argument("--device", default="cpu")
    p.add_argument("--num-threads", type=int, default=1)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_torch_threads(args.num_threads)
    official_dir = Path(args.official_dir)
    out_dir = ensure_dir(Path(args.output_dir))
    ver_path = Path(args.verification_json) if args.verification_json else out_dir / "verification.json"
    ver = load_json(ver_path)
    device = torch.device(args.device)
    meta = ver["meta"]
    vrows = ver["rows"]
    seeds = sorted({int(r["seed"]) for r in vrows})
    splits_needed = sorted({str(r["split"]) for r in vrows})
    data_splits = load_eval_splits(official_dir, splits_needed)
    n_examples_setting = int(meta.get("n_examples_per_split_budget", 0))
    subset_seed = int(meta.get("subset_seed", 0))

    mismatches: list[dict[str, Any]] = []
    mismatched_rows: list[dict[str, Any]] = []
    models: dict[int, torch.nn.Module] = {}
    npz_cache: dict[int, Any] = {}
    for row in vrows:
        if int(row.get("n_mismatch", 0)) <= 0:
            continue
        seed = int(row["seed"])
        split = str(row["split"])
        budget = int(row["budget"])
        mismatched_rows.append(row)
        if seed not in models:
            model, _ = load_checkpoint(official_dir / "checkpoints" / f"cot_l2__s{seed}.pt", device=device)
            model.eval()
            models[seed] = model
        model = models[seed]
        if seed not in npz_cache:
            p = official_dir / "conditions" / f"cot_l2__s{seed}.npz"
            npz_cache[seed] = np.load(p) if p.exists() else None
        npz = npz_cache[seed]
        full_exs = data_splits[split]
        sel = stratified_subset_indices(full_exs, n_examples_setting if n_examples_setting > 0 else len(full_exs), subset_seed)
        exs = [full_exs[i] for i in sel]
        relaxed = budget > STRICT_CONTEXT_BUDGET_MAX
        if relaxed:
            ref_out = generate_cot_nocache_relaxed(model, exs, budget, device=device, allow_overflow_skip=True)
            cached_out = generate_cot_cached(model, exs, budget, device=device, strict_context_guard=False, allow_overflow_skip=True)
        else:
            ref_out = generate_cot(model, exs, budget, batch_size=256, device=device)
            cached_out = generate_cot_cached(model, exs, budget, device=device, strict_context_guard=True)
        bad_local = _mismatch_local_indices(ref_out, cached_out, len(exs))
        # Fallback if recomputed row is now clean (e.g. nondeterminism); use recorded first mismatch.
        if not bad_local and row.get("first_mismatch_index") is not None:
            bad_local = [int(row["first_mismatch_index"])]
        for loc in bad_local:
            ex = exs[loc]
            diag = _diagnose_example(
                model, ex, budget, atol=float(args.atol), rtol=float(args.rtol), near_tie_tol=float(args.near_tie_tol)
            )
            official_pred = None
            official_match_cached = None
            official_match_nocache = None
            glob = sel[loc]
            if npz is not None and budget in {0, 1, 2, 4, 8, 12, 16}:
                key = f"cot__{split}__T{budget}__pred"
                if key in npz.files:
                    official_pred = int(npz[key][glob])
                    official_match_cached = bool(official_pred == int(diag["cached"]["prediction"]))
                    official_match_nocache = bool(official_pred == int(diag["nocache"]["prediction"]))
            mismatches.append(
                {
                    "seed": seed,
                    "split": split,
                    "budget": budget,
                    "local_index": int(loc),
                    "global_index": int(glob),
                    "example_index": int(ex.get("index", glob)),
                    "k": int(ex["k"]),
                    "prompt_len": len(ex["prompt"]),
                    "reference_kind": row.get("reference_kind"),
                    **diag,
                    "official_pred": official_pred,
                    "official_matches_cached": official_match_cached,
                    "official_matches_nocache": official_match_nocache,
                }
            )
            print(
                f"[mismatch] seed={seed} {split} T={budget} global_idx={glob} "
                f"stage={diag['divergence'].get('stage')} class={diag['divergence'].get('classification')} "
                f"margin={diag['divergence'].get('max_top2_margin')} max_abs_diff={diag['divergence'].get('max_abs_logit_diff')}"
            )

    n_mis = len(mismatches)
    n_near = sum(1 for m in mismatches if m["divergence"].get("classification") == "near_tie_float_rounding")
    n_other = n_mis - n_near
    overall = ver["overall"]
    n_compared = int(overall["n_examples_compared"])
    n_matched = int(overall["n_matched"])
    margins = [m["divergence"].get("max_top2_margin") for m in mismatches if m["divergence"].get("max_top2_margin") is not None]
    diffs = [m["divergence"].get("max_abs_logit_diff") for m in mismatches if m["divergence"].get("max_abs_logit_diff") is not None]
    tie_aware_matched = int(n_matched + n_near)
    payload = {
        "meta": {
            "schema": "phase3-cost-mismatch-analysis-v1",
            "generated_at": utc_now_iso(),
            "verification_json": str(ver_path),
            "atol": float(args.atol),
            "rtol": float(args.rtol),
            "near_tie_tol": float(args.near_tie_tol),
            "near_tie_definition": (
                "At the first divergent decision, cached and no-cache logits are allclose over the full vocabulary and "
                "over the allowed set at atol/rtol, and the larger allowed-set top-2 logit margin (cached or no-cache) is "
                "<= near_tie_tol. This indicates an argmax flip between two logits separated by float32 rounding-level "
                "differences, not a protocol/cache bug."
            ),
            "note": "Analysis re-runs only verification rows with n_mismatch > 0; all other rows matched exactly in verification.json.",
        },
        "summary": {
            "verification_n_compared": n_compared,
            "verification_n_matched_exact": n_matched,
            "verification_exact_match_rate": float(overall["match_rate"]) if overall.get("match_rate") is not None else None,
            "verification_n_mismatch": int(overall.get("n_mismatch", n_compared - n_matched)),
            "n_mismatch_rows": len(mismatched_rows),
            "n_mismatch_examples_analyzed": n_mis,
            "n_near_tie_float_rounding": n_near,
            "n_no_near_tie_explanation": n_other,
            "all_exact_mismatches_explained_by_float_near_tie": bool(n_mis > 0 and n_other == 0),
            "tie_aware_match_count": tie_aware_matched if n_other == 0 else None,
            "tie_aware_match_rate": float(tie_aware_matched / n_compared) if (n_other == 0 and n_compared) else None,
            "max_top2_margin_among_mismatches": max(margins) if margins else None,
            "max_abs_logit_diff_among_mismatches": max(diffs) if diffs else None,
            "interpretation": (
                "No mismatches: exact cached vs no-cache greedy parity."
                if n_mis == 0
                else (
                    "All exact argmax mismatches are float32 near-tie flips within logit tolerance; see mismatches list."
                    if n_other == 0
                    else "Some mismatches are NOT explained by float near-ties; investigate these first."
                )
            ),
        },
        "rows_with_mismatch_in_verification": mismatched_rows,
        "mismatches": mismatches,
    }
    save_json(out_dir / "verification_mismatch_analysis.json", payload)
    flat_rows = []
    for m in mismatches:
        d = m["divergence"]
        flat_rows.append(
            {
                "seed": m["seed"], "split": m["split"], "budget": m["budget"], "local_index": m["local_index"],
                "global_index": m["global_index"], "example_index": m["example_index"], "k": m["k"],
                "cached_prediction": m["cached"]["prediction"], "nocache_prediction": m["nocache"]["prediction"],
                "cached_trace_len": m["cached"]["trace_len"], "nocache_trace_len": m["nocache"]["trace_len"],
                "decision_index": d.get("decision_index"), "stage": d.get("stage"),
                "cached_choice": d.get("cached_choice"), "nocache_choice": d.get("nocache_choice"),
                "max_abs_logit_diff": d.get("max_abs_logit_diff"),
                "max_abs_logit_diff_allowed": d.get("max_abs_logit_diff_allowed"),
                "allclose_full_vocab": d.get("allclose_full_vocab"), "allclose_allowed": d.get("allclose_allowed"),
                "cached_margin": d.get("cached_margin"), "nocache_margin": d.get("nocache_margin"),
                "max_top2_margin": d.get("max_top2_margin"), "near_tie_tol": d.get("near_tie_tol"),
                "classification": d.get("classification"), "official_pred": m.get("official_pred"),
                "official_matches_cached": m.get("official_matches_cached"),
                "official_matches_nocache": m.get("official_matches_nocache"),
            }
        )
    write_csv(out_dir / "verification_mismatches.csv", flat_rows)
    print(
        f"[mismatch] analyzed={n_mis} near_tie={n_near} other={n_other} "
        f"exact_rate={payload['summary']['verification_exact_match_rate']} "
        f"tie_aware_rate={payload['summary']['tie_aware_match_rate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
