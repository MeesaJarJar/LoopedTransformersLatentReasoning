"""Experiment 3: sampling diversity on graph coloring + toy linear probes.

Diversity protocol (fixed-valid-sample budget)
---------------------------------------------
For each test graph and model/budget, draw ``samples_per_graph`` i.i.d. samples
at temperature T (default 1.0). Record the raw validity rate over all draws.
Then collect the first K valid colorings (K = ``valid_target``), canonicalise
them under color permutation, and measure unique valid colorings, coverage of
the graph's full canonical solution set, and Shannon entropy normalised by
log(min(K, canonical_total)). If fewer than K valid samples occur, all valid
samples are used and the graph is marked as not reaching the target. Diversity
numbers are therefore conditional on validity; raw validity and the fraction
of graphs reaching K are reported alongside. Because all models must produce
valid samples to enter the conditional set, this is a pragmatic comparable-
validity protocol, not a claim that raw validity is matched.

Probes are independent of the sampled outputs: see src/probes.py.
"""

from __future__ import annotations

import math
import random
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import resolve_output_dir
from .probes import build_probe_candidates, run_probe_analysis
from .tasks_coloring import (
    build_coloring_datasets,
    canonical_coloring,
    evaluate_colorings,
    generate_coloring_cot,
    generate_coloring_direct,
    mask_to_edge_bits,
    mask_to_prompt,
    validity_and_violations,
)
from .train import load_checkpoint
from .utils import ensure_dir, fmt_seconds, load_json, run_with_oom_fallback, save_json, set_seed

EXP_DIR = "exp3_side_tests"


def diversity_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    loops = [int(r) for r in cfg["loops"]]
    max_r = max(loops)
    cot_layers = int(cfg["coloring"].get("cot_layers", max_r))
    rows: list[dict[str, Any]] = []
    for R in loops:
        rows.append({"row_id": f"looped_r{R}", "condition": f"looped_r{R}", "kind": "looped", "mode": "direct", "loops": R, "budget": None})
    rows.append({"row_id": "std_p", "condition": "std_p", "kind": "std_p", "mode": "direct", "loops": None, "budget": None})
    rows.append({"row_id": f"std_c_r{max_r}", "condition": f"std_c_r{max_r}", "kind": "std_c", "mode": "direct", "loops": max_r, "budget": None})
    cot_cond = f"cot_std_c_r{cot_layers}"
    cot_budgets = [int(b) for b in cfg["diversity"].get("cot_budgets", cfg["coloring"]["cot_budgets"])]
    for T in cot_budgets:
        rows.append(
            {
                "row_id": f"{cot_cond}__T{T}",
                "condition": cot_cond,
                "kind": "cot",
                "mode": "cot",
                "loops": None,
                "budget": T,
            }
        )
    return rows


def _coloring_checkpoint_path(out_dir: Path, condition: str) -> Path:
    return out_dir / "checkpoints" / "exp2_coloring" / f"{condition}.pt"


def _run_sampling_and_metrics(
    cfg: dict[str, Any],
    row: dict[str, Any],
    model,
    examples: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    dcfg = cfg["diversity"]
    G = len(examples)
    attempts = int(dcfg["samples_per_graph"])
    K = int(dcfg["valid_target"])
    temperature = float(dcfg.get("temperature", 1.0))
    batch_size = int(dcfg.get("batch_size", 256))
    # Deterministic row seed without Python's salted hash().
    seed = int(cfg["seed"]) + 33000 + int(zlib.crc32(row["row_id"].encode("utf-8")) % 1_000_003)

    prompts = np.asarray([mask_to_prompt(ex["mask"]) for ex in examples], dtype=np.int64)
    expanded = np.repeat(prompts, attempts, axis=0)  # graph-major order
    t0 = time.perf_counter()
    if row["mode"] == "direct":
        out = generate_coloring_direct(model, expanded, batch_size=batch_size, device=device, temperature=temperature, seed=seed)
    else:
        out = generate_coloring_cot(
            model,
            expanded,
            budget=int(row["budget"]),
            batch_size=batch_size,
            device=device,
            temperature=temperature,
            seed=seed,
        )
    sample_seconds = time.perf_counter() - t0
    answers = out["answers"].reshape(G, attempts, 6)
    flops = out["flops"].reshape(G, attempts)
    trace_len = out["trace_len"].reshape(G, attempts)
    forced = out["forced_marker"].reshape(G, attempts)
    marker_emitted = out["marker_emitted"].reshape(G, attempts)

    edge_bits = np.stack([mask_to_edge_bits(ex["mask"]) for ex in examples], axis=0)  # (G,15)
    valid, _ = validity_and_violations(edge_bits[:, None, :], answers)  # (G, attempts)
    raw_valid_rate = float(valid.mean()) if valid.size else float("nan")

    per_graph: list[dict[str, Any]] = []
    for g, ex in enumerate(examples):
        valid_mask = valid[g]
        valid_idx = np.flatnonzero(valid_mask)
        n_valid = int(valid_idx.size)
        chosen = valid_idx[:K]
        collected = int(chosen.size)
        canon_total = int(len(ex["canonical_solutions"]))
        if collected > 0:
            canon_counts: dict[tuple[int, ...], int] = {}
            for idx in chosen:
                c = canonical_coloring(answers[g, int(idx)])
                canon_counts[c] = canon_counts.get(c, 0) + 1
            n_unique = len(canon_counts)
            coverage = n_unique / float(canon_total) if canon_total > 0 else None
            entropy = 0.0
            for count in canon_counts.values():
                p = count / float(collected)
                entropy -= p * math.log(p)
            denom = math.log(min(K, canon_total)) if min(K, canon_total) > 1 else 0.0
            norm_entropy = float(entropy / denom) if denom > 0 else 0.0
        else:
            n_unique = 0
            coverage = 0.0
            entropy = 0.0
            norm_entropy = 0.0
        reached = collected >= K
        per_graph.append(
            {
                "raw_valid_count": n_valid,
                "raw_valid_rate": n_valid / float(attempts),
                "collected_valid": collected,
                "reached_target": bool(reached),
                "unique_valid": n_unique,
                "canonical_total": canon_total,
                "coverage": float(coverage),
                "entropy_nats": float(entropy),
                "entropy_norm": float(norm_entropy),
            }
        )

    any_valid = [pg for pg in per_graph if pg["collected_valid"] > 0]
    reached_graphs = [pg for pg in per_graph if pg["reached_target"]]
    attempts_per_valid = [
        attempts / float(pg["raw_valid_count"]) for pg in per_graph if pg["raw_valid_count"] > 0
    ]
    metrics: dict[str, Any] = {
        "row_id": row["row_id"],
        "condition": row["condition"],
        "kind": row["kind"],
        "mode": row["mode"],
        "budget": row["budget"],
        "loops": row["loops"],
        "n_graphs": G,
        "samples_per_graph": attempts,
        "valid_target": K,
        "temperature": temperature,
        "raw_valid_rate": raw_valid_rate,
        "mean_raw_valid_rate_per_graph": float(np.mean([pg["raw_valid_rate"] for pg in per_graph])) if per_graph else None,
        "valid_target_fraction_collected": float(sum(pg["collected_valid"] for pg in per_graph) / float(G * K)) if G else None,
        "frac_graphs_with_any_valid": float(len(any_valid) / G) if G else None,
        "frac_graphs_reached_target": float(len(reached_graphs) / G) if G else None,
        "valid_samples_collected_per_graph": float(np.mean([pg["collected_valid"] for pg in per_graph])) if per_graph else None,
        "attempts_per_valid_mean": float(np.mean(attempts_per_valid)) if attempts_per_valid else None,
        "unique_valid_mean_given_valid": float(np.mean([pg["unique_valid"] for pg in any_valid])) if any_valid else None,
        "unique_valid_mean_all_graphs": float(np.mean([pg["unique_valid"] for pg in per_graph])) if per_graph else None,
        "coverage_mean_given_valid": float(np.mean([pg["coverage"] for pg in any_valid])) if any_valid else None,
        "coverage_mean_all_graphs": float(np.mean([pg["coverage"] for pg in per_graph])) if per_graph else None,
        "entropy_norm_mean_given_valid": float(np.mean([pg["entropy_norm"] for pg in any_valid])) if any_valid else None,
        "mean_inference_flops": float(np.mean(flops)) if flops.size else None,
        "mean_flops_per_valid_answer": (
            float(flops.sum() / max(1, int(valid.sum()))) if int(valid.sum()) > 0 else None
        ),
        "mean_trace_len": float(np.mean(trace_len)) if trace_len.size else None,
        "marker_emitted_rate": float(np.mean(marker_emitted)) if row["mode"] == "cot" and marker_emitted.size else None,
        "forced_marker_rate": float(np.mean(forced)) if row["mode"] == "cot" and forced.size else None,
        "sampling_seconds": sample_seconds,
        "seed": int(seed),
    }
    return {"metrics": metrics, "per_graph": per_graph}


def _row_artifacts(
    cfg: dict[str, Any],
    row: dict[str, Any],
    model,
    examples: list[dict[str, Any]],
    probe_candidates: list[dict[str, Any]],
    probe_train_graphs: set[int],
    probe_test_graphs: set[int],
    device: torch.device,
) -> dict[str, Any]:
    div = _run_sampling_and_metrics(cfg, row, model, examples, device)
    metrics = div["metrics"]
    metrics["device"] = str(device)
    probe_batch = int(cfg["diversity"].get("probe_batch_size", 256))
    t0 = time.perf_counter()
    probe = run_probe_analysis(
        model,
        probe_candidates,
        probe_train_graphs,
        probe_test_graphs,
        mode=row["mode"],
        budget=row["budget"],
        batch_size=probe_batch,
        device=device,
    )
    probe["extract_and_fit_seconds"] = time.perf_counter() - t0
    probe["row_id"] = row["row_id"]
    probe["condition"] = row["condition"]
    probe["kind"] = row["kind"]
    probe["mode"] = row["mode"]
    probe["budget"] = row["budget"]
    probe["loops"] = row["loops"]
    probe["device"] = str(device)
    return {"diversity": {"metrics": metrics, "per_graph": div["per_graph"]}, "probes": probe}


def run_diversity_experiment(
    cfg: dict[str, Any],
    out_dir: str | Path | None = None,
    device: torch.device | None = None,
    force: bool = False,
    log: bool = True,
) -> list[dict[str, Any]]:
    out_dir = resolve_output_dir(cfg, out_dir)
    exp_dir = ensure_dir(out_dir / EXP_DIR)
    div_dir = ensure_dir(exp_dir / "diversity")
    probe_dir = ensure_dir(exp_dir / "probes")
    if device is None:
        device = torch.device("cpu")
    dcfg = cfg["diversity"]

    # Build/select test graphs and check checkpoints before expensive work.
    data = build_coloring_datasets(cfg, int(cfg["seed"]))
    test_all = data["test"]
    n_graphs = min(int(dcfg["n_graphs"]), len(test_all))
    sel_rng = random.Random(int(cfg["seed"]) + 31000)
    selected_indices = sorted(sel_rng.sample(range(len(test_all)), n_graphs))
    examples = [test_all[i] for i in selected_indices]
    rows = diversity_rows(cfg)
    missing = sorted({row["condition"] for row in rows if not _coloring_checkpoint_path(out_dir, row["condition"]).exists()})
    if missing:
        raise FileNotFoundError(
            "Missing coloring checkpoints for diversity/probes: "
            + ", ".join(missing)
            + ". Run the coloring experiment first (python -m src.run_all --config ...)."
        )

    # Probe dataset + graph-level split, shared by all rows.
    probe_candidates = build_probe_candidates(examples, seed=int(cfg["seed"]) + 32000)
    probe_rng = random.Random(int(cfg["seed"]) + 32001)
    perm = list(range(n_graphs))
    probe_rng.shuffle(perm)
    n_train_g = max(1, int(round(float(dcfg.get("probe_train_graph_fraction", 0.7)) * n_graphs)))
    if n_graphs >= 2:
        n_train_g = min(n_train_g, n_graphs - 1)
    probe_train_graphs = set(perm[:n_train_g])
    probe_test_graphs = set(perm[n_train_g:])
    save_json(
        exp_dir / "protocol.json",
        {
            "n_graphs": n_graphs,
            "test_masks": [int(ex["mask"]) for ex in examples],
            "selection": "seeded sample of exp2 test graphs",
            "diversity": {k: v for k, v in dcfg.items() if k not in {"seed_offset"}},
            "rows": rows,
            "probe_train_graph_indices": sorted(probe_train_graphs),
            "probe_test_graph_indices": sorted(probe_test_graphs),
            "probe_n_candidates": len(probe_candidates),
        },
    )

    loaded_models: dict[str, Any] = {}
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        cond = row["condition"]
        if cond not in loaded_models:
            model, payload = load_checkpoint(_coloring_checkpoint_path(out_dir, cond), device="cpu")
            loaded_models[cond] = (model, payload)
        model, payload = loaded_models[cond]
        div_path = div_dir / f"{row['row_id']}.json"
        probe_path = probe_dir / f"{row['row_id']}.json"
        if not force and div_path.exists() and probe_path.exists():
            dres = load_json(div_path)
            pres = load_json(probe_path)
            out_rows.append({"row": row, "diversity": dres, "probes": pres})
            if log:
                m = dres["metrics"]
                print(
                    f"[exp3] skip {row['row_id']} (complete): raw_valid={m['raw_valid_rate']:.3f} "
                    f"unique_valid={m['unique_valid_mean_given_valid']}",
                    flush=True,
                )
            continue

        call_start = time.perf_counter()

        def _run(dev, row=row, model=model):
            return _row_artifacts(
                cfg, row, model, examples, probe_candidates, probe_train_graphs, probe_test_graphs, dev
            )

        artifacts, used_device = run_with_oom_fallback(_run, device, label=f"exp3/{row['row_id']}")
        dres = artifacts["diversity"]
        dres["metrics"]["device"] = str(used_device)
        pres = artifacts["probes"]
        pres["device"] = str(used_device)
        save_json(div_path, dres)
        save_json(probe_path, pres)
        out_rows.append({"row": row, "diversity": dres, "probes": pres})
        if log:
            m = dres["metrics"]
            vp = pres["validity"]
            ap = pres["violated_edges"]["macro_average_precision"]
            print(
                f"[exp3] done {row['row_id']}: raw_valid={m['raw_valid_rate']:.3f} "
                f"reachK={m['frac_graphs_reached_target']:.2f} "
                f"uniq_valid={m['unique_valid_mean_given_valid'] if m['unique_valid_mean_given_valid'] is None else round(m['unique_valid_mean_given_valid'], 2)} "
                f"cov={m['coverage_mean_given_valid'] if m['coverage_mean_given_valid'] is None else round(m['coverage_mean_given_valid'], 3)} "
                f"probe_auroc={vp['auroc'] if vp else None} edge_AP={ap} "
                f"time={fmt_seconds(time.perf_counter() - call_start)}",
                flush=True,
            )
    return out_rows
