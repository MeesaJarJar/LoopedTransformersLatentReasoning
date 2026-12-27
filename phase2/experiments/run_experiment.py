"""Main Phase 2 CLI runner: train + evaluate + summarize + diagnostics.

Examples (run from repository root):
    D:\\python312\\python.exe -m phase2.experiments.run_experiment --config phase2/configs/pilot.json
    D:\\python312\\python.exe -m phase2.experiments.run_experiment --config phase2/configs/pilot.json --only looped_r8 --force
    D:\\python312\\python.exe -m phase2.experiments.run_experiment --config phase2/configs/pilot.json --device cpu --skip-diagnostics
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.config import (
    clone_config,
    expand_conditions,
    expand_runs,
    load_config,
    public_config,
    resolve_output_dir,
)
from ..core.costs import COST_CONVENTIONS, cost_row_fields
from ..core.generate import (
    evaluate_cot_outputs,
    evaluate_direct_adaptive,
    evaluate_direct_predictions,
    generate_cot,
    generate_direct,
)
from ..core.models import build_model, spec_from_dict
from ..core.tasks import load_or_build_dataset
from ..core.train import (
    build_cot_samples,
    build_direct_samples,
    load_checkpoint,
    save_checkpoint,
    train_model,
)
from ..core.utils import (
    RunLogger,
    ensure_dir,
    fmt_seconds,
    load_json,
    now_iso,
    resolve_device,
    run_with_oom_fallback,
    save_json,
    set_seed,
)
from .diagnostics import resolve_diag_targets, run_diagnostics
from .summarize import summarize_output_dir

SPLITS = ("iid", "ood_mid", "ood_long")


def _data_seed(cfg: dict[str, Any]) -> int:
    return int(cfg["seed"]) + int(cfg.get("data", {}).get("data_seed_offset", 0))


def _cond_meta(cond: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "id", "arch", "target", "variant", "n_layers", "d_model", "d_ff", "params", "headline_t",
        "headline_mode", "training_mode", "eval_mode", "aux", "loop_sweep",
        "seed_offset", "hrt", "param_match", "spec",
    ]
    return {k: cond.get(k) for k in keys}


def effective_training_cfg(cfg: dict[str, Any], cond: dict[str, Any]) -> dict[str, Any]:
    tcfg = dict(cfg["training"])
    if cond["target"] == "cot" and isinstance(tcfg.get("cot_overrides"), dict):
        tcfg.update(tcfg["cot_overrides"])
    raw_tr = cond.get("raw", {}).get("training")
    if isinstance(raw_tr, dict):
        tcfg.update(raw_tr)
    return tcfg


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _evaluate_direct(model, data, cfg, cond, device, log_fn) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    ev_cfg = cfg.get("evaluation", {})
    tcfg = cfg["training"]
    batch_size = int(tcfg.get("eval_batch_size", 512))
    variant = cond["variant"]
    eval_mode = str(cond.get("eval_mode", "fixed_t"))
    headline_t = cond.get("headline_t")
    if cond.get("loop_sweep"):
        ts = sorted({int(t) for t in cond["loop_sweep"]})
    elif cond["arch"] == "hrt":
        ts = sorted({int(t) for t in ev_cfg.get("hrt_loop_sweep", list(range(1, 17)))})
    elif variant == "looped":
        ts = sorted({int(t) for t in ev_cfg.get("direct_loop_sweep", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16])})
    else:
        ts = list(range(1, int(cond["n_layers"]) + 1))
    if eval_mode == "fixed_t":
        if headline_t is None:
            raise ValueError(f"fixed_t condition {cond['id']} requires headline_t")
        headline_t = int(headline_t)
        if headline_t not in ts:
            ts = sorted(set(ts) | {headline_t})
    else:
        headline_t = None

    splits_out: dict[str, Any] = {}
    npz: dict[str, np.ndarray] = {}
    for split in SPLITS:
        examples = data["splits"][split]
        by_t: dict[str, Any] = {}
        for t in ts:
            out = generate_direct(model, examples, n_steps=t, batch_size=batch_size, device=device)
            res = evaluate_direct_predictions(examples, out["predictions"], t=t)
            row = {
                "t": int(t),
                "n": int(res["n"]),
                "n_correct": int(res["n_correct"]),
                "overall": res["overall"],
                "by_k": res["by_k"],
                "is_headline": bool(eval_mode == "fixed_t" and int(t) == int(headline_t)),
                "cycle_shortcut": res["cycle_shortcut"],
                "cost": cost_row_fields(out["no_cache_flops"], out["kv_cache_flops"]),
                "cost_conventions": COST_CONVENTIONS,
            }
            by_t[str(t)] = row
            npz[f"direct__{split}__t{t}__pred"] = out["predictions"].astype(np.int8)
            npz[f"direct__{split}__t{t}__correct"] = res["correct"].astype(bool)
            npz[f"direct__{split}__t{t}__noncoincident"] = res["noncoincident"].astype(bool)
            npz[f"direct__{split}__t{t}__no_cache_flops"] = out["no_cache_flops"].astype(np.float64)
            npz[f"direct__{split}__t{t}__kv_cache_flops"] = out["kv_cache_flops"].astype(np.float64)
        split_rec: dict[str, Any] = {"n": len(examples), "by_t": by_t}
        if eval_mode == "adaptive_k":
            steps = [int(ex["k"]) for ex in examples]
            out = generate_direct(model, examples, n_steps=steps, batch_size=batch_size, device=device)
            res = evaluate_direct_adaptive(examples, out["predictions"])
            adapt_row = {
                "t": "k",
                "n": int(res["n"]),
                "n_correct": int(res["n_correct"]),
                "overall": res["overall"],
                "by_k": res["by_k"],
                "is_headline": True,
                "cycle_shortcut": res["cycle_shortcut"],
                "cost": cost_row_fields(out["no_cache_flops"], out["kv_cache_flops"]),
                "cost_conventions": COST_CONVENTIONS,
            }
            split_rec["headline"] = adapt_row
            npz[f"direct__{split}__k__pred"] = out["predictions"].astype(np.int8)
            npz[f"direct__{split}__k__correct"] = res["correct"].astype(bool)
            npz[f"direct__{split}__k__noncoincident"] = res["noncoincident"].astype(bool)
            npz[f"direct__{split}__k__no_cache_flops"] = out["no_cache_flops"].astype(np.float64)
            npz[f"direct__{split}__k__kv_cache_flops"] = out["kv_cache_flops"].astype(np.float64)
            log_fn(
                f"[eval] {cond['id']} split={split} headline t=k: acc={adapt_row['overall']:.4f} "
                f"(fixed-t sweep t={ts[0]}..{ts[-1]})"
            )
        else:
            split_rec["headline"] = by_t[str(int(headline_t))]
            log_fn(
                f"[eval] {cond['id']} split={split} headline t={headline_t}: acc={by_t[str(int(headline_t))]['overall']:.4f} "
                f"(sweep t={ts[0]}..{ts[-1]})"
            )
        splits_out[split] = split_rec
    return {
        "eval_mode": eval_mode,
        "headline_mode": cond.get("headline_mode", "fixed_t"),
        "loop_sweep": ts,
        "headline_t": headline_t,
        "splits": splits_out,
    }, npz


def _evaluate_cot(model, data, cfg, cond, device, log_fn) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    ev_cfg = cfg.get("evaluation", {})
    tcfg = cfg["training"]
    batch_size = int(tcfg.get("cot_eval_batch_size", tcfg.get("cot_batch_size", 256)))
    budgets = sorted({int(b) for b in ev_cfg.get("cot_budgets", [0, 1, 2, 4, 8, 12, 16])})
    splits_out: dict[str, Any] = {}
    npz: dict[str, np.ndarray] = {}
    for split in SPLITS:
        examples = data["splits"][split]
        by_budget: dict[str, Any] = {}
        for budget in budgets:
            out = generate_cot(model, examples, budget, batch_size=batch_size, device=device)
            res = evaluate_cot_outputs(examples, out)
            row = res["row"]
            by_budget[str(budget)] = row
            pe = res["per_example"]
            pre = f"cot__{split}__T{budget}__"
            npz[pre + "pred"] = out["predictions"].astype(np.int8)
            npz[pre + "final_correct"] = pe["final_correct"].astype(bool)
            npz[pre + "trace_len"] = out["trace_len"].astype(np.int16)
            npz[pre + "marker_emitted"] = out["marker_emitted"].astype(bool)
            npz[pre + "forced_marker"] = out["forced_marker"].astype(bool)
            npz[pre + "trace_prefix_exact"] = pe["trace_prefix_exact"].astype(bool)
            npz[pre + "trace_full_exact"] = pe["trace_full_exact"].astype(bool)
            npz[pre + "trace_step_correct"] = pe["trace_step_correct"].astype(np.int16)
            npz[pre + "trace_steps_emitted"] = pe["trace_steps_emitted"].astype(np.int16)
            npz[pre + "no_cache_flops"] = out["no_cache_flops"].astype(np.float64)
            npz[pre + "kv_cache_flops"] = out["kv_cache_flops"].astype(np.float64)
            log_fn(
                f"[eval] {cond['id']} split={split} T={budget}: final_acc={row['overall'].get('final_accuracy'):.4f} "
                f"trace_len={row['overall'].get('mean_trace_len'):.2f} "
                f"marker={row['overall'].get('marker_emitted_rate'):.3f} "
                f"no_cache_flops={row['cost'].get('mean_no_cache_flops'):.3e}"
            )
        splits_out[split] = {"n": len(examples), "by_budget": by_budget}
    return {"budgets": budgets, "splits": splits_out}, npz


def _execute_run_impl(run: dict[str, Any], cfg: dict[str, Any], data: dict[str, Any], out_dir: Path, device: torch.device, force: bool, logger: RunLogger) -> dict[str, Any]:
    run_id = run["run_id"]
    cond = run["cond"]
    cond_id = cond["id"]
    res_json = out_dir / "conditions" / f"{run_id}.json"
    npz_path = out_dir / "conditions" / f"{run_id}.npz"
    ckpt_path = out_dir / "checkpoints" / f"{run_id}.pt"

    if res_json.exists() and npz_path.exists() and not force:
        logger.log(f"[skip] {run_id}: existing artifacts (use --force to recompute)")
        return load_json(res_json)

    spec = spec_from_dict(cond["spec"])
    data_seed = _data_seed(cfg)
    target = cond["target"]
    train_examples = data["splits"]["train"]
    if target == "direct":
        sdata = build_direct_samples(train_examples)
    else:
        cot_cfg = cfg.get("cot", {})
        cutoff_budgets = cot_cfg.get("cutoff_budgets", cfg.get("evaluation", {}).get("cot_budgets", [0, 1, 2, 4, 8, 12, 16]))
        sdata = build_cot_samples(
            train_examples,
            cutoff_budgets=[int(b) for b in cutoff_budgets],
            seed=data_seed + 409,
            truncation_fraction=float(cot_cfg.get("truncation_fraction", 0.5)),
        )
    samples = sdata["samples"]
    max_len = max(len(x) for x, _ in samples)
    if max_len > spec.max_seq_len:
        raise ValueError(f"training sample length {max_len} exceeds max_seq_len {spec.max_seq_len}")

    checkpoint_loaded = False
    extra: dict[str, Any] | None = None
    if ckpt_path.exists() and not force:
        logger.log(f"[resume] {run_id}: loading checkpoint {ckpt_path.name}")
        model, payload = load_checkpoint(ckpt_path, device=device)
        extra = payload.get("extra", {})
        train_info = extra.get("train", {})
        train_seconds = float(extra.get("train_seconds", train_info.get("train_seconds", 0.0)))
        train_device = extra.get("train_device", "unknown")
        checkpoint_loaded = True
    else:
        tcfg = effective_training_cfg(cfg, cond)
        set_seed(run["seed"])
        model = build_model(spec, device=None)
        logger.log(
            f"[train] {run_id}: params={sum(p.numel() for p in model.parameters())} samples={len(samples)} "
            f"epochs={tcfg['epochs']} batch={tcfg['batch_size']} lr={tcfg['lr']} seed={run['seed']} device={device}"
        )
        train_mode = str(cond.get("training_mode", "default"))
        aux_cfg = cond.get("aux")
        adaptive_flag = train_mode in {"adaptive_k", "aux_adaptive"}
        need_k = (cond.get("hrt") is not None) or adaptive_flag or (aux_cfg is not None)
        train_info = train_model(
            model,
            samples,
            epochs=int(tcfg["epochs"]),
            batch_size=int(tcfg["batch_size"]),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg.get("weight_decay", 0.01)),
            warmup_frac=float(tcfg.get("warmup_frac", 0.05)),
            min_lr_frac=float(tcfg.get("min_lr_frac", 0.05)),
            grad_clip=float(tcfg.get("grad_clip", 1.0)),
            device=device,
            seed=int(run["seed"]),
            sample_k=sdata["sample_k"] if need_k and "sample_k" in sdata else None,
            sample_traj=sdata.get("sample_traj") if aux_cfg is not None else None,
            hrt=cond.get("hrt"),
            adaptive=adaptive_flag,
            aux=aux_cfg,
            label=run_id,
            log_fn=logger.log,
            log_every=int(tcfg.get("log_every", 1)),
        )
        train_seconds = float(train_info["train_seconds"])
        train_device = str(device)
        logger.log(f"[train] {run_id}: done in {fmt_seconds(train_seconds)} final_loss={train_info['final_loss']:.4f}")
        extra = {
            "run_id": run_id,
            "condition_id": cond_id,
            "seed_index": int(run["seed_index"]),
            "seed": int(run["seed"]),
            "cond": cond,
            "train": train_info,
            "sample_stats": sdata["stats"],
            "train_seconds": train_seconds,
            "train_device": train_device,
            "data_seed": data_seed,
        }
        model = model.to("cpu")
        save_checkpoint(ckpt_path, model, cond_id, extra=extra)
        model = model.to(device)

    model.eval()
    ev_start = time.perf_counter()
    if target == "direct":
        eval_payload, npz = _evaluate_direct(model, data, cfg, cond, device, logger.log)
    else:
        eval_payload, npz = _evaluate_cot(model, data, cfg, cond, device, logger.log)
    eval_seconds = time.perf_counter() - ev_start

    result: dict[str, Any] = {
        "run_id": run_id,
        "condition_id": cond_id,
        "seed_index": int(run["seed_index"]),
        "seed": int(run["seed"]),
        "target_kind": target,
        "cond": cond,
        "model_spec": spec.to_dict(),
        "params": int(sum(p.numel() for p in model.parameters())),
        "train_device": train_device,
        "eval_device": str(device),
        "checkpoint_loaded": checkpoint_loaded,
        "train": train_info,
        "sample_stats": sdata["stats"],
        "train_seconds": train_seconds,
        "eval_seconds": float(eval_seconds),
        "total_seconds": float((0.0 if checkpoint_loaded else train_seconds) + eval_seconds),
        "checkpoint": str(ckpt_path),
        "data_seed": data_seed,
        "evaluation": {target: eval_payload},
    }
    _save_npz_atomic(npz_path, npz)
    save_json(res_json, result)
    logger.log(
        f"[done] {run_id}: train={fmt_seconds(train_seconds)} eval={fmt_seconds(eval_seconds)} "
        f"device={device} (checkpoint_loaded={checkpoint_loaded})"
    )
    return result


def execute_run(run: dict[str, Any], cfg: dict[str, Any], data: dict[str, Any], out_dir: Path, device: torch.device, force: bool, logger: RunLogger) -> tuple[dict[str, Any], torch.device]:
    force_now = [force]

    def _attempt(dev: torch.device):
        try:
            return _execute_run_impl(run, cfg, data, out_dir, dev, force_now[0], logger)
        except BaseException:
            force_now[0] = False
            raise

    return run_with_oom_fallback(_attempt, device, run["run_id"], log_fn=logger.log)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Phase 2 latent pointer-chasing experiments.")
    p.add_argument("--config", required=True, help="Path to config JSON (e.g. phase2/configs/pilot.json)")
    p.add_argument("--output-dir", default=None, help="Override config output_dir")
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="Override config device")
    p.add_argument("--force", action="store_true", help="Retrain and re-evaluate selected runs, overwriting artifacts")
    p.add_argument("--only", default=None, help="Comma-separated condition ids or run ids (e.g. looped_r8,cot_l2 or looped_r8:s0)")
    p.add_argument("--skip-diagnostics", action="store_true", help="Do not run loop-wise diagnostics")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    out_dir = resolve_output_dir(cfg, args.output_dir)
    ensure_dir(out_dir)
    logger = RunLogger(out_dir / "run.log")
    requested_device = args.device if args.device is not None else cfg.get("device", "auto")
    device, dev_info = resolve_device(
        requested_device,
        float(cfg.get("cuda_min_free_gb", 8.0)),
        float(cfg.get("cuda_max_utilization_pct", 10.0)),
        bool(cfg.get("cuda_speed_check", True)),
    )
    data_seed = _data_seed(cfg)
    runs = expand_runs(cfg, args.only)
    all_runs = expand_runs(cfg, None)
    logger.log(f"[run] config={args.config} name={cfg.get('name')} output={out_dir} force={args.force} only={args.only}")
    logger.log(f"[run] device requested={requested_device} selected={device} ({dev_info.get('reason')})")
    logger.log(f"[run] data_seed={data_seed} runs_selected={len(runs)}/{len(all_runs)}")
    started_at = now_iso()
    t_all = time.perf_counter()
    timings: dict[str, Any] = {}
    t0 = time.perf_counter()
    data = load_or_build_dataset(out_dir, cfg["data"], data_seed)
    timings["data_seconds"] = time.perf_counter() - t0
    logger.log(
        "[data] " + ", ".join(f"{s}={len(data['splits'][s])}" for s in ["train", *SPLITS])
        + f" (overlap_counts={data['meta']['overlap_counts']})"
    )

    run_timings: dict[str, Any] = {}
    for run in runs:
        t1 = time.perf_counter()
        try:
            res, used_dev = execute_run(run, cfg, data, out_dir, device, args.force, logger)
        except Exception as exc:  # noqa: BLE001
            logger.log(f"[error] {run['run_id']}: {type(exc).__name__}: {exc}")
            raise
        elapsed = time.perf_counter() - t1
        run_timings[run["run_id"]] = {
            "wall_seconds": float(elapsed),
            "train_seconds": float(res.get("train_seconds", 0.0)),
            "eval_seconds": float(res.get("eval_seconds", 0.0)),
            "device": str(used_dev),
            "checkpoint_loaded": bool(res.get("checkpoint_loaded", False)),
        }
        timings[f"run:{run['run_id']}"] = run_timings[run["run_id"]]

    # Diagnostics on configured looped target(s) from saved checkpoints, before summary.
    # Single target -> diagnostics/aggregate.json + examples.json (backward compatible).
    # Multiple targets -> diagnostics/<condition>/{aggregate,examples}.json.
    diag_cfg = cfg.get("diagnostics", {})
    diag_targets = resolve_diag_targets(diag_cfg)
    multi_diag = len(diag_targets) > 1
    diag_info: dict[str, Any] = {
        "enabled": bool(diag_cfg.get("enabled", True)),
        "ran": False,
        "targets": [],
    }
    if diag_info["enabled"] and not args.skip_diagnostics:
        t2 = time.perf_counter()
        entries: list[dict[str, Any]] = []
        for tgt in diag_targets:
            cid = str(tgt["condition"])
            si = int(tgt["seed_index"])
            run_id = f"{cid}__s{si}"
            ckpt = out_dir / "checkpoints" / f"{run_id}.pt"
            entry: dict[str, Any] = {"condition": cid, "seed_index": si, "run_id": run_id}
            if not ckpt.exists():
                entry.update({"ran": False, "reason": f"checkpoint {run_id}.pt not found"})
                logger.log(f"[diag] skipped {run_id}: checkpoint not found")
                entries.append(entry)
                continue
            out_subdir = cid if multi_diag else None
            try:
                agg = run_diagnostics(
                    cfg, out_dir, device=device, condition_id=cid, seed_index=si, out_subdir=out_subdir, log_fn=logger.log
                )
                files = (
                    [f"diagnostics/{out_subdir}/aggregate.json", f"diagnostics/{out_subdir}/examples.json"]
                    if out_subdir is not None
                    else ["diagnostics/aggregate.json", "diagnostics/examples.json"]
                )
                entry.update({"ran": True, "files": files, "seconds": agg.get("runtime_seconds")})
            except Exception as exc:  # noqa: BLE001
                entry.update({"ran": False, "error": f"{type(exc).__name__}: {exc}"})
                logger.log(f"[diag] FAILED {run_id}: {type(exc).__name__}: {exc}")
            entries.append(entry)
        timings["diagnostics_seconds"] = time.perf_counter() - t2
        any_ran = any(e.get("ran") for e in entries)
        diag_info.update({"ran": any_ran, "targets": entries, "seconds": timings["diagnostics_seconds"]})
        if len(diag_targets) == 1:
            e0 = entries[0]
            if e0.get("ran"):
                diag_info.update({"canonical_run": e0["run_id"], "files": e0["files"]})
            elif "reason" in e0:
                diag_info["reason"] = e0["reason"]
    elif args.skip_diagnostics:
        diag_info["reason"] = "--skip-diagnostics"
        logger.log("[diag] skipped by flag")

    timings["total_seconds"] = time.perf_counter() - t_all
    conds_meta = [_cond_meta(c) for c in expand_conditions(cfg)]
    try:
        import sklearn

        sklearn_version = sklearn.__version__
    except Exception:  # noqa: BLE001
        sklearn_version = None
    run_meta: dict[str, Any] = {
        "name": cfg.get("name"),
        "config_path": cfg.get("_config_path"),
        "output_dir": str(out_dir),
        "started_at": started_at,
        "finished_at": now_iso(),
        "device": {"requested": requested_device, "selected": str(device), **dev_info},
        "base_seed": int(cfg["seed"]),
        "seeds": [int(s) for s in cfg.get("seeds", [0])],
        "data_seed": data_seed,
        "conditions": conds_meta,
        "runs_order": [r["run_id"] for r in all_runs],
        "runs_selected": [r["run_id"] for r in runs],
        "runs_completed": sorted(p.stem for p in (out_dir / "conditions").glob("*.json")) if (out_dir / "conditions").exists() else [],
        "data": data["meta"],
        "cost_conventions": COST_CONVENTIONS,
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "sklearn": sklearn_version,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "config": public_config(cfg),
        "timings": timings,
        "run_timings": run_timings,
        "diagnostics": diag_info,
    }
    save_json(out_dir / "run_meta.json", run_meta)
    save_json(out_dir / "run_timings.json", timings)

    t3 = time.perf_counter()
    summarize_output_dir(cfg, out_dir)
    timings["summary_seconds"] = time.perf_counter() - t3
    timings["total_seconds"] = time.perf_counter() - t_all
    run_meta["timings"] = timings
    save_json(out_dir / "run_meta.json", run_meta)
    save_json(out_dir / "run_timings.json", timings)
    # Refresh summary metadata with final total_seconds without rebuilding CSVs' content
    summarize_output_dir(cfg, out_dir)

    logger.log(
        f"[run] finished: total={fmt_seconds(timings['total_seconds'])} "
        f"(data={fmt_seconds(timings['data_seconds'])}, sum_runs={fmt_seconds(sum(v['wall_seconds'] for v in run_timings.values()))}, "
        f"diagnostics={fmt_seconds(timings.get('diagnostics_seconds', 0.0))}, summary={fmt_seconds(timings['summary_seconds'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
