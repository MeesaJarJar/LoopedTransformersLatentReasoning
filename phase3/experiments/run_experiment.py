"""Phase 3 CLI runner: train + evaluate baselines and learned-halting models on clean table-disjoint data.

Examples (from repository root):
    D:\\python312\\python.exe -m phase3.experiments.run_experiment --config phase3/configs/pilot.json
    D:\\python312\\python.exe -m phase3.experiments.run_experiment --config phase3/configs/pilot.json --device cpu --only halt_bce_lh2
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

from phase2.core.config import load_config, public_config, resolve_output_dir
from phase2.core.costs import COST_CONVENTIONS
from phase2.core.models import build_model, spec_from_dict
from phase2.core.train import (
    build_cot_samples,
    build_direct_samples,
    load_checkpoint,
    save_checkpoint,
    train_model,
)
from phase2.core.utils import (
    RunLogger,
    ensure_dir,
    fmt_seconds,
    now_iso,
    resolve_device,
    run_with_oom_fallback,
    save_json,
    set_seed,
)
from phase2.experiments.run_experiment import (
    _evaluate_cot,
    _evaluate_direct,
    effective_training_cfg,
)
from phase3.core.config import expand_conditions, expand_runs
from phase3.core.data import load_or_build_clean_dataset
from phase3.core.halting import (
    HALTING_COST_CONVENTIONS,
    build_halting_model,
    count_halting_parameters,
    evaluate_halting_outputs,
    generate_halting,
    load_halting_checkpoint,
    save_halting_checkpoint,
    train_halting_model,
)
from phase3.experiments.summarize import summarize_output_dir

SPLITS = ("iid", "ood_mid", "ood_long")


def _data_seed(cfg: dict[str, Any]) -> int:
    return int(cfg["seed"]) + int(cfg.get("data", {}).get("data_seed_offset", 0))


def _cond_meta(cond: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "id", "arch", "model_kind", "target", "variant", "n_layers", "t_max", "d_model", "d_ff", "params",
        "params_base", "params_halt_head", "params_total", "halt_hidden", "scheme", "beta", "aux_lambda",
        "lambda_h", "final_ce_weight", "threshold", "headline_t", "headline_mode", "training_mode", "eval_mode",
        "aux", "hrt", "param_match", "loop_sweep", "spec",
    ]
    return {k: cond.get(k) for k in keys}


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _evaluate_halting(model, data, cfg, cond, device, log_fn) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    tcfg = cfg["training"]
    batch_size = int(tcfg.get("eval_batch_size", 512))
    scheme = str(cond["scheme"])
    threshold = float(cond["threshold"])
    splits_out: dict[str, Any] = {}
    npz: dict[str, np.ndarray] = {}
    for split in SPLITS:
        examples = data["splits"][split]
        out = generate_halting(model, examples, scheme, threshold=threshold, batch_size=batch_size, device=device)
        res = evaluate_halting_outputs(examples, out)
        row = res["row"]
        splits_out[split] = row
        pe = res["per_example"]
        pre = f"halt__{split}__"
        for key in (
            "pred", "correct", "t_star", "k", "pmf", "halt_probs", "expected_loops", "halt_entropy", "mixture_pred",
            "noncoincident", "loop_correct", "oracle_horizon_correct", "final_t16_correct", "no_cache_flops", "kv_cache_flops",
        ):
            npz[pre + key] = pe[key]
        ov = row["overall"]
        log_fn(
            f"[eval] {cond['id']} split={split}: acc={ov['accuracy']:.4f} noncoinc={ov['noncoincident_accuracy']} "
            f"mix_acc={ov['mixture_accuracy']} mean_t*={ov['mean_t_star']:.2f} mean_k={ov['mean_k']:.2f} "
            f"exact={ov['exact_halt_rate']:.3f} under={ov['under_halt_rate']:.3f} over={ov['over_halt_rate']:.3f} "
            f"E[t]={ov['expected_loops']:.2f} no_cache_flops={ov['mean_no_cache_flops']:.3e}"
        )
    payload = {
        "scheme": scheme,
        "threshold": threshold,
        "t_max": int(model.t_max),
        "halt_hidden": int(model.halt_hidden),
        "loss_config": {
            "scheme": scheme,
            "beta": float(cond.get("beta", 0.0)),
            "aux_lambda": float(cond.get("aux_lambda", 0.0)),
            "lambda_h": float(cond.get("lambda_h", 1.0)),
            "final_ce_weight": float(cond.get("final_ce_weight", 0.0)),
        },
        "params_base": int(model.base_params),
        "params_halt_head": int(model.halt_head_params),
        "params_total": int(model.n_parameters),
        "cost_conventions": HALTING_COST_CONVENTIONS,
        "splits": splits_out,
    }
    return payload, npz


def _execute_run_impl(
    run: dict[str, Any],
    cfg: dict[str, Any],
    data: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    force: bool,
    logger: RunLogger,
) -> dict[str, Any]:
    run_id = run["run_id"]
    cond = run["cond"]
    cond_id = cond["id"]
    res_json = out_dir / "conditions" / f"{run_id}.json"
    npz_path = out_dir / "conditions" / f"{run_id}.npz"
    ckpt_path = out_dir / "checkpoints" / f"{run_id}.pt"

    if res_json.exists() and npz_path.exists() and not force:
        logger.log(f"[skip] {run_id}: existing artifacts (use --force to recompute)")
        return json_load(res_json)

    spec = spec_from_dict(cond["spec"])
    data_seed = _data_seed(cfg)
    target = cond["target"]
    model_kind = str(cond.get("model_kind", "base"))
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
    train_info: dict[str, Any]
    model: Any
    if ckpt_path.exists() and not force:
        logger.log(f"[resume] {run_id}: loading checkpoint {ckpt_path.name}")
        if model_kind == "halting":
            model, payload = load_halting_checkpoint(ckpt_path, device=device)
        else:
            model, payload = load_checkpoint(ckpt_path, device=device)
        extra = payload.get("extra", {})
        train_info = extra.get("train", {})
        train_seconds = float(extra.get("train_seconds", train_info.get("train_seconds", 0.0)))
        train_device = extra.get("train_device", "unknown")
        checkpoint_loaded = True
    else:
        tcfg = effective_training_cfg(cfg, cond)
        set_seed(run["seed"])
        if model_kind == "halting":
            model = build_halting_model(spec, halt_hidden=int(cond["halt_hidden"]), device=None)
            pc = count_halting_parameters(model)
            logger.log(
                f"[train] {run_id}: params={pc['params_total']} (base {pc['params_base']} + halt_head {pc['params_halt_head']}) "
                f"t_max={cond['t_max']} scheme={cond['scheme']} beta={cond.get('beta')} aux_lambda={cond.get('aux_lambda')} "
                f"lambda_h={cond.get('lambda_h')} final_ce_weight={cond.get('final_ce_weight')} samples={len(samples)} "
                f"epochs={tcfg['epochs']} batch={tcfg['batch_size']} lr={tcfg['lr']} seed={run['seed']} device={device}"
            )
            train_info = train_halting_model(
                model,
                samples,
                sdata["sample_k"],
                sdata["sample_traj"],
                scheme=str(cond["scheme"]),
                beta=float(cond.get("beta", 0.0)),
                aux_lambda=float(cond.get("aux_lambda", 0.0)),
                lambda_h=float(cond.get("lambda_h", 1.0)),
                final_ce_weight=float(cond.get("final_ce_weight", 0.0)),
                epochs=int(tcfg["epochs"]),
                batch_size=int(tcfg["batch_size"]),
                lr=float(tcfg["lr"]),
                weight_decay=float(tcfg.get("weight_decay", 0.01)),
                warmup_frac=float(tcfg.get("warmup_frac", 0.05)),
                min_lr_frac=float(tcfg.get("min_lr_frac", 0.05)),
                grad_clip=float(tcfg.get("grad_clip", 1.0)),
                device=device,
                seed=int(run["seed"]),
                label=run_id,
                log_fn=logger.log,
                log_every=int(tcfg.get("log_every", 1)),
            )
        else:
            model = build_model(spec, device=None)
            train_mode = str(cond.get("training_mode", "default"))
            aux_cfg = cond.get("aux")
            adaptive_flag = train_mode in {"adaptive_k", "aux_adaptive"}
            need_k = (cond.get("hrt") is not None) or adaptive_flag or (aux_cfg is not None)
            logger.log(
                f"[train] {run_id}: params={sum(p.numel() for p in model.parameters())} samples={len(samples)} "
                f"epochs={tcfg['epochs']} batch={tcfg['batch_size']} lr={tcfg['lr']} seed={run['seed']} device={device}"
            )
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
        if model_kind == "halting":
            save_halting_checkpoint(ckpt_path, model, cond_id, extra=extra)
        else:
            save_checkpoint(ckpt_path, model, cond_id, extra=extra)
        model = model.to(device)

    model.eval()
    ev_start = time.perf_counter()
    if model_kind == "halting":
        eval_payload, npz = _evaluate_halting(model, data, cfg, cond, device, logger.log)
        params_total = int(eval_payload["params_total"])
        params_base = int(eval_payload["params_base"])
        params_halt_head = int(eval_payload["params_halt_head"])
        ev_key = "halting"
    else:
        if target == "direct":
            eval_payload, npz = _evaluate_direct(model, data, cfg, cond, device, logger.log)
        else:
            eval_payload, npz = _evaluate_cot(model, data, cfg, cond, device, logger.log)
        params_base = int(sum(p.numel() for p in model.parameters()))
        params_halt_head = 0
        params_total = params_base
        ev_key = target
    eval_seconds = time.perf_counter() - ev_start
    result: dict[str, Any] = {
        "run_id": run_id,
        "condition_id": cond_id,
        "seed_index": int(run["seed_index"]),
        "seed": int(run["seed"]),
        "target_kind": target,
        "model_kind": model_kind,
        "cond": cond,
        "model_spec": spec.to_dict(),
        "params": params_total,
        "params_total": params_total,
        "params_base": params_base,
        "params_halt_head": params_halt_head,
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
        "data_schema": data["meta"].get("dataset_schema"),
        "evaluation": {ev_key: eval_payload},
    }
    _save_npz_atomic(npz_path, npz)
    save_json(res_json, result)
    logger.log(
        f"[done] {run_id}: train={fmt_seconds(train_seconds)} eval={fmt_seconds(eval_seconds)} "
        f"device={device} (checkpoint_loaded={checkpoint_loaded})"
    )
    return result


def json_load(path: Path) -> Any:
    from phase2.core.utils import load_json

    return load_json(path)


def execute_run(run, cfg, data, out_dir, device, force, logger):
    force_now = [force]

    def _attempt(dev: torch.device):
        try:
            return _execute_run_impl(run, cfg, data, out_dir, dev, force_now[0], logger)
        except BaseException:
            force_now[0] = False
            raise

    return run_with_oom_fallback(_attempt, device, run["run_id"], log_fn=logger.log)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Phase 3 clean-split & learned-halting experiments.")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    p.add_argument("--force", action="store_true")
    p.add_argument("--only", default=None, help="Comma-separated condition ids or run ids")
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
    data = load_or_build_clean_dataset(out_dir, cfg["data"], data_seed)
    timings["data_seconds"] = time.perf_counter() - t0
    meta = data["meta"]
    logger.log(
        "[data] clean table-disjoint: "
        + ", ".join(f"{s}={len(data['splits'][s])}" for s in ["train", *SPLITS])
        + f"; train_pool={meta['train_pool_size']} eval_pool={meta['eval_pool_size']}"
        + f"; overlaps(prompt={meta['overlap_counts']['prompt_key']}, table={meta['overlap_counts']['table_id']})"
    )

    run_timings: dict[str, Any] = {}
    for run in runs:
        t1 = time.perf_counter()
        res, used_dev = execute_run(run, cfg, data, out_dir, device, args.force, logger)
        elapsed = time.perf_counter() - t1
        run_timings[run["run_id"]] = {
            "wall_seconds": float(elapsed),
            "train_seconds": float(res.get("train_seconds", 0.0)),
            "eval_seconds": float(res.get("eval_seconds", 0.0)),
            "device": str(used_dev),
            "checkpoint_loaded": bool(res.get("checkpoint_loaded", False)),
        }
        timings[f"run:{run['run_id']}"] = run_timings[run["run_id"]]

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
        "clean_split_schema": meta.get("dataset_schema"),
        "conditions": conds_meta,
        "runs_order": [r["run_id"] for r in all_runs],
        "runs_selected": [r["run_id"] for r in runs],
        "runs_completed": sorted(p.stem for p in (out_dir / "conditions").glob("*.json")) if (out_dir / "conditions").exists() else [],
        "data": meta,
        "cost_conventions": {**COST_CONVENTIONS, **HALTING_COST_CONVENTIONS},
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
    }
    save_json(out_dir / "run_meta.json", run_meta)
    save_json(out_dir / "run_timings.json", timings)

    t3 = time.perf_counter()
    summarize_output_dir(cfg, out_dir)
    timings["summary_seconds"] = time.perf_counter() - t3
    timings["total_seconds"] = time.perf_counter() - t_all
    run_meta["timings"] = timings
    run_meta["finished_at"] = now_iso()
    save_json(out_dir / "run_meta.json", run_meta)
    save_json(out_dir / "run_timings.json", timings)
    summarize_output_dir(cfg, out_dir)
    logger.log(
        f"[run] finished: total={fmt_seconds(timings['total_seconds'])} "
        f"(data={fmt_seconds(timings['data_seconds'])}, sum_runs={fmt_seconds(sum(v['wall_seconds'] for v in run_timings.values()))}, "
        f"summary={fmt_seconds(timings['summary_seconds'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
