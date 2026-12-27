"""Experiment 2: graph-coloring search cost, latent loops vs standard and CoT."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import resolve_output_dir
from .models import ModelSpec, build_model, count_parameters, find_param_matched_standard, spec_from_dict
from .tasks_coloring import (
    MAX_SEQ_LEN,
    VOCAB_SIZE,
    build_coloring_datasets,
    cot_training_samples,
    direct_training_samples,
    evaluate_colorings,
    generate_coloring_cot,
    generate_coloring_direct,
    mask_to_prompt,
)
from .train import save_checkpoint, train_language_model
from .utils import ensure_dir, fmt_seconds, load_json, run_with_oom_fallback, save_json, set_seed

TASK = "coloring"
EXP_DIR = "exp2_coloring"


def make_coloring_spec(
    cfg: dict[str, Any],
    variant: str,
    n_layers: int,
    d_model: int | None = None,
    d_ff: int | None = None,
) -> ModelSpec:
    m = cfg["model"]
    c = cfg["coloring"]
    return ModelSpec(
        task=TASK,
        variant=variant,
        vocab_size=VOCAB_SIZE,
        max_seq_len=int(c.get("max_seq_len", MAX_SEQ_LEN)),
        d_model=int(d_model if d_model is not None else m["d_model"]),
        n_heads=int(m["n_heads"]),
        d_ff=int(d_ff if d_ff is not None else m["d_ff"]),
        n_layers=int(n_layers),
        dropout=float(m.get("dropout", 0.0)),
    )


def get_coloring_param_match(cfg: dict[str, Any]) -> dict[str, Any]:
    loops = [int(r) for r in cfg["loops"]]
    max_loops = max(loops)
    m = cfg["model"]
    target_spec = make_coloring_spec(cfg, "looped", max_loops)
    target_params = count_parameters(build_model(target_spec))
    match = find_param_matched_standard(
        target_params=target_params,
        task=TASK,
        vocab_size=VOCAB_SIZE,
        max_seq_len=int(cfg["coloring"].get("max_seq_len", MAX_SEQ_LEN)),
        n_heads=int(m["n_heads"]),
        dropout=float(m.get("dropout", 0.0)),
    )
    match["target_model_spec"] = target_spec.to_dict()
    return match


def coloring_conditions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    loops = [int(r) for r in cfg["loops"]]
    conds: list[dict[str, Any]] = []
    for R in loops:
        conds.append({"id": f"looped_r{R}", "kind": "looped", "mode": "direct", "loops": R, "epochs": int(cfg["coloring"]["latent_epochs"])})
    for R in loops:
        conds.append({"id": f"std_c_r{R}", "kind": "std_c", "mode": "direct", "loops": R, "epochs": int(cfg["coloring"]["latent_epochs"])})
    conds.append({"id": "std_p", "kind": "std_p", "mode": "direct", "loops": None, "epochs": int(cfg["coloring"]["latent_epochs"])})
    cot_layers = int(cfg["coloring"].get("cot_layers", max(loops)))
    conds.append(
        {
            "id": f"cot_std_c_r{cot_layers}",
            "kind": "cot",
            "mode": "cot",
            "loops": None,
            "layers": cot_layers,
            "epochs": int(cfg["coloring"]["cot_epochs"]),
        }
    )
    return conds


def spec_for_coloring_condition(cfg: dict[str, Any], cond: dict[str, Any], param_match: dict[str, Any]) -> ModelSpec:
    if cond["kind"] == "looped":
        return make_coloring_spec(cfg, "looped", int(cond["loops"]))
    if cond["kind"] == "std_c":
        return make_coloring_spec(cfg, "standard", int(cond["loops"]))
    if cond["kind"] == "std_p":
        return spec_from_dict(param_match["spec"])
    if cond["kind"] == "cot":
        return make_coloring_spec(cfg, "standard", int(cond.get("layers", int(cfg["coloring"].get("cot_layers", max(cfg["loops"]))))))
    raise ValueError(cond["kind"])


def _prompts_array(examples: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([mask_to_prompt(ex["mask"]) for ex in examples], dtype=np.int64)


def evaluate_coloring_direct_condition(model, test_examples: list[dict[str, Any]], batch_size: int, device: torch.device) -> dict[str, Any]:
    prompts = _prompts_array(test_examples)
    out = generate_coloring_direct(model, prompts, batch_size=batch_size, device=device, temperature=0.0)
    ev = evaluate_colorings(test_examples, out["answers"])
    return {
        "n": ev["n"],
        "valid_rate": ev["valid_rate"],
        "n_valid": ev["n_valid"],
        "mean_violated_edges": ev["mean_violated_edges"],
        "mean_inference_flops": float(np.mean(out["flops"])) if len(test_examples) else None,
    }


def evaluate_coloring_cot_condition(
    model,
    test_examples: list[dict[str, Any]],
    budgets: list[int],
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    prompts = _prompts_array(test_examples)
    out_budgets: dict[str, Any] = {}
    for T in budgets:
        out = generate_coloring_cot(model, prompts, budget=int(T), batch_size=batch_size, device=device, temperature=0.0)
        ev = evaluate_colorings(test_examples, out["answers"])
        out_budgets[str(int(T))] = {
            "budget": int(T),
            "n": ev["n"],
            "valid_rate": ev["valid_rate"],
            "n_valid": ev["n_valid"],
            "mean_violated_edges": ev["mean_violated_edges"],
            "mean_inference_flops": float(np.mean(out["flops"])) if len(test_examples) else None,
            "mean_trace_len": float(np.mean(out["trace_len"])) if len(test_examples) else None,
            "marker_emitted_rate": float(np.mean(out["marker_emitted"])) if len(test_examples) else None,
            "forced_marker_rate": float(np.mean(out["forced_marker"])) if len(test_examples) else None,
        }
    return out_budgets


def _train_and_evaluate_coloring_condition(
    cfg: dict[str, Any],
    cond: dict[str, Any],
    data: dict[str, Any],
    param_match: dict[str, Any],
    device: torch.device,
    train_seed: int,
) -> tuple[dict[str, Any], Any]:
    spec = spec_for_coloring_condition(cfg, cond, param_match)
    ccfg = cfg["coloring"]
    tcfg = cfg["training"]
    set_seed(train_seed)
    model = build_model(spec, device=None)
    params = count_parameters(model)
    if cond["mode"] == "direct":
        samples = direct_training_samples(data["train"])
    else:
        samples = cot_training_samples(
            data["train"],
            ccfg["cot_budgets"],
            seed=train_seed + 77,
            truncation_fraction=float(ccfg.get("cot_truncation_fraction", 0.5)),
        )
    print(
        f"[exp2] training {cond['id']} ({spec.variant}, blocks={spec.n_layers}, params={params:,}, "
        f"device={device}, samples={len(samples)})",
        flush=True,
    )
    hist = train_language_model(
        model,
        samples,
        epochs=int(cond["epochs"]),
        batch_size=int(tcfg["batch_size"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        warmup_frac=float(tcfg.get("warmup_frac", 0.05)),
        grad_clip=float(tcfg.get("grad_clip", 1.0)),
        device=device,
        seed=train_seed,
        label=f"exp2/{cond['id']}",
    )
    t0 = time.perf_counter()
    if cond["mode"] == "direct":
        eval_batch = int(ccfg.get("eval_batch_size", 512))
        eval_out = {"direct": evaluate_coloring_direct_condition(model, data["test"], eval_batch, device), "budgets": {}}
    else:
        cot_batch = int(ccfg.get("cot_eval_batch_size", 256))
        eval_out = {
            "direct": None,
            "budgets": evaluate_coloring_cot_condition(
                model, data["test"], [int(b) for b in ccfg["cot_budgets"]], cot_batch, device
            ),
        }
    eval_seconds = time.perf_counter() - t0
    result = {
        "experiment": EXP_DIR,
        "condition": cond["id"],
        "kind": cond["kind"],
        "mode": cond["mode"],
        "model_spec": spec.to_dict(),
        "params": params,
        "num_blocks": spec.n_layers,
        "loops": int(cond["loops"]) if cond["kind"] == "looped" else None,
        "train_seed": int(train_seed),
        "device": str(device),
        "train_seconds": hist["train_seconds"],
        "eval_seconds": eval_seconds,
        "hist": hist,
        "eval": eval_out,
        "param_match": param_match if cond["kind"] == "std_p" else None,
    }
    return result, model


def run_coloring_experiment(
    cfg: dict[str, Any],
    out_dir: str | Path | None = None,
    device: torch.device | None = None,
    force: bool = False,
    log: bool = True,
) -> list[dict[str, Any]]:
    out_dir = resolve_output_dir(cfg, out_dir)
    exp_dir = ensure_dir(out_dir / EXP_DIR)
    ckpt_dir = ensure_dir(out_dir / "checkpoints" / EXP_DIR)
    if device is None:
        device = torch.device("cpu")
    train_seed = int(cfg["seed"]) + 600

    t0 = time.perf_counter()
    data = build_coloring_datasets(cfg, int(cfg["seed"]))
    data_seconds = time.perf_counter() - t0
    save_json(exp_dir / "dataset_meta.json", data["meta"])
    param_match = get_coloring_param_match(cfg)
    save_json(exp_dir / "param_match.json", param_match)
    if log:
        print(
            f"[exp2] data ready in {fmt_seconds(data_seconds)}: "
            + ", ".join(f"{k}={len(v)}" for k, v in data.items() if k in {"train", "val", "test"})
            + f"; eligible_pool={data['meta']['eligible_pool_size']}"
            + f"; param-matched std_p target={param_match['target_params']:,} got={param_match['params']:,} "
            f"({param_match['relative_diff_percent']:.2f}% diff)",
            flush=True,
        )

    conditions = coloring_conditions(cfg)
    results: list[dict[str, Any]] = []
    for cond in conditions:
        res_path = exp_dir / f"{cond['id']}.json"
        ckpt_path = ckpt_dir / f"{cond['id']}.pt"
        if not force and res_path.exists() and ckpt_path.exists():
            res = load_json(res_path)
            if log:
                ev = res["eval"]
                if ev.get("direct"):
                    desc = f"valid={ev['direct']['valid_rate']:.3f}"
                else:
                    b = ev["budgets"]
                    desc = " ".join(f"T{k}={v['valid_rate']:.3f}" for k, v in b.items())
                print(f"[exp2] skip {cond['id']} (complete): {desc}", flush=True)
            results.append(res)
            continue
        if ckpt_path.exists() and not force:
            ckpt_path.unlink()
        call_start = time.perf_counter()
        n_cond = cond["id"]
        pair, used_device = run_with_oom_fallback(
            lambda dev, cond=cond: _train_and_evaluate_coloring_condition(
                cfg, cond, data, param_match, dev, train_seed
            ),
            device,
            label=f"exp2/{n_cond}",
        )
        result, model = pair
        result["device"] = str(used_device)
        save_checkpoint(
            ckpt_path,
            model.cpu(),
            n_cond,
            extra={"task": TASK, "experiment": EXP_DIR, "params": result["params"]},
        )
        save_json(res_path, result)
        results.append(result)
        if log:
            ev = result["eval"]
            if ev.get("direct"):
                desc = f"valid={ev['direct']['valid_rate']:.3f} flops={ev['direct']['mean_inference_flops']:.3e}"
            else:
                desc = " ".join(
                    f"T{k}:valid={v['valid_rate']:.3f}/flops={v['mean_inference_flops']:.3e}"
                    for k, v in ev["budgets"].items()
                )
            print(
                f"[exp2] done {n_cond}: {desc} params={result['params']:,} "
                f"total={fmt_seconds(time.perf_counter() - call_start)}",
                flush=True,
            )
    return results
