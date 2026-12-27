"""Experiment 1: geometry analogy, latent loops vs standard and CoT baselines."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import resolve_output_dir
from .models import ModelSpec, build_model, count_parameters, find_param_matched_standard, spec_from_dict
from .tasks_geometry import (
    MAX_SEQ_LEN,
    VOCAB_SIZE,
    build_geometry_datasets,
    decode_geometry_trace,
    generate_geometry_answers,
    geometry_training_samples,
    score_geometry_predictions,
)
from .train import save_checkpoint, train_language_model
from .utils import ensure_dir, fmt_seconds, load_json, run_with_oom_fallback, save_json, set_seed

TASK = "geometry"
EXP_DIR = "exp1_geometry"


def make_geometry_spec(cfg: dict[str, Any], variant: str, n_layers: int, d_model: int | None = None, d_ff: int | None = None) -> ModelSpec:
    m = cfg["model"]
    g = cfg["geometry"]
    return ModelSpec(
        task=TASK,
        variant=variant,
        vocab_size=VOCAB_SIZE,
        max_seq_len=int(g.get("max_seq_len", MAX_SEQ_LEN)),
        d_model=int(d_model if d_model is not None else m["d_model"]),
        n_heads=int(m["n_heads"]),
        d_ff=int(d_ff if d_ff is not None else m["d_ff"]),
        n_layers=int(n_layers),
        dropout=float(m.get("dropout", 0.0)),
    )


def get_geometry_param_match(cfg: dict[str, Any]) -> dict[str, Any]:
    loops = [int(r) for r in cfg["loops"]]
    max_loops = max(loops)
    m = cfg["model"]
    target_spec = make_geometry_spec(cfg, "looped", max_loops)
    target_params = count_parameters(build_model(target_spec))
    match = find_param_matched_standard(
        target_params=target_params,
        task=TASK,
        vocab_size=VOCAB_SIZE,
        max_seq_len=int(cfg["geometry"].get("max_seq_len", MAX_SEQ_LEN)),
        n_heads=int(m["n_heads"]),
        dropout=float(m.get("dropout", 0.0)),
    )
    match["target_model_spec"] = target_spec.to_dict()
    return match


def geometry_conditions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    loops = [int(r) for r in cfg["loops"]]
    conds: list[dict[str, Any]] = []
    for R in loops:
        conds.append({"id": f"looped_r{R}", "kind": "looped", "mode": "direct", "loops": R, "epochs": int(cfg["geometry"]["latent_epochs"])})
    for R in loops:
        conds.append({"id": f"std_c_r{R}", "kind": "std_c", "mode": "direct", "loops": R, "epochs": int(cfg["geometry"]["latent_epochs"])})
    conds.append({"id": "std_p", "kind": "std_p", "mode": "direct", "loops": None, "epochs": int(cfg["geometry"]["latent_epochs"])})
    cot_layers = int(cfg["geometry"].get("cot_layers", max(loops)))
    conds.append(
        {
            "id": f"cot_std_c_r{cot_layers}",
            "kind": "cot",
            "mode": "cot",
            "loops": None,
            "layers": cot_layers,
            "epochs": int(cfg["geometry"]["cot_epochs"]),
        }
    )
    return conds


def _spec_for_condition(cfg: dict[str, Any], cond: dict[str, Any], param_match: dict[str, Any]) -> ModelSpec:
    if cond["kind"] == "looped":
        return make_geometry_spec(cfg, "looped", int(cond["loops"]))
    if cond["kind"] == "std_c":
        return make_geometry_spec(cfg, "standard", int(cond["loops"]))
    if cond["kind"] == "std_p":
        return spec_from_dict(param_match["spec"])
    if cond["kind"] == "cot":
        return make_geometry_spec(cfg, "standard", int(cond.get("layers", int(cfg["geometry"].get("cot_layers", max(cfg["loops"]))))))
    raise ValueError(cond["kind"])


def _prompts_array(examples: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([ex["prompt"] for ex in examples], dtype=np.int64)


def evaluate_geometry_model(
    model,
    splits: dict[str, list[dict[str, Any]]],
    mode: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for split_name in ("test_iid", "test_ood"):
        examples = splits[split_name]
        out = generate_geometry_answers(model, _prompts_array(examples), mode=mode, batch_size=batch_size, device=device)
        scores = score_geometry_predictions(examples, out["answers"])
        entry: dict[str, Any] = {
            "n": len(examples),
            "exact_match": scores["exact_match"],
            "cell_accuracy": scores["cell_accuracy"],
            "mean_inference_flops": float(np.mean(out["flops"])) if len(examples) else None,
            "mean_forward_calls": 7.0 if mode == "cot" else 3.0,
        }
        if mode == "cot" and out["trace_tokens"] is not None:
            correct_trace = [
                decode_geometry_trace([int(x) for x in tr]) == tuple(ex["transform"])
                for ex, tr in zip(examples, out["trace_tokens"])
            ]
            entry["trace_accuracy"] = float(np.mean(correct_trace))
        if split_name == "test_iid":
            truth = np.asarray([ex["answer_cells"] for ex in examples], dtype=np.int64)
            exact_vec = (np.asarray(out["answers"]) == truth).all(axis=1)
            fam = np.asarray([ex["family"] for ex in examples])
            entry["family_exact_match"] = {
                name: float(exact_vec[fam == name].mean()) for name in ("d4_only", "translation") if bool((fam == name).any())
            }
        key = "iid" if split_name == "test_iid" else "ood"
        metrics[key] = entry
    return metrics


def _train_and_evaluate_geometry_condition(
    cfg: dict[str, Any],
    cond: dict[str, Any],
    data: dict[str, Any],
    param_match: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    train_seed: int,
) -> tuple[dict[str, Any], Any]:
    spec = _spec_for_condition(cfg, cond, param_match)
    set_seed(train_seed)
    model = build_model(spec, device=None)
    params = count_parameters(model)
    examples_train = data["splits"]["train"]
    samples = geometry_training_samples(examples_train, "direct" if cond["mode"] == "direct" else "cot")
    tcfg = cfg["training"]
    print(
        f"[exp1] training {cond['id']} ({spec.variant}, blocks={spec.n_layers}, params={params:,}, "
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
        label=f"exp1/{cond['id']}",
    )
    eval_batch = int(cfg["geometry"].get("eval_batch_size", tcfg.get("eval_batch_size", 512)))
    t0 = time.perf_counter()
    metrics = evaluate_geometry_model(model, data["splits"], cond["mode"], eval_batch, device)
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
        "metrics": metrics,
        "param_match": param_match if cond["kind"] == "std_p" else None,
    }
    return result, model


def run_geometry_experiment(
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
    train_seed = int(cfg["seed"]) + 500

    t0 = time.perf_counter()
    data = build_geometry_datasets(cfg, int(cfg["seed"]))
    data_seconds = time.perf_counter() - t0
    save_json(exp_dir / "dataset_meta.json", data["meta"])
    param_match = get_geometry_param_match(cfg)
    save_json(exp_dir / "param_match.json", param_match)
    if log:
        print(
            f"[exp1] data ready in {fmt_seconds(data_seconds)}: "
            + ", ".join(f"{k}={len(v)}" for k, v in data["splits"].items())
            + f"; param-matched std_p target={param_match['target_params']:,} got={param_match['params']:,} "
            f"({param_match['relative_diff_percent']:.2f}% diff)",
            flush=True,
        )

    conditions = geometry_conditions(cfg)
    results: list[dict[str, Any]] = []
    for cond in conditions:
        res_path = exp_dir / f"{cond['id']}.json"
        ckpt_path = ckpt_dir / f"{cond['id']}.pt"
        if not force and res_path.exists() and ckpt_path.exists():
            res = load_json(res_path)
            if log:
                m = res["metrics"]
                print(
                    f"[exp1] skip {cond['id']} (complete): IID={m['iid']['exact_match']:.3f} "
                    f"OOD={m['ood']['exact_match']:.3f}",
                    flush=True,
                )
            results.append(res)
            continue
        if ckpt_path.exists() and not force:
            ckpt_path.unlink()
        call_start = time.perf_counter()
        n_cond = cond["id"]
        pair, used_device = run_with_oom_fallback(
            lambda dev, cond=cond: _train_and_evaluate_geometry_condition(
                cfg, cond, data, param_match, out_dir, dev, train_seed
            ),
            device,
            label=f"exp1/{n_cond}",
        )
        result, model = pair
        result["device"] = str(used_device)
        # Save artifacts only after training + evaluation both succeeded.
        save_checkpoint(
            ckpt_path,
            model.cpu(),
            n_cond,
            extra={"task": TASK, "experiment": EXP_DIR, "params": result["params"]},
        )
        save_json(res_path, result)
        results.append(result)
        if log:
            m = result["metrics"]
            print(
                f"[exp1] done {n_cond}: IID={m['iid']['exact_match']:.3f} OOD={m['ood']['exact_match']:.3f} "
                f"cellIID={m['iid']['cell_accuracy']:.3f} flops={m['iid']['mean_inference_flops']:.3e} "
                f"params={result['params']:,} total={fmt_seconds(time.perf_counter() - call_start)}",
                flush=True,
            )
    return results
