"""Runner for the D4 word-reduction stretch probe (single-seed exploratory pilot).

Usage (from repository root):
    D:\\python312\\python.exe -m phase2.stretch.run_stretch --out results/phase2/stretch --device auto

Outputs under ``--out``:
    data/splits.json, data/split_meta.json
    checkpoints/<condition>__s0.pt
    conditions/<condition>__s0.json  (raw per-condition JSON: config, history, metrics)
    conditions/<condition>__s0.npz   (per-example predictions / correctness / trace arrays)
    summary.json, summary.md
    run_meta.json, run_timings.json, run.log
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from phase2.core.utils import (
    RunLogger,
    ensure_dir,
    fmt_seconds,
    load_json,
    now_iso,
    resolve_device,
    save_json,
    set_seed,
)

from .d4_word import (
    DEFAULT_IID_SIZE,
    DEFAULT_OOD_LONG_SIZE,
    DEFAULT_OOD_MID_SIZE,
    DEFAULT_TRAIN_SIZE,
    ELEM_IDS,
    build_cot_samples,
    build_d4_datasets,
    build_direct_samples,
    load_dataset,
    save_dataset,
    verify_d4_axioms,
)
from .stretch_eval import (
    direct_metrics,
    evaluate_cot_outputs,
    evaluate_direct,
    generate_cot,
    looped_adaptive_readout,
    readout_metrics,
)
from .stretch_train import (
    DEFAULT_SEED,
    build_model,
    make_model_spec,
    save_checkpoint,
    train_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_NAMES = ("iid", "ood_mid", "ood_long")

CONDITIONS: dict[str, dict[str, Any]] = {
    "looped_adaptive": {
        "id": "looped_adaptive",
        "label": "looped adaptive (t=L), direct loss only",
        "variant": "looped",
        "n_layers": 8,
        "target": "direct",
        "adaptive": True,
        "aux_lambda": 0.0,
        "headline": "t=L (adaptive)",
    },
    "looped_adaptive_aux": {
        "id": "looped_adaptive_aux",
        "label": "looped adaptive (t=L) + aux readout at every loop t=1..L (lambda=1.0)",
        "variant": "looped",
        "n_layers": 8,
        "target": "direct",
        "adaptive": True,
        "aux_lambda": 1.0,
        "headline": "t=L (adaptive)",
    },
    "looped_r8": {
        "id": "looped_r8",
        "label": "looped fixed 8 loops, direct loss only",
        "variant": "looped",
        "n_layers": 8,
        "target": "direct",
        "adaptive": False,
        "aux_lambda": 0.0,
        "headline": "t=8",
    },
    "std_c_r8": {
        "id": "std_c_r8",
        "label": "standard 8 untied blocks, direct loss only",
        "variant": "standard",
        "n_layers": 8,
        "target": "direct",
        "adaptive": False,
        "aux_lambda": 0.0,
        "headline": "t=8",
    },
    "cot_l2": {
        "id": "cot_l2",
        "label": "standard 2 untied blocks trained on CoT target",
        "variant": "standard",
        "n_layers": 2,
        "target": "cot",
        "adaptive": False,
        "aux_lambda": 0.0,
        "headline": "T=8 / T=16 (CoT)",
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "name": "d4_word_stretch",
    "seed": DEFAULT_SEED,
    "data_seed": 20261226,
    "model": {
        "d_model": 64,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,
        "max_seq_len": 48,
        "loop_enc_scale": 0.1,
    },
    # Calibrated schedule (see phase2/STRETCH_NOTES.md): the brief's initial
    # 30 direct / 20 CoT epochs left every condition at chance; calibration runs
    # (kept under results/phase2/stretch/calibration/) showed the task is
    # learnable with more steps at the same lr/batch.  Direct models are trained
    # for 200 epochs (4800 steps) and CoT for 250 epochs (9000 steps), still well
    # inside the CPU time box (~6 min total).
    "training": {
        "direct_epochs": 200,
        "cot_epochs": 250,
        "batch_size": 128,
        "lr": 2e-3,
        "weight_decay": 0.01,
        "warmup_frac": 0.05,
        "min_lr_frac": 0.05,
        "grad_clip": 1.0,
        "log_every": 25,
    },
    "cot": {
        "cutoff_budgets": [0, 1, 2, 4],
        "truncation_fraction": 0.5,
        "budgets": [8, 16],
    },
    "eval": {
        "batch_size": 256,
        "cot_batch_size": 256,
        "sweep_conditions": ["looped_r8", "std_c_r8"],
        "sweep_t": [1, 2, 3, 4, 5, 6, 7, 8],
        "readout_conditions": ["looped_adaptive", "looped_adaptive_aux"],
    },
    "data": {
        "train_size": DEFAULT_TRAIN_SIZE,
        "iid_size": DEFAULT_IID_SIZE,
        "ood_mid_size": DEFAULT_OOD_MID_SIZE,
        "ood_long_size": DEFAULT_OOD_LONG_SIZE,
    },
    "conditions": ["looped_adaptive", "looped_adaptive_aux", "looped_r8", "std_c_r8", "cot_l2"],
    "device": "auto",
}


def _merge_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_CONFIG)
    if cfg:
        for k, v in cfg.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            else:
                merged[k] = v
    return merged


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)


def _pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * float(x):.{digits}f}%"


def _f(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.{digits}f}"


def _select_device(requested: str, log) -> tuple[torch.device, dict[str, Any]]:
    dev, info = resolve_device(
        requested,
        min_free_gb=8.0,
        max_utilization_pct=10.0,
        speed_check=True,
        min_cuda_speedup=1.0,
    )
    log(
        f"[device] requested={requested} selected={dev} reason={info.get('reason')} "
        f"cuda_available={info.get('torch_cuda_available')} free_gb={info.get('cuda_free_gb')} "
        f"util={info.get('cuda_utilization_pct')}"
    )
    return dev, info


def _truth(examples: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(ex["answer"]) for ex in examples], dtype=np.int64)


def _eval_direct_all_splits(model, data, *, adaptive: bool, fixed_steps: int | None,
                            batch_size: int, device, npz: dict[str, np.ndarray] | None = None,
                            npz_prefix: str = "") -> dict[str, Any]:
    """Headline direct evaluation on all three splits (optionally filling per-example NPZ)."""
    out: dict[str, Any] = {"splits": {}}
    for split in SPLIT_NAMES:
        exs = data["splits"][split]
        mode = "adaptive" if adaptive else "fixed"
        res = evaluate_direct(
            model, exs, mode=mode, fixed_steps=None if adaptive else fixed_steps,
            batch_size=batch_size, device=device,
        )
        m = direct_metrics(exs, res["preds"])
        m["headline_depth"] = "L" if adaptive else int(fixed_steps if fixed_steps is not None else model.spec.n_layers)
        m["mean_no_cache_flops"] = float(res["no_cache_flops"].mean())
        m["mean_kv_cache_flops"] = float(res["kv_cache_flops"].mean())
        m["pred_histogram_ELEM_0_to_7"] = [int(x) for x in np.bincount(res["preds"], minlength=8)]
        out["splits"][split] = m
        if npz is not None:
            npz[f"{npz_prefix}{split}__pred"] = res["preds"].astype(np.int64)
            npz[f"{npz_prefix}{split}__correct"] = (res["preds"] == _truth(exs)).astype(bool)
            npz[f"{npz_prefix}{split}__L"] = np.asarray([ex["L"] for ex in exs], dtype=np.int64)
            npz[f"{npz_prefix}{split}__depth"] = res["per_example_depth"].astype(np.int64)
            npz[f"{npz_prefix}{split}__no_cache_flops"] = res["no_cache_flops"].astype(np.float64)
            npz[f"{npz_prefix}{split}__kv_cache_flops"] = res["kv_cache_flops"].astype(np.float64)
    out["mode"] = "adaptive (per-example t=L)" if adaptive else f"fixed t={fixed_steps}"
    return out


def run_pipeline(
    out_dir: str | Path,
    *,
    device: str = "auto",
    cfg: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
    force: bool = True,
    log_fn=None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run data build + training + evaluation + summary.  Returns summary dict."""
    cfg = _merge_cfg(cfg)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "conditions")
    ensure_dir(out_dir / "checkpoints")
    ensure_dir(out_dir / "data")

    logger = RunLogger(out_dir / "run.log")
    if log_fn is None:
        log = logger.log
    else:
        log_path = logger.log_path
        assert log_path is not None

        def log(msg: str) -> None:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(str(msg) + "\n")
            log_fn(msg)

    run_start = time.perf_counter()
    timings: dict[str, Any] = {}
    dev, dev_info = _select_device(str(device), log)
    log(
        f"[env] python={torch.__version__} threads={torch.get_num_threads()} seed={cfg['seed']} "
        f"data_seed={cfg['data_seed']} out={_rel(out_dir)}"
    )
    d4_check = verify_d4_axioms()
    log(
        f"[d4] closure_pairs={d4_check['closure_pairs_checked']} "
        f"assoc_triples={d4_check['associativity_triples_checked']} "
        f"noncommuting={d4_check['noncommuting_example']}"
    )

    # ---------------- data ----------------
    t0 = time.perf_counter()
    if dataset is None:
        data = build_d4_datasets(
            data_seed=int(cfg["data_seed"]),
            train_size=int(cfg["data"]["train_size"]),
            iid_size=int(cfg["data"]["iid_size"]),
            ood_mid_size=int(cfg["data"]["ood_mid_size"]),
            ood_long_size=int(cfg["data"]["ood_long_size"]),
        )
    else:
        data = dataset
    save_dataset(out_dir, data)
    data_seconds = time.perf_counter() - t0
    timings["data_seconds"] = data_seconds
    dmeta = data["meta"]
    log(
        f"[data] sizes={dmeta['sizes']} L_histograms={dmeta['L_histograms']} "
        f"overlap_counts={dmeta['overlap_counts']} unused_L1_L4={dmeta['universe']['L1_L4_unused_total']} "
        f"({fmt_seconds(data_seconds)})"
    )
    log(f"[data] split_design: {dmeta['split_design']['note']}")

    # ---------------- conditions ----------------
    all_cond_ids = [c for c in cfg["conditions"] if c in CONDITIONS]
    for cond_id in cfg["conditions"]:
        if cond_id not in CONDITIONS:
            raise ValueError(f"unknown condition {cond_id!r}")
    cond_results: dict[str, dict[str, Any]] = {}
    for cond_id in all_cond_ids:
        ccfg = CONDITIONS[cond_id]
        ckpt_path = out_dir / "checkpoints" / f"{cond_id}__s0.pt"
        json_path = out_dir / "conditions" / f"{cond_id}__s0.json"
        npz_path = out_dir / "conditions" / f"{cond_id}__s0.npz"
        if (not force) and json_path.exists() and npz_path.exists() and ckpt_path.exists():
            cond_results[cond_id] = load_json(json_path)
            log(f"[skip] {cond_id} already has checkpoint + results ({_rel(json_path)}); use --force to rerun")
            continue

        c_start = time.perf_counter()
        log("=" * 88)
        log(f"[condition] {cond_id}: {ccfg['label']}")
        spec = make_model_spec(
            ccfg["variant"],
            ccfg["n_layers"],
            d_model=int(cfg["model"]["d_model"]),
            n_heads=int(cfg["model"]["n_heads"]),
            d_ff=int(cfg["model"]["d_ff"]),
            dropout=float(cfg["model"]["dropout"]),
            max_seq_len=int(cfg["model"]["max_seq_len"]),
            loop_enc_scale=float(cfg["model"]["loop_enc_scale"]),
        )
        set_seed(int(cfg["seed"]))
        model = build_model(spec, device=None)
        n_params = int(sum(p.numel() for p in model.parameters()))
        log(f"[model] spec={spec.to_dict()} params={n_params}")

        # samples
        if ccfg["target"] == "direct":
            built = build_direct_samples(data["splits"]["train"])
            samples = built["samples"]
            sample_L = built["sample_L"]
            sample_traj = built["sample_traj"]
            sample_stats = built["stats"]
            epochs_key, epochs = "direct_epochs", int(cfg["training"]["direct_epochs"])
        else:
            built = build_cot_samples(
                data["splits"]["train"],
                cutoff_budgets=tuple(cfg["cot"]["cutoff_budgets"]),
                truncation_fraction=float(cfg["cot"]["truncation_fraction"]),
                seed=int(cfg["seed"]) + 409,
            )
            samples = built["samples"]
            sample_L = built["sample_L"]
            sample_traj = built["sample_traj"]
            sample_stats = built["stats"]
            epochs_key, epochs = "cot_epochs", int(cfg["training"]["cot_epochs"])
        log(f"[samples] {sample_stats} epochs={epochs} ({epochs_key})")

        # train
        train_info = train_model(
            model,
            samples,
            label=cond_id,
            epochs=epochs,
            batch_size=int(cfg["training"]["batch_size"]),
            lr=float(cfg["training"]["lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
            warmup_frac=float(cfg["training"]["warmup_frac"]),
            min_lr_frac=float(cfg["training"]["min_lr_frac"]),
            grad_clip=float(cfg["training"]["grad_clip"]),
            device=dev,
            seed=int(cfg["seed"]),
            adaptive=bool(ccfg["adaptive"]),
            aux_lambda=float(ccfg["aux_lambda"]),
            sample_L=sample_L,
            sample_traj=sample_traj,
            log_fn=log,
            log_every=int(cfg["training"]["log_every"]),
        )
        train_seconds = float(train_info["train_seconds"])
        save_checkpoint(
            ckpt_path,
            model,
            cond_id,
            extra={
                "run_id": f"{cond_id}__s0",
                "epochs": epochs,
                "seed": int(cfg["seed"]),
                "target": ccfg["target"],
                "adaptive": bool(ccfg["adaptive"]),
                "aux_lambda": float(ccfg["aux_lambda"]),
                "config": cfg,
            },
        )
        log(
            f"[train-done] {cond_id} final_loss={train_info['final_loss']:.4f} "
            f"train_seconds={train_seconds:.1f}s ckpt={_rel(ckpt_path)}"
        )

        # eval
        model.eval()
        t_eval = time.perf_counter()
        npz_payload: dict[str, np.ndarray] = {}
        cond_json: dict[str, Any] = {
            "condition_id": cond_id,
            "run_id": f"{cond_id}__s0",
            "seed": int(cfg["seed"]),
            "seed_index": 0,
            "condition_config": copy.deepcopy(ccfg),
            "model_spec": spec.to_dict(),
            "n_parameters": n_params,
            "target": ccfg["target"],
            "adaptive": bool(ccfg["adaptive"]),
            "aux_lambda": float(ccfg["aux_lambda"]),
            "epochs": epochs,
            "sample_stats": sample_stats,
            "train": train_info,
            "device": str(dev),
            "d4_axioms_summary": {
                "closure_pairs_checked": d4_check["closure_pairs_checked"],
                "associativity_triples_checked": d4_check["associativity_triples_checked"],
                "noncommuting_example": d4_check["noncommuting_example"],
            },
            "artifacts": {
                "checkpoint": _rel(ckpt_path),
                "per_example_npz": _rel(npz_path),
            },
        }
        eval_batch = int(cfg["eval"]["batch_size"])

        if ccfg["target"] == "direct":
            headline = _eval_direct_all_splits(
                model,
                data,
                adaptive=bool(ccfg["adaptive"]),
                fixed_steps=None if ccfg["adaptive"] else int(ccfg["n_layers"]),
                batch_size=eval_batch,
                device=dev,
                npz=npz_payload,
            )
            cond_json["headline"] = headline
            # Need headline predictions for readout consistency check.
            head_preds = {
                split: npz_payload[f"{split}__pred"].copy() for split in SPLIT_NAMES
            }
            if cond_id in cfg["eval"]["sweep_conditions"]:
                sweep: dict[str, Any] = {}
                for t in cfg["eval"]["sweep_t"]:
                    sweep[str(int(t))] = {}
                    for split in SPLIT_NAMES:
                        exs = data["splits"][split]
                        res_t = evaluate_direct(
                            model, exs, mode="fixed", fixed_steps=int(t), batch_size=eval_batch, device=dev
                        )
                        m_t = direct_metrics(exs, res_t["preds"])
                        m_t["mean_no_cache_flops"] = float(res_t["no_cache_flops"].mean())
                        sweep[str(int(t))][split] = m_t
                cond_json["loop_sweep"] = {
                    "t_values": [int(t) for t in cfg["eval"]["sweep_t"]],
                    "note": "fixed t loops/blocks for every example (early-exit sweep); per-L in by_L",
                    "splits": sweep,
                }
            if cond_id in cfg["eval"]["readout_conditions"]:
                readout: dict[str, Any] = {}
                for split in SPLIT_NAMES:
                    exs = data["splits"][split]
                    pred_step = looped_adaptive_readout(model, exs, batch_size=eval_batch, device=dev)
                    rm = readout_metrics(exs, pred_step)
                    final_preds_ro = rm.pop("final_preds")
                    if not np.array_equal(final_preds_ro, head_preds[split]):
                        raise AssertionError(
                            f"{cond_id}/{split}: readout-at-t=L predictions differ from adaptive direct eval"
                        )
                    readout[split] = rm
                    npz_payload[f"{split}__readout_pred_step"] = pred_step.astype(np.int64)
                cond_json["readout"] = {
                    "note": (
                        "logit-lens readout (ln_f+head) at last real token after loop t, ELEM-constrained; "
                        "rows with L>=t only (loop t actually executed); aux readout is training-only"
                    ),
                    "splits": readout,
                }
            for split in SPLIT_NAMES:
                m = cond_json["headline"]["splits"][split]
                log(
                    f"[eval] {cond_id} {split}: acc={_pct(m['overall_accuracy'])} "
                    f"macro_by_L={_pct(m['macro_by_L_accuracy'])} by_L="
                    + ",".join(f"L{k}:{_pct(v['accuracy'])}" for k, v in m["by_L"].items())
                )
        else:
            cot_out: dict[str, Any] = {}
            cot_batch = int(cfg["eval"]["cot_batch_size"])
            for T in cfg["cot"]["budgets"]:
                T = int(T)
                cot_out[str(T)] = {}
                for split in SPLIT_NAMES:
                    exs = data["splits"][split]
                    gen = generate_cot(model, exs, T, batch_size=cot_batch, device=dev)
                    ev = evaluate_cot_outputs(exs, gen)
                    row = ev["row"]
                    pe = ev["per_example"]
                    cot_out[str(T)][split] = row
                    for k, arr in pe.items():
                        npz_payload[f"cot_T{T}_{split}__{k}"] = np.asarray(arr)
                    ov = row["overall"]
                    log(
                        f"[eval] {cond_id} T={T} {split}: final={_pct(ov['final_accuracy'])} "
                        f"trace_len={ov['mean_trace_len']:.2f} marker={_pct(ov['marker_emitted_rate'])} "
                        f"forced={_pct(ov['forced_marker_rate'])} prefix={_pct(ov['trace_prefix_exact_rate'])} "
                        f"full={_pct(ov['trace_full_exact_rate'])} step={_pct(ov['trace_step_accuracy_micro'])}"
                    )
                log(
                    f"[eval] {cond_id} T={T} by_L final: "
                    + "; ".join(
                        f"{split}[" + ",".join(
                            f"L{k}:{_pct(v['final_accuracy'])}/{_pct(v['trace_prefix_exact_rate'])}"
                            for k, v in cot_out[str(T)][split]["by_L"].items()
                        ) + "]"
                        for split in SPLIT_NAMES
                    )
                )
            cond_json["cot"] = {
                "budgets": [int(T) for T in cfg["cot"]["budgets"]],
                "protocol": (
                    "greedy, trace allowed {ELEM(0..7), ANSWER_MARK}; voluntary marker ends trace; "
                    "if T trace tokens emitted, force ANSWER_MARK; then final ELEM from ELEM ids. "
                    "by_L metrics: final_accuracy, mean_trace_len, marker_emitted_rate, forced_marker_rate, "
                    "early_marker_rate (voluntary marker with trace_len < L-1), trace_prefix_exact_rate "
                    "(empty prefix counts exact), trace_prefix_exact_nonempty_rate, trace_full_exact_rate, "
                    "trace_step_accuracy_micro, early_marker_oracle_prefix_equals_final_rate (oracle x_ell==x_L)."
                ),
                "splits_by_budget": cot_out,
            }

        eval_seconds = time.perf_counter() - t_eval
        wall_seconds = time.perf_counter() - c_start
        cond_json["timings"] = {
            "train_seconds": train_seconds,
            "eval_seconds": float(eval_seconds),
            "wall_seconds": float(wall_seconds),
        }
        cond_json["eval_batch_size"] = eval_batch
        np.savez_compressed(npz_path, **npz_payload)
        save_json(json_path, cond_json)
        timings[cond_id] = {"train_seconds": train_seconds, "eval_seconds": float(eval_seconds),
                            "wall_seconds": float(wall_seconds)}
        cond_results[cond_id] = cond_json
        log(
            f"[condition-done] {cond_id} train={train_seconds:.1f}s eval={eval_seconds:.1f}s "
            f"wall={wall_seconds:.1f}s"
        )

    # ---------------- summary ----------------
    t_sum = time.perf_counter()
    timings["total_seconds"] = time.perf_counter() - run_start
    run_meta = {
        "timestamp": now_iso(),
        "task": "d4_word_reduction (exploratory stretch probe)",
        "single_seed": True,
        "seed": int(cfg["seed"]),
        "data_seed": int(cfg["data_seed"]),
        "device_requested": str(device),
        "device_selected": str(dev),
        "device_info": dev_info,
        "python": __import__("sys").version,
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "out_dir": _rel(out_dir),
        "config": cfg,
    }
    save_json(out_dir / "run_meta.json", run_meta)
    summary = build_summary(out_dir, cfg, data["meta"], run_meta, timings, cond_ids=all_cond_ids, log=log)
    timings["summary_seconds"] = time.perf_counter() - t_sum
    save_json(out_dir / "run_timings.json", timings)
    log(f"[timing] {json.dumps(timings, sort_keys=True)}")
    log(f"[done] total={timings['total_seconds']:.1f}s out={_rel(out_dir)}")
    return summary


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------
def build_summary(
    out_dir: str | Path,
    cfg: dict[str, Any],
    data_meta: dict[str, Any],
    run_meta: dict[str, Any],
    timings: dict[str, Any],
    *,
    cond_ids: list[str] | None = None,
    log=print,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    cond_ids = [c for c in (cond_ids or cfg["conditions"])]
    loaded: dict[str, dict[str, Any]] = {}
    for cond_id in cond_ids:
        p = out_dir / "conditions" / f"{cond_id}__s0.json"
        if p.exists():
            loaded[cond_id] = load_json(p)

    # Compact summary.json (per-condition JSON holds full training history).
    summary_conditions: dict[str, Any] = {}
    for cond_id, cj in loaded.items():
        entry: dict[str, Any] = {
            "condition_id": cond_id,
            "label": cj["condition_config"]["label"],
            "target": cj["target"],
            "adaptive": cj["adaptive"],
            "aux_lambda": cj["aux_lambda"],
            "n_parameters": cj["n_parameters"],
            "model_spec": cj["model_spec"],
            "epochs": cj["epochs"],
            "final_train_loss": cj["train"]["final_loss"],
            "final_ce_final": cj["train"].get("final_final_ce"),
            "final_ce_aux": cj["train"].get("final_aux_ce"),
            "timings": cj["timings"],
            "config": cj["condition_config"],
            "artifacts": cj["artifacts"],
        }
        if "headline" in cj:
            entry["headline"] = cj["headline"]
        if "loop_sweep" in cj:
            entry["loop_sweep"] = cj["loop_sweep"]
        if "readout" in cj:
            entry["readout"] = cj["readout"]
        if "cot" in cj:
            entry["cot"] = cj["cot"]
        summary_conditions[cond_id] = entry

    summary = {
        "task": "d4_word_reduction_stretch",
        "label": "exploratory single-seed pilot (NOT part of the official Phase 2 study)",
        "protocol": {
            "group": "D4 order 8 from src/tasks_geometry.py D4_MATS/D4_DECOMP",
            "word_convention": "x0=identity, x_t = g_t o x_{t-1} (apply g1, then g2, ...); answer x_L",
            "prompt": "BOS WORD ELEM(g1)...ELEM(gL) QUERY (len 3+L)",
            "direct_target": "[ELEM(x_L)]",
            "cot_target": "[ELEM(x_1)...ELEM(x_{L-1}), ANSWER_MARK, ELEM(x_L)]",
            "model_defaults": cfg["model"],
            "training": cfg["training"],
            "cot": cfg["cot"],
            "eval": cfg["eval"],
            "seed": cfg["seed"],
        },
        "data": data_meta,
        "run_meta": run_meta,
        "timings": timings,
        "conditions": summary_conditions,
    }
    save_json(out_dir / "summary.json", summary)
    md = render_summary_md(summary)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return summary


def render_summary_md(summary: dict[str, Any]) -> str:
    data = summary["data"]
    conds: dict[str, Any] = summary["conditions"]
    order = [c for c in summary["run_meta"]["config"]["conditions"] if c in conds]
    lines: list[str] = []
    A = lines.append
    A("# D4 Word Reduction - Stretch Probe Summary (single seed, exploratory pilot)")
    A("")
    A("Generated by `phase2/stretch/run_stretch.py`. **Exploratory single-seed pilot**; not part of the official Phase 2 study and not multi-seed.")
    A("")
    A(f"- Seed: `{summary['run_meta']['seed']}` (data seed `{summary['run_meta']['data_seed']}`); device: `{summary['run_meta']['device_selected']}`; torch `{summary['run_meta']['torch_version']}`")
    A("- Conv: word `[g1..gL]` = apply g1, then g2, ...: `x_0 = identity`, `x_t = g_t o x_{t-1}` (matrix `X_t = M[g_t] @ X_{t-1}`); answer `x_L`. D4 from `src/tasks_geometry.py` (`D4_MATS`/`D4_DECOMP`); closure/associativity/identity/inverses verified.")
    A("- Prompt: `BOS WORD g1 ... gL QUERY` (len `3+L`); direct target `ELEM(x_L)`; CoT target `ELEM(x_1)...ELEM(x_{L-1}) ANSWER_MARK ELEM(x_L)`.")
    A(f"- Model: d_model={summary['protocol']['model_defaults']['d_model']}, heads={summary['protocol']['model_defaults']['n_heads']}, d_ff={summary['protocol']['model_defaults']['d_ff']}, dropout=0, fixed sinusoidal positional + loop-step encodings (loop_enc_scale={summary['protocol']['model_defaults']['loop_enc_scale']}), max_seq_len={summary['protocol']['model_defaults']['max_seq_len']}, vocab 13 (PAD=0, BOS=1, WORD=2, QUERY=3, ELEM 0..7 = 4..11, ANSWER_MARK=12).")
    tr = summary["protocol"]["training"]
    A(f"- Training: AdamW lr={tr['lr']}, wd={tr['weight_decay']}, warmup_frac={tr['warmup_frac']}, cosine to {tr['min_lr_frac']}*lr, clip={tr['grad_clip']}, batch={tr['batch_size']}, {tr['direct_epochs']} direct epochs / {tr['cot_epochs']} CoT epochs.")
    A("")
    A("## Data splits")
    A("")
    A("| Split | n | L histogram |")
    A("|---|---:|---|")
    for s in ("train", "iid", "ood_mid", "ood_long"):
        A(f"| {s} | {data['sizes'][s]} | {data['L_histograms'][s]} |")
    A("")
    A(f"- Overlap counts (all zero): `{data['overlap_counts']}`; within-split duplicates: `{data['within_split_duplicates']}`; used L<=4 words: {data['universe']['L1_L4_used']}/{data['universe']['L1_L4_total']}; unused: {data['universe']['L1_L4_unused_by_L']}.")
    A(f"- **Split feasibility deviation:** {data['split_design']['note']}")
    A("")
    A("## Headline accuracy")
    A("")
    A("| Condition | Headline | Params | Epochs | Train s | Eval s | IID | IID macro-by-L | OOD_MID | OOD_LONG | Final train loss |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid in order:
        c = conds[cid]
        t = c["timings"]
        if c["target"] == "direct":
            h = c["headline"]["splits"]
            A(
                f"| {cid} | {c['config']['headline']} | {c['n_parameters']:,} | {c['epochs']} | {t['train_seconds']:.1f} | {t['eval_seconds']:.1f} | "
                f"{_pct(h['iid']['overall_accuracy'])} | {_pct(h['iid']['macro_by_L_accuracy'])} | "
                f"{_pct(h['ood_mid']['overall_accuracy'])} | {_pct(h['ood_long']['overall_accuracy'])} | {c['final_train_loss']:.4f} |"
            )
        else:
            for T in c["cot"]["budgets"]:
                h = c["cot"]["splits_by_budget"][str(T)]
                A(
                    f"| {cid} (T={T}) | CoT budget T={T} | {c['n_parameters']:,} | {c['epochs']} | {t['train_seconds']:.1f} | {t['eval_seconds']:.1f} | "
                    f"{_pct(h['iid']['overall']['final_accuracy'])} | n/a | {_pct(h['ood_mid']['overall']['final_accuracy'])} | "
                    f"{_pct(h['ood_long']['overall']['final_accuracy'])} | {c['final_train_loss']:.4f} |"
                )
    A("")
    A("Chance = 1/8 = 12.5% (8 ELEM outputs). IID overall (micro) is dominated by L=4 (1208/1500); IID macro-by-L is the unweighted mean of per-L accuracies.")
    A("")
    A("## Accuracy by L (headline)")
    A("")
    A("IID test n by L: " + ", ".join(f"L{k}={v}" for k, v in data["L_histograms"]["iid"].items())
      + " | OOD_MID: " + ", ".join(f"L{k}={v}" for k, v in data["L_histograms"]["ood_mid"].items())
      + " | OOD_LONG: " + ", ".join(f"L{k}={v}" for k, v in data["L_histograms"]["ood_long"].items()))
    A("")
    A("| Condition | Split | L=1 | L=2 | L=3 | L=4 | L=5 | L=6 | L=7 | L=8 | Overall |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid in order:
        c = conds[cid]
        if c["target"] == "direct":
            for split in SPLIT_NAMES:
                m = c["headline"]["splits"][split]
                cells = []
                for L in range(1, 9):
                    v = m["by_L"].get(str(L))
                    cells.append(_pct(v["accuracy"]) if v else "n/a")
                A(f"| {cid} | {split} | " + " | ".join(cells) + f" | {_pct(m['overall_accuracy'])} |")
        else:
            for T in c["cot"]["budgets"]:
                for split in SPLIT_NAMES:
                    m = c["cot"]["splits_by_budget"][str(T)][split]
                    cells = []
                    for L in range(1, 9):
                        v = m["by_L"].get(str(L))
                        cells.append(_pct(v["final_accuracy"]) if v else "n/a")
                    A(f"| {cid} T={T} | {split} | " + " | ".join(cells) + f" | {_pct(m['overall']['final_accuracy'])} |")
    A("")
    # loop sweep
    sweep_ids = [cid for cid in order if "loop_sweep" in conds[cid]]
    if sweep_ids:
        A("## Early-exit / fixed-t loop sweep (direct models)")
        A("")
        A("| Condition | Split | " + " | ".join(f"t={t}" for t in range(1, 9)) + " |")
        A("|---|---|" + "---:|" * 8)
        for cid in sweep_ids:
            sw = conds[cid]["loop_sweep"]["splits"]
            for split in SPLIT_NAMES:
                cells = [_pct(sw[str(t)][split]["overall_accuracy"]) if str(t) in sw else "n/a" for t in range(1, 9)]
                A(f"| {cid} | {split} | " + " | ".join(cells) + " |")
        A("")
    # readout
    ro_ids = [cid for cid in order if "readout" in conds[cid]]
    if ro_ids:
        A("## Adaptive loop-state readout (logit lens; rows with L >= t)")
        A("")
        A("After loop t, the shared readout at the QUERY position is constrained to ELEM tokens; accuracy is vs the true intermediate product `x_t` on examples with `L >= t` (loop t executed). For `looped_adaptive_aux` this readout is the same one supervised during training (training-only aux); for `looped_adaptive` it is an unsupervised logit lens. At `t=L_i` the readout equals the headline direct answer.")
        A("")
        A("| Condition | Split | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |")
        A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cid in ro_ids:
            for split in SPLIT_NAMES:
                by_t = conds[cid]["readout"]["splits"][split]["by_t"]
                cells = [_pct(by_t[str(t)]["acc_vs_xt"]) if str(t) in by_t and by_t[str(t)]["n"] > 0 else "n/a" for t in range(1, 9)]
                A(f"| {cid} | {split} | " + " | ".join(cells) + " |")
        A("")
        A("n (rows with L >= t), same for both adaptive conditions:")
        A("")
        A("| Split | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for split in SPLIT_NAMES:
            by_t = conds[ro_ids[0]]["readout"]["splits"][split]["by_t"]
            A(f"| {split} | " + " | ".join(str(by_t[str(t)]["n"]) if str(t) in by_t else "0" for t in range(1, 9)) + " |")
        A("")
    # CoT
    cot_ids = [cid for cid in order if "cot" in conds[cid]]
    if cot_ids:
        A("## CoT results (greedy, trace budgets T=8 and T=16)")
        A("")
        A("Protocol mirrors Phase 2: trace allowed {ELEM(0..7), ANSWER_MARK}; voluntary marker ends trace; if T trace tokens emitted without marker, marker is force-appended; final ELEM from ELEM ids. `prefix` counts an empty emitted trace as exact (Phase 2 convention); `prefix+` restricts to nonempty traces. `early` = voluntary marker with trace_len < L-1; `early oracle` = fraction of early rows where the oracle prefix product `x_ell` already equals `x_L` (random remaining product would give ~1/8).")
        A("")
        for T in summary["protocol"]["cot"]["budgets"]:
            T = int(T)
            A(f"### Budget T={T}")
            A("")
            A("| Condition | Split | Final acc | Mean trace len | Marker emitted | Forced marker | Early marker | Early final acc | Early oracle shortcut | Prefix exact (all) | Prefix exact (nonempty) | Full exact | Step acc (micro) | No-cache FLOPs | KV FLOPs* |")
            A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for cid in cot_ids:
                if str(T) not in conds[cid]["cot"]["splits_by_budget"]:
                    continue
                for split in SPLIT_NAMES:
                    m = conds[cid]["cot"]["splits_by_budget"][str(T)][split]
                    ov = m["overall"]
                    A(
                        f"| {cid} | {split} | {_pct(ov['final_accuracy'])} | {ov['mean_trace_len']:.2f} | {_pct(ov['marker_emitted_rate'])} | "
                        f"{_pct(ov['forced_marker_rate'])} | {_pct(ov['early_marker_rate'])} | {_pct(ov['early_marker_final_accuracy'])} | "
                        f"{_pct(ov['early_marker_oracle_prefix_equals_final_rate'])} | {_pct(ov['trace_prefix_exact_rate'])} | "
                        f"{_pct(ov['trace_prefix_exact_nonempty_rate'])} | {_pct(ov['trace_full_exact_rate'])} | "
                        f"{_pct(ov['trace_step_accuracy_micro'])} | {m['cost']['no_kv_cache_actual']:.3e} | {m['cost']['kv_cache_optimistic_hypothetical']:.3e} |"
                    )
            A("")
            A("*KV FLOPs are analytic hypothetical (not implemented runtime), same conventions as Phase 2.")
            A("")
            A("By L (final acc / mean trace len / prefix exact / step acc micro):")
            A("")
            A("| Condition | Split | L | n | Final acc | Mean trace len | Marker emitted | Prefix exact | Full exact | Step acc |")
            A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for cid in cot_ids:
                if str(T) not in conds[cid]["cot"]["splits_by_budget"]:
                    continue
                for split in SPLIT_NAMES:
                    for L, v in conds[cid]["cot"]["splits_by_budget"][str(T)][split]["by_L"].items():
                        A(
                            f"| {cid} | {split} | {L} | {v['n']} | {_pct(v['final_accuracy'])} | {v['mean_trace_len']:.2f} | "
                            f"{_pct(v['marker_emitted_rate'])} | {_pct(v['trace_prefix_exact_rate'])} | "
                            f"{_pct(v['trace_full_exact_rate'])} | {_pct(v['trace_step_accuracy_micro'])} |"
                        )
            A("")
    A("## Runtime (CPU wall-clock, seconds)")
    A("")
    A("| Stage | Train s | Eval s | Wall s |")
    A("|---|---:|---:|---:|")
    tm = summary["timings"]
    A(f"| data | - | - | {tm.get('data_seconds', 0.0):.1f} |")
    for cid in order:
        c = conds[cid]
        t = c["timings"]
        A(f"| {cid} | {t['train_seconds']:.1f} | {t['eval_seconds']:.1f} | {t['wall_seconds']:.1f} |")
    A(f"| summary | - | - | {tm.get('summary_seconds', 0.0):.1f} |")
    A(f"| **total** | | | **{tm.get('total_seconds', 0.0):.1f}** |")
    A("")
    A("## Caveats (fixed)")
    A("")
    A("- Single seed; exploratory pilot only, no multi-seed variance estimates. Differences of a few points are noise.")
    A("- IID/train L counts are forced by the 8^L word universe (L=1: 8 words, L=2: 64 words); see split feasibility deviation above. IID L=1 and L=2 cells have n=4 and n=32.")
    A("- Cycle/prefix shortcut: if a CoT model emits ANSWER_MARK after `ell < L-1` trace tokens that are correct, the final answer can still be right when the remaining product is the identity (probability ~1/8 for random generators). Report prefix/step metrics with final accuracy.")
    A("- Auxiliary readouts (looped_adaptive_aux) are training-only; inference emits only the final ELEM token.")
    A("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Smoke pipeline (used by tests)
# ---------------------------------------------------------------------------
def _subset_dataset_by_L(data: dict[str, Any], picks: dict[str, dict[int, int]]) -> dict[str, Any]:
    sub_splits: dict[str, list[dict[str, Any]]] = {}
    for split, spec in picks.items():
        exs = data["splits"][split]
        chosen: list[dict[str, Any]] = []
        for L in sorted(spec):
            need = int(spec[L])
            take = [ex for ex in exs if int(ex["L"]) == L][:need]
            if len(take) < need:
                raise ValueError(f"smoke subset: split {split} L={L} requested {need}, only {len(take)} available")
            chosen.extend(take)
        sub_splits[split] = chosen
    meta = copy.deepcopy(data["meta"])
    meta["smoke"] = True
    meta["note"] = "SMOKE subset for tests; not the real dataset"
    meta["sizes"] = {s: len(v) for s, v in sub_splits.items()}
    meta["L_histograms"] = {}
    for s, exs in sub_splits.items():
        h: dict[str, int] = {}
        for ex in exs:
            h[str(ex["L"])] = h.get(str(ex["L"]), 0) + 1
        meta["L_histograms"][s] = dict(sorted(h.items(), key=lambda kv: int(kv[0])))
    meta["within_split_duplicates"] = {s: 0 for s in sub_splits}
    order = list(sub_splits)
    key_sets = {s: set(tuple(ex["word"]) for ex in exs) for s, exs in sub_splits.items()}
    meta["overlap_counts"] = {
        f"{a}__{b}": len(key_sets[a] & key_sets[b]) for i, a in enumerate(order) for b in order[i + 1 :]
    }
    word_sets = {s: [tuple(ex["word"]) for ex in exs] for s, exs in sub_splits.items()}
    return {"splits": sub_splits, "meta": meta, "word_sets": word_sets}


def run_smoke(out_dir: str | Path, log_fn=None) -> dict[str, Any]:
    """Tiny end-to-end run (small dims/subset/1 epoch) exercising the full pipeline."""
    data = build_d4_datasets()
    dataset = _subset_dataset_by_L(
        data,
        {
            "train": {1: 4, 2: 6, 3: 8, 4: 16},
            "iid": {1: 2, 2: 4, 3: 6, 4: 6},
            "ood_mid": {5: 3, 6: 3},
            "ood_long": {7: 3, 8: 3},
        },
    )
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["model"].update({"d_model": 16, "n_heads": 2, "d_ff": 32})
    cfg["training"].update({"direct_epochs": 1, "cot_epochs": 1, "batch_size": 16, "log_every": 1})
    cfg["eval"].update({"batch_size": 16, "cot_batch_size": 16, "sweep_t": [1, 2, 8]})
    cfg["name"] = "d4_word_stretch_smoke"
    return run_pipeline(
        out_dir, device="cpu", cfg=cfg, dataset=dataset, force=True, log_fn=log_fn, verbose=False
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="D4 word-reduction stretch probe (single-seed exploratory)")
    parser.add_argument("--out", default="results/phase2/stretch", help="output directory")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--only", default="", help="comma-separated condition ids to run")
    parser.add_argument("--force", action="store_true", help="retrain/re-evaluate even if artifacts exist")
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end smoke run (tests)")
    args = parser.parse_args(argv)
    if args.smoke:
        out = Path(args.out if args.out != "results/phase2/stretch" else "results/phase2/stretch/smoke")
        run_smoke(out, log_fn=print)
        return 0
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.only:
        ids = [s.strip() for s in args.only.split(",") if s.strip()]
        for cid in ids:
            if cid not in CONDITIONS:
                raise SystemExit(f"unknown condition {cid!r}; choose from {list(CONDITIONS)}")
        cfg["conditions"] = ids
        # keep sweep/readout config; conditions not selected are simply skipped
    run_pipeline(args.out, device=args.device, cfg=cfg, force=bool(args.force))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
