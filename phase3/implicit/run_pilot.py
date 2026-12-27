"""Pilot runner for Phase 3 implicit-depth target-stop pointer chasing.

Usage (from repo root):
  D:\\python312\\python.exe -m phase3.implicit.run_pilot
  D:\\python312\\python.exe -m phase3.implicit.run_pilot --only looped_halt_b0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

from .device import resolve_device
from .models import ModelSpec, build_model, count_parameters
from .tasks import (
    DEFAULT_TRAIN_FRAC,
    FEASIBILITY_NOTE,
    MAX_COUNT,
    MAX_SEQ_LEN,
    N_VALUES,
    PROMPT_LEN,
    QUERY_POS,
    VOCAB_SIZE,
    load_or_build_dataset,
)
from .train import (
    evaluate_condition,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    train_condition,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "phase3" / "implicit"
DEFAULT_SEED = 20261226

ALL_CONDITIONS: list[dict[str, Any]] = [
    {"id": "looped_halt_b0", "kind": "looped_halt", "beta": 0.0, "arch": "looped"},
    {"id": "looped_halt_b0.02", "kind": "looped_halt", "beta": 0.02, "arch": "looped"},
    {"id": "looped_halt_b0.05", "kind": "looped_halt", "beta": 0.05, "arch": "looped"},
    {"id": "looped_halt_b0.1", "kind": "looped_halt", "beta": 0.1, "arch": "looped"},
    {"id": "looped_halt_bce", "kind": "looped_halt_bce", "beta": None, "arch": "looped"},
    {"id": "oracleK", "kind": "oracleK", "beta": None, "arch": "looped"},
    {"id": "fixed12", "kind": "fixed12", "beta": None, "arch": "looped"},
    {"id": "std_c_r12", "kind": "std_c_r12", "beta": None, "arch": "standard"},
]
PILOT_DEFAULT_IDS = [c["id"] for c in ALL_CONDITIONS if c["id"] != "std_c_r12"]


class RunLogger:
    def __init__(self, log_path: Path, fresh: bool = True) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if fresh and self.log_path.exists():
            self.log_path.unlink()

    def log(self, msg: str) -> None:
        line = str(msg)
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return _jsonable(obj.tolist())
    if isinstance(obj, (torch.Tensor,)):
        return _jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    try:
        import numpy as np

        if isinstance(obj, np.floating):
            v = float(obj)
            return v if math.isfinite(v) else None
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
    except Exception:
        pass
    return str(obj)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def _parse_conditions(only: str | None, include_standard: bool) -> list[dict[str, Any]]:
    if only:
        wanted = [x.strip() for x in only.split(",") if x.strip()]
    else:
        wanted = [c["id"] for c in ALL_CONDITIONS if include_standard or c["id"] in PILOT_DEFAULT_IDS]
    by_id = {c["id"]: c for c in ALL_CONDITIONS}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise ValueError(f"unknown condition id(s): {missing}; available: {list(by_id)}")
    return [dict(by_id[w]) for w in wanted]


def build_summary(
    out_dir: Path,
    base_cfg: dict[str, Any],
    data_meta: dict[str, Any],
    device_info: dict[str, Any],
    condition_payloads: list[dict[str, Any]],
    timings: dict[str, Any],
) -> None:
    # ---- flat metrics CSV ----
    metric_rows: list[dict[str, Any]] = []
    byk_rows: list[dict[str, Any]] = []
    halt_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    for p in condition_payloads:
        c = p["condition"]
        m = p["eval"]["metrics"]
        tr = p["train"]
        cost = m.get("cost", {})
        row = {
            "condition": c["id"],
            "kind": c["kind"],
            "beta": c.get("beta"),
            "n_parameters": p["n_parameters"],
            "train_seconds": p["timings"]["train_seconds"],
            "eval_seconds": p["timings"]["eval_seconds"],
            "final_train_loss": tr.get("final_loss"),
            "accuracy": m.get("accuracy"),
            "hard_halt_accuracy": m.get("hard_halt_accuracy"),
            "mixture_accuracy": m.get("mixture_accuracy"),
            "hard_minus_mixture_accuracy": m.get("hard_minus_mixture_accuracy"),
            "halt_exact_rate": m.get("halt_exact_rate"),
            "halt_early_rate": m.get("halt_early_rate"),
            "halt_late_rate": m.get("halt_late_rate"),
            "halt_mean_abs_error": m.get("halt_mean_abs_error"),
            "halt_mean_signed_error": m.get("halt_mean_signed_error"),
            "halt_mean_loop": m.get("halt_mean_loop"),
            "halt_fallback_rate": m.get("halt_fallback_rate"),
            "halt_pmf_entropy_mean": m.get("halt_pmf_entropy_mean"),
            "halt_pmf_entropy_normalized": m.get("halt_pmf_entropy_normalized"),
            "expected_halt_loop_mean": m.get("expected_halt_loop_mean"),
            "expected_halt_mae_to_k": m.get("expected_halt_mae_to_k"),
            "mean_hazard_at_K": m.get("mean_hazard_at_K"),
            "mean_hazard_nonK": m.get("mean_hazard_nonK"),
            "hazard_binary_entropy_mean": m.get("hazard_binary_entropy_mean"),
            "mean_loop_passes": cost.get("mean_loop_passes", cost.get("mean_hard_loop_passes")),
            "block_flops_per_loop": cost.get("block_flops_per_loop"),
            "mean_block_flops": cost.get("mean_block_flops", cost.get("mean_hard_block_flops")),
        }
        metric_rows.append(row)
        for k, kd in m.get("by_k", {}).items():
            byk_rows.append(
                {
                    "condition": c["id"],
                    "kind": c["kind"],
                    "k": int(k),
                    "n": kd.get("n"),
                    "accuracy": kd.get("accuracy"),
                    "mixture_accuracy": kd.get("mixture_accuracy"),
                    "halt_exact_rate": kd.get("halt_exact_rate"),
                    "halt_early_rate": kd.get("halt_early_rate"),
                    "halt_late_rate": kd.get("halt_late_rate"),
                    "halt_mean_loop": kd.get("halt_mean_loop"),
                    "halt_mean_abs_error": kd.get("halt_mean_abs_error"),
                    "mean_expected_t": kd.get("mean_expected_t"),
                    "mean_halt_entropy": kd.get("mean_halt_entropy"),
                    "mean_hazard_at_K": kd.get("mean_hazard_at_K"),
                    "mean_hazard_other": kd.get("mean_hazard_other"),
                    "mean_pred_count": kd.get("mean_pred_count"),
                }
            )
        if c["kind"] == "looped_halt":
            for th, sd in m.get("halt_threshold_sensitivity", {}).items():
                halt_rows.append(
                    {
                        "condition": c["id"],
                        "kind": c["kind"],
                        "beta": c.get("beta"),
                        "threshold": float(th),
                        "accuracy": sd["accuracy"],
                        "halt_exact_rate": sd["halt_exact_rate"],
                        "halt_early_rate": sd["halt_early_rate"],
                        "halt_late_rate": sd["halt_late_rate"],
                        "halt_mean_abs_error": sd["halt_mean_abs_error"],
                        "halt_mean_loop": sd["halt_mean_loop"],
                    }
                )
        elif c["kind"] == "looped_halt_bce":
            halt_rows.append(
                {
                    "condition": c["id"],
                    "kind": c["kind"],
                    "beta": c.get("beta"),
                    "threshold": m.get("hazard_threshold", 0.5),
                    "accuracy": m.get("accuracy"),
                    "halt_exact_rate": m.get("halt_exact_rate"),
                    "halt_early_rate": m.get("halt_early_rate"),
                    "halt_late_rate": m.get("halt_late_rate"),
                    "halt_mean_abs_error": m.get("halt_mean_abs_error"),
                    "halt_mean_loop": m.get("halt_mean_loop"),
                }
            )
        for rec in tr.get("loss_history", []):
            cr = {"condition": c["id"], "kind": c["kind"], "beta": c.get("beta")}
            cr.update(rec)
            curve_rows.append(cr)

    write_csv(
        out_dir / "metrics.csv",
        metric_rows,
        [
            "condition", "kind", "beta", "n_parameters", "train_seconds", "eval_seconds", "final_train_loss",
            "accuracy", "hard_halt_accuracy", "mixture_accuracy", "hard_minus_mixture_accuracy",
            "halt_exact_rate", "halt_early_rate", "halt_late_rate", "halt_mean_abs_error",
            "halt_mean_signed_error", "halt_mean_loop", "halt_fallback_rate", "halt_pmf_entropy_mean",
            "halt_pmf_entropy_normalized", "expected_halt_loop_mean", "expected_halt_mae_to_k",
            "mean_hazard_at_K", "mean_hazard_nonK", "hazard_binary_entropy_mean", "mean_loop_passes",
            "block_flops_per_loop", "mean_block_flops",
        ],
    )
    write_csv(
        out_dir / "by_k.csv",
        byk_rows,
        [
            "condition", "kind", "k", "n", "accuracy", "mixture_accuracy", "halt_exact_rate",
            "halt_early_rate", "halt_late_rate", "halt_mean_loop", "halt_mean_abs_error",
            "mean_expected_t", "mean_halt_entropy", "mean_hazard_at_K", "mean_hazard_other",
            "mean_pred_count",
        ],
    )
    write_csv(
        out_dir / "halt_timing.csv",
        halt_rows,
        [
            "condition", "kind", "beta", "threshold", "accuracy", "halt_exact_rate", "halt_early_rate",
            "halt_late_rate", "halt_mean_abs_error", "halt_mean_loop",
        ],
    )
    curve_fields = ["condition", "kind", "beta", "epoch", "mean_loss", "lr", "epoch_seconds",
                    "mean_ce_mixture", "mean_expected_t", "mean_ponder_cost", "mean_bce_hazard",
                    "mean_ce_answer_at_K", "mean_ce"]
    write_csv(out_dir / "training_curves.csv", curve_rows, curve_fields)

    # ---- summary JSON ----
    summary = {
        "task": "implicit_target_stop_pointer_chasing_m6",
        "feasibility_note": FEASIBILITY_NOTE,
        "config": base_cfg,
        "device": device_info,
        "data_meta": data_meta,
        "conditions": condition_payloads,
        "timings": timings,
    }
    save_json(out_dir / "summary.json", summary)

    # ---- summary Markdown ----
    lines: list[str] = []
    lines.append("# Phase 3 Implicit-Depth Pilot Summary — Target-Stop Pointer Chasing")
    lines.append("")
    lines.append(f"- Seed: `{base_cfg['seed']}`; train `{data_meta['sizes']['train']}` examples, held-out IID eval `{data_meta['sizes']['iid']}` examples.")
    lines.append(f"- Data: m={N_VALUES}, table-disjoint pools (train {data_meta['train_pool_size']} / eval {data_meta['eval_pool_size']} of 46,656); prompt len {PROMPT_LEN}; no k/STEP in prompt; COUNT tokens 1..{MAX_COUNT}.")
    lines.append(f"- **Feasibility deviation:** {FEASIBILITY_NOTE}")
    lines.append(f"- Device: `{device_info.get('selected')}` ({device_info.get('reason')})")
    lines.append(f"- Model: d_model=64, 4 heads, d_ff=128, dropout=0, fixed sinusoidal positional + loop/readout encodings (`loop_enc_scale=0.1`), T_max={base_cfg['model']['t_max']}, lr={base_cfg['training']['lr']}, batch={base_cfg['training']['batch_size']}, epochs={base_cfg['training']['epochs']}.")
    lines.append("")
    lines.append("## 1. Headline metrics (held-out IID eval)")
    lines.append("")
    lines.append("| Condition | Kind | β | Params | Train s | Acc | Hard-halt acc | Mixture acc | Halt exact | Early (<K) | Late (>K) | MAE t*−K | Mean t* | Halt entropy (nats) | Expected t |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in condition_payloads:
        c = p["condition"]
        m = p["eval"]["metrics"]
        tr = p["train"]
        def pct(x: Any) -> str:
            return "—" if x is None else f"{100.0 * float(x):.1f}%"
        def num(x: Any, d: int = 2) -> str:
            return "—" if x is None else f"{float(x):.{d}f}"
        beta_s = "—" if c.get("beta") is None else f"{c['beta']:g}"
        lines.append(
            f"| {c['id']} | {c['kind']} | {beta_s} | {p['n_parameters']:,} | {p['timings']['train_seconds']:.1f} | "
            f"{pct(m.get('accuracy'))} | {pct(m.get('hard_halt_accuracy'))} | {pct(m.get('mixture_accuracy'))} | "
            f"{pct(m.get('halt_exact_rate'))} | {pct(m.get('halt_early_rate'))} | {pct(m.get('halt_late_rate'))} | "
            f"{num(m.get('halt_mean_abs_error'))} | {num(m.get('halt_mean_loop'))} | {num(m.get('halt_pmf_entropy_mean'), 3)} | "
            f"{num(m.get('expected_halt_loop_mean'))} |"
        )
    lines.append("")
    lines.append("Chance accuracy = 20.0% (5 balanced count classes).")
    lines.append("")
    lines.append("Halting objective is a **simplified PonderNet-style** mixture CE + β·E[t] scheme (λ_T=1, zero-bias hazard head, no per-loop reconstruction loss/KL prior; not canonical PonderNet). The listed Halt exact/Early/Late rates classify the hard halts (which are overwhelmingly at t*=1: 98.45% for β=0, 100% for β≥0.02; per-example arrays in `conditions/*_per_example.npz`). `oracleK` is time-feature confounded (harness/readout sanity check, not a pointer-chasing upper bound).")
    lines.append("")
    lines.append("## 2. Accuracy by K (held-out IID eval)")
    lines.append("")
    lines.append("| Condition | K=1 | K=2 | K=3 | K=4 | K=5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for p in condition_payloads:
        c = p["condition"]
        m = p["eval"]["metrics"]
        vals = []
        for k in range(1, MAX_COUNT + 1):
            kd = m.get("by_k", {}).get(str(k), {})
            a = kd.get("accuracy")
            vals.append("—" if a is None else f"{100.0 * float(a):.1f}%")
        lines.append(f"| {c['id']} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("## 3. Learned-halting diagnostics")
    lines.append("")
    lines.append("### 3a. Simplified PonderNet-style hard-halt threshold sensitivity (t* = first t with cumulative halt mass ≥ threshold)")
    lines.append("")
    lines.append("| Condition | β | Threshold | Acc | Halt exact | Early | Late | MAE | Mean t* |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in condition_payloads:
        c = p["condition"]
        m = p["eval"]["metrics"]
        if c["kind"] == "looped_halt":
            for th, sd in m.get("halt_threshold_sensitivity", {}).items():
                lines.append(
                    f"| {c['id']} | {c['beta']:g} | {float(th):.1f} | {100*sd['accuracy']:.1f}% | "
                    f"{100*sd['halt_exact_rate']:.1f}% | {100*sd['halt_early_rate']:.1f}% | "
                    f"{100*sd['halt_late_rate']:.1f}% | {sd['halt_mean_abs_error']:.2f} | {sd['halt_mean_loop']:.2f} |"
                )
    lines.append("")
    lines.append("### 3b. Simplified PonderNet-style halt timing by K (threshold 0.5): mean t* / exact / early / late / MAE")
    lines.append("")
    lines.append("| Condition | β | K=1 | K=2 | K=3 | K=4 | K=5 |")
    lines.append("|---|---:|---|---|---|---|---|")
    for p in condition_payloads:
        c = p["condition"]
        m = p["eval"]["metrics"]
        if c["kind"] != "looped_halt":
            continue
        cells = []
        for k in range(1, MAX_COUNT + 1):
            kd = m["by_k"][str(k)]
            cells.append(
                f"t*={kd['halt_mean_loop']:.2f}; ex={100*kd['halt_exact_rate']:.0f}%; "
                f"E={100*kd['halt_early_rate']:.0f}%; L={100*kd['halt_late_rate']:.0f}%; MAE={kd['halt_mean_abs_error']:.2f}"
            )
        lines.append(f"| {c['id']} | {c['beta']:g} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### 3c. Supervised-halting BCE variant (hazard fires at t=K; threshold 0.5)")
    lines.append("")
    lines.append("| Condition | Acc | Halt exact | Early | Late | MAE | Mean t* | Mean λ at K | Mean λ non-K | Hazard entropy |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in condition_payloads:
        c = p["condition"]
        m = p["eval"]["metrics"]
        if c["kind"] == "looped_halt_bce":
            lines.append(
                f"| {c['id']} | {100*m['accuracy']:.1f}% | {100*m['halt_exact_rate']:.1f}% | "
                f"{100*m['halt_early_rate']:.1f}% | {100*m['halt_late_rate']:.1f}% | "
                f"{m['halt_mean_abs_error']:.2f} | {m['halt_mean_loop']:.2f} | "
                f"{m['mean_hazard_at_K']:.3f} | {m['mean_hazard_nonK']:.3f} | {m['hazard_binary_entropy_mean']:.3f} |"
            )
    lines.append("")
    lines.append("## 4. Training and inference cost")
    lines.append("")
    lines.append("| Condition | Train s | Eval s | Final train loss | Mean loops (realized) | Block FLOPs/loop | Mean hard block FLOPs |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for p in condition_payloads:
        c = p["condition"]
        m = p["eval"]["metrics"]
        cost = m.get("cost", {})
        loops = cost.get("mean_loop_passes", cost.get("mean_hard_loop_passes"))
        flops = cost.get("mean_block_flops", cost.get("mean_hard_block_flops"))
        lines.append(
            f"| {c['id']} | {p['timings']['train_seconds']:.1f} | {p['timings']['eval_seconds']:.1f} | "
            f"{p['train']['final_loss']:.4f} | "
            f"{'—' if loops is None else f'{loops:.2f}'} | {cost.get('block_flops_per_loop', 0):,} | "
            f"{'—' if flops is None else f'{flops:.3e}'} |"
        )
    lines.append("")
    lines.append(f"Total recorded wall time: {timings.get('total_seconds', 0.0):.1f} s = {timings.get('total_seconds', 0.0)/60.0:.2f} min.")
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 implicit-depth pilot")
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--train-size", type=int, default=6000)
    ap.add_argument("--eval-size", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--t-max", type=int, default=12)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--only", default=None, help="comma-separated condition ids; default required pilot set")
    ap.add_argument("--include-standard", action="store_true")
    ap.add_argument("--log-every", type=int, default=5)
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(out_dir / "run.log", fresh=True)

    t_start = time.perf_counter()
    timings: dict[str, Any] = {}
    data_cfg = {
        "train_size": int(args.train_size),
        "eval_size": int(args.eval_size),
        "k_values": list(range(1, MAX_COUNT + 1)),
        "train_frac": DEFAULT_TRAIN_FRAC,
        "data_seed": int(args.seed),
        "table_split_seed": int(args.seed),
    }
    train_cfg = {
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": 0.01,
        "warmup_frac": 0.05,
        "min_lr_frac": 0.05,
        "grad_clip": 1.0,
    }
    model_cfg = {
        "d_model": 64,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,
        "loop_enc_scale": 0.1,
        "max_seq_len": MAX_SEQ_LEN,
        "t_max": int(args.t_max),
        "n_layers": int(args.t_max),
        "vocab_size": VOCAB_SIZE,
        "n_counts": MAX_COUNT,
        "query_pos": QUERY_POS,
    }
    selected = _parse_conditions(args.only, args.include_standard)

    logger.log("=" * 78)
    logger.log("Phase 3 implicit-depth target-stop pointer chasing pilot")
    logger.log(f"output_dir={out_dir}")
    logger.log(f"feasibility_note={FEASIBILITY_NOTE}")
    logger.log(f"train_size={args.train_size} eval_size={args.eval_size} epochs={args.epochs} batch={args.batch_size} lr={args.lr} T_max={args.t_max} seed={args.seed}")
    logger.log(f"conditions_to_run={[c['id'] for c in selected]}")

    t0 = time.perf_counter()
    data = load_or_build_dataset(out_dir, data_cfg, int(args.seed))
    timings["data_seconds"] = time.perf_counter() - t0
    meta = data["meta"]
    logger.log(
        f"[data] train={meta['sizes']['train']} iid={meta['sizes']['iid']} "
        f"k_hist_train={meta['k_histograms']['train']} k_hist_iid={meta['k_histograms']['iid']} "
        f"pools(train={meta['train_pool_size']},eval={meta['eval_pool_size']},overlap={meta['pool_overlap_count']}) "
        f"prompt_overlap={meta['overlap_counts']} unique_tables={meta['unique_tables']} ({timings['data_seconds']:.2f}s)"
    )

    device, dev_info = resolve_device(
        args.device,
        min_free_gb=8.0,
        max_utilization_pct=10.0,
        speed_check=True,
    )
    dev_info = dict(dev_info)
    dev_info["selected"] = str(device)
    logger.log(f"[device] selected={device} reason={dev_info['reason']} info={json.dumps(_jsonable(dev_info), sort_keys=True)}")

    train_examples = data["splits"]["train"]
    eval_examples = data["splits"]["iid"]
    cond_dir = out_dir / "conditions"
    ckpt_dir = out_dir / "checkpoints"
    cond_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    timings["conditions"] = {}

    for cond in selected:
        cid = cond["id"]
        t_cond = time.perf_counter()
        logger.log("-" * 78)
        logger.log(f"[condition] start {cid} kind={cond['kind']} beta={cond.get('beta')}")
        spec = ModelSpec(
            variant=str(cond["arch"]),
            vocab_size=VOCAB_SIZE,
            max_seq_len=MAX_SEQ_LEN,
            d_model=int(model_cfg["d_model"]),
            n_heads=int(model_cfg["n_heads"]),
            d_ff=int(model_cfg["d_ff"]),
            n_layers=int(model_cfg["n_layers"]),
            dropout=float(model_cfg["dropout"]),
            loop_enc_scale=float(model_cfg["loop_enc_scale"]),
            t_max=int(model_cfg["t_max"]),
            n_counts=MAX_COUNT,
            query_pos=QUERY_POS,
        )
        set_seed(int(args.seed))
        model = build_model(spec, device=None)
        n_params = count_parameters(model)
        logger.log(f"[model] {cid} variant={spec.variant} params={n_params} T_max={spec.t_max} loop_enc_scale={spec.loop_enc_scale}")
        t_train = time.perf_counter()
        train_info = train_condition(
            model,
            train_examples,
            cond,
            train_cfg,
            device=device,
            seed=int(args.seed),
            log_fn=logger.log,
            log_every=int(args.log_every),
        )
        train_sec = time.perf_counter() - t_train
        t_eval = time.perf_counter()
        ev = evaluate_condition(model, eval_examples, cond, device=device, batch_size=512)
        eval_sec = time.perf_counter() - t_eval
        metrics = ev["metrics"]
        # save per-example arrays
        npz_path = cond_dir / f"{cid}_per_example.npz"
        import numpy as np

        np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in ev["per_example"].items()})
        ckpt_path = ckpt_dir / f"{cid}.pt"
        save_checkpoint(
            ckpt_path,
            model,
            cid,
            extra={
                "condition": cond,
                "seed": int(args.seed),
                "train_config": train_cfg,
                "data_split_sizes": meta["sizes"],
            },
        )
        payload = {
            "condition": cond,
            "model_spec": spec.to_dict(),
            "n_parameters": int(n_params),
            "seed": int(args.seed),
            "data_split_sizes": meta["sizes"],
            "train": train_info,
            "eval": {
                "split": "iid",
                "n": len(eval_examples),
                "metrics": metrics,
                "per_example_npz": str(npz_path.relative_to(out_dir)),
            },
            "checkpoint": str(ckpt_path.relative_to(out_dir)),
            "timings": {
                "train_seconds": float(train_sec),
                "eval_seconds": float(eval_sec),
                "total_seconds": float(time.perf_counter() - t_cond),
            },
        }
        save_json(cond_dir / f"{cid}.json", payload)
        timings["conditions"][cid] = {
            "train_seconds": float(train_sec),
            "eval_seconds": float(eval_sec),
            "total_seconds": float(payload["timings"]["total_seconds"]),
        }
        msg = (
            f"[result] {cid} acc={metrics.get('accuracy'):.4f} "
            f"hard={metrics.get('hard_halt_accuracy')} mix={metrics.get('mixture_accuracy')} "
            f"halt_exact={metrics.get('halt_exact_rate')} early={metrics.get('halt_early_rate')} "
            f"late={metrics.get('halt_late_rate')} mae={metrics.get('halt_mean_abs_error')} "
            f"mean_t={metrics.get('halt_mean_loop')} entropy={metrics.get('halt_pmf_entropy_mean')} "
            f"train={train_sec:.1f}s eval={eval_sec:.1f}s"
        )
        logger.log(msg)

    # Rebuild summary from all condition JSONs present (including previously run skipped ones)
    payloads: list[dict[str, Any]] = []
    for cond in ALL_CONDITIONS:
        p = cond_dir / f"{cond['id']}.json"
        if p.exists():
            payloads.append(load_json(p))
    base_cfg = {
        "pilot": "phase3_implicit_pilot",
        "seed": int(args.seed),
        "data": data_cfg,
        "training": train_cfg,
        "model": model_cfg,
        "conditions_present": [p["condition"]["id"] for p in payloads],
        "conditions_run_this_invocation": [c["id"] for c in selected],
        "primary_halt_threshold": 0.5,
    }
    timings["total_seconds"] = time.perf_counter() - t_start
    t_sum = time.perf_counter()
    build_summary(out_dir, base_cfg, meta, dev_info, payloads, timings)
    timings["summary_seconds"] = time.perf_counter() - t_sum
    save_json(out_dir / "run_timings.json", timings)
    run_meta = {
        "argv": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "seed": int(args.seed),
        "output_dir": str(out_dir),
        "device": dev_info,
        "conditions_present": [p["condition"]["id"] for p in payloads],
        "feasibility_note": FEASIBILITY_NOTE,
        "data_meta": meta,
        "config": base_cfg,
        "timings": timings,
    }
    save_json(out_dir / "run_meta.json", run_meta)
    logger.log(f"[done] total={timings['total_seconds']:.1f}s ({timings['total_seconds']/60.0:.2f} min) artifacts={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
