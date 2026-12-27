"""Training loop and checkpoint helpers for the tiny causal LMs."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .models import ModelSpec, PAD_ID, build_model, spec_from_dict
from .utils import ensure_dir, fmt_seconds, set_seed

IGNORE_INDEX = -100


def collate_samples(samples: list[tuple[list[int], list[int]]], pad_id: int = PAD_ID):
    """Right-pad (input_ids, labels) pairs; ignore padding in loss."""
    max_len = max(len(x) for x, _ in samples)
    B = len(samples)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    labels = torch.full((B, max_len), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    for i, (x, y) in enumerate(samples):
        L = len(x)
        input_ids[i, :L] = torch.as_tensor(x, dtype=torch.long)
        labels[i, :L] = torch.as_tensor(y, dtype=torch.long)
        attention_mask[i, :L] = 1
    return input_ids, labels, attention_mask


def _lr_lambda(total_steps: int, warmup_steps: int, min_ratio: float = 0.05):
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps))

    def fn(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return fn


def train_language_model(
    model,
    samples: list[tuple[list[int], list[int]]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.05,
    grad_clip: float = 1.0,
    device: torch.device | str = "cpu",
    seed: int = 0,
    label: str = "",
    log: bool = True,
) -> dict[str, Any]:
    """Train with AdamW + warmup/cosine schedule. Returns timing/loss history."""
    device = torch.device(device)
    model = model.to(device)
    if not samples:
        raise ValueError("No training samples")
    B = int(batch_size)
    steps_per_epoch = int(math.ceil(len(samples) / B))
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = int(round(float(warmup_frac) * total_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(total_steps, warmup_steps))

    model.train()
    history: list[dict[str, Any]] = []
    start_all = time.perf_counter()
    for epoch in range(int(epochs)):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 1009 * (epoch + 1))
        perm = torch.randperm(len(samples), generator=gen).tolist()
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0
        last_lr = optimizer.param_groups[0]["lr"]
        for i in range(0, len(perm), B):
            batch_samples = [samples[j] for j in perm[i : i + B]]
            input_ids, labels, attention_mask = collate_samples(batch_samples)
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, attention_mask=attention_mask)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE_INDEX)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach().item())
            n_batches += 1
            last_lr = float(optimizer.param_groups[0]["lr"])
        mean_loss = loss_sum / max(1, n_batches)
        elapsed = time.perf_counter() - epoch_start
        rec = {
            "epoch": epoch + 1,
            "mean_loss": mean_loss,
            "lr": last_lr,
            "epoch_seconds": elapsed,
        }
        history.append(rec)
        if log:
            print(
                f"[train] {label} epoch {epoch + 1}/{epochs} loss={mean_loss:.4f} "
                f"lr={last_lr:.2e} {fmt_seconds(elapsed)}",
                flush=True,
            )
    elapsed_all = time.perf_counter() - start_all
    return {
        "epochs": int(epochs),
        "batch_size": B,
        "steps": int(total_steps),
        "n_samples": len(samples),
        "seed": int(seed),
        "device": str(device),
        "train_seconds": float(elapsed_all),
        "final_loss": float(history[-1]["mean_loss"]) if history else None,
        "loss_history": history,
    }


def save_checkpoint(path: str | Path, model, condition_id: str, extra: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    payload = {
        "condition_id": condition_id,
        "model_spec": model.spec.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[Any, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    spec = spec_from_dict(payload["model_spec"])
    model = build_model(spec, device=None)
    model.load_state_dict(payload["state_dict"])
    model = model.to(torch.device(device))
    model.eval()
    return model, payload
