"""Training for the D4 word-reduction stretch probe.

Reuses the Phase 2 architecture/encoding code (``phase2.core.models``) and
checkpoint helpers (``phase2.core.train``), with losses defined here for the D4
vocabulary (ELEM tokens 4..11) and adaptive-loop auxiliary supervision.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

from phase2.core.models import (
    ModelSpec,
    _causal_key_mask,
    build_model,
    sinusoidal_encoding,
)
from phase2.core.train import load_checkpoint, save_checkpoint
from phase2.core.utils import fmt_seconds

from .d4_word import (
    IGNORE_INDEX,
    MAX_SEQ_LEN,
    VOCAB_SIZE,
    collate_samples,
    elem_token,
)

DEFAULT_SEED = 20261226


def make_model_spec(
    variant: str,
    n_layers: int,
    *,
    d_model: int = 64,
    n_heads: int = 4,
    d_ff: int = 128,
    dropout: float = 0.0,
    max_seq_len: int = MAX_SEQ_LEN,
    loop_enc_scale: float = 0.1,
    vocab_size: int = VOCAB_SIZE,
    task: str = "d4_word",
) -> ModelSpec:
    """Phase 2 ModelSpec adapted to the D4 task (fixed sinusoidal encodings)."""
    return ModelSpec(
        task=task,
        variant=variant,
        vocab_size=int(vocab_size),
        max_seq_len=int(max_seq_len),
        d_model=int(d_model),
        n_heads=int(n_heads),
        d_ff=int(d_ff),
        n_layers=int(n_layers),
        dropout=float(dropout),
        loop_enc_scale=float(loop_enc_scale),
    )


def lr_lambda(total_steps: int, warmup_steps: int, min_ratio: float = 0.05):
    """Linear warmup + cosine decay to ``min_ratio * lr`` (same as Phase 2)."""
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


def fixed_forward_loss(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    n_steps: torch.Tensor | int | None = None,
) -> torch.Tensor:
    """Full-vocab cross-entropy (ignore_index = -100) for fixed-depth / CoT training."""
    if n_steps is None:
        logits = model(input_ids, attention_mask=attention_mask)
    else:
        logits = model(input_ids, attention_mask=attention_mask, n_steps=n_steps)
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE_INDEX
    )


def adaptive_aux_loss(
    model,
    batch_samples: list[tuple[list[int], list[int]]],
    L_vals: list[int],
    traj_vals: list[list[int]],
    aux_lambda: float = 1.0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Adaptive-k direct loss plus training-only auxiliary readout at every loop.

    Each row i runs exactly L_i loops (per-row ``n_steps=L_i``).  After loop
    t = 1..L_i the shared readout (ln_f + head, identical weights to the final
    readout) is applied to the last real token (QUERY position) of row i's
    residual stream and predicts ELEM(x_t), where ``traj_vals[i][t-1]`` is x_t.
    Per-example aux loss = ``(1/L_i) * sum_{t=1..L_i} CE_aux(t)``; batch aux loss
    = mean over examples.  Total = ``CE_final(t=L_i) + lambda * aux``.
    Final loss is the full-vocab CE of the last real token against the direct
    target ELEM(x_{L_i}).

    Returns ``(total_loss, {"final_loss": float, "aux_loss": float})``.
    """
    device = torch.device(device)
    input_ids, labels, attention_mask = collate_samples(batch_samples)
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    attention_mask = attention_mask.to(device)
    B, S = input_ids.shape
    if len(L_vals) != B or len(traj_vals) != B:
        raise ValueError("L_vals and traj_vals must align with batch_samples")
    lengths = attention_mask.sum(dim=1).to(torch.long)
    last_idx = lengths - 1
    rows = torch.arange(B, device=device)
    n_steps = torch.as_tensor([int(k) for k in L_vals], dtype=torch.long, device=device)
    for i, k in enumerate(L_vals):
        if int(k) < 1:
            raise ValueError("all loop counts must be >= 1")
        if len(traj_vals[i]) != int(k):
            raise ValueError(f"traj_vals[{i}] length {len(traj_vals[i])} != L={k}")
    max_steps = int(n_steps.max().item())
    final_targets = labels[rows, last_idx]
    if bool((final_targets == IGNORE_INDEX).any()):
        raise ValueError("direct samples must supervise the last real token of each row")

    x = model.embed(input_ids)
    mask = _causal_key_mask(attention_mask, S, device)
    spec = model.spec
    enc_all = (
        sinusoidal_encoding(
            torch.arange(max_steps, device=device), spec.d_model, device=device, dtype=x.dtype
        )
        * float(spec.loop_enc_scale)
    )
    aux_sum = torch.zeros(B, dtype=x.dtype, device=device)
    aux_count = torch.zeros(B, dtype=x.dtype, device=device)
    for step in range(max_steps):
        active = torch.nonzero(n_steps > step, as_tuple=False).squeeze(1)
        if active.numel() == 0:
            break
        sub_mask = mask if mask.shape[0] == 1 else mask[active]
        x_new = model.block(x[active] + enc_all[step], sub_mask)
        x = x.index_copy(0, active, x_new)
        active_list = active.detach().cpu().tolist()
        h_last = x[active, last_idx[active], :]
        logits_aux = model.head(model.ln_f(h_last))
        # Aux target at loop step t=step+1 is ELEM(x_t) for every active row (L_i > step).
        tgt_tokens = torch.as_tensor(
            [elem_token(traj_vals[i][step]) for i in active_list], dtype=torch.long, device=device
        )
        ce = F.cross_entropy(logits_aux, tgt_tokens, reduction="none")
        aux_sum = aux_sum.index_add(0, active, ce)
        aux_count = aux_count.index_add(0, active, torch.ones_like(ce))
    h_final_last = x[rows, last_idx, :]
    final_logits = model.head(model.ln_f(h_final_last))
    final_loss = F.cross_entropy(final_logits, final_targets)
    aux_per_example = aux_sum / aux_count.clamp(min=1.0)
    aux_loss = aux_per_example.mean()
    total = final_loss + float(aux_lambda) * aux_loss
    return total, {
        "final_loss": float(final_loss.detach().item()),
        "aux_loss": float(aux_loss.detach().item()),
    }


def train_model(
    model,
    samples: list[tuple[list[int], list[int]]],
    *,
    label: str = "",
    epochs: int,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.05,
    grad_clip: float = 1.0,
    device: torch.device | str = "cpu",
    seed: int = DEFAULT_SEED,
    adaptive: bool = False,
    aux_lambda: float = 0.0,
    sample_L: list[int] | None = None,
    sample_traj: list[list[int]] | None = None,
    log_fn: Callable[[str], None] | None = print,
    log_every: int = 5,
) -> dict[str, Any]:
    """AdamW + warmup/cosine training for all D4 conditions.

    Modes:
    * default (``adaptive=False, aux_lambda=0``): one forward with the model's
      default depth/loop count (``spec.n_layers``; CoT uses 2 blocks).
    * ``adaptive=True, aux_lambda=0``: each row runs exactly L_i loops
      (per-row ``n_steps`` tensor); full-vocab CE on the final ELEM target.
    * ``aux_lambda > 0`` (requires ``adaptive=True`` and looped model):
      ``adaptive_aux_loss``; total = CE_final + lambda * mean_t CE_aux(t).
    """
    device = torch.device(device)
    model = model.to(device)
    if not samples:
        raise ValueError("No training samples")
    if aux_lambda > 0:
        if sample_L is None or sample_traj is None:
            raise ValueError("sample_L and sample_traj are required for auxiliary-loss training")
        if getattr(model.spec, "variant", None) != "looped":
            raise ValueError("aux training is only defined for looped models")
        if not adaptive:
            raise ValueError("aux_lambda > 0 requires adaptive=True (adaptive per-example loops)")
    if adaptive:
        if sample_L is None:
            raise ValueError("sample_L is required for adaptive training")
        if getattr(model.spec, "variant", None) != "looped":
            raise ValueError("adaptive training requires a looped model")
        if len(sample_L) != len(samples):
            raise ValueError("sample_L must align with samples")

    B = int(batch_size)
    epochs = int(epochs)
    steps_per_epoch = int(math.ceil(len(samples) / B))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(round(float(warmup_frac) * total_steps))
    lr = float(lr)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(total_steps, warmup_steps, float(min_lr_frac))
    )

    model.train()
    history: list[dict[str, Any]] = []
    start_all = time.perf_counter()
    for epoch in range(epochs):
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(int(seed) + 1009 * (epoch + 1))
        perm = torch.randperm(len(samples), generator=perm_gen).tolist()
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        final_sum = 0.0
        aux_sum = 0.0
        n_batches = 0
        last_lr = float(optimizer.param_groups[0]["lr"])
        for i in range(0, len(perm), B):
            idxs = perm[i : i + B]
            batch_samples = [samples[j] for j in idxs]
            input_ids, labels, attention_mask = collate_samples(batch_samples)
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            if aux_lambda > 0:
                assert sample_L is not None and sample_traj is not None
                loss, comps = adaptive_aux_loss(
                    model,
                    batch_samples,
                    [int(sample_L[j]) for j in idxs],
                    [sample_traj[j] for j in idxs],
                    float(aux_lambda),
                    device=device,
                )
                final_sum += comps["final_loss"]
                aux_sum += comps["aux_loss"]
            elif adaptive:
                assert sample_L is not None
                steps_t = torch.as_tensor([int(sample_L[j]) for j in idxs], dtype=torch.long, device=device)
                loss = fixed_forward_loss(model, input_ids, labels, attention_mask, n_steps=steps_t)
            else:
                loss = fixed_forward_loss(model, input_ids, labels, attention_mask, n_steps=None)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach().item())
            n_batches += 1
            last_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.perf_counter() - epoch_start
        rec: dict[str, Any] = {
            "epoch": epoch + 1,
            "mean_loss": loss_sum / max(1, n_batches),
            "lr": last_lr,
            "epoch_seconds": elapsed,
        }
        if aux_lambda > 0:
            rec["mean_final_loss"] = final_sum / max(1, n_batches)
            rec["mean_aux_loss"] = aux_sum / max(1, n_batches)
        history.append(rec)
        if log_fn is not None and (
            epoch == 0 or epoch == epochs - 1 or (log_every > 0 and (epoch + 1) % log_every == 0)
        ):
            extra = ""
            if aux_lambda > 0:
                extra = f" final_ce={rec['mean_final_loss']:.4f} aux_ce={rec['mean_aux_loss']:.4f}"
            log_fn(
                f"[train] {label} epoch {epoch + 1}/{epochs} loss={rec['mean_loss']:.4f} lr={last_lr:.2e}"
                f"{extra} {fmt_seconds(elapsed)}"
            )
    elapsed_all = time.perf_counter() - start_all
    out: dict[str, Any] = {
        "epochs": epochs,
        "batch_size": B,
        "steps": int(total_steps),
        "steps_per_epoch": steps_per_epoch,
        "n_samples": len(samples),
        "seed": int(seed),
        "device": str(device),
        "lr": lr,
        "weight_decay": float(weight_decay),
        "warmup_frac": float(warmup_frac),
        "min_lr_frac": float(min_lr_frac),
        "grad_clip": float(grad_clip),
        "adaptive": bool(adaptive),
        "aux_lambda": float(aux_lambda),
        "train_seconds": float(elapsed_all),
        "final_loss": float(history[-1]["mean_loss"]) if history else None,
        "loss_history": history,
    }
    if aux_lambda > 0 and history:
        out["final_final_ce"] = float(history[-1]["mean_final_loss"])
        out["final_aux_ce"] = float(history[-1]["mean_aux_loss"])
    return out


__all__ = [
    "DEFAULT_SEED",
    "adaptive_aux_loss",
    "fixed_forward_loss",
    "load_checkpoint",
    "lr_lambda",
    "make_model_spec",
    "save_checkpoint",
    "train_model",
    "build_model",
]
