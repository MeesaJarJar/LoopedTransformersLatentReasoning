"""Explicit-k learned halting on the Phase 2 looped Transformer.

Model
-----
``HaltingLoopedModel`` wraps a Phase 2 ``LoopedTransformer`` (shared block,
fixed sinusoidal positional + loop-step encodings, loop_enc_scale=0.1,
parameter-free loop/positional encodings) and adds a small **halting head**.
For loops t = 1..T_max (default 16) at the QUERY/last-prompt position:

    h_t   = pre-LN residual state after loop t (d_model)
    z_t   = base.head(base.ln_f(h_t)) restricted to VALUE tokens -> 6 classes
            (class v = VALUE(v) token 8+v)
    a_t   = halt_head([h_t ; sinusoidal(t-1)])  -> scalar hazard logit
            (fixed sinusoidal loop-step feature for t-1, unscaled, d_model)
    halt_head: Linear(2*d_model -> halt_hidden) -> GELU -> Linear(halt_hidden -> 1)

Parameters (d=64, halt_hidden=32): base 40,000 + halt head 4,161 = 44,161
(reported separately and in total).

Training schemes
----------------
1. PonderNet-style (``scheme="ponder"``):
     lambda_t = sigmoid(a_t) for t=1..T-1, lambda_T = 1
     p_t = lambda_t * prod_{s<t}(1 - lambda_s)
     p(y) = sum_t p_t * softmax(z_t)   (6 VALUE classes)
     loss = CE(p(y), y) + beta * E_p[t]  (+ aux_lambda * mean_{t,b} CE(z_t, x_{min(t,k)}))
   ``aux_lambda=0`` is ``halt_ponder``; ``aux_lambda=1`` is ``halt_ponder_aux``.
   Inference: first t with cumulative halting mass >= threshold (0.5), fallback T_max;
   emit argmax z_t. Mixture prediction argmax p(y) is also reported (uses all loops).

2. Halt-BCE + loop-wise answer supervision (``scheme="bce"``):
     target x_{min(t,k)} for every t=1..T (hold x_k for t>=k)
     halt target = 1 only at t=k, 0 at all other t (k <= T_max)
     loss = mean_{t,b} CE(z_t, x_{min(t,k)}) + lambda_h * mean_{t,b} BCEWithLogits(a_t, 1[t=k])
            (+ final_ce_weight * CE(z_T, x_k) for the ``_aux`` variant)
   Inference: first t with sigmoid(a_t) >= threshold (0.5), fallback T_max; emit argmax z_t.
   No mixture prediction is defined for BCE (reported as null).

Both schemes learn halting from the prompt's unary k via training targets; at
inference **no oracle loop schedule is supplied** - only the learned hazard
sequence and the threshold rule determine t*.

Answer vocabulary is restricted to the 6 VALUE classes for loop readouts, CE,
Ponder mixture, and inference; final answers are VALUE classes 0..5 (tokens 8+v).
"""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase2.core.costs import (
    COST_CONVENTIONS,
    COST_KIND_KV_CACHE,
    COST_KIND_NO_CACHE,
    cost_row_fields,
    direct_inference_costs,
)
from phase2.core.models import (
    ModelSpec,
    PAD_ID,
    LoopedTransformer,
    _causal_key_mask,
    sinusoidal_encoding,
    spec_from_dict,
)
from phase2.core.tasks import VALUE_IDS, iterated_values, value_token
from phase2.core.train import IGNORE_INDEX, _lr_lambda, collate_samples
from phase2.core.utils import ensure_dir, fmt_seconds

VALUE_CLASSES = tuple(range(len(VALUE_IDS)))  # class v -> VALUE(v) token VALUE_IDS[v] = 8+v
HALTING_SCHEMES = ("ponder", "bce")
HALTING_COST_CONVENTIONS = {
    **COST_CONVENTIONS,
    "halting_base": (
        "direct_inference_costs(prompt_len, t*, spec): t* block passes over the prompt plus one LM head "
        "(same conventions as Phase 2 direct; counts the halted-step answer readout conservatively)"
    ),
    "halting_head": (
        "adds t* * (4*d_model*halt_hidden + 2*halt_hidden) FLOPs: the two linear layers of the halting head "
        "(2d -> H -> 1) evaluated at the QUERY position for every loop 1..t* needed to make halt decisions; "
        "concat/GELU excluded"
    ),
    "mixture": "Ponder mixture accuracy uses all T_max loops and is not charged to hard-halt costs",
}


class HaltingLoopedModel(nn.Module):
    def __init__(self, spec: ModelSpec, halt_hidden: int = 32) -> None:
        super().__init__()
        if spec.variant != "looped":
            raise ValueError("HaltingLoopedModel requires a looped ModelSpec")
        if spec.n_layers < 1:
            raise ValueError("t_max (spec.n_layers) must be >= 1")
        if halt_hidden < 1:
            raise ValueError("halt_hidden must be >= 1")
        self.spec = spec
        self.t_max = int(spec.n_layers)
        self.halt_hidden = int(halt_hidden)
        self.base = LoopedTransformer(spec)
        self.halt_head = nn.Sequential(
            nn.Linear(2 * spec.d_model, halt_hidden),
            nn.GELU(),
            nn.Linear(halt_hidden, 1),
        )
        for m in self.halt_head:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    @property
    def num_blocks(self) -> int:
        return self.t_max

    @property
    def base_params(self) -> int:
        return int(sum(p.numel() for p in self.base.parameters()))

    @property
    def halt_head_params(self) -> int:
        return int(sum(p.numel() for p in self.halt_head.parameters()))

    @property
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward_loops(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        t_max: int | None = None,
        return_last_hiddens: bool = False,
    ) -> dict[str, Any]:
        """Run loops 1..T and return VALUE-class logits and hazard logits at QUERY."""
        T = int(self.t_max if t_max is None else t_max)
        if not 1 <= T <= self.t_max:
            raise ValueError(f"t_max={T} must be in [1, {self.t_max}]")
        spec = self.spec
        x = self.base.embed(input_ids)
        B, S, D = x.shape
        mask = _causal_key_mask(attention_mask, input_ids.shape[1], input_ids.device)
        if attention_mask is not None:
            lengths = attention_mask.to(device=input_ids.device).sum(dim=1).to(torch.long)
            last_idx = lengths - 1
        else:
            last_idx = torch.full((B,), S - 1, dtype=torch.long, device=input_ids.device)
        rows = torch.arange(B, device=input_ids.device)
        enc_all = (
            sinusoidal_encoding(torch.arange(T, device=input_ids.device), spec.d_model, device=input_ids.device, dtype=x.dtype)
            * float(spec.loop_enc_scale)
        )
        halt_feat = sinusoidal_encoding(
            torch.arange(T, device=input_ids.device), spec.d_model, device=input_ids.device, dtype=x.dtype
        )
        value_ids = torch.as_tensor(list(VALUE_IDS), dtype=torch.long, device=input_ids.device)
        h_list: list[torch.Tensor] = []
        for step in range(T):
            x = self.base.block(x + enc_all[step], mask)
            h_list.append(x[rows, last_idx, :])  # (B, D) residual state at QUERY after loop t
        H = torch.stack(h_list, dim=1)  # (B, T, D)
        # Vectorized readouts over all loops: ln_f and the shared answer head applied to the stacked
        # (B, T, D) states (numerically equivalent to per-loop ln_f/head; same parameters).
        z_all = self.base.head(self.base.ln_f(H))  # (B, T, V)
        answer_logits = z_all[:, :, value_ids]  # (B, T, 6) VALUE classes
        feat = halt_feat.unsqueeze(0).expand(B, T, D)  # fixed sinusoidal loop-step feature for t-1
        hazard_logits = self.halt_head(torch.cat([H, feat], dim=-1)).squeeze(-1)  # (B, T)
        out: dict[str, Any] = {
            "answer_logits": answer_logits,
            "hazard_logits": hazard_logits,
        }
        if return_last_hiddens:
            out["last_hiddens"] = H
        return out

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_loops(input_ids, attention_mask=attention_mask)["answer_logits"]


def build_halting_model(spec: ModelSpec, halt_hidden: int = 32, device: torch.device | str | None = None) -> HaltingLoopedModel:
    model = HaltingLoopedModel(spec, halt_hidden=halt_hidden)
    if device is not None:
        model = model.to(device)
    return model


def count_halting_parameters(model: HaltingLoopedModel) -> dict[str, int]:
    return {
        "params_base": int(model.base_params),
        "params_halt_head": int(model.halt_head_params),
        "params_total": int(model.n_parameters),
    }


def halt_head_flops_per_loop(d_model: int, halt_hidden: int) -> int:
    """Matmul FLOPs of the halting head for one QUERY evaluation (1 multiply-add = 2 FLOPs)."""
    d = int(d_model)
    h = int(halt_hidden)
    # Linear(2d -> h): 2 * (2d) * h = 4*d*h ; Linear(h -> 1): 2 * h * 1 = 2*h
    return int(4 * d * h + 2 * h)


def halting_inference_costs(prompt_len: int, t_star: int, spec: ModelSpec | dict[str, Any], halt_hidden: int) -> dict[str, int]:
    """Both Phase 2 cost kinds for one hard-halt example at actual loops t* (includes halting head)."""
    t = int(t_star)
    if t < 1:
        raise ValueError("t_star must be >= 1")
    base = direct_inference_costs(int(prompt_len), t, spec)
    d = spec.d_model if isinstance(spec, ModelSpec) else int(spec["d_model"])
    head_flops = int(t) * halt_head_flops_per_loop(d, int(halt_hidden))
    return {
        "no_cache_flops": int(base["no_cache_flops"] + head_flops),
        "kv_cache_flops": int(base["kv_cache_flops"] + head_flops),
        "base_no_cache_flops": int(base["no_cache_flops"]),
        "base_kv_cache_flops": int(base["kv_cache_flops"]),
        "halt_head_flops": int(head_flops),
    }


# ---------------------------------------------------------------------------
# Halting distributions / decisions
# ---------------------------------------------------------------------------
def _pmf_stats(pmf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T = pmf.shape[1]
    steps = torch.arange(1, T + 1, dtype=pmf.dtype, device=pmf.device).unsqueeze(0)
    expected = (pmf * steps).sum(dim=1)
    entropy = -(pmf * torch.log(pmf.clamp_min(1e-12))).sum(dim=1)
    return expected, entropy


def ponder_pmf(hazard_logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """PonderNet halting distribution: lambda_T forced to 1; p_t = lambda_t prod_{s<t}(1-lambda_s)."""
    if hazard_logits.ndim != 2:
        raise ValueError("hazard_logits must have shape (B, T)")
    B, T = hazard_logits.shape
    if T < 1:
        raise ValueError("T must be >= 1")
    device = hazard_logits.device
    dtype = hazard_logits.dtype
    if T == 1:
        lam = torch.ones((B, 1), dtype=dtype, device=device)
    else:
        lam = torch.cat(
            [torch.sigmoid(hazard_logits[:, : T - 1]), torch.ones((B, 1), dtype=dtype, device=device)], dim=1
        )
    one_minus = 1.0 - lam
    surv = torch.cumprod(one_minus, dim=1)
    prev_surv = torch.cat([torch.ones((B, 1), dtype=dtype, device=device), surv[:, :-1]], dim=1)
    pmf = lam * prev_surv
    expected, entropy = _pmf_stats(pmf)
    return {"pmf": pmf, "halt_probs": lam, "expected_loops": expected, "halt_entropy": entropy}


def bce_implied_pmf(hazard_logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """Implied first-halt pmf from independent per-step probabilities for diagnostics only.

    p_t = q_t prod_{s<t}(1-q_s) for t = 1..T-1; p_T = prod_{s<T}(1-q_s) (residual at T).
    The actual BCE inference rule is the first t with q_t >= threshold (fallback T);
    this pmf is used only for expected loops / entropy summaries.
    """
    if hazard_logits.ndim != 2:
        raise ValueError("hazard_logits must have shape (B, T)")
    B, T = hazard_logits.shape
    device = hazard_logits.device
    dtype = hazard_logits.dtype
    q = torch.sigmoid(hazard_logits)
    if T == 1:
        pmf = torch.ones((B, 1), dtype=dtype, device=device)
    else:
        q_prev = q[:, : T - 1]
        one_minus = 1.0 - q_prev
        surv = torch.cumprod(one_minus, dim=1)
        prev_surv = torch.cat([torch.ones((B, 1), dtype=dtype, device=device), surv[:, :-1]], dim=1)
        first = q_prev * prev_surv
        last = surv[:, -1:]
        pmf = torch.cat([first, last], dim=1)
    expected, entropy = _pmf_stats(pmf)
    return {"pmf": pmf, "halt_probs": q, "expected_loops": expected, "halt_entropy": entropy}


def halt_decisions(
    answer_logits: torch.Tensor,
    hazard_logits: torch.Tensor,
    scheme: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Apply the inference halting rule and return t*, hard predictions, mixture predictions and stats.

    answer_logits: (B, T, 6) VALUE-class logits; hazard_logits: (B, T).
    * ponder: t* = first t with cumulative sum of p_t >= threshold (fallback T);
              hard prediction = argmax z_{t*}; mixture = argmax sum_t p_t softmax(z_t).
    * bce:    t* = first t with sigmoid(a_t) >= threshold (fallback T); no mixture.
    """
    if scheme not in HALTING_SCHEMES:
        raise ValueError(f"unknown halting scheme: {scheme!r}")
    if answer_logits.ndim != 3 or answer_logits.shape[2] != len(VALUE_IDS):
        raise ValueError("answer_logits must have shape (B, T, 6)")
    B, T, _ = answer_logits.shape
    device = answer_logits.device
    rows = torch.arange(B, device=device)
    threshold = float(threshold)
    if scheme == "ponder":
        stats = ponder_pmf(hazard_logits)
        reached = torch.cumsum(stats["pmf"], dim=1) >= (threshold - 1e-12)
    else:
        stats = bce_implied_pmf(hazard_logits)
        q = torch.sigmoid(hazard_logits)
        reached = q >= threshold
    any_reached = reached.any(dim=1)
    first = reached.to(torch.long).argmax(dim=1) + 1
    t_star = torch.where(any_reached, first, torch.full_like(first, T))
    hard_pred = answer_logits[rows, t_star - 1, :].argmax(dim=-1)
    mixture_pred = None
    mixture_probs = None
    if scheme == "ponder":
        probs = torch.softmax(answer_logits, dim=-1)  # (B, T, 6)
        mixture_probs = (stats["pmf"].unsqueeze(-1) * probs).sum(dim=1)  # (B, 6)
        mixture_pred = mixture_probs.argmax(dim=-1)
    return {
        "t_star": t_star,
        "hard_pred": hard_pred,
        "mixture_pred": mixture_pred,
        "mixture_probs": mixture_probs,
        "pmf": stats["pmf"],
        "halt_probs": stats["halt_probs"],
        "expected_loops": stats["expected_loops"],
        "halt_entropy": stats["halt_entropy"],
    }


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def loop_value_targets(k_vals: list[int], traj_vals: list[list[int]], t_max: int) -> torch.Tensor:
    """Hold-target value classes x_{min(t,k)} (0..5) for loops t=1..T; works for any k >= 1."""
    T = int(t_max)
    B = len(k_vals)
    if len(traj_vals) != B:
        raise ValueError("k_vals and traj_vals must have the same length")
    value_targets = torch.zeros((B, T), dtype=torch.long)
    for i, (k, traj) in enumerate(zip(k_vals, traj_vals)):
        k = int(k)
        if k < 1 or len(traj) != k:
            raise ValueError(f"traj_vals[{i}] length {len(traj)} != k={k}")
        for step in range(T):
            t = step + 1
            value_targets[i, step] = int(traj[min(t, k) - 1])
    return value_targets


def halting_targets(k_vals: list[int], traj_vals: list[list[int]], t_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (value_targets (B,T) class 0..5, halt_targets (B,T)) for loops t=1..T.

    value_targets[b, t-1] = x_{min(t, k_b)} (class = value 0..5); halt_targets[b, t-1] = 1[t == k_b].
    k_b must be in [1, T] (training k is 1..8, T=16).
    """
    T = int(t_max)
    B = len(k_vals)
    if len(traj_vals) != B:
        raise ValueError("k_vals and traj_vals must have the same length")
    value_targets = loop_value_targets(k_vals, traj_vals, T)
    halt_targets = torch.zeros((B, T), dtype=torch.float32)
    for i, k in enumerate(k_vals):
        k = int(k)
        if k < 1 or k > T:
            raise ValueError(f"k={k} must be in [1, t_max={T}]")
        halt_targets[i, k - 1] = 1.0
    return value_targets, halt_targets


def halting_loss(
    answer_logits: torch.Tensor,
    hazard_logits: torch.Tensor,
    k_vals: list[int],
    traj_vals: list[list[int]],
    scheme: str,
    *,
    beta: float = 0.0,
    aux_lambda: float = 0.0,
    lambda_h: float = 1.0,
    final_ce_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the halting training loss and detached component scalars."""
    if scheme not in HALTING_SCHEMES:
        raise ValueError(f"unknown halting scheme: {scheme!r}")
    if answer_logits.ndim != 3 or answer_logits.shape[2] != len(VALUE_IDS):
        raise ValueError("answer_logits must have shape (B, T, 6)")
    B, T, _ = answer_logits.shape
    if hazard_logits.shape != (B, T):
        raise ValueError("hazard_logits must have shape (B, T)")
    device = answer_logits.device
    value_targets, halt_targets = halting_targets(k_vals, traj_vals, T)
    value_targets = value_targets.to(device)
    halt_targets = halt_targets.to(device)
    if scheme == "ponder":
        stats = ponder_pmf(hazard_logits)
        pmf = stats["pmf"]
        probs = torch.softmax(answer_logits, dim=-1)
        mixture = (pmf.unsqueeze(-1) * probs).sum(dim=1).clamp_min(1e-12)  # (B, 6)
        y = value_targets[:, -1]  # final value x_k
        mixture_ce = -torch.log(mixture[torch.arange(B, device=device), y]).mean()
        expected = stats["expected_loops"].mean()
        aux_ce = F.cross_entropy(answer_logits.reshape(-1, len(VALUE_IDS)), value_targets.reshape(-1))
        total = mixture_ce + float(beta) * expected + float(aux_lambda) * aux_ce
        comps = {
            "mixture_ce": float(mixture_ce.detach().item()),
            "loop_ce": float(aux_ce.detach().item()),
            "expected_loops": float(expected.detach().item()),
            "halt_bce": None,
            "final_ce": None,
        }
        return total, comps
    # Halt-BCE scheme
    loop_ce = F.cross_entropy(answer_logits.reshape(-1, len(VALUE_IDS)), value_targets.reshape(-1))
    halt_bce = F.binary_cross_entropy_with_logits(hazard_logits, halt_targets)
    final_ce = F.cross_entropy(answer_logits[:, -1, :], value_targets[:, -1])
    total = loop_ce + float(lambda_h) * halt_bce + float(final_ce_weight) * final_ce
    implied = bce_implied_pmf(hazard_logits)
    comps = {
        "loop_ce": float(loop_ce.detach().item()),
        "final_ce": float(final_ce.detach().item()),
        "halt_bce": float(halt_bce.detach().item()),
        "expected_loops": float(implied["expected_loops"].mean().detach().item()),
        "mixture_ce": None,
    }
    return total, comps


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_halting_model(
    model: HaltingLoopedModel,
    samples: list[tuple[list[int], list[int]]],
    sample_k: list[int],
    sample_traj: list[list[int]],
    *,
    scheme: str,
    beta: float = 0.0,
    aux_lambda: float = 0.0,
    lambda_h: float = 1.0,
    final_ce_weight: float = 0.0,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.05,
    grad_clip: float = 1.0,
    device: torch.device | str = "cpu",
    seed: int = 0,
    label: str = "",
    log_fn: Callable[[str], None] | None = print,
    log_every: int = 1,
    callback: Callable[[int, Any], None] | None = None,
) -> dict[str, Any]:
    device = torch.device(device)
    model = model.to(device)
    if not samples:
        raise ValueError("No training samples")
    if scheme not in HALTING_SCHEMES:
        raise ValueError(f"unknown halting scheme: {scheme!r}")
    if len(sample_k) != len(samples) or len(sample_traj) != len(samples):
        raise ValueError("sample_k and sample_traj must align with samples")
    B = int(batch_size)
    epochs = int(epochs)
    steps_per_epoch = int(math.ceil(len(samples) / B))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(round(float(warmup_frac) * total_steps))
    lr = float(lr)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda(total_steps, warmup_steps, float(min_lr_frac))
    )
    model.train()
    history: list[dict[str, Any]] = []
    start_all = time.perf_counter()
    comp_keys = ["mixture_ce", "loop_ce", "final_ce", "halt_bce", "expected_loops"]
    for epoch in range(epochs):
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(int(seed) + 1009 * (epoch + 1))
        perm = torch.randperm(len(samples), generator=perm_gen).tolist()
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0
        comp_sums = {k: 0.0 for k in comp_keys}
        comp_counts = {k: 0 for k in comp_keys}
        last_lr = float(optimizer.param_groups[0]["lr"])
        for i in range(0, len(perm), B):
            idxs = perm[i : i + B]
            batch_samples = [samples[j] for j in idxs]
            k_vals = [int(sample_k[j]) for j in idxs]
            traj_vals = [sample_traj[j] for j in idxs]
            input_ids, labels, attention_mask = collate_samples(batch_samples)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model.forward_loops(input_ids, attention_mask=attention_mask)
            loss, comps = halting_loss(
                out["answer_logits"],
                out["hazard_logits"],
                k_vals,
                traj_vals,
                scheme,
                beta=float(beta),
                aux_lambda=float(aux_lambda),
                lambda_h=float(lambda_h),
                final_ce_weight=float(final_ce_weight),
            )
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach().item())
            n_batches += 1
            for ck in comp_keys:
                val = comps.get(ck)
                if val is not None:
                    comp_sums[ck] += float(val)
                    comp_counts[ck] += 1
            last_lr = float(optimizer.param_groups[0]["lr"])
        mean_loss = loss_sum / max(1, n_batches)
        elapsed = time.perf_counter() - epoch_start
        rec: dict[str, Any] = {
            "epoch": epoch + 1,
            "mean_loss": mean_loss,
            "lr": last_lr,
            "epoch_seconds": elapsed,
        }
        for ck in comp_keys:
            if comp_counts[ck] > 0:
                rec[f"mean_{ck}"] = comp_sums[ck] / comp_counts[ck]
        history.append(rec)
        if log_fn is not None and (epoch == 0 or epoch == epochs - 1 or (log_every > 0 and (epoch + 1) % log_every == 0)):
            extra = ""
            if "mean_mixture_ce" in rec:
                extra += f" mix_ce={rec['mean_mixture_ce']:.4f}"
            if "mean_loop_ce" in rec:
                extra += f" loop_ce={rec['mean_loop_ce']:.4f}"
            if "mean_halt_bce" in rec:
                extra += f" halt_bce={rec['mean_halt_bce']:.4f}"
            if "mean_expected_loops" in rec:
                extra += f" E[t]={rec['mean_expected_loops']:.2f}"
            log_fn(
                f"[train] {label} epoch {epoch + 1}/{epochs} loss={mean_loss:.4f} lr={last_lr:.2e}{extra} "
                f"{fmt_seconds(elapsed)}"
            )
        if callback is not None:
            callback(epoch + 1, model)
    elapsed_all = time.perf_counter() - start_all
    return {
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
        "scheme": scheme,
        "beta": float(beta),
        "aux_lambda": float(aux_lambda),
        "lambda_h": float(lambda_h),
        "final_ce_weight": float(final_ce_weight),
        "train_seconds": float(elapsed_all),
        "final_loss": float(history[-1]["mean_loss"]) if history else None,
        "loss_history": history,
    }


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_halting_checkpoint(path: str | Path, model: HaltingLoopedModel, condition_id: str, extra: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    payload = {
        "condition_id": condition_id,
        "model_kind": "halting",
        "model_spec": model.spec.to_dict(),
        "halt_hidden": int(model.halt_hidden),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_halting_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[HaltingLoopedModel, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("model_kind") != "halting":
        raise ValueError("not a halting checkpoint")
    spec = spec_from_dict(payload["model_spec"])
    model = HaltingLoopedModel(spec, halt_hidden=int(payload["halt_hidden"]))
    model.load_state_dict(payload["state_dict"])
    model = model.to(torch.device(device))
    model.eval()
    return model, payload


# ---------------------------------------------------------------------------
# Evaluation / generation
# ---------------------------------------------------------------------------
def _pad_prompts(prompts: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = [len(p) for p in prompts]
    maxlen = max(lengths)
    ids = torch.full((len(prompts), maxlen), PAD_ID, dtype=torch.long, device=device)
    attn = torch.zeros((len(prompts), maxlen), dtype=torch.long, device=device)
    for i, row in enumerate(prompts):
        ids[i, : len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        attn[i, : len(row)] = 1
    return ids, attn


@torch.no_grad()
def generate_halting(
    model: HaltingLoopedModel,
    examples: list[dict[str, Any]],
    scheme: str,
    *,
    threshold: float = 0.5,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run all T_max loops, apply the learned halting rule, and compute per-example costs/stats."""
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    if scheme not in HALTING_SCHEMES:
        raise ValueError(f"unknown halting scheme: {scheme!r}")
    N = len(examples)
    T = int(model.t_max)
    spec = model.spec
    halt_hidden = int(model.halt_hidden)
    k_arr = np.asarray([int(ex["k"]) for ex in examples], dtype=np.int64)
    ans_arr = np.asarray([int(ex["answer_value"]) for ex in examples], dtype=np.int64)
    t_star = np.zeros(N, dtype=np.int64)
    hard_pred = np.zeros(N, dtype=np.int64)
    mixture_pred = np.full(N, -1, dtype=np.int64)
    pmf_all = np.zeros((N, T), dtype=np.float32)
    halt_probs_all = np.zeros((N, T), dtype=np.float32)
    expected_loops = np.zeros(N, dtype=np.float32)
    halt_entropy = np.zeros(N, dtype=np.float32)
    loop_correct = np.zeros((N, T), dtype=bool)
    oracle_horizon_correct = np.zeros(N, dtype=bool)
    final_t16_correct = np.zeros(N, dtype=bool)
    no_cache = np.zeros(N, dtype=np.float64)
    kv_cache = np.zeros(N, dtype=np.float64)

    for start in range(0, N, batch_size):
        batch = examples[start : start + batch_size]
        B = len(batch)
        prompts = [list(ex["prompt"]) for ex in batch]
        ids, attn = _pad_prompts(prompts, device)
        out = model.forward_loops(ids, attention_mask=attn)
        z = out["answer_logits"]  # (B, T, 6)
        a = out["hazard_logits"]  # (B, T)
        dec = halt_decisions(z, a, scheme, threshold=threshold)
        sl = slice(start, start + B)
        t_star[sl] = dec["t_star"].detach().cpu().numpy().astype(np.int64)
        hard_pred[sl] = dec["hard_pred"].detach().cpu().numpy().astype(np.int64)
        if dec["mixture_pred"] is not None:
            mixture_pred[sl] = dec["mixture_pred"].detach().cpu().numpy().astype(np.int64)
        pmf_all[sl] = dec["pmf"].detach().cpu().numpy().astype(np.float32)
        halt_probs_all[sl] = dec["halt_probs"].detach().cpu().numpy().astype(np.float32)
        expected_loops[sl] = dec["expected_loops"].detach().cpu().numpy().astype(np.float32)
        halt_entropy[sl] = dec["halt_entropy"].detach().cpu().numpy().astype(np.float32)
        # loop-wise accuracy against hold target x_{min(t,k)} and final target x_k at t=T
        preds_all = z.argmax(dim=-1).detach().cpu().numpy().astype(np.int64)  # (B, T)
        b_vt = loop_value_targets([int(ex["k"]) for ex in batch], [ex["trajectory"] for ex in batch], T)
        b_vt_np = b_vt.numpy()
        loop_correct[sl] = preds_all == b_vt_np
        rows_np = np.arange(B)
        bk = np.asarray([int(ex["k"]) for ex in batch], dtype=np.int64)
        in_range = bk <= T
        if in_range.any():
            oracle_horizon_correct[sl] = False
            cur = np.zeros(B, dtype=bool)
            cur[in_range] = preds_all[rows_np[in_range], bk[in_range] - 1] == ans_arr[sl][in_range]
            oracle_horizon_correct[sl] = cur
        final_t16_correct[sl] = preds_all[:, -1] == ans_arr[sl]
        for j, ex in enumerate(batch):
            c = halting_inference_costs(len(ex["prompt"]), int(t_star[start + j]), spec, halt_hidden)
            no_cache[start + j] = c["no_cache_flops"]
            kv_cache[start + j] = c["kv_cache_flops"]

    under = t_star < k_arr
    noncoincident = np.ones(N, dtype=bool)
    for i, ex in enumerate(examples):
        if under[i]:
            traj = ex["trajectory"]
            ts = int(t_star[i])
            # f^{t*}(s) = traj[t*-1]; f^k(s) = traj[-1]
            noncoincident[i] = int(traj[ts - 1]) != int(traj[-1])
    return {
        "scheme": scheme,
        "threshold": float(threshold),
        "t_max": T,
        "t_star": t_star,
        "hard_pred": hard_pred,
        "hard_correct": hard_pred == ans_arr,
        "mixture_pred": mixture_pred,
        "mixture_correct": (mixture_pred == ans_arr) if scheme == "ponder" else None,
        "pmf": pmf_all,
        "halt_probs": halt_probs_all,
        "expected_loops": expected_loops,
        "halt_entropy": halt_entropy,
        "loop_correct": loop_correct,
        "oracle_horizon_correct": oracle_horizon_correct,
        "final_t16_correct": final_t16_correct,
        "noncoincident": noncoincident,
        "no_cache_flops": no_cache,
        "kv_cache_flops": kv_cache,
        "halt_head_flops_per_loop": halt_head_flops_per_loop(spec.d_model, halt_hidden),
    }


def evaluate_halting_outputs(examples: list[dict[str, Any]], out: dict[str, Any]) -> dict[str, Any]:
    """Aggregate hard-halt metrics overall and by k, plus per-example arrays for NPZ."""
    N = len(examples)
    k_arr = np.asarray([int(ex["k"]) for ex in examples], dtype=np.int64)
    t_star = np.asarray(out["t_star"], dtype=np.int64)
    correct = np.asarray(out["hard_correct"], dtype=bool)
    noncoincident = np.asarray(out["noncoincident"], dtype=bool)
    mix_correct = None if out.get("mixture_correct") is None else np.asarray(out["mixture_correct"], dtype=bool)
    under = t_star < k_arr
    exact = t_star == k_arr
    over = t_star > k_arr
    T = int(out["t_max"])

    def _metrics(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        nm = mask & noncoincident
        n_nm = int(nm.sum())
        oracle_ok = mask & (k_arr <= T)
        return {
            "n": n,
            "accuracy": float(correct[mask].mean()),
            "n_correct": int(correct[mask].sum()),
            "noncoincident_accuracy": float(correct[nm].mean()) if n_nm else None,
            "n_noncoincident": n_nm,
            "coincidence_rate_overall": float((~noncoincident[mask]).mean()),
            "mixture_accuracy": float(mix_correct[mask].mean()) if mix_correct is not None else None,
            "mean_t_star": float(t_star[mask].mean()),
            "mean_k": float(k_arr[mask].mean()),
            "mean_abs_t_star_minus_k": float(np.abs(t_star[mask] - k_arr[mask]).mean()),
            "under_halt_rate": float(under[mask].mean()),
            "exact_halt_rate": float(exact[mask].mean()),
            "over_halt_rate": float(over[mask].mean()),
            "expected_loops": float(out["expected_loops"][mask].mean()),
            "halt_entropy_nats": float(out["halt_entropy"][mask].mean()),
            "loops_saved_vs_tmax": float(1.0 - t_star[mask].mean() / float(T)),
            "oracle_horizon_accuracy_tk": float(np.asarray(out["oracle_horizon_correct"])[oracle_ok].mean()) if oracle_ok.any() else None,
            "final_answer_accuracy_t16": float(np.asarray(out["final_t16_correct"])[mask].mean()),
        }

    overall = _metrics(np.ones(N, dtype=bool))
    cost = cost_row_fields(out["no_cache_flops"], out["kv_cache_flops"])
    overall["mean_no_cache_flops"] = cost["mean_no_cache_flops"]
    overall["mean_kv_cache_flops"] = cost["mean_kv_cache_flops"]
    overall["total_no_cache_flops"] = cost["total_no_cache_flops"]
    overall["total_kv_cache_flops"] = cost["total_kv_cache_flops"]
    by_k: dict[str, Any] = {}
    for k in sorted(set(k_arr.tolist())):
        km = k_arr == k
        kmet = _metrics(km)
        kmet["mean_no_cache_flops"] = float(np.asarray(out["no_cache_flops"])[km].mean())
        kmet["mean_kv_cache_flops"] = float(np.asarray(out["kv_cache_flops"])[km].mean())
        by_k[str(int(k))] = kmet
    loop_acc = {str(t): float(np.asarray(out["loop_correct"])[:, t - 1].mean()) for t in range(1, T + 1)}
    row = {
        "scheme": out["scheme"],
        "threshold": float(out["threshold"]),
        "t_max": T,
        "n": N,
        "overall": overall,
        "by_k": by_k,
        "loop_target_accuracy_by_t": loop_acc,
        "final_answer_accuracy_t16": float(np.asarray(out["final_t16_correct"]).mean()),
        "oracle_horizon_accuracy_tk": (
            float(np.asarray(out["oracle_horizon_correct"])[k_arr <= T].mean()) if (k_arr <= T).any() else None
        ),
        "cost": cost,
        "cost_conventions": HALTING_COST_CONVENTIONS,
    }
    per_example = {
        "pred": np.asarray(out["hard_pred"], dtype=np.int8),
        "correct": correct.astype(bool),
        "t_star": t_star.astype(np.int16),
        "k": k_arr.astype(np.int16),
        "pmf": np.asarray(out["pmf"], dtype=np.float32),
        "halt_probs": np.asarray(out["halt_probs"], dtype=np.float32),
        "expected_loops": np.asarray(out["expected_loops"], dtype=np.float32),
        "halt_entropy": np.asarray(out["halt_entropy"], dtype=np.float32),
        "mixture_pred": np.asarray(out["mixture_pred"], dtype=np.int8),
        "noncoincident": noncoincident.astype(bool),
        "loop_correct": np.asarray(out["loop_correct"], dtype=bool),
        "oracle_horizon_correct": np.asarray(out["oracle_horizon_correct"], dtype=bool),
        "final_t16_correct": np.asarray(out["final_t16_correct"], dtype=bool),
        "no_cache_flops": np.asarray(out["no_cache_flops"], dtype=np.float64),
        "kv_cache_flops": np.asarray(out["kv_cache_flops"], dtype=np.float64),
    }
    return {"row": row, "per_example": per_example}
