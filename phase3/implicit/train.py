"""Training, halting losses, inference metrics and checkpointing for Phase 3 implicit-depth task."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from .models import ModelSpec, build_model, spec_from_dict
from .tasks import PROMPT_LEN, MAX_COUNT, N_COUNTS

IGNORE_INDEX = -100
PRIMARY_HALT_THRESHOLD = 0.5
HALT_THRESHOLD_SENSITIVITY = (0.3, 0.5, 0.7)


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        try:
            torch.cuda.manual_seed_all(seed)
        except Exception:
            pass


def encode_examples(examples: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prompts = [list(e["prompt"]) for e in examples]
    if any(len(p) != PROMPT_LEN for p in prompts):
        raise ValueError(f"all prompts must have fixed length {PROMPT_LEN}")
    input_ids = torch.as_tensor(prompts, dtype=torch.long)
    targets = torch.as_tensor([int(e["count_idx"]) for e in examples], dtype=torch.long)
    k_vals = torch.as_tensor([int(e["k"]) for e in examples], dtype=torch.long)
    return input_ids, targets, k_vals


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


# ---------------------------------------------------------------------------
# Halting distributions and losses
# ---------------------------------------------------------------------------
def halting_log_pmf(halt_logits: torch.Tensor) -> torch.Tensor:
    """Log halt pmf from hazard logits (B, T); lambda_T is forced to 1 (index T-1).

    p_t = lambda_t * prod_{s<t} (1 - lambda_s), t = 1..T.
    """
    if halt_logits.ndim != 2:
        raise ValueError("halt_logits must have shape (B, T)")
    B, T = halt_logits.shape
    if T < 1:
        raise ValueError("T must be >= 1")
    if T == 1:
        log_p = torch.zeros((B, 1), dtype=halt_logits.dtype, device=halt_logits.device)
    else:
        lam_logits = halt_logits[:, : T - 1]
        log_lam = -F.softplus(-lam_logits)
        log_1m = -F.softplus(lam_logits)
        zeros = torch.zeros((B, 1), dtype=halt_logits.dtype, device=halt_logits.device)
        log_surv = torch.cat([zeros, torch.cumsum(log_1m, dim=1)], dim=1)  # (B, T)
        log_p = torch.cat([log_surv[:, : T - 1] + log_lam, log_surv[:, T - 1 :]], dim=1)
    log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
    return log_p


def halting_pmf(halt_logits: torch.Tensor) -> torch.Tensor:
    return halting_log_pmf(halt_logits).exp()


def halting_expected_steps(p: torch.Tensor) -> torch.Tensor:
    T = p.shape[-1]
    t = torch.arange(1, T + 1, dtype=p.dtype, device=p.device)
    return (p * t).sum(dim=-1)


def halting_entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * torch.log(p.clamp(min=1e-12))).sum(dim=-1)


def ponder_loss(
    ans_logits: torch.Tensor,
    halt_logits: torch.Tensor,
    targets: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Simplified PonderNet-style loss: CE(mixture answer, COUNT_K) + beta * E[t] (t = 1..T).

    Not canonical PonderNet: lambda_T=1, zero-bias hazard head, no per-loop
    reconstruction loss, KL prior, or explicit exploration term.
    """
    if ans_logits.ndim != 3 or halt_logits.ndim != 2:
        raise ValueError("expected ans_logits (B,T,C) and halt_logits (B,T)")
    B, T, C = ans_logits.shape
    if halt_logits.shape != (B, T):
        raise ValueError("halt_logits shape mismatch")
    log_p = halting_log_pmf(halt_logits)
    p = log_p.exp()
    log_ans = F.log_softmax(ans_logits, dim=-1)
    log_mix = torch.logsumexp(log_p.unsqueeze(-1) + log_ans, dim=1)  # (B, C)
    ce = F.nll_loss(log_mix, targets.long())
    exp_t = halting_expected_steps(p).mean()
    ponder_cost = float(beta) * exp_t
    loss = ce + ponder_cost
    return loss, {
        "ce_mixture": float(ce.detach().item()),
        "expected_t": float(exp_t.detach().item()),
        "ponder_cost": float(ponder_cost.detach().item()),
    }


def halt_bce_loss(
    ans_logits: torch.Tensor,
    halt_logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Supervised halting: hazard BCE (1 at t=K, 0 elsewhere) + answer CE at loop K.

    ``targets`` are 0-based count indices (K-1).  Same loop alignment as the
    implicit task: after loop t the model has chased t arrows, so the target is
    first reached at loop K and halt hazard should fire at t=K.
    """
    if ans_logits.ndim != 3 or halt_logits.ndim != 2:
        raise ValueError("expected ans_logits (B,T,C) and halt_logits (B,T)")
    B, T, C = ans_logits.shape
    if halt_logits.shape != (B, T):
        raise ValueError("halt_logits shape mismatch")
    k = targets.long()
    if int(k.min().item()) < 0 or int(k.max().item()) >= T:
        raise ValueError("halt_bce_loss requires 1 <= K <= T")
    hazard_target = torch.zeros((B, T), dtype=halt_logits.dtype, device=halt_logits.device)
    hazard_target[torch.arange(B, device=halt_logits.device), k] = 1.0
    bce = F.binary_cross_entropy_with_logits(halt_logits, hazard_target, reduction="mean")
    rows = torch.arange(B, device=ans_logits.device)
    ans_ref = ans_logits[rows, k, :]
    ce = F.cross_entropy(ans_ref, k)
    loss = bce + ce
    return loss, {
        "bce_hazard": float(bce.detach().item()),
        "ce_answer_at_K": float(ce.detach().item()),
    }


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def first_crossing_loop(p: torch.Tensor, threshold: float = PRIMARY_HALT_THRESHOLD) -> tuple[torch.Tensor, torch.Tensor]:
    """First 1-based loop t where cumulative halt mass >= threshold; fallback T."""
    if p.ndim != 2:
        raise ValueError("p must be (B, T)")
    B, T = p.shape
    cum = torch.cumsum(p, dim=-1)
    crossed = cum >= float(threshold)
    any_cross = crossed.any(dim=-1)
    first_idx = crossed.to(torch.int64).argmax(dim=-1)  # 0 if none
    first_idx = torch.where(any_cross, first_idx, torch.full_like(first_idx, T - 1))
    fell_back = ~any_cross
    return first_idx + 1, fell_back


def bce_halt_loop(hazard_probs: torch.Tensor, threshold: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """First 1-based loop where marginal hazard >= threshold; fallback T."""
    B, T = hazard_probs.shape
    fired = hazard_probs >= float(threshold)
    any_fire = fired.any(dim=-1)
    first_idx = fired.to(torch.int64).argmax(dim=-1)
    first_idx = torch.where(any_fire, first_idx, torch.full_like(first_idx, T - 1))
    return first_idx + 1, ~any_fire


def _block_forward_flops(seq_len: int, d_model: int, d_ff: int) -> int:
    s = int(seq_len)
    d = int(d_model)
    ff = int(d_ff)
    return int(8 * s * d * d + 4 * s * s * d + 4 * s * d * ff)


def _accuracy_block(k_true: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    k_true = np.asarray(k_true, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    correct = pred == k_true
    out: dict[str, Any] = {
        "n": int(k_true.size),
        "accuracy": float(correct.mean()) if k_true.size else None,
        "n_correct": int(correct.sum()) if k_true.size else 0,
        "by_k": {},
    }
    for k in sorted(set(k_true.tolist())):
        m = k_true == k
        vals = correct[m]
        out["by_k"][str(k)] = {
            "n": int(m.sum()),
            "accuracy": float(vals.mean()) if vals.size else None,
            "mean_pred_count": float(pred[m].mean()) if m.any() else None,
        }
    return out


def _halt_timing_block(k_true: np.ndarray, halt_loop: np.ndarray) -> dict[str, Any]:
    k_true = np.asarray(k_true, dtype=np.int64)
    halt_loop = np.asarray(halt_loop, dtype=np.int64)
    diff = halt_loop - k_true
    exact = diff == 0
    early = diff < 0
    late = diff > 0
    out: dict[str, Any] = {
        "n": int(k_true.size),
        "halt_exact_rate": float(exact.mean()) if k_true.size else None,
        "halt_early_rate": float(early.mean()) if k_true.size else None,
        "halt_late_rate": float(late.mean()) if k_true.size else None,
        "halt_mean_abs_error": float(np.abs(diff).mean()) if k_true.size else None,
        "halt_mean_signed_error": float(diff.mean()) if k_true.size else None,
        "halt_mean_loop": float(halt_loop.mean()) if k_true.size else None,
        "by_k": {},
    }
    for k in sorted(set(k_true.tolist())):
        m = k_true == k
        d = diff[m]
        out["by_k"][str(k)] = {
            "n": int(m.sum()),
            "halt_exact_rate": float((d == 0).mean()) if d.size else None,
            "halt_early_rate": float((d < 0).mean()) if d.size else None,
            "halt_late_rate": float((d > 0).mean()) if d.size else None,
            "halt_mean_loop": float(halt_loop[m].mean()) if d.size else None,
            "halt_mean_abs_error": float(np.abs(d).mean()) if d.size else None,
        }
    return out


@torch.no_grad()
def evaluate_condition(
    model,
    examples: list[dict[str, Any]],
    condition: dict[str, Any],
    device: torch.device | str = "cpu",
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate a condition and return metrics + per-example arrays."""
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    kind = str(condition["kind"])
    spec: ModelSpec = model.spec
    T = int(spec.t_max)
    N = len(examples)
    if N == 0:
        raise ValueError("no examples")
    input_ids_all, targets_all, k_all = encode_examples(examples)
    k_np = k_all.numpy().astype(np.int64)
    per: dict[str, np.ndarray] = {}

    if kind == "looped_halt":
        pred_hard = np.zeros(N, dtype=np.int64)
        pred_mix = np.zeros(N, dtype=np.int64)
        halt_loop = np.zeros(N, dtype=np.int64)
        fell_back = np.zeros(N, dtype=bool)
        exp_t = np.zeros(N, dtype=np.float64)
        entropy = np.zeros(N, dtype=np.float64)
        pmf_all = np.zeros((N, T), dtype=np.float64)
        hazard_all = np.zeros((N, T), dtype=np.float64)
        threshold_preds: dict[float, np.ndarray] = {th: np.zeros(N, dtype=np.int64) for th in HALT_THRESHOLD_SENSITIVITY}
        threshold_halt: dict[float, np.ndarray] = {th: np.zeros(N, dtype=np.int64) for th in HALT_THRESHOLD_SENSITIVITY}
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            ids = input_ids_all[s:e].to(device)
            attn = torch.ones_like(ids)
            ans, halt = model.forward_all(ids, attn, n_loops=T, return_all=True, return_halt=True)
            log_p = halting_log_pmf(halt)
            p = log_p.exp()
            ans_probs = F.softmax(ans, dim=-1)
            mix = (p.unsqueeze(-1) * ans_probs).sum(dim=1)
            for th in HALT_THRESHOLD_SENSITIVITY:
                t_star, fb = first_crossing_loop(p, th)
                rows = torch.arange(ids.shape[0], device=device)
                preds = ans[rows, t_star - 1, :].argmax(dim=-1) + 1  # 1-based COUNT_k
                threshold_halt[th][s:e] = t_star.detach().cpu().numpy()
                threshold_preds[th][s:e] = preds.detach().cpu().numpy()
            # primary threshold
            t_star, fb = first_crossing_loop(p, PRIMARY_HALT_THRESHOLD)
            rows = torch.arange(ids.shape[0], device=device)
            pred_h = ans[rows, t_star - 1, :].argmax(dim=-1) + 1  # 1-based COUNT_k
            pred_m = mix.argmax(dim=-1) + 1  # 1-based COUNT_k
            lam = torch.sigmoid(halt[:, : T - 1])
            lam_full = torch.cat([lam, torch.ones((ids.shape[0], 1), device=device)], dim=1)
            pred_hard[s:e] = pred_h.detach().cpu().numpy()
            pred_mix[s:e] = pred_m.detach().cpu().numpy()
            halt_loop[s:e] = t_star.detach().cpu().numpy()
            fell_back[s:e] = fb.detach().cpu().numpy()
            exp_t[s:e] = halting_expected_steps(p).detach().cpu().numpy()
            entropy[s:e] = halting_entropy(p).detach().cpu().numpy()
            pmf_all[s:e] = p.detach().cpu().numpy()
            hazard_all[s:e] = lam_full.detach().cpu().numpy()

        hard_acc = float((pred_hard == k_np).mean())
        mix_acc = float((pred_mix == k_np).mean())
        hard_block = _accuracy_block(k_np, pred_hard)
        mix_block = _accuracy_block(k_np, pred_mix)
        timing = _halt_timing_block(k_np, halt_loop)
        # by_k enriched
        by_k: dict[str, Any] = {}
        for k in sorted(set(k_np.tolist())):
            m = k_np == k
            by_k[str(k)] = {
                "n": int(m.sum()),
                "accuracy": hard_block["by_k"][str(k)]["accuracy"],
                "mixture_accuracy": mix_block["by_k"][str(k)]["accuracy"],
                **timing["by_k"][str(k)],
                "mean_expected_t": float(exp_t[m].mean()),
                "mean_halt_entropy": float(entropy[m].mean()),
            }
        sens = {}
        for th in HALT_THRESHOLD_SENSITIVITY:
            ht = threshold_halt[th]
            pr = threshold_preds[th]
            d = ht - k_np
            sens[str(th)] = {
                "accuracy": float((pr == k_np).mean()),
                "halt_exact_rate": float((d == 0).mean()),
                "halt_early_rate": float((d < 0).mean()),
                "halt_late_rate": float((d > 0).mean()),
                "halt_mean_abs_error": float(np.abs(d).mean()),
                "halt_mean_loop": float(ht.mean()),
            }
        loops_hard = halt_loop.astype(np.float64)
        mean_loops_hard = float(loops_hard.mean())
        per = {
            "k": k_np,
            "pred_hard": pred_hard,
            "pred_mixture": pred_mix,
            "halt_loop": halt_loop,
            "halt_fell_back": fell_back.astype(np.int64),
            "expected_t": exp_t,
            "halt_entropy": entropy,
            "halt_pmf": pmf_all,
            "hazard_probs": hazard_all,
            "correct_hard": (pred_hard == k_np).astype(np.int64),
            "correct_mixture": (pred_mix == k_np).astype(np.int64),
        }
        metrics: dict[str, Any] = {
            "kind": kind,
            "n": N,
            "accuracy": hard_acc,
            "hard_halt_accuracy": hard_acc,
            "mixture_accuracy": mix_acc,
            "hard_minus_mixture_accuracy": hard_acc - mix_acc,
            "halt_exact_rate": timing["halt_exact_rate"],
            "halt_early_rate": timing["halt_early_rate"],
            "halt_late_rate": timing["halt_late_rate"],
            "halt_mean_abs_error": timing["halt_mean_abs_error"],
            "halt_mean_signed_error": timing["halt_mean_signed_error"],
            "halt_mean_loop": timing["halt_mean_loop"],
            "halt_fallback_rate": float(fell_back.mean()),
            "halt_pmf_entropy_mean": float(entropy.mean()),
            "halt_pmf_entropy_normalized": float(entropy.mean() / math.log(T)) if T > 1 else 0.0,
            "expected_halt_loop_mean": float(exp_t.mean()),
            "expected_halt_mae_to_k": float(np.abs(exp_t - k_np).mean()),
            "halt_threshold": PRIMARY_HALT_THRESHOLD,
            "halt_threshold_sensitivity": sens,
            "by_k": by_k,
            "pred_histogram": {str(c): int((pred_hard == c).sum()) for c in range(1, N_COUNTS + 1)},
            "cost": {
                "mean_hard_loop_passes": mean_loops_hard,
                "inference_loop_passes_for_mixture": T,
                "block_flops_per_loop": _block_forward_flops(PROMPT_LEN, spec.d_model, spec.d_ff),
                "mean_hard_block_flops": mean_loops_hard * _block_forward_flops(PROMPT_LEN, spec.d_model, spec.d_ff),
                "mean_mixture_block_flops": float(T) * _block_forward_flops(PROMPT_LEN, spec.d_model, spec.d_ff),
                "cost_note": "matmul FLOPs of shared blocks only (readout head/attention softmax excluded); t* is 1-based loop count",
            },
        }
    elif kind == "looped_halt_bce":
        pred_hard = np.zeros(N, dtype=np.int64)
        halt_loop = np.zeros(N, dtype=np.int64)
        fell_back = np.zeros(N, dtype=bool)
        hazard_all = np.zeros((N, T), dtype=np.float64)
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            ids = input_ids_all[s:e].to(device)
            attn = torch.ones_like(ids)
            ans, halt = model.forward_all(ids, attn, n_loops=T, return_all=True, return_halt=True)
            hazard = torch.sigmoid(halt)
            t_star, fb = bce_halt_loop(hazard, 0.5)
            rows = torch.arange(ids.shape[0], device=device)
            preds = ans[rows, t_star - 1, :].argmax(dim=-1) + 1  # 1-based COUNT_k
            pred_hard[s:e] = preds.detach().cpu().numpy()
            halt_loop[s:e] = t_star.detach().cpu().numpy()
            fell_back[s:e] = fb.detach().cpu().numpy()
            hazard_all[s:e] = hazard.detach().cpu().numpy()
        acc_block = _accuracy_block(k_np, pred_hard)
        timing = _halt_timing_block(k_np, halt_loop)
        by_k: dict[str, Any] = {}
        for k in sorted(set(k_np.tolist())):
            m = k_np == k
            hit = hazard_all[m, k - 1]
            other_mask = np.ones(T, dtype=bool)
            other_mask[k - 1] = False
            other = hazard_all[m][:, other_mask]
            by_k[str(k)] = {
                "n": int(m.sum()),
                "accuracy": acc_block["by_k"][str(k)]["accuracy"],
                **timing["by_k"][str(k)],
                "mean_hazard_at_K": float(hit.mean()),
                "mean_hazard_other": float(other.mean()),
            }
        hit_h = hazard_all[np.arange(N), k_np - 1]
        other_mask_all = np.ones((N, T), dtype=bool)
        other_mask_all[np.arange(N), k_np - 1] = False
        other_h = hazard_all[other_mask_all]
        eps = 1e-12
        h_ent = -(hazard_all * np.log(np.clip(hazard_all, eps, 1)) + (1 - hazard_all) * np.log(np.clip(1 - hazard_all, eps, 1)))
        loops_mean = float(halt_loop.mean())
        per = {
            "k": k_np,
            "pred_hard": pred_hard,
            "halt_loop": halt_loop,
            "halt_fell_back": fell_back.astype(np.int64),
            "hazard_probs": hazard_all,
            "correct_hard": (pred_hard == k_np).astype(np.int64),
        }
        metrics = {
            "kind": kind,
            "n": N,
            "accuracy": float((pred_hard == k_np).mean()),
            "hard_halt_accuracy": float((pred_hard == k_np).mean()),
            "halt_exact_rate": timing["halt_exact_rate"],
            "halt_early_rate": timing["halt_early_rate"],
            "halt_late_rate": timing["halt_late_rate"],
            "halt_mean_abs_error": timing["halt_mean_abs_error"],
            "halt_mean_signed_error": timing["halt_mean_signed_error"],
            "halt_mean_loop": timing["halt_mean_loop"],
            "halt_fallback_rate": float(fell_back.mean()),
            "hazard_threshold": 0.5,
            "mean_hazard_at_K": float(hit_h.mean()),
            "mean_hazard_nonK": float(other_h.mean()),
            "hazard_binary_entropy_mean": float(h_ent.mean()),
            "by_k": by_k,
            "pred_histogram": {str(c): int((pred_hard == c).sum()) for c in range(1, N_COUNTS + 1)},
            "cost": {
                "training_loop_passes": T,
                "mean_hard_loop_passes": loops_mean,
                "block_flops_per_loop": _block_forward_flops(PROMPT_LEN, spec.d_model, spec.d_ff),
                "mean_hard_block_flops": loops_mean * _block_forward_flops(PROMPT_LEN, spec.d_model, spec.d_ff),
            },
        }
    else:
        pred = np.zeros(N, dtype=np.int64)
        loops = np.zeros(N, dtype=np.float64)
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            ids = input_ids_all[s:e].to(device)
            attn = torch.ones_like(ids)
            if kind == "oracleK":
                kk = k_all[s:e].to(device)
                logits = model.forward_per_row(ids, attn, kk)
                loops[s:e] = kk.detach().cpu().numpy()
            elif kind == "fixed12":
                logits = model.forward_all(ids, attn, n_loops=T, return_all=False)
                loops[s:e] = T
            elif kind == "std_c_r12":
                logits = model(ids, attn)
                loops[s:e] = spec.n_layers
            else:
                raise ValueError(f"unknown condition kind: {kind!r}")
            pred[s:e] = logits.argmax(dim=-1).detach().cpu().numpy() + 1  # 1-based COUNT_k
        acc_block = _accuracy_block(k_np, pred)
        mean_loops = float(loops.mean())
        per = {
            "k": k_np,
            "pred_count": pred,
            "loops": loops,
            "correct": (pred == k_np).astype(np.int64),
        }
        metrics = {
            "kind": kind,
            "n": N,
            "accuracy": acc_block["accuracy"],
            "n_correct": acc_block["n_correct"],
            "by_k": acc_block["by_k"],
            "pred_histogram": {str(c): int((pred == c).sum()) for c in range(1, N_COUNTS + 1)},
            "cost": {
                "mean_loop_passes": mean_loops,
                "block_flops_per_loop": _block_forward_flops(PROMPT_LEN, spec.d_model, spec.d_ff),
                "mean_block_flops": mean_loops * _block_forward_flops(PROMPT_LEN, spec.d_model, spec.d_ff),
                "cost_note": "matmul FLOPs of blocks only (readout head/attention softmax excluded)",
            },
        }

    return {"metrics": metrics, "per_example": per}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_condition(
    model,
    examples: list[dict[str, Any]],
    condition: dict[str, Any],
    train_cfg: dict[str, Any],
    *,
    device: torch.device | str = "cpu",
    seed: int = 0,
    log_fn: Callable[[str], None] = print,
    log_every: int = 5,
) -> dict[str, Any]:
    """Train one condition with AdamW + warmup + cosine decay; deterministic."""
    device = torch.device(device)
    model = model.to(device)
    kind = str(condition["kind"])
    epochs = int(train_cfg.get("epochs", 40))
    B = int(train_cfg.get("batch_size", 128))
    lr = float(train_cfg.get("lr", 2e-3))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_frac = float(train_cfg.get("warmup_frac", 0.05))
    min_lr_frac = float(train_cfg.get("min_lr_frac", 0.05))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    beta_raw = condition.get("beta")
    beta = float(0.0 if beta_raw is None else beta_raw)
    spec: ModelSpec = model.spec
    T = int(spec.t_max)
    cid = str(condition["id"])

    input_ids_all, targets_all, k_all = encode_examples(examples)
    N = len(examples)
    steps_per_epoch = int(math.ceil(N / B))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(round(warmup_frac * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(total_steps, warmup_steps, min_lr_frac))

    model.train()
    history: list[dict[str, Any]] = []
    start_all = time.perf_counter()
    for epoch in range(epochs):
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(int(seed) + 1009 * (epoch + 1))
        perm = torch.randperm(N, generator=perm_gen).tolist()
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        comp_sums: dict[str, float] = {}
        n_batches = 0
        last_lr = float(optimizer.param_groups[0]["lr"])
        for i in range(0, N, B):
            idxs = perm[i : i + B]
            ids = input_ids_all[idxs].to(device)
            targets = targets_all[idxs].to(device)
            attn = torch.ones_like(ids)
            optimizer.zero_grad(set_to_none=True)
            if kind == "looped_halt":
                ans, halt = model.forward_all(ids, attn, n_loops=T, return_all=True, return_halt=True)
                loss, comps = ponder_loss(ans, halt, targets, beta)
            elif kind == "looped_halt_bce":
                ans, halt = model.forward_all(ids, attn, n_loops=T, return_all=True, return_halt=True)
                loss, comps = halt_bce_loss(ans, halt, targets)
            elif kind == "fixed12":
                logits = model.forward_all(ids, attn, n_loops=T, return_all=False)
                loss = F.cross_entropy(logits, targets)
                comps = {"ce": float(loss.detach().item())}
            elif kind == "oracleK":
                kk = k_all[idxs].to(device)
                logits = model.forward_per_row(ids, attn, kk)
                loss = F.cross_entropy(logits, targets)
                comps = {"ce": float(loss.detach().item())}
            elif kind == "std_c_r12":
                logits = model(ids, attn)
                loss = F.cross_entropy(logits, targets)
                comps = {"ce": float(loss.detach().item())}
            else:
                raise ValueError(f"unknown condition kind: {kind!r}")
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach().item())
            for ck, cv in comps.items():
                comp_sums[ck] = comp_sums.get(ck, 0.0) + float(cv)
            n_batches += 1
            last_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.perf_counter() - epoch_start
        rec: dict[str, Any] = {
            "epoch": epoch + 1,
            "mean_loss": loss_sum / max(1, n_batches),
            "lr": last_lr,
            "epoch_seconds": elapsed,
        }
        for ck, cv in comp_sums.items():
            rec[f"mean_{ck}"] = cv / max(1, n_batches)
        history.append(rec)
        if log_fn is not None and (
            epoch == 0 or epoch == epochs - 1 or (log_every > 0 and (epoch + 1) % log_every == 0)
        ):
            extra = ""
            for ck in comp_sums:
                extra += f" {ck}={rec[f'mean_{ck}']:.4f}"
            log_fn(
                f"[train] {cid} epoch {epoch + 1}/{epochs} loss={rec['mean_loss']:.4f}"
                f"{extra} lr={last_lr:.2e} {elapsed:.1f}s"
            )
    elapsed_all = time.perf_counter() - start_all
    return {
        "condition_id": cid,
        "kind": kind,
        "beta": beta if kind == "looped_halt" else None,
        "epochs": epochs,
        "batch_size": B,
        "steps": int(total_steps),
        "steps_per_epoch": steps_per_epoch,
        "n_examples": N,
        "seed": int(seed),
        "device": str(device),
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_frac": warmup_frac,
        "min_lr_frac": min_lr_frac,
        "grad_clip": grad_clip,
        "train_seconds": float(elapsed_all),
        "final_loss": float(history[-1]["mean_loss"]) if history else None,
        "loss_history": history,
        "n_parameters": int(model.n_parameters),
    }


def save_checkpoint(path: str | Path, model, condition_id: str, extra: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    spec = spec_from_dict(payload["model_spec"])
    model = build_model(spec, device=None)
    model.load_state_dict(payload["state_dict"])
    model = model.to(torch.device(device))
    model.eval()
    return model, payload
