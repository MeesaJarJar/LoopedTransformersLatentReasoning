"""Training, sample construction, checkpointing for Phase 2."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .models import PAD_ID, _causal_key_mask, build_model, sinusoidal_encoding, spec_from_dict
from .tasks import ANSWER_MARK, PAD, make_causal_sample, value_token
from .utils import ensure_dir, fmt_seconds

IGNORE_INDEX = -100


def collate_samples(samples: list[tuple[list[int], list[int]]], pad_id: int = PAD_ID):
    """Right-pad (input_ids, labels) pairs; padding is ignored in loss and attention."""
    max_len = max(len(x) for x, _ in samples)
    B = len(samples)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    labels = torch.full((B, max_len), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    for i, (x, y) in enumerate(samples):
        L = len(x)
        if len(y) != L:
            raise ValueError("input/label length mismatch in sample")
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


def build_direct_samples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """One causal sample per example; loss on the single final VALUE target token."""
    samples: list[tuple[list[int], list[int]]] = []
    sample_k: list[int] = []
    sample_traj: list[list[int]] = []
    for ex in examples:
        samples.append(make_causal_sample(ex["prompt"], ex["direct_target"]))
        sample_k.append(int(ex["k"]))
        sample_traj.append([int(v) for v in ex["trajectory"]])  # x_1, ..., x_k
    return {
        "samples": samples,
        "sample_k": sample_k,
        "sample_traj": sample_traj,
        "stats": {"n_examples": len(examples), "n_samples": len(samples), "n_full": len(samples), "n_truncated": 0},
    }


def build_cot_samples(
    examples: list[dict[str, Any]],
    cutoff_budgets: list[int],
    seed: int,
    truncation_fraction: float = 0.5,
) -> dict[str, Any]:
    """Full-trace samples plus truncated-prefix samples with a forced ANSWER_MARK.

    For every example: one full sample with loss on the whole CoT target
    (trace VALUE tokens + ANSWER_MARK + final VALUE). With probability
    ``truncation_fraction``, one extra truncated sample is added:
        prompt + trace[:c] + ANSWER_MARK -> final VALUE,
    with c drawn from ``cutoff_budgets`` restricted to budgets strictly smaller
    than k-1 (including 0 when k-1 > 0). The truncated prefix and the forced
    ANSWER_MARK are context-only; loss is applied only to the final VALUE token.
    For k=1 (trace length 0) there is no cutoff strictly smaller than k-1, so no
    truncated sample is generated.
    """
    budgets = sorted({int(b) for b in cutoff_budgets if int(b) >= 0})
    rng = random.Random(int(seed))
    samples: list[tuple[list[int], list[int]]] = []
    sample_k: list[int] = []
    cutoff_hist: dict[str, int] = {}
    n_full = 0
    n_trunc = 0
    for ex in examples:
        prompt = list(ex["prompt"])
        k = int(ex["k"])
        trace = [value_token(v) for v in ex["trajectory"][:-1]]
        final_tok = value_token(ex["answer_value"])
        full_target = trace + [ANSWER_MARK, final_tok]
        assert full_target == list(ex["cot_target"])
        samples.append(make_causal_sample(prompt, full_target))
        sample_k.append(k)
        n_full += 1
        cutoffs = [b for b in budgets if b < k - 1]
        if cutoffs and rng.random() < float(truncation_fraction):
            c = int(rng.choice(cutoffs))
            prefix_ctx = trace[:c] + [ANSWER_MARK]
            samples.append(make_causal_sample(prompt, prefix_ctx + [final_tok], loss_start=len(prefix_ctx)))
            sample_k.append(k)
            n_trunc += 1
            cutoff_hist[str(c)] = cutoff_hist.get(str(c), 0) + 1
    return {
        "samples": samples,
        "sample_k": sample_k,
        "stats": {
            "n_examples": len(examples),
            "n_samples": len(samples),
            "n_full": n_full,
            "n_truncated": n_trunc,
            "truncation_fraction": float(truncation_fraction),
            "cutoff_budgets": budgets,
            "cutoff_histogram": dict(sorted(cutoff_hist.items(), key=lambda kv: int(kv[0]))),
        },
    }


def looped_aux_loss(
    model,
    batch_samples: list[tuple[list[int], list[int]]],
    k_vals: list[int],
    traj_vals: list[list[int]],
    aux_mode: str,
    aux_lambda: float = 1.0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Direct loss plus latent process supervision at every executed loop.

    ``aux_mode = "fixed_R"``: every row runs R = model.num_blocks loops; the
    shared readout (ln_f + head) at the last real token after loop t predicts
    VALUE(x_{min(t, k)}), with x_{min(t,k)} = x_k held for t >= k. Per-example
    auxiliary loss = mean_{t=1..R} CE_t; batch aux = mean over examples.
    Total = CE_final(t=R) + lambda * aux.

    ``aux_mode = "adaptive_k"``: every row i runs k_i loops; the aux readout
    after loop t (1 <= t <= k_i) predicts VALUE(x_t). Per-example auxiliary
    loss = mean_{t=1..k_i} CE_t; batch aux = mean over examples.
    Total = CE_final(t=k_i) + lambda * aux.

    Loss is computed only from the last real token of each (right-padded) row.
    Returns (total_loss, {"final_loss": float, "aux_loss": float}).
    """
    device = torch.device(device)
    if aux_mode not in {"fixed_R", "adaptive_k"}:
        raise ValueError(f"unknown aux_mode: {aux_mode!r}")
    input_ids, labels, attention_mask = collate_samples(batch_samples)
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    attention_mask = attention_mask.to(device)
    B, S = input_ids.shape
    if len(k_vals) != B or len(traj_vals) != B:
        raise ValueError("k_vals and traj_vals must align with batch_samples")
    lengths = attention_mask.sum(dim=1).to(torch.long)
    last_idx = lengths - 1
    rows = torch.arange(B, device=device)
    if aux_mode == "fixed_R":
        n_steps = torch.full((B,), int(model.num_blocks), dtype=torch.long, device=device)
    else:
        n_steps = torch.as_tensor([int(k) for k in k_vals], dtype=torch.long, device=device)
        for i, k in enumerate(k_vals):
            if len(traj_vals[i]) != int(k):
                raise ValueError(f"traj_vals[{i}] length {len(traj_vals[i])} != k={k}")
    if int(n_steps.min().item()) < 1:
        raise ValueError("all loop counts must be >= 1")
    max_steps = int(n_steps.max().item())
    final_targets = labels[rows, last_idx]
    if bool((final_targets == IGNORE_INDEX).any()):
        raise ValueError("direct samples must supervise the last real token of each row")

    x = model.embed(input_ids)
    mask = _causal_key_mask(attention_mask, S, device)
    spec = model.spec
    enc_all = (
        sinusoidal_encoding(torch.arange(max_steps, device=device), spec.d_model, device=device, dtype=x.dtype)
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
        if aux_mode == "fixed_R":
            tgt_vals = [int(traj_vals[i][min(step, int(k_vals[i]) - 1)]) for i in active_list]
        else:
            tgt_vals = [int(traj_vals[i][step]) for i in active_list]
        tgt_tokens = torch.as_tensor([value_token(v) for v in tgt_vals], dtype=torch.long, device=device)
        ce = F.cross_entropy(logits_aux, tgt_tokens, reduction="none")
        aux_sum = aux_sum.index_add(0, active, ce)
        aux_count = aux_count.index_add(0, active, torch.ones_like(ce))
    h_final_last = x[rows, last_idx, :]
    final_logits = model.head(model.ln_f(h_final_last))
    final_loss = F.cross_entropy(final_logits, final_targets)
    aux_per_example = aux_sum / aux_count.clamp(min=1.0)
    aux_loss = aux_per_example.mean()
    total = final_loss + float(aux_lambda) * aux_loss
    return total, {"final_loss": float(final_loss.detach().item()), "aux_loss": float(aux_loss.detach().item())}


def sample_hrt_steps(k_values: list[int], r_train_max: int, rng: random.Random) -> list[int]:
    """Sample R_eff uniformly from {k, ..., R_train_max} for each example."""
    r_max = int(r_train_max)
    out: list[int] = []
    for k in k_values:
        k = int(k)
        if k > r_max:
            raise ValueError(f"training k={k} exceeds hrt r_train_max={r_max}")
        out.append(rng.randint(k, r_max))
    return out


def train_model(
    model,
    samples: list[tuple[list[int], list[int]]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.05,
    grad_clip: float = 1.0,
    device: torch.device | str = "cpu",
    seed: int = 0,
    sample_k: list[int] | None = None,
    sample_traj: list[list[int]] | None = None,
    hrt: dict[str, Any] | None = None,
    adaptive: bool = False,
    aux: dict[str, Any] | None = None,
    label: str = "",
    log_fn: Callable[[str], None] = print,
    log_every: int = 1,
    callback: Callable[[int, Any], None] | None = None,
) -> dict[str, Any]:
    """Train with AdamW + linear warmup + cosine decay to ``min_lr_frac * lr``.

    Loop-count / supervision modes:
    * default: one forward with the model's default depth/loop count.
    * ``hrt`` (e.g. {"r_train_max": 12}): every training example in every epoch
      gets an effective loop count R_eff sampled uniformly from {k, ..., r_train_max}
      (fresh from a seeded RNG) as a per-row ``n_steps`` tensor.
    * ``adaptive=True``: each row runs exactly k_i loops (per-row ``n_steps`` = k_i).
    * ``aux={"mode": "fixed_R"|"adaptive_k", "lambda": 1.0}``: latent process
      supervision via ``looped_aux_loss`` (requires ``sample_k`` and ``sample_traj``).
      ``adaptive`` is implied by mode ``adaptive_k``.
    """
    device = torch.device(device)
    model = model.to(device)
    if not samples:
        raise ValueError("No training samples")
    if hrt is not None and sample_k is None:
        raise ValueError("sample_k is required for HRT training")
    if aux is not None:
        if sample_k is None or sample_traj is None:
            raise ValueError("sample_k and sample_traj are required for auxiliary-loss training")
        if hrt is not None:
            raise ValueError("aux training cannot be combined with hrt")
        aux_mode = str(aux.get("mode"))
        if aux_mode not in {"fixed_R", "adaptive_k"}:
            raise ValueError(f"unknown aux mode: {aux_mode!r}")
        if float(aux.get("lambda", 1.0)) < 0:
            raise ValueError("aux lambda must be >= 0")
        if getattr(model.spec, "variant", None) != "looped":
            raise ValueError("aux training is only defined for looped models")
        if aux_mode == "adaptive_k":
            adaptive = True
    if adaptive:
        if sample_k is None:
            raise ValueError("sample_k is required for adaptive-k training")
        if getattr(model.spec, "variant", None) != "looped":
            raise ValueError("adaptive-k training requires a looped model")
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
    for epoch in range(epochs):
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(int(seed) + 1009 * (epoch + 1))
        perm = torch.randperm(len(samples), generator=perm_gen).tolist()
        hrt_rng = random.Random(int(seed) + 7919 * (epoch + 1)) if hrt is not None else None
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0
        last_lr = float(optimizer.param_groups[0]["lr"])
        r_eff_sum = 0.0
        r_eff_count = 0
        aux_final_sum = 0.0
        aux_aux_sum = 0.0
        aux_batches = 0
        for i in range(0, len(perm), B):
            idxs = perm[i : i + B]
            batch_samples = [samples[j] for j in idxs]
            input_ids, labels, attention_mask = collate_samples(batch_samples)
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            k_vals = [int(sample_k[j]) for j in idxs] if sample_k is not None else None
            if aux is not None:
                assert k_vals is not None and sample_traj is not None
                traj_vals = [sample_traj[j] for j in idxs]
                loss, comps = looped_aux_loss(
                    model,
                    batch_samples,
                    k_vals,
                    traj_vals,
                    str(aux.get("mode")),
                    float(aux.get("lambda", 1.0)),
                    device=device,
                )
                aux_final_sum += comps["final_loss"]
                aux_aux_sum += comps["aux_loss"]
                aux_batches += 1
            elif hrt is not None:
                assert k_vals is not None and hrt_rng is not None
                r_effs = sample_hrt_steps(k_vals, int(hrt["r_train_max"]), hrt_rng)
                r_eff_sum += float(sum(r_effs))
                r_eff_count += len(r_effs)
                steps_t = torch.as_tensor(r_effs, dtype=torch.long, device=device)
                logits = model(input_ids, attention_mask=attention_mask, n_steps=steps_t)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE_INDEX
                )
            elif adaptive:
                assert k_vals is not None
                steps_t = torch.as_tensor(k_vals, dtype=torch.long, device=device)
                logits = model(input_ids, attention_mask=attention_mask, n_steps=steps_t)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE_INDEX
                )
            else:
                logits = model(input_ids, attention_mask=attention_mask)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE_INDEX
                )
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
        rec: dict[str, Any] = {
            "epoch": epoch + 1,
            "mean_loss": mean_loss,
            "lr": last_lr,
            "epoch_seconds": elapsed,
        }
        if hrt is not None:
            rec["mean_r_eff"] = r_eff_sum / max(1, r_eff_count)
        if aux is not None:
            rec["mean_final_loss"] = aux_final_sum / max(1, aux_batches)
            rec["mean_aux_loss"] = aux_aux_sum / max(1, aux_batches)
        history.append(rec)
        if log_fn is not None and (epoch == 0 or epoch == epochs - 1 or (log_every > 0 and (epoch + 1) % log_every == 0)):
            extra = f" mean_r_eff={rec['mean_r_eff']:.2f}" if "mean_r_eff" in rec else ""
            if aux is not None:
                extra += f" final_ce={rec['mean_final_loss']:.4f} aux_ce={rec['mean_aux_loss']:.4f}"
            log_fn(
                f"[train] {label} epoch {epoch + 1}/{epochs} loss={mean_loss:.4f} lr={last_lr:.2e}"
                f"{extra} {fmt_seconds(elapsed)}"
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
        "hrt": dict(hrt) if hrt is not None else None,
        "adaptive": bool(adaptive),
        "aux": dict(aux) if aux is not None else None,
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
