"""Constrained direct and CoT decoding, evaluation metrics, costs for Phase 2."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .costs import (
    COST_CONVENTIONS,
    cost_row_fields,
    cot_inference_costs,
    direct_inference_costs,
)
from .tasks import (
    ANSWER_MARK,
    N_VALUES,
    PAD,
    QUERY,
    TRACE_ALLOWED,
    VALUE_BASE,
    VALUE_IDS,
    decode_value_token,
    iterated_values,
)


def _make_torch_generator(seed: int | None) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed if seed is not None else 0) % (2**63 - 1))
    return gen


def _choose_tokens(
    logits: torch.Tensor,
    allowed: tuple[int, ...] | list[int],
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    masked = torch.full_like(logits, float("-inf"))
    allowed_t = torch.as_tensor(list(allowed), dtype=torch.long, device=logits.device)
    masked[:, allowed_t] = logits[:, allowed_t]
    if temperature <= 0.0:
        return masked.argmax(dim=-1)
    probs = torch.softmax(masked / float(temperature), dim=-1)
    sampled = torch.multinomial(probs.detach().float().cpu(), num_samples=1, generator=generator).squeeze(1)
    return sampled.to(device=logits.device, dtype=torch.long)


def _pad_batch(seqs: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    lengths = [len(s) for s in seqs]
    maxlen = max(lengths)
    ids = torch.full((len(seqs), maxlen), PAD, dtype=torch.long, device=device)
    attn = torch.zeros((len(seqs), maxlen), dtype=torch.long, device=device)
    for i, row in enumerate(seqs):
        ids[i, : len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        attn[i, : len(row)] = 1
    return ids, attn, lengths


def _last_logits(
    model,
    ids: torch.Tensor,
    attn: torch.Tensor,
    lengths: list[int],
    n_steps: int | torch.Tensor | None = None,
) -> torch.Tensor:
    if n_steps is None:
        logits = model(ids, attention_mask=attn)
    elif isinstance(n_steps, torch.Tensor):
        logits = model(ids, attention_mask=attn, n_steps=n_steps)
    else:
        logits = model(ids, attention_mask=attn, n_steps=int(n_steps))
    rows = torch.arange(ids.shape[0], device=ids.device)
    len_t = torch.as_tensor(lengths, dtype=torch.long, device=ids.device)
    return logits[rows, len_t - 1, :]


@torch.no_grad()
def generate_direct(
    model,
    examples: list[dict[str, Any]],
    *,
    n_steps: int | list[int] | np.ndarray | torch.Tensor | None = None,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Direct constrained decoding: one VALUE token from the prompt's last position.

    ``n_steps`` may be a scalar loop count for every example or a per-example
    sequence of loop counts (requires a looped model). Per-example costs use
    that example's loop count.
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    spec = model.spec
    N = len(examples)
    per_example_steps: np.ndarray | None = None
    if n_steps is not None and not isinstance(n_steps, (int, np.integer)):
        per_example_steps = np.asarray(n_steps, dtype=np.int64).reshape(-1)
        if per_example_steps.size != N:
            raise ValueError(f"per-example n_steps has length {per_example_steps.size}, expected {N}")
        if spec.variant != "looped":
            raise ValueError("per-example n_steps is only supported for looped models")
        if N and int(per_example_steps.min()) < 1:
            raise ValueError("all per-example loop counts must be >= 1")
        effective_depth: int | None = None
        scalar_steps: int | None = None
    else:
        effective_depth = int(n_steps) if n_steps is not None else int(model.num_blocks)
        scalar_steps = int(n_steps) if n_steps is not None else None
        if n_steps is not None and spec.variant == "standard" and not (1 <= effective_depth <= spec.n_layers):
            raise ValueError(f"std early-exit t={effective_depth} outside [1, {spec.n_layers}]")
        if n_steps is not None and spec.variant == "looped" and effective_depth < 1:
            raise ValueError("looped n_steps must be >= 1")
    gen = _make_torch_generator(seed) if temperature > 0.0 else None

    pred_values = np.zeros(N, dtype=np.int64)
    pred_tokens = np.zeros(N, dtype=np.int64)
    no_cache = np.zeros(N, dtype=np.float64)
    kv_cache = np.zeros(N, dtype=np.float64)

    for i, ex in enumerate(examples):
        P = len(ex["prompt"])
        depth_i = int(per_example_steps[i]) if per_example_steps is not None else int(effective_depth)  # type: ignore[arg-type]
        costs = direct_inference_costs(P, depth_i, spec)
        no_cache[i] = costs["no_cache_flops"]
        kv_cache[i] = costs["kv_cache_flops"]

    for start in range(0, N, batch_size):
        batch = examples[start : start + batch_size]
        seqs = [list(ex["prompt"]) for ex in batch]
        ids, attn, lengths = _pad_batch(seqs, device)
        if per_example_steps is not None:
            batch_steps = torch.as_tensor(per_example_steps[start : start + len(batch)], dtype=torch.long, device=device)
            logits = _last_logits(model, ids, attn, lengths, n_steps=batch_steps)
        else:
            logits = _last_logits(model, ids, attn, lengths, n_steps=scalar_steps)
        nxt = _choose_tokens(logits, VALUE_IDS, temperature, gen)
        toks = nxt.detach().cpu().numpy().astype(np.int64)
        pred_tokens[start : start + len(batch)] = toks
        pred_values[start : start + len(batch)] = toks - VALUE_BASE

    return {
        "predictions": pred_values,
        "pred_tokens": pred_tokens,
        "no_cache_flops": no_cache,
        "kv_cache_flops": kv_cache,
        "n_steps": effective_depth,
        "n_steps_per_example": None if per_example_steps is None else per_example_steps.copy(),
        "temperature": float(temperature),
    }


def accuracy_summary(examples: list[dict[str, Any]], correct: np.ndarray) -> dict[str, Any]:
    """Overall and by-k accuracy for a boolean correctness array."""
    correct = np.asarray(correct, dtype=bool)
    n = len(examples)
    out: dict[str, Any] = {
        "n": int(n),
        "overall": float(correct.mean()) if n else None,
        "n_correct": int(correct.sum()) if n else 0,
        "by_k": {},
    }
    by_k: dict[int, list[bool]] = {}
    for ex, c in zip(examples, correct):
        by_k.setdefault(int(ex["k"]), []).append(bool(c))
    for k in sorted(by_k):
        vals = np.asarray(by_k[k], dtype=bool)
        out["by_k"][str(k)] = {"n": int(vals.size), "accuracy": float(vals.mean()) if vals.size else None}
    return out


def cycle_shortcut_analysis(examples: list[dict[str, Any]], t: int) -> dict[str, np.ndarray]:
    """Final-answer cycle coincidence for an early-exit count ``t``.

    For examples with t < k, returning f^t(s) still matches the required final
    answer f^k(s) whenever the orbit has already entered a cycle whose period
    divides k - t. Such examples are *cycle-coincident*: final-answer accuracy
    on them does not demonstrate that k pointer-chasing steps were executed.
    Examples with k <= t (or with f^t(s) != f^k(s)) are "non-coincident" /
    resolvable; a model with t loops/blocks can only solve them by actually
    chasing the pointer for enough steps.
    """
    t = int(t)
    N = len(examples)
    k_gt_t = np.zeros(N, dtype=bool)
    coincides = np.zeros(N, dtype=bool)
    for i, ex in enumerate(examples):
        k = int(ex["k"])
        if t < k:
            k_gt_t[i] = True
            vals = iterated_values(ex["table"], ex["start"], k)  # vals[j] = x_{j+1}
            coincides[i] = int(vals[t - 1]) == int(vals[k - 1])
    noncoincident = ~(k_gt_t & coincides)
    return {"k_gt_t": k_gt_t, "coincides": coincides, "noncoincident": noncoincident}


def evaluate_direct_predictions(
    examples: list[dict[str, Any]],
    predictions: np.ndarray,
    t: int | None = None,
) -> dict[str, Any]:
    pred = np.asarray(predictions, dtype=np.int64)
    targets = np.asarray([int(ex["answer_value"]) for ex in examples], dtype=np.int64)
    correct = pred == targets
    out = accuracy_summary(examples, correct)
    out["correct"] = correct
    out["predictions"] = pred
    if t is not None:
        t = int(t)
        ca = cycle_shortcut_analysis(examples, t)
        k_gt_t = ca["k_gt_t"]
        coincides = ca["coincides"]
        noncoincident = ca["noncoincident"]
        n_lt = int(k_gt_t.sum())
        n_coinc = int((k_gt_t & coincides).sum())
        n_non = int(noncoincident.sum())
        out["noncoincident"] = noncoincident
        out["cycle_shortcut"] = {
            "t": t,
            "n_examples_t_lt_k": n_lt,
            "n_coincident_t_lt_k": n_coinc,
            "coincidence_rate_among_t_lt_k": float(n_coinc / n_lt) if n_lt else 0.0,
            "coincidence_rate_overall": float(n_coinc / len(examples)) if examples else None,
            "n_noncoincident": n_non,
            "noncoincident_accuracy": float(correct[noncoincident].mean()) if n_non else None,
            "oracle_shortcut_accuracy": float(np.mean(np.where(k_gt_t, coincides, True))) if examples else None,
        }
        # enrich by-k entries
        ks = np.asarray([int(ex["k"]) for ex in examples], dtype=np.int64)
        for k_str, krow in out["by_k"].items():
            km = ks == int(k_str)
            nk_lt = int((km & k_gt_t).sum())
            nk_coinc = int((km & k_gt_t & coincides).sum())
            nk_non_mask = km & noncoincident
            nk_non = int(nk_non_mask.sum())
            krow["n_t_lt_k"] = nk_lt
            krow["coincidence_rate"] = float(nk_coinc / km.sum()) if km.any() else 0.0
            krow["n_noncoincident"] = nk_non
            krow["noncoincident_accuracy"] = float(correct[nk_non_mask].mean()) if nk_non else None
    return out


def evaluate_direct_adaptive(examples: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    """Metrics for adaptive-k direct decoding (each example runs exactly k_i loops).

    Since t_i = k_i for every example, t >= k always and no example is
    cycle-coincident; non-coincident accuracy equals raw accuracy.
    """
    ev = evaluate_direct_predictions(examples, predictions, t=None)
    N = len(examples)
    correct = ev["correct"]
    ev["noncoincident"] = np.ones(N, dtype=bool)
    ev["cycle_shortcut"] = {
        "t": "k",
        "n_examples_t_lt_k": 0,
        "n_coincident_t_lt_k": 0,
        "coincidence_rate_among_t_lt_k": 0.0,
        "coincidence_rate_overall": 0.0,
        "n_noncoincident": int(N),
        "noncoincident_accuracy": float(correct.mean()) if N else None,
        "oracle_shortcut_accuracy": 1.0,
    }
    for _k_str, krow in ev["by_k"].items():
        krow["n_t_lt_k"] = 0
        krow["coincidence_rate"] = 0.0
        krow["n_noncoincident"] = int(krow["n"])
        krow["noncoincident_accuracy"] = krow["accuracy"]
    return ev


@torch.no_grad()
def generate_cot(
    model,
    examples: list[dict[str, Any]],
    budget: int,
    *,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """CoT decoding under an explicit trace budget T (number of trace tokens).

    At each trace step the allowed tokens are {VALUE(v) for v in 0..5, ANSWER_MARK}.
    If ANSWER_MARK is emitted, trace decoding stops and goes to the final answer.
    If T trace tokens are generated without a marker, ANSWER_MARK is force-appended.
    Then one final VALUE token is sampled from {VALUE tokens}. For T=0 the marker
    is forced immediately.
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be >= 0")
    spec = model.spec
    depth = int(model.num_blocks)
    N = len(examples)
    if N == 0:
        raise ValueError("no examples")
    max_prompt = max(len(ex["prompt"]) for ex in examples)
    if max_prompt + budget + 1 > spec.max_seq_len:
        raise ValueError(
            f"budget {budget} needs context length {max_prompt + budget + 1} > max_seq_len {spec.max_seq_len}"
        )
    gen = _make_torch_generator(seed) if temperature > 0.0 else None

    final_tokens = np.zeros(N, dtype=np.int64)
    trace_tokens: list[list[int]] = [[] for _ in range(N)]
    trace_len = np.zeros(N, dtype=np.int64)
    marker_emitted = np.zeros(N, dtype=bool)
    forced_marker = np.zeros(N, dtype=bool)
    no_cache = np.zeros(N, dtype=np.float64)
    kv_cache = np.zeros(N, dtype=np.float64)

    for start in range(0, N, batch_size):
        batch = examples[start : start + batch_size]
        B = len(batch)
        seqs: list[list[int]] = [list(ex["prompt"]) for ex in batch]
        prompt_lens = [len(ex["prompt"]) for ex in batch]
        row_trace: list[list[int]] = [[] for _ in range(B)]
        row_marker = np.zeros(B, dtype=bool)
        row_forced = np.zeros(B, dtype=bool)

        if budget > 0:
            active = list(range(B))
            step = 0
            while active and step < budget:
                active_seqs = [seqs[i] for i in active]
                ids, attn, lengths = _pad_batch(active_seqs, device)
                logits = _last_logits(model, ids, attn, lengths)
                nxt = _choose_tokens(logits, TRACE_ALLOWED, temperature, gen)
                nxt_list = nxt.detach().cpu().tolist()
                new_active: list[int] = []
                for pos, i in enumerate(active):
                    tok = int(nxt_list[pos])
                    if tok == ANSWER_MARK:
                        seqs[i].append(tok)
                        row_marker[i] = True
                        # row_trace[i] already holds the trace tokens emitted before the marker
                    else:
                        seqs[i].append(tok)
                        row_trace[i].append(tok)
                        new_active.append(i)
                active = new_active
                step += 1
            for i in active:
                seqs[i].append(ANSWER_MARK)
                row_forced[i] = True
        else:
            for i in range(B):
                seqs[i].append(ANSWER_MARK)
                row_forced[i] = True

        ids, attn, lengths = _pad_batch(seqs, device)
        logits = _last_logits(model, ids, attn, lengths)
        nxt = _choose_tokens(logits, VALUE_IDS, temperature, gen)
        toks = nxt.detach().cpu().numpy().astype(np.int64)

        for i in range(B):
            row = start + i
            final_tokens[row] = int(toks[i])
            trace_tokens[row] = list(row_trace[i])
            trace_len[row] = len(row_trace[i])
            marker_emitted[row] = bool(row_marker[i])
            forced_marker[row] = bool(row_forced[i])
            if bool(row_marker[i]) == bool(row_forced[i]):
                raise AssertionError("each CoT row must have exactly one of marker_emitted/forced_marker")
            if bool(row_marker[i]) and len(row_trace[i]) >= budget:
                raise AssertionError("emitted marker must occur before budget cutoff")
            if bool(row_forced[i]) and len(row_trace[i]) != budget:
                raise AssertionError("forced marker requires trace_len == budget")
            costs = cot_inference_costs(
                prompt_lens[i], depth, spec, len(row_trace[i]), bool(row_marker[i]), budget
            )
            no_cache[row] = costs["no_cache_flops"]
            kv_cache[row] = costs["kv_cache_flops"]

    return {
        "predictions": final_tokens - VALUE_BASE,
        "final_tokens": final_tokens,
        "trace_tokens": trace_tokens,
        "trace_len": trace_len,
        "marker_emitted": marker_emitted,
        "forced_marker": forced_marker,
        "no_cache_flops": no_cache,
        "kv_cache_flops": kv_cache,
        "budget": budget,
        "depth": depth,
        "temperature": float(temperature),
    }


def evaluate_cot_outputs(examples: list[dict[str, Any]], out: dict[str, Any]) -> dict[str, Any]:
    """Score CoT outputs: final accuracy, trace correctness, marker stats, costs."""
    N = len(examples)
    final_correct = np.zeros(N, dtype=bool)
    prefix_exact = np.zeros(N, dtype=bool)
    full_exact = np.zeros(N, dtype=bool)
    step_correct = np.zeros(N, dtype=np.int64)
    steps_emitted = np.zeros(N, dtype=np.int64)
    step_fraction = np.full(N, np.nan, dtype=np.float64)

    for i, ex in enumerate(examples):
        true_trace = [int(v) for v in ex["trajectory"][:-1]]
        true_final = int(ex["answer_value"])
        emitted = [decode_value_token(t) for t in out["trace_tokens"][i]]
        if any(v is None for v in emitted):
            raise AssertionError("non-VALUE token in emitted trace")
        emitted_vals = [int(v) for v in emitted]  # type: ignore[arg-type]
        l = len(emitted_vals)
        steps_emitted[i] = l
        correct_steps = sum(1 for j in range(min(l, len(true_trace))) if emitted_vals[j] == true_trace[j])
        step_correct[i] = correct_steps
        prefix_exact[i] = bool(l <= len(true_trace) and emitted_vals == true_trace[:l])
        full_exact[i] = bool(l == len(true_trace) and emitted_vals == true_trace)
        if l > 0:
            step_fraction[i] = correct_steps / float(l)
        final_correct[i] = int(out["predictions"][i]) == true_final

    def _metrics(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        nonempty = mask & (steps_emitted > 0)
        total_steps = int(steps_emitted[mask].sum())
        total_correct = int(step_correct[mask].sum())
        return {
            "n": n,
            "final_accuracy": float(final_correct[mask].mean()),
            "mean_trace_len": float(out["trace_len"][mask].mean()),
            "marker_emitted_rate": float(out["marker_emitted"][mask].mean()),
            "forced_marker_rate": float(out["forced_marker"][mask].mean()),
            "trace_prefix_exact_rate": float(prefix_exact[mask].mean()),
            "trace_prefix_exact_nonempty_rate": float(prefix_exact[nonempty].mean()) if nonempty.any() else None,
            "trace_full_exact_rate": float(full_exact[mask].mean()),
            "trace_step_accuracy_micro": float(total_correct / total_steps) if total_steps > 0 else None,
            "trace_step_fraction_mean_nonempty": float(np.nanmean(step_fraction[nonempty])) if nonempty.any() else None,
            "mean_steps_correct": float(step_correct[mask].mean()),
            "mean_steps_emitted": float(steps_emitted[mask].mean()),
        }

    overall = _metrics(np.ones(N, dtype=bool))
    by_k: dict[str, Any] = {}
    ks = np.asarray([int(ex["k"]) for ex in examples], dtype=np.int64)
    for k in sorted(set(ks.tolist())):
        by_k[str(k)] = _metrics(ks == k)

    row = {
        "budget": int(out["budget"]),
        "n": N,
        "overall": overall,
        "by_k": by_k,
        "cost": cost_row_fields(out["no_cache_flops"], out["kv_cache_flops"]),
        "cost_conventions": COST_CONVENTIONS,
    }
    per_example = {
        "final_correct": final_correct,
        "trace_prefix_exact": prefix_exact,
        "trace_full_exact": full_exact,
        "trace_step_correct": step_correct,
        "trace_steps_emitted": steps_emitted,
        "trace_step_fraction": step_fraction,
    }
    return {"row": row, "per_example": per_example}


def direct_row_fields(out: dict[str, Any], n_steps: int) -> dict[str, Any]:
    return {
        "t": int(n_steps),
        "cost": cost_row_fields(out["no_cache_flops"], out["kv_cache_flops"]),
        "cost_conventions": COST_CONVENTIONS,
    }


def cot_metrics_to_row_fields(metrics: dict[str, Any]) -> dict[str, Any]:
    """Flatten per-budget metrics into a CSV-friendly row prefix."""
    return {
        "final_accuracy": metrics.get("final_accuracy"),
        "mean_trace_len": metrics.get("mean_trace_len"),
        "marker_emitted_rate": metrics.get("marker_emitted_rate"),
        "forced_marker_rate": metrics.get("forced_marker_rate"),
        "trace_prefix_exact_rate": metrics.get("trace_prefix_exact_rate"),
        "trace_prefix_exact_nonempty_rate": metrics.get("trace_prefix_exact_nonempty_rate"),
        "trace_full_exact_rate": metrics.get("trace_full_exact_rate"),
        "trace_step_accuracy_micro": metrics.get("trace_step_accuracy_micro"),
        "trace_step_fraction_mean_nonempty": metrics.get("trace_step_fraction_mean_nonempty"),
    }
