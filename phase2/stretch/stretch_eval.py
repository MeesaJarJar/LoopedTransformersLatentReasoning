"""Evaluation for the D4 word-reduction stretch probe.

Direct evaluation: greedy constrained argmax over ELEM tokens (4..11) at the
last prompt token (QUERY).  ``mode="adaptive"`` runs exactly L loops per
example (L = word length); ``mode="fixed"`` runs a fixed loop/block count t.

CoT evaluation mirrors the Phase 2 protocol: at each trace step the allowed
tokens are {ELEM(0..7), ANSWER_MARK}; a voluntary ANSWER_MARK ends the trace;
if T trace tokens are generated without a marker, ANSWER_MARK is force-appended;
one final ELEM token is then generated from ELEM tokens.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from phase2.core.costs import cot_inference_costs, direct_inference_costs
from phase2.core.models import _causal_key_mask, sinusoidal_encoding

from .d4_word import (
    ANSWER_MARK,
    ELEM_BASE,
    ELEM_IDS,
    PAD,
    TRACE_ALLOWED,
)


def _constrained_argmax(logits: torch.Tensor, allowed: tuple[int, ...] | list[int]) -> torch.Tensor:
    masked = torch.full_like(logits, float("-inf"))
    allowed_t = torch.as_tensor(list(allowed), dtype=torch.long, device=logits.device)
    masked[:, allowed_t] = logits[:, allowed_t]
    return masked.argmax(dim=-1)


def _pad_seqs(seqs: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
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
    seqs: list[list[int]],
    *,
    per_row_steps: list[int] | None = None,
    fixed_steps: int | None = None,
    device: torch.device,
) -> torch.Tensor:
    """Logits at the last real token of each (right-padded) sequence."""
    ids, attn, lengths = _pad_seqs(seqs, device)
    if per_row_steps is not None:
        steps_t = torch.as_tensor([int(s) for s in per_row_steps], dtype=torch.long, device=device)
        logits = model(ids, attention_mask=attn, n_steps=steps_t)
    elif fixed_steps is not None:
        logits = model(ids, attention_mask=attn, n_steps=int(fixed_steps))
    else:
        logits = model(ids, attention_mask=attn)
    rows = torch.arange(ids.shape[0], device=device)
    len_t = torch.as_tensor(lengths, dtype=torch.long, device=device)
    return logits[rows, len_t - 1, :]


@torch.no_grad()
def evaluate_direct(
    model,
    examples: list[dict[str, Any]],
    *,
    mode: str = "adaptive",
    fixed_steps: int | None = None,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Greedy constrained direct decoding (ELEM tokens only).

    ``mode="adaptive"``: looped models run L loops per example (L from the
    prompt length: ``len(prompt) - 3``, checked against ``ex["L"]``).
    ``mode="fixed"``: every example runs ``fixed_steps`` loops/blocks
    (defaults to the model's nominal depth ``spec.n_layers``).
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    mode = str(mode)
    if mode not in {"adaptive", "fixed"}:
        raise ValueError("mode must be 'adaptive' or 'fixed'")
    N = len(examples)
    spec = model.spec
    if mode == "adaptive":
        if spec.variant != "looped":
            raise ValueError("adaptive per-example loops require a looped model")
        if fixed_steps is not None:
            raise ValueError("fixed_steps is not allowed with mode='adaptive'")
        depths = []
        for ex in examples:
            L = len(ex["prompt"]) - 3
            if L != int(ex["L"]):
                raise AssertionError("prompt length does not match L")
            depths.append(int(L))
    else:
        t = int(fixed_steps) if fixed_steps is not None else int(spec.n_layers)
        if t < 1:
            raise ValueError("fixed_steps must be >= 1")
        if spec.variant == "standard" and t > int(spec.n_layers):
            raise ValueError(f"std early-exit t={t} outside [1, {spec.n_layers}]")
        depths = [t] * N

    preds = np.zeros(N, dtype=np.int64)
    no_cache = np.zeros(N, dtype=np.float64)
    kv_cache = np.zeros(N, dtype=np.float64)
    for i, ex in enumerate(examples):
        costs = direct_inference_costs(len(ex["prompt"]), depths[i], spec)
        no_cache[i] = costs["no_cache_flops"]
        kv_cache[i] = costs["kv_cache_flops"]

    for start in range(0, N, batch_size):
        batch = examples[start : start + batch_size]
        seqs = [list(ex["prompt"]) for ex in batch]
        if mode == "adaptive":
            logits = _last_logits(model, seqs, per_row_steps=depths[start : start + len(batch)], device=device)
        else:
            logits = _last_logits(model, seqs, fixed_steps=depths[start], device=device)
        nxt = _constrained_argmax(logits, ELEM_IDS)
        preds[start : start + len(batch)] = (nxt - ELEM_BASE).cpu().numpy().astype(np.int64)

    return {
        "preds": preds,
        "per_example_depth": np.asarray(depths, dtype=np.int64),
        "no_cache_flops": no_cache,
        "kv_cache_flops": kv_cache,
        "mode": mode,
        "fixed_steps": None if mode == "adaptive" else int(depths[0]) if N else fixed_steps,
    }


def direct_metrics(examples: list[dict[str, Any]], preds: np.ndarray) -> dict[str, Any]:
    """Overall (micro), macro-by-L, and by-L accuracy for direct predictions."""
    truth = np.asarray([int(ex["answer"]) for ex in examples], dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    if preds.shape != truth.shape:
        raise ValueError("preds shape mismatch")
    correct = preds == truth
    Ls = np.asarray([int(ex["L"]) for ex in examples], dtype=np.int64)
    by_L: dict[str, Any] = {}
    for L in sorted(set(Ls.tolist())):
        mask = Ls == L
        by_L[str(int(L))] = {
            "n": int(mask.sum()),
            "n_correct": int(correct[mask].sum()),
            "accuracy": float(correct[mask].mean()) if mask.any() else None,
        }
    accs = [v["accuracy"] for v in by_L.values() if v["accuracy"] is not None]
    return {
        "n": int(len(examples)),
        "n_correct": int(correct.sum()),
        "overall_accuracy": float(correct.mean()) if len(examples) else None,
        "macro_by_L_accuracy": float(np.mean(accs)) if accs else None,
        "by_L": by_L,
    }


@torch.no_grad()
def looped_adaptive_readout(
    model,
    examples: list[dict[str, Any]],
    *,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Logit-lens readout after every executed loop for an adaptive looped model.

    Runs each row for exactly L_i loops (same forward path as adaptive direct
    eval / aux training).  After loop step t (1-based), for every active row
    (L_i >= t), decodes the shared readout (ln_f + head) at the last real token
    over ELEM tokens.  Returns ``pred_step`` of shape ``(N, max_L)`` with
    predicted element ids; entries with ``t > L_i`` are -1.
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    if model.spec.variant != "looped":
        raise ValueError("looped_adaptive_readout requires a looped model")
    N = len(examples)
    max_L = max(int(ex["L"]) for ex in examples)
    pred_step = np.full((N, max_L), -1, dtype=np.int64)
    spec = model.spec
    for start in range(0, N, batch_size):
        batch = examples[start : start + batch_size]
        B = len(batch)
        seqs = [list(ex["prompt"]) for ex in batch]
        ids, attn, lengths = _pad_seqs(seqs, device)
        S = ids.shape[1]
        last_idx = torch.as_tensor(lengths, dtype=torch.long, device=device) - 1
        rows = torch.arange(B, device=device)
        steps_t = torch.as_tensor([int(ex["L"]) for ex in batch], dtype=torch.long, device=device)
        max_steps = int(steps_t.max().item())
        x = model.embed(ids)
        mask = _causal_key_mask(attn, S, device)
        enc_all = (
            sinusoidal_encoding(torch.arange(max_steps, device=device), spec.d_model, device=device, dtype=x.dtype)
            * float(spec.loop_enc_scale)
        )
        for step in range(max_steps):
            active = torch.nonzero(steps_t > step, as_tuple=False).squeeze(1)
            if active.numel() == 0:
                break
            sub_mask = mask if mask.shape[0] == 1 else mask[active]
            x_new = model.block(x[active] + enc_all[step], sub_mask)
            x = x.index_copy(0, active, x_new)
            h_last = x[active, last_idx[active], :]
            logits = model.head(model.ln_f(h_last))
            nxt = _constrained_argmax(logits, ELEM_IDS) - ELEM_BASE
            for pos, i_local in enumerate(active.detach().cpu().tolist()):
                pred_step[start + i_local, step] = int(nxt[pos].item())
    return pred_step


def readout_metrics(examples: list[dict[str, Any]], pred_step: np.ndarray) -> dict[str, Any]:
    """Per-loop readout accuracy: prediction after loop t vs true x_t and vs final x_L.

    Rows included at step t are those with L >= t (on-protocol: loop t is
    actually executed for them).  At t = L_i the readout prediction is the
    model's adaptive direct answer.
    """
    N = len(examples)
    if pred_step.shape[0] != N:
        raise ValueError("pred_step rows must match examples")
    max_L = int(pred_step.shape[1])
    by_t: dict[str, Any] = {}
    for t in range(1, max_L + 1):
        idx = [i for i, ex in enumerate(examples) if int(ex["L"]) >= t]
        if not idx:
            by_t[str(t)] = {
                "n": 0,
                "n_correct_xt": 0,
                "acc_vs_xt": None,
                "n_correct_final": 0,
                "acc_vs_final": None,
            }
            continue
        preds = pred_step[idx, t - 1]
        true_xt = np.asarray([int(examples[i]["trajectory"][t - 1]) for i in idx], dtype=np.int64)
        finals = np.asarray([int(examples[i]["answer"]) for i in idx], dtype=np.int64)
        by_t[str(t)] = {
            "n": int(len(idx)),
            "n_correct_xt": int((preds == true_xt).sum()),
            "acc_vs_xt": float((preds == true_xt).mean()),
            "n_correct_final": int((preds == finals).sum()),
            "acc_vs_final": float((preds == finals).mean()),
        }
    final_preds = np.asarray(
        [int(pred_step[i, int(ex["L"]) - 1]) for i, ex in enumerate(examples)], dtype=np.int64
    )
    return {"by_t": by_t, "max_t": max_L, "final_preds": final_preds}


@torch.no_grad()
def generate_cot(
    model,
    examples: list[dict[str, Any]],
    budget: int,
    *,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Greedy constrained CoT decoding under trace-token budget ``T=budget``.

    At each trace step the allowed tokens are ``ELEM(0..7) + ANSWER_MARK``.
    Emitting ANSWER_MARK voluntarily stops the trace and goes to the final
    answer; if T trace tokens are produced without a marker, ANSWER_MARK is
    force-appended.  The final answer is one ELEM token from ``ELEM_IDS``.
    For T=0 the marker is forced immediately.  Note: unlike Phase 2, D4 has no
    separate trace token alphabet: trace tokens and final answer are both ELEM.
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

    preds = np.zeros(N, dtype=np.int64)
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
        prompt_lens = [len(s) for s in seqs]
        row_trace: list[list[int]] = [[] for _ in range(B)]
        row_marker = np.zeros(B, dtype=bool)
        row_forced = np.zeros(B, dtype=bool)

        if budget > 0:
            active = list(range(B))
            step = 0
            while active and step < budget:
                active_seqs = [seqs[i] for i in active]
                logits = _last_logits(model, active_seqs, fixed_steps=None, device=device)
                nxt = _constrained_argmax(logits, TRACE_ALLOWED)
                nxt_list = nxt.detach().cpu().tolist()
                new_active: list[int] = []
                for pos, i in enumerate(active):
                    tok = int(nxt_list[pos])
                    seqs[i].append(tok)
                    if tok == ANSWER_MARK:
                        row_marker[i] = True
                        # voluntary marker: not part of emitted trace tokens
                    else:
                        row_trace[i].append(tok - ELEM_BASE)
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

        logits = _last_logits(model, seqs, fixed_steps=None, device=device)
        nxt = _constrained_argmax(logits, ELEM_IDS)
        toks = nxt.detach().cpu().numpy().astype(np.int64)
        for i in range(B):
            row = start + i
            final_tok = int(toks[i])
            final_tokens[row] = final_tok
            preds[row] = final_tok - ELEM_BASE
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
        "predictions": preds,
        "final_tokens": final_tokens,
        "trace_tokens": trace_tokens,  # emitted ELEM element ids 0..7
        "trace_len": trace_len,
        "marker_emitted": marker_emitted,
        "forced_marker": forced_marker,
        "no_cache_flops": no_cache,
        "kv_cache_flops": kv_cache,
        "budget": budget,
        "depth": depth,
    }


def evaluate_cot_outputs(examples: list[dict[str, Any]], out: dict[str, Any]) -> dict[str, Any]:
    """Score CoT outputs: final accuracy, trace prefix/step accuracy, early-exit stats."""
    N = len(examples)
    budget = int(out["budget"])
    final_correct = np.zeros(N, dtype=bool)
    prefix_exact = np.zeros(N, dtype=bool)
    full_exact = np.zeros(N, dtype=bool)
    early_marker = np.zeros(N, dtype=bool)
    oracle_prefix_equals_final = np.zeros(N, dtype=bool)
    step_correct = np.zeros(N, dtype=np.int64)
    steps_emitted = np.zeros(N, dtype=np.int64)
    step_fraction = np.full(N, np.nan, dtype=np.float64)
    Ls = np.zeros(N, dtype=np.int64)
    max_trace = max([len(t) for t in out["trace_tokens"]] + [0])
    trace_padded = np.full((N, max_trace), -1, dtype=np.int16)

    for i, ex in enumerate(examples):
        L = int(ex["L"])
        Ls[i] = L
        true_traj = [int(v) for v in ex["trajectory"]]  # x_1..x_L
        true_trace = true_traj[:-1]  # x_1..x_{L-1}
        true_final = int(ex["answer"])
        emitted = [int(t) for t in out["trace_tokens"][i]]
        if any(not 0 <= v < 8 for v in emitted):
            raise AssertionError("non-ELEM value in emitted trace")
        ell = len(emitted)
        steps_emitted[i] = ell
        if ell > 0:
            trace_padded[i, :ell] = np.asarray(emitted, dtype=np.int16)
        n_cmp = min(ell, len(true_trace))
        correct_steps = sum(1 for j in range(n_cmp) if emitted[j] == true_trace[j])
        step_correct[i] = correct_steps
        prefix_exact[i] = bool(ell <= len(true_trace) and emitted == true_trace[:ell])
        full_exact[i] = bool(ell == len(true_trace) and emitted == true_trace)
        if ell > 0:
            step_fraction[i] = correct_steps / float(ell)
        final_correct[i] = int(out["predictions"][i]) == true_final
        early_marker[i] = bool(out["marker_emitted"][i]) and ell < L - 1
        # Oracle product of the emitted-prefix length: x_ell (x_0 = identity); defined for ell <= L.
        if ell < L - 1:
            x_ell = 0 if ell == 0 else true_traj[ell - 1]
            oracle_prefix_equals_final[i] = bool(x_ell == true_final)

    def _metrics(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        nonempty = mask & (steps_emitted > 0)
        early = mask & early_marker
        total_steps = int(steps_emitted[mask].sum())
        total_correct = int(step_correct[mask].sum())
        m: dict[str, Any] = {
            "n": n,
            "final_accuracy": float(final_correct[mask].mean()),
            "mean_trace_len": float(out["trace_len"][mask].mean()),
            "marker_emitted_rate": float(out["marker_emitted"][mask].mean()),
            "forced_marker_rate": float(out["forced_marker"][mask].mean()),
            "early_marker_rate": float(early_marker[mask].mean()),
            "trace_prefix_exact_rate": float(prefix_exact[mask].mean()),
            "trace_prefix_exact_nonempty_rate": float(prefix_exact[nonempty].mean()) if nonempty.any() else None,
            "trace_full_exact_rate": float(full_exact[mask].mean()),
            "trace_step_accuracy_micro": float(total_correct / total_steps) if total_steps > 0 else None,
            "trace_step_fraction_mean_nonempty": float(np.nanmean(step_fraction[nonempty]))
            if nonempty.any()
            else None,
            "mean_steps_correct": float(step_correct[mask].mean()),
            "mean_steps_emitted": float(steps_emitted[mask].mean()),
        }
        if early.any():
            m["early_marker_final_accuracy"] = float(final_correct[early].mean())
            m["early_marker_oracle_prefix_equals_final_rate"] = float(
                oracle_prefix_equals_final[early].mean()
            )
            m["early_marker_mean_trace_len"] = float(out["trace_len"][early].mean())
        else:
            m["early_marker_final_accuracy"] = None
            m["early_marker_oracle_prefix_equals_final_rate"] = None
            m["early_marker_mean_trace_len"] = None
        return m

    overall = _metrics(np.ones(N, dtype=bool))
    by_L: dict[str, Any] = {}
    for L in sorted(set(Ls.tolist())):
        by_L[str(int(L))] = _metrics(Ls == L)

    row = {
        "budget": budget,
        "n": N,
        "overall": overall,
        "by_L": by_L,
        "cost": {
            "no_kv_cache_actual": float(out["no_cache_flops"].mean()),
            "kv_cache_optimistic_hypothetical": float(out["kv_cache_flops"].mean()),
            "no_kv_cache_total": float(out["no_cache_flops"].sum()),
            "kv_cache_total": float(out["kv_cache_flops"].sum()),
            "flop_convention": "analytic matmul FLOPs (phase2.core.costs); KV-cache is hypothetical, not implemented",
        },
        "marker_emitted_total": int(np.asarray(out["marker_emitted"]).sum()),
        "forced_marker_total": int(np.asarray(out["forced_marker"]).sum()),
    }
    per_example = {
        "final_correct": final_correct,
        "final_pred": np.asarray(out["predictions"], dtype=np.int64),
        "final_tokens": np.asarray(out["final_tokens"], dtype=np.int64),
        "trace_len": np.asarray(out["trace_len"], dtype=np.int64),
        "marker_emitted": np.asarray(out["marker_emitted"], dtype=bool),
        "forced_marker": np.asarray(out["forced_marker"], dtype=bool),
        "early_marker": early_marker,
        "oracle_prefix_equals_final": oracle_prefix_equals_final,
        "trace_prefix_exact": prefix_exact,
        "trace_full_exact": full_exact,
        "trace_step_correct": step_correct,
        "trace_steps_emitted": steps_emitted,
        "trace_step_fraction": step_fraction,
        "trace_tokens_padded": trace_padded,
    }
    return {"row": row, "per_example": per_example}
