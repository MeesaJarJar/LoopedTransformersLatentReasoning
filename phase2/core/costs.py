"""Analytic inference FLOPs for Phase 2: no-KV-cache (actual) and KV-cache (hypothetical).

Conventions
-----------
* One multiply-add = 2 FLOPs.
* Only matmuls are counted: QKV projection, attention scores q @ k^T,
  attention weighted sum, output projection, FFN (two linears) and LM head.
  Embeddings (token / sinusoidal), LayerNorm, softmax, GELU, dropout, bias
  adds and sampling overhead are excluded, matching Phase 1.
* ``block_forward_flops(S, d, ff)`` is one block over S tokens in one full
  causal forward call::

      8*S*d^2 + 4*S^2*d + 4*S*d*d_ff

  (QKV 6Sd^2 + output projection 2Sd^2; scores 2S^2d + weighted sum 2S^2d;
  FFN 4*S*d*ff).
* ``forward_flops(S, L, spec)`` is one full forward call over S tokens with L
  block passes plus the LM head over all S positions (``2*S*d*vocab``). This is
  what the actual no-cache generation code executes: every call runs all blocks
  over the whole growing context and computes logits at every position.

Cost kinds
----------
1. ``no_cache_flops`` (``cost_kind = "no_kv_cache_actual"``): matches the actual
   no-KV-cache decoding path implemented in ``phase2.core.generate``.
   Direct decoding is a single forward call at prompt length P. CoT decoding is
   one forward call per trace step on the growing context, plus one forward call
   on prompt + trace + marker to sample the final VALUE token.
2. ``kv_cache_flops`` (``cost_kind = "kv_cache_optimistic_hypothetical"``): an
   analytic, *not implemented* sensitivity analysis for an optimistic KV-cached
   decoder. Conventions:
     - Prefill processes all P prompt tokens through every block with causal
       attention (``block_forward_flops(P) * L``). The LM head is evaluated only
       at the last prompt position and only if a sampling decision is made from
       it (i.e. when trace budget > 0); no head is charged otherwise.
     - Each incremental decoding step processes one token with projections/FFN
       (``8*d^2 + 4*d*d_ff``) and attention over the current cache of length
       ``context_len`` (``4*context_len*d``), i.e.
       ``incremental_block_flops(context_len, d, ff) = 8*d^2 + 4*context_len*d + 4*d*d_ff``.
       The LM head is charged only at positions from which a token is sampled.
     - Forced tokens still extend the context and are processed as context: a
       forced ANSWER_MARK is processed as an incremental token (blocks) before
       sampling the final VALUE token, even though no logits were used to
       choose it. Likewise, after the last allowed trace token at budget T (when
       the marker will be forced), that last trace token is processed for its
       KV cache without a head evaluation.
     - The final emitted VALUE token is not fed back (generation ends).
"""

from __future__ import annotations

from typing import Any

from .models import ModelSpec

COST_KIND_NO_CACHE = "no_kv_cache_actual"
COST_KIND_KV_CACHE = "kv_cache_optimistic_hypothetical"
COST_CONVENTIONS = {
    "flop_convention": "1 multiply-add = 2 FLOPs; matmuls only (QKV, attention scores, attention weighted sum, output proj, FFN, LM head)",
    "excluded": "embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout, bias adds, sampling",
    "no_cache": "matches actual no-cache generation: every forward call runs all blocks over the full growing context and the head over all positions",
    "kv_cache_hypothetical": (
        "not implemented at runtime: prefill counts all prompt tokens through all blocks plus a last-position head only when "
        "a token is sampled from prefill (trace budget > 0); every incremental step counts per-token projections/FFN + attention "
        "over the current cache; head only at positions sampled from; forced/emitted tokens extend the cache and are processed "
        "as context; final emitted answer token is not processed"
    ),
    "direct": "single forward call at prompt length P (no generated token is fed back; the one-token answer ends decoding)",
}


def _spec_fields(spec: ModelSpec | dict[str, Any]) -> tuple[int, int, int]:
    if isinstance(spec, ModelSpec):
        return int(spec.d_model), int(spec.d_ff), int(spec.vocab_size)
    return int(spec["d_model"]), int(spec["d_ff"]), int(spec["vocab_size"])


def block_forward_flops(seq_len: int, d_model: int, d_ff: int) -> int:
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    s = int(seq_len)
    d = int(d_model)
    ff = int(d_ff)
    return int(8 * s * d * d + 4 * s * s * d + 4 * s * d * ff)


def incremental_block_flops(context_len: int, d_model: int, d_ff: int) -> int:
    """One token through one block with a KV cache of total length ``context_len``.

    ``context_len`` is the sequence length including the new token, i.e. the
    number of keys attended to at this step (>= 1).
    """
    if context_len < 1:
        raise ValueError("context_len must be >= 1")
    n = int(context_len)
    d = int(d_model)
    ff = int(d_ff)
    return int(8 * d * d + 4 * n * d + 4 * d * ff)


def head_flops_one_position(d_model: int, vocab_size: int) -> int:
    return int(2 * int(d_model) * int(vocab_size))


def forward_flops(seq_len: int, num_blocks: int, spec: ModelSpec | dict[str, Any]) -> int:
    """FLOPs of one full no-cache forward call over ``seq_len`` tokens."""
    d, ff, vocab = _spec_fields(spec)
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1")
    s = int(seq_len)
    if s < 1:
        raise ValueError("seq_len must be >= 1")
    return int(int(num_blocks) * block_forward_flops(s, d, ff) + 2 * s * d * vocab)


def model_forward_flops(seq_len: int, model) -> int:
    return forward_flops(seq_len, model.num_blocks, model.spec)


def direct_inference_costs(prompt_len: int, num_blocks: int, spec: ModelSpec | dict[str, Any]) -> dict[str, int]:
    """Both cost kinds for one direct-answer example."""
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1")
    p = int(prompt_len)
    if p < 1:
        raise ValueError("prompt_len must be >= 1")
    d, ff, vocab = _spec_fields(spec)
    no_cache = forward_flops(p, num_blocks, spec)
    kv_cache = int(num_blocks * block_forward_flops(p, d, ff) + head_flops_one_position(d, vocab))
    return {"no_cache_flops": int(no_cache), "kv_cache_flops": int(kv_cache)}


def cot_inference_costs(
    prompt_len: int,
    num_blocks: int,
    spec: ModelSpec | dict[str, Any],
    trace_len: int,
    marker_emitted: bool,
    budget: int,
) -> dict[str, int]:
    """Both cost kinds for one realized CoT example path.

    ``trace_len`` is the number of trace VALUE tokens emitted before the answer
    marker. If ``marker_emitted`` is True, the model chose ANSWER_MARK
    voluntarily at trace step ``trace_len`` (so ``trace_len < budget``);
    otherwise ANSWER_MARK was forced at the budget cutoff (``trace_len == budget``).
    """
    p = int(prompt_len)
    t = int(trace_len)
    budget = int(budget)
    if p < 1:
        raise ValueError("prompt_len must be >= 1")
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if t < 0 or t > budget:
        raise ValueError(f"trace_len={t} must be in [0, budget={budget}]")
    if marker_emitted:
        if t >= budget:
            raise ValueError("emitted marker requires trace_len < budget")
        if budget == 0:
            raise ValueError("budget=0 always forces the marker")
    else:
        if t != budget:
            raise ValueError("forced marker requires trace_len == budget")
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1")
    d, ff, vocab = _spec_fields(spec)
    head1 = head_flops_one_position(d, vocab)

    # --- no KV cache (actual path) ---
    if marker_emitted:
        call_lengths = [p + s for s in range(t + 1)]  # last call predicts ANSWER_MARK
    else:
        call_lengths = [p + s for s in range(t)]  # forced marker: no call predicts it
    call_lengths.append(p + t + 1)  # final VALUE sampled with marker in context
    no_cache = int(sum(forward_flops(s, num_blocks, spec) for s in call_lengths))

    # --- optimistic KV cache (hypothetical) ---
    kv = int(num_blocks * block_forward_flops(p, d, ff))
    if budget > 0:
        kv += head1  # head at last prompt position samples first trace decision
    for s in range(t):
        # Trace token s is processed at total context length p + s + 1.
        kv += int(num_blocks * incremental_block_flops(p + s + 1, d, ff))
        if marker_emitted or s < t - 1:
            kv += head1
    # Marker (emitted or forced) is always processed as context; head samples final VALUE.
    kv += int(num_blocks * incremental_block_flops(p + t + 1, d, ff)) + head1

    if kv > no_cache:
        raise AssertionError(f"cached FLOPs exceeded no-cache FLOPs: {kv} > {no_cache}")
    return {
        "no_cache_flops": int(no_cache),
        "kv_cache_flops": int(kv),
        "no_cache_forward_calls": len(call_lengths),
    }


def cost_row_fields(no_cache_values, kv_cache_values) -> dict[str, Any]:
    """Summarize per-example cost arrays into row fields."""
    import numpy as np

    nc = np.asarray(no_cache_values, dtype=np.float64)
    kv = np.asarray(kv_cache_values, dtype=np.float64)
    return {
        "cost_kind_no_cache": COST_KIND_NO_CACHE,
        "cost_kind_kv_cache": COST_KIND_KV_CACHE,
        "mean_no_cache_flops": float(nc.mean()) if nc.size else None,
        "mean_kv_cache_flops": float(kv.mean()) if kv.size else None,
        "total_no_cache_flops": float(nc.sum()) if nc.size else None,
        "total_kv_cache_flops": float(kv.sum()) if kv.size else None,
    }
