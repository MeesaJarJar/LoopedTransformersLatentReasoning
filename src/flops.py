"""Analytic inference FLOPs for the manual tiny Transformer.

Conventions
-----------
* One multiply-add = 2 FLOPs.
* For one forward pass over S tokens with L effective blocks (loops for the
  looped model, layers for the standard model), counting every matmul the
  actual forward executes:
    - QKV projection:              6 * S * d^2
    - attention scores q @ k^T:    2 * S^2 * d
    - attention weighted sum:      2 * S^2 * d
    - output projection:           2 * S * d^2
    - FFN (two linears):           4 * S * d * d_ff
    - LM head (all S positions):   2 * S * d * vocab
  Per block: 8*S*d^2 + 4*S^2*d + 4*S*d*d_ff.  The head is applied once.
* Embeddings, LayerNorm, softmax, GELU, dropout and bias adds are excluded.
* Generation is evaluated without a KV cache: G generated tokens require G
  forward calls on growing contexts (this is what src.tasks_* actually run).
  Per-example FLOPs count logical (unbatched, unpadded) forward calls so batch
  padding does not inflate one example's cost.
"""

from __future__ import annotations

from typing import Any, Iterable

from .models import ModelSpec


def block_forward_flops(seq_len: int, d_model: int, d_ff: int) -> int:
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    s = int(seq_len)
    d = int(d_model)
    ff = int(d_ff)
    projections = 8 * s * d * d
    attention = 4 * s * s * d
    ffn = 4 * s * d * ff
    return int(projections + attention + ffn)


def forward_flops(seq_len: int, num_blocks: int, spec: ModelSpec | dict[str, Any]) -> int:
    """FLOPs of one full causal forward pass over ``seq_len`` tokens."""
    if isinstance(spec, ModelSpec):
        d = spec.d_model
        ff = spec.d_ff
        vocab = spec.vocab_size
    else:
        d = int(spec["d_model"])
        ff = int(spec["d_ff"])
        vocab = int(spec["vocab_size"])
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1")
    s = int(seq_len)
    if s < 1:
        raise ValueError("seq_len must be >= 1")
    return int(num_blocks * block_forward_flops(s, d, ff) + 2 * s * d * vocab)


def model_forward_flops(seq_len: int, model) -> int:
    """Convenience wrapper for an instantiated model."""
    return forward_flops(seq_len, model.num_blocks, model.spec)


def generation_flops(context_lengths: Iterable[int], model) -> list[int]:
    """FLOPs for an unbatched generation path given the context length of each forward call.

    For a direct 6-token answer from a 17-token prompt, pass
    ``range(17, 23)``. For a cached-KV path this would differ; this project
    deliberately runs and counts the no-cache path.
    """
    spec = model.spec
    blocks = model.num_blocks
    return [forward_flops(int(s), blocks, spec) for s in context_lengths]


def direct_generation_flops(prompt_len: int, n_generated: int, model) -> list[int]:
    """Context lengths of the forward calls for direct constrained decoding."""
    p = int(prompt_len)
    g = int(n_generated)
    if p < 1 or g < 1:
        return []
    return [model_forward_flops(s, model) for s in range(p, p + g)]
