"""Real KV-cached greedy decoding for the Phase 2 standard (CoT) Transformers.

The implementation is deliberately self-contained (it only imports the Phase 2
model/task/cost definitions) and is written for inference, batch size 1, greedy
decoding.  It mirrors ``phase2.core.generate.generate_cot`` for the standard
Transformer used by the Phase 2 CoT baseline (``cot_l2``: 2 layers, d_model=64,
4 heads, d_ff=128, fixed sinusoidal positional encodings, untied LM head).

Cache design
------------
* One preallocated key tensor and one value tensor per Transformer block,
  shape ``(batch, n_heads, max_seq_len, head_dim)`` (float32, same dtype as the
  model).  Preallocation avoids per-step ``torch.cat`` copies and makes the
  memory footprint explicit: 2 (K/V) * n_layers * n_heads * max_seq_len *
  head_dim * 4 bytes, for cot_l2 = 2*2*4*48*16*4 = 49,152 bytes per stream
  (batch=1).
* Prefill runs the prompt once through every block, writing K/V for positions
  ``0..P-1``.  Only the last-position hidden state is sent through ``ln_f`` and
  the LM head when a sampling decision is needed from prefill (budget > 0).
* Each incremental step embeds one token with the sinusoidal encoding for its
  absolute position ``cache.length``, projects Q/K/V, writes the new K/V at that
  position, attends over cache positions ``0..length`` with no future mask
  (there is only one query position), and runs the FFN/residual updates.  Only
  the last position goes through ``ln_f`` and the LM head if logits are needed.
* No padding / attention mask is needed for single-stream decoding: every cached
  position is a real token.  Position indices are absolute and never reset.
* ``cache.reset()`` only sets ``length = 0``; old values beyond the new length
  are never read and are overwritten before use.

Protocol (identical to ``phase2.core.generate.generate_cot``)
--------------------------------------------------------------
At each trace step choose greedily from
``TRACE_ALLOWED = VALUE(0..5) + (ANSWER_MARK,)``.  If ``ANSWER_MARK`` is chosen
voluntarily, decoding stops tracing, the marker is processed through the model,
and the final token is chosen from ``VALUE_IDS``.  If ``T`` trace tokens have
been emitted without a marker, ``ANSWER_MARK`` is forced: the last trace token
still extends the KV cache (without a head evaluation), then the forced marker
is processed and the final token is chosen from ``VALUE_IDS``.  For ``T = 0``
the marker is forced immediately after prompt prefill (no prefill logits/head
are needed).  The emitted final VALUE token is never fed back.

Context limit
-------------
``StandardTransformer.embed`` rejects any forward with length > ``max_seq_len``
(48 for the official checkpoints).  ``generate_cot`` enforces the conservative
preflight guard ``max_prompt + budget + 1 <= max_seq_len``.  The cached decoder
can enforce that guard (``strict_context_guard=True``, default) or the dynamic
version (``strict_context_guard=False``) that only requires the *actual*
decoded context (prompt + emitted trace + marker) to fit within
``max_seq_len``.  The dynamic mode is used only for T=32/64, where the Phase 2
preflight guard rejects every full split even though voluntary markers usually
stop generation far before the context limit.  Examples whose actual decode
would exceed the context limit are flagged as overflow and excluded when
``allow_overflow_skip=True``.  For every budget accepted by Phase 2
(``max_prompt + budget + 1 <= max_seq_len``) the strict guard and protocol match
``generate_cot``; greedy outputs match 89,985/89,986 exactly in full verification
(tie-aware 100% counting the single diagnosed float32 near-tie argmax flip; logits
allclose within 1e-5; max abs logit diff order 1e-6-1e-5).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase2.core.costs import cot_inference_costs  # noqa: E402
from phase2.core.models import sinusoidal_encoding  # noqa: E402
from phase2.core.tasks import ANSWER_MARK, TRACE_ALLOWED, VALUE_BASE, VALUE_IDS  # noqa: E402


class ContextLimitExceeded(RuntimeError):
    """Raised when the actual decoded context would exceed model.spec.max_seq_len."""


def choose_tokens_greedy(logits: torch.Tensor, allowed: Sequence[int]) -> torch.Tensor:
    """Greedy argmax over ``allowed`` token ids.

    This is a copy of the temperature<=0 branch of
    ``phase2.core.generate._choose_tokens`` (masked full-vocab argmax, so ties
    are broken by lowest token id in vocabulary order, matching Phase 2).
    ``logits`` has shape ``(B, vocab_size)``; returns ``(B,)`` long tensor.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D, got shape {tuple(logits.shape)}")
    masked = torch.full_like(logits, float("-inf"))
    allowed_t = torch.as_tensor(list(allowed), dtype=torch.long, device=logits.device)
    masked[:, allowed_t] = logits[:, allowed_t]
    return masked.argmax(dim=-1)


@dataclass
class KVCache:
    """Per-layer preallocated key/value cache for one stream (or a batch)."""

    n_layers: int
    n_heads: int
    head_dim: int
    max_len: int
    batch_size: int = 1
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    dtype: torch.dtype = torch.float32
    length: int = 0
    keys: list[torch.Tensor] = field(init=False, repr=False)
    values: list[torch.Tensor] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self.keys = [self._empty() for _ in range(self.n_layers)]
        self.values = [self._empty() for _ in range(self.n_layers)]

    def _empty(self) -> torch.Tensor:
        return torch.zeros(
            (self.batch_size, self.n_heads, self.max_len, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )

    def reset(self, batch_size: int | None = None) -> None:
        if batch_size is not None and int(batch_size) != self.batch_size:
            self.batch_size = int(batch_size)
            self.keys = [self._empty() for _ in range(self.n_layers)]
            self.values = [self._empty() for _ in range(self.n_layers)]
        self.length = 0

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.keys) + sum(
            t.numel() * t.element_size() for t in self.values
        )


class KVCachedStandardTransformer:
    """Incremental prefill + decode wrapper around a Phase 2 StandardTransformer."""

    def __init__(self, model: torch.nn.Module, *, device: torch.device | str | None = None, batch_size: int = 1) -> None:
        spec = getattr(model, "spec", None)
        if spec is None or getattr(spec, "variant", None) != "standard":
            raise TypeError(
                "KVCachedStandardTransformer requires a standard-variant model "
                "(Phase 2 StandardTransformer, e.g. cot_l2); looped models use a shared block and are not wrapped here"
            )
        if device is not None:
            model = model.to(torch.device(device))
        self.model = model.eval()
        self.spec = spec
        try:
            self.device = next(self.model.parameters()).device
        except StopIteration:  # pragma: no cover - models always have parameters
            self.device = torch.device("cpu")
        self.dtype = self.model.token_emb.weight.dtype
        self.d_model = int(spec.d_model)
        self.n_heads = int(spec.n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.n_layers = len(self.model.blocks)
        self.max_len = int(spec.max_seq_len)
        self.cache = KVCache(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            max_len=self.max_len,
            batch_size=int(batch_size),
            device=self.device,
            dtype=self.dtype,
        )
        # Statistics for diagnostics (not used for control flow).
        self.prefill_calls = 0
        self.step_calls = 0
        self.head_calls = 0

    def reset(self, batch_size: int | None = None) -> "KVCachedStandardTransformer":
        self.cache.reset(batch_size)
        return self

    def reset_stats(self) -> None:
        self.prefill_calls = 0
        self.step_calls = 0
        self.head_calls = 0

    def _embed_single(self, token_ids: torch.Tensor, position: int) -> torch.Tensor:
        """Embed one token per batch row at absolute ``position`` -> (B, 1, D)."""
        tok = self.model.token_emb(token_ids)  # (B, D)
        pos = torch.tensor([int(position)], dtype=torch.long, device=tok.device)
        pe = sinusoidal_encoding(pos, self.d_model, device=tok.device, dtype=tok.dtype)[0]
        return (tok + pe.unsqueeze(0)).unsqueeze(1)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor | Sequence[int], *, need_last_logits: bool = True) -> torch.Tensor | None:
        """Run all prompt tokens through every block, filling the K/V cache.

        Returns last-position logits ``(B, V)`` when ``need_last_logits`` is
        True, otherwise None.  Causal attention over the prompt is identical to
        ``StandardTransformer.forward`` under eval mode.
        """
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(list(input_ids), dtype=torch.long)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 1-D or 2-D, got shape {tuple(input_ids.shape)}")
        input_ids = input_ids.to(device=self.device, dtype=torch.long)
        B, S = input_ids.shape
        if S < 1:
            raise ValueError("prefill requires at least one token")
        if S > self.max_len:
            raise ContextLimitExceeded(
                f"prompt length {S} exceeds max_seq_len {self.max_len}"
            )
        if B != self.cache.batch_size:
            self.reset(B)
        else:
            self.reset()

        x = self.model.embed(input_ids)  # (B, S, D), eval mode => no dropout
        causal = torch.ones((S, S), dtype=torch.bool, device=self.device).tril()
        mask = causal.view(1, 1, S, S)
        for layer_idx, block in enumerate(self.model.blocks):
            h = block.ln_1(x)
            qkv = block.attn.qkv(h)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            self.cache.keys[layer_idx][:, :, :S, :] = k
            self.cache.values[layer_idx][:, :, :S, :] = v
            att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            att = att.masked_fill(~mask, torch.finfo(att.dtype).min)
            att = F.softmax(att, dim=-1)
            y = torch.matmul(att, v)
            y = y.transpose(1, 2).contiguous().view(B, S, self.d_model)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.ln_2(x))
        self.cache.length = S
        self.prefill_calls += 1
        if not need_last_logits:
            return None
        self.head_calls += 1
        # ln_f is token-wise, so computing it on the last position is identical
        # to Phase 2's head over the whole sequence followed by slicing [:, -1].
        return self.model.head(self.model.ln_f(x[:, -1, :]))

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor | Sequence[int] | int, *, need_logits: bool = True) -> torch.Tensor | None:
        """Process one new token at position ``cache.length`` and extend the cache.

        ``need_logits=False`` skips ``ln_f`` + LM head (used for the last allowed
        trace token before a forced marker).  Returns ``(B, V)`` logits or None.
        """
        if isinstance(token_ids, (int, np.integer)):
            token_ids = torch.tensor([int(token_ids)], dtype=torch.long)
        elif not isinstance(token_ids, torch.Tensor):
            token_ids = torch.as_tensor(list(token_ids), dtype=torch.long)
        if token_ids.ndim == 2:
            if token_ids.shape[1] != 1:
                raise ValueError(f"step accepts one token per row, got shape {tuple(token_ids.shape)}")
            token_ids = token_ids[:, 0]
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must be scalar/1-D/2-D (B,1), got shape {tuple(token_ids.shape)}")
        token_ids = token_ids.to(device=self.device, dtype=torch.long)
        B = token_ids.shape[0]
        if B != self.cache.batch_size:
            raise ValueError(f"batch size {B} does not match cache batch_size {self.cache.batch_size}; call reset(B)")
        pos = int(self.cache.length)
        if pos >= self.max_len:
            raise ContextLimitExceeded(
                f"cannot process token at position {pos}: max_seq_len={self.max_len} reached"
            )
        x = self._embed_single(token_ids, pos)  # (B, 1, D)
        new_len = pos + 1
        for layer_idx, block in enumerate(self.model.blocks):
            h = block.ln_1(x)
            qkv = block.attn.qkv(h)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)  # (B,H,1,hd)
            k = k.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
            self.cache.keys[layer_idx][:, :, pos : pos + 1, :] = k
            self.cache.values[layer_idx][:, :, pos : pos + 1, :] = v
            k_all = self.cache.keys[layer_idx][:, :, :new_len, :]
            v_all = self.cache.values[layer_idx][:, :, :new_len, :]
            att = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale  # (B,H,1,new_len)
            att = F.softmax(att, dim=-1)
            y = torch.matmul(att, v_all)  # (B,H,1,hd)
            y = y.transpose(1, 2).contiguous().view(B, 1, self.d_model)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.ln_2(x))
        self.cache.length = new_len
        self.step_calls += 1
        if not need_logits:
            return None
        self.head_calls += 1
        return self.model.head(self.model.ln_f(x[:, 0, :]))


def decode_cot_example_cached(
    decoder: KVCachedStandardTransformer,
    prompt: Sequence[int],
    budget: int,
    *,
    record_logits: bool = False,
) -> dict[str, Any]:
    """Cached greedy CoT decoding for one example (no preflight context guard)."""
    prompt = [int(t) for t in prompt]
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if not prompt:
        raise ValueError("prompt must be non-empty")
    dev = decoder.device
    decoder.reset(1)
    trace: list[int] = []
    decisions: list[torch.Tensor] = []
    marker_emitted = False
    forced_marker = False

    if budget == 0:
        decoder.prefill(torch.as_tensor([prompt], dtype=torch.long, device=dev), need_last_logits=False)
        # Forced ANSWER_MARK is processed as context; its last-position logits
        # sample the final VALUE token.
        final_logits = decoder.step(ANSWER_MARK, need_logits=True)
        forced_marker = True
        assert decoder.cache.length == len(prompt) + 1
    else:
        cur_logits = decoder.prefill(
            torch.as_tensor([prompt], dtype=torch.long, device=dev), need_last_logits=True
        )
        assert cur_logits is not None
        step_idx = 0
        while True:
            if record_logits:
                decisions.append(cur_logits[0].detach().clone())
            tok = int(choose_tokens_greedy(cur_logits, TRACE_ALLOWED)[0].item())
            if tok == ANSWER_MARK:
                # Voluntary marker: process it and sample the answer.
                final_logits = decoder.step(tok, need_logits=True)
                marker_emitted = True
                break
            trace.append(tok)
            if step_idx == budget - 1:
                # Budget cutoff: last trace token extends KV without a head,
                # then the forced marker is processed and predicts the answer.
                decoder.step(tok, need_logits=False)
                final_logits = decoder.step(ANSWER_MARK, need_logits=True)
                forced_marker = True
                break
            cur_logits = decoder.step(tok, need_logits=True)
            step_idx += 1

    if record_logits:
        assert final_logits is not None
        decisions.append(final_logits[0].detach().clone())
    final_tok = int(choose_tokens_greedy(final_logits, VALUE_IDS)[0].item())
    trace_len = len(trace)
    assert marker_emitted != forced_marker
    if marker_emitted:
        assert trace_len < budget
    if forced_marker:
        assert trace_len == budget
    assert decoder.cache.length == len(prompt) + trace_len + 1
    costs = cot_inference_costs(len(prompt), decoder.n_layers, decoder.spec, trace_len, marker_emitted, budget)
    return {
        "final_token": final_tok,
        "prediction": final_tok - VALUE_BASE,
        "trace_tokens": trace,
        "trace_len": trace_len,
        "marker_emitted": marker_emitted,
        "forced_marker": forced_marker,
        "no_cache_flops": costs["no_cache_flops"],
        "kv_cache_flops": costs["kv_cache_flops"],
        "incremental_steps": (trace_len + 1) if budget > 0 or forced_marker else 0,
        "cache_len": decoder.cache.length,
        "decision_logits": decisions,
        "prefill_length": len(prompt),
    }


@torch.no_grad()
def generate_cot_cached(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    budget: int,
    *,
    device: torch.device | str = "cpu",
    strict_context_guard: bool = True,
    allow_overflow_skip: bool = False,
    record_logits: bool = False,
    decoder: KVCachedStandardTransformer | None = None,
) -> dict[str, Any]:
    """KV-cached greedy CoT generation for a list of examples (single stream).

    Output arrays/keys mirror ``phase2.core.generate.generate_cot`` for the
    common fields, plus cache diagnostics (``cached``, ``completed``,
    ``overflow``, ``incremental_steps``).  With ``strict_context_guard=True``
    (default) the Phase 2 preflight context check is enforced exactly.  With
    ``strict_context_guard=False``, only actual decoded contexts longer than
    ``spec.max_seq_len`` fail; they are skipped and flagged if
    ``allow_overflow_skip=True``.
    """
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if not examples:
        raise ValueError("no examples")
    if decoder is None:
        decoder = KVCachedStandardTransformer(model, device=device)
    else:
        decoder.model.eval()
        device = decoder.device
    spec = decoder.spec
    max_prompt = max(len(ex["prompt"]) for ex in examples)
    if strict_context_guard and max_prompt + budget + 1 > spec.max_seq_len:
        raise ValueError(
            f"budget {budget} needs context length {max_prompt + budget + 1} > max_seq_len {spec.max_seq_len}"
        )

    N = len(examples)
    final_tokens = np.full(N, -1, dtype=np.int64)
    predictions = np.full(N, -1, dtype=np.int64)
    trace_tokens: list[list[int]] = [[] for _ in range(N)]
    trace_len = np.zeros(N, dtype=np.int64)
    marker_emitted = np.zeros(N, dtype=bool)
    forced_marker = np.zeros(N, dtype=bool)
    no_cache = np.zeros(N, dtype=np.float64)
    kv_cache = np.zeros(N, dtype=np.float64)
    completed = np.ones(N, dtype=bool)
    overflow = np.zeros(N, dtype=bool)
    overflow_reason: list[str | None] = [None] * N
    incremental_steps = np.zeros(N, dtype=np.int64)
    decision_logits: list[list[torch.Tensor] | None] = [None] * N

    for i, ex in enumerate(examples):
        try:
            rec = decode_cot_example_cached(decoder, ex["prompt"], budget, record_logits=record_logits)
        except ContextLimitExceeded as exc:
            if not allow_overflow_skip:
                raise
            completed[i] = False
            overflow[i] = True
            overflow_reason[i] = str(exc)
            continue
        final_tokens[i] = int(rec["final_token"])
        predictions[i] = int(rec["prediction"])
        trace_tokens[i] = list(rec["trace_tokens"])
        trace_len[i] = int(rec["trace_len"])
        marker_emitted[i] = bool(rec["marker_emitted"])
        forced_marker[i] = bool(rec["forced_marker"])
        no_cache[i] = float(rec["no_cache_flops"])
        kv_cache[i] = float(rec["kv_cache_flops"])
        incremental_steps[i] = int(rec["incremental_steps"])
        if record_logits:
            decision_logits[i] = rec["decision_logits"]

    out: dict[str, Any] = {
        "predictions": predictions,
        "final_tokens": final_tokens,
        "trace_tokens": trace_tokens,
        "trace_len": trace_len,
        "marker_emitted": marker_emitted,
        "forced_marker": forced_marker,
        "no_cache_flops": no_cache,
        "kv_cache_flops": kv_cache,
        "budget": budget,
        "depth": decoder.n_layers,
        "temperature": 0.0,
        "cached": True,
        "completed": completed,
        "overflow": overflow,
        "overflow_reason": overflow_reason,
        "incremental_steps": incremental_steps,
    }
    if record_logits:
        out["decision_logits"] = decision_logits
    return out


@torch.no_grad()
def decode_cot_example_nocache(
    model: torch.nn.Module,
    prompt: Sequence[int],
    budget: int,
    *,
    device: torch.device | str = "cpu",
    record_logits: bool = False,
) -> dict[str, Any]:
    """Single-example no-cache CoT decoding, mirroring Phase 2's call pattern.

    This is intentionally a per-example mirror of
    ``phase2.core.generate.generate_cot(batch_size=1)`` *without* the upfront
    ``max_prompt + budget + 1`` preflight guard: a ContextLimitExceeded is
    raised only when a full forward actually needs > max_seq_len tokens.  For
    every budget accepted by the Phase 2 guard it produces the same tokens and
    the same forward-call pattern as Phase 2; it is used as the no-cache
    reference for T=32/64 relaxed-context validation and for decision-logit
    comparisons.
    """
    model = model.eval()
    dev = torch.device(device)
    prompt = [int(t) for t in prompt]
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if not prompt:
        raise ValueError("prompt must be non-empty")
    spec = model.spec
    max_len = int(spec.max_seq_len)

    def forward_last(seq: list[int]) -> torch.Tensor:
        if len(seq) > max_len:
            raise ContextLimitExceeded(
                f"actual context length {len(seq)} exceeds max_seq_len {max_len}"
            )
        ids = torch.as_tensor([seq], dtype=torch.long, device=dev)
        logits = model(ids)  # (1, S, V); batch=1, no padding needed
        return logits[:, -1, :]

    seq = list(prompt)
    trace: list[int] = []
    decisions: list[torch.Tensor] = []
    marker_emitted = False
    forced_marker = False
    forward_calls = 0
    if budget == 0:
        seq.append(ANSWER_MARK)
        final_logits = forward_last(seq)
        forward_calls += 1
        forced_marker = True
    else:
        cur_logits = forward_last(seq)
        forward_calls += 1
        step_idx = 0
        while True:
            if record_logits:
                decisions.append(cur_logits[0].detach().clone())
            tok = int(choose_tokens_greedy(cur_logits, TRACE_ALLOWED)[0].item())
            if tok == ANSWER_MARK:
                seq.append(tok)
                final_logits = forward_last(seq)
                forward_calls += 1
                marker_emitted = True
                break
            trace.append(tok)
            seq.append(tok)
            if step_idx == budget - 1:
                seq.append(ANSWER_MARK)
                final_logits = forward_last(seq)
                forward_calls += 1
                forced_marker = True
                break
            cur_logits = forward_last(seq)
            forward_calls += 1
            step_idx += 1
    if record_logits:
        decisions.append(final_logits[0].detach().clone())
    final_tok = int(choose_tokens_greedy(final_logits, VALUE_IDS)[0].item())
    trace_len = len(trace)
    assert marker_emitted != forced_marker
    if marker_emitted:
        assert trace_len < budget
    if forced_marker:
        assert trace_len == budget
    costs = cot_inference_costs(len(prompt), int(model.num_blocks), spec, trace_len, marker_emitted, budget)
    return {
        "final_token": final_tok,
        "prediction": final_tok - VALUE_BASE,
        "trace_tokens": trace,
        "trace_len": trace_len,
        "marker_emitted": marker_emitted,
        "forced_marker": forced_marker,
        "no_cache_flops": costs["no_cache_flops"],
        "kv_cache_flops": costs["kv_cache_flops"],
        "forward_calls": forward_calls,
        "no_cache_forward_calls": costs["no_cache_forward_calls"],
        "decision_logits": decisions,
        "context_len": len(seq),
    }


@torch.no_grad()
def generate_cot_nocache_relaxed(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    budget: int,
    *,
    device: torch.device | str = "cpu",
    allow_overflow_skip: bool = True,
    record_logits: bool = False,
) -> dict[str, Any]:
    """Per-example no-cache CoT generation with the dynamic context check.

    Used only as the T=32/64 reference where the strict Phase 2 preflight guard
    rejects all full splits.  Output schema mirrors ``generate_cot_cached``.
    """
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if not examples:
        raise ValueError("no examples")
    model = model.to(torch.device(device)).eval()
    spec = model.spec
    N = len(examples)
    final_tokens = np.full(N, -1, dtype=np.int64)
    predictions = np.full(N, -1, dtype=np.int64)
    trace_tokens: list[list[int]] = [[] for _ in range(N)]
    trace_len = np.zeros(N, dtype=np.int64)
    marker_emitted = np.zeros(N, dtype=bool)
    forced_marker = np.zeros(N, dtype=bool)
    no_cache = np.zeros(N, dtype=np.float64)
    kv_cache = np.zeros(N, dtype=np.float64)
    completed = np.ones(N, dtype=bool)
    overflow = np.zeros(N, dtype=bool)
    overflow_reason: list[str | None] = [None] * N
    forward_calls = np.zeros(N, dtype=np.int64)
    decision_logits: list[list[torch.Tensor] | None] = [None] * N
    for i, ex in enumerate(examples):
        try:
            rec = decode_cot_example_nocache(
                model, ex["prompt"], budget, device=device, record_logits=record_logits
            )
        except ContextLimitExceeded as exc:
            if not allow_overflow_skip:
                raise
            completed[i] = False
            overflow[i] = True
            overflow_reason[i] = str(exc)
            continue
        final_tokens[i] = int(rec["final_token"])
        predictions[i] = int(rec["prediction"])
        trace_tokens[i] = list(rec["trace_tokens"])
        trace_len[i] = int(rec["trace_len"])
        marker_emitted[i] = bool(rec["marker_emitted"])
        forced_marker[i] = bool(rec["forced_marker"])
        no_cache[i] = float(rec["no_cache_flops"])
        kv_cache[i] = float(rec["kv_cache_flops"])
        forward_calls[i] = int(rec["forward_calls"])
        if record_logits:
            decision_logits[i] = rec["decision_logits"]
    out: dict[str, Any] = {
        "predictions": predictions,
        "final_tokens": final_tokens,
        "trace_tokens": trace_tokens,
        "trace_len": trace_len,
        "marker_emitted": marker_emitted,
        "forced_marker": forced_marker,
        "no_cache_flops": no_cache,
        "kv_cache_flops": kv_cache,
        "budget": budget,
        "depth": int(model.num_blocks),
        "temperature": 0.0,
        "cached": False,
        "completed": completed,
        "overflow": overflow,
        "overflow_reason": overflow_reason,
        "forward_calls": forward_calls,
    }
    if record_logits:
        out["decision_logits"] = decision_logits
    return out


def compare_logits_cached_vs_nocache(
    model: torch.nn.Module,
    prompt: Sequence[int],
    budget: int,
    *,
    device: torch.device | str = "cpu",
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> dict[str, Any]:
    """Compare cached vs per-example no-cache logits at every decision point.

    Returns max absolute difference, whether all entries are close, agreement
    of greedy choices at each decision point, and whether final outputs match.
    """
    dev = torch.device(device)
    cached = KVCachedStandardTransformer(model, device=dev)
    cached_rec = decode_cot_example_cached(cached, prompt, budget, record_logits=True)
    ref_rec = decode_cot_example_nocache(model, prompt, budget, device=dev, record_logits=True)
    c_logits = cached_rec["decision_logits"]
    r_logits = ref_rec["decision_logits"]
    if len(c_logits) != len(r_logits):
        raise AssertionError(f"decision count mismatch: cached={len(c_logits)} no-cache={len(r_logits)}")
    max_abs = 0.0
    mean_abs = 0.0
    total = 0
    all_close = True
    argmax_equal = True
    per_decision = []
    for j, (cl, rl) in enumerate(zip(c_logits, r_logits)):
        diff = (cl - rl).abs()
        dmax = float(diff.max().item())
        dmean = float(diff.mean().item())
        max_abs = max(max_abs, dmax)
        mean_abs += dmean
        total += 1
        close = bool(torch.allclose(cl.float(), rl.float(), atol=float(atol), rtol=float(rtol)))
        all_close = all_close and close
        amax_c = int(cl.argmax().item())
        amax_r = int(rl.argmax().item())
        argmax_equal = argmax_equal and (amax_c == amax_r)
        per_decision.append({"decision": j, "max_abs_diff": dmax, "mean_abs_diff": dmean, "allclose": close, "argmax_equal": amax_c == amax_r})
    mean_abs = mean_abs / max(1, total)
    # Also compare prefill last-position logits (even when budget=0, where the
    # cached path skips the prefill head in normal decoding).
    cached.reset(1)
    c_prefill = cached.prefill(torch.as_tensor([list(prompt)], dtype=torch.long, device=dev), need_last_logits=True)
    with torch.no_grad():
        r_prefill = model(torch.as_tensor([list(prompt)], dtype=torch.long, device=dev))[:, -1, :]
    prefill_max_abs = float((c_prefill - r_prefill).abs().max().item())
    prefill_close = bool(torch.allclose(c_prefill.float(), r_prefill.float(), atol=float(atol), rtol=float(rtol)))
    outputs_match = (
        cached_rec["prediction"] == ref_rec["prediction"]
        and cached_rec["trace_tokens"] == ref_rec["trace_tokens"]
        and cached_rec["trace_len"] == ref_rec["trace_len"]
        and cached_rec["marker_emitted"] == ref_rec["marker_emitted"]
        and cached_rec["forced_marker"] == ref_rec["forced_marker"]
        and cached_rec["no_cache_flops"] == ref_rec["no_cache_flops"]
        and cached_rec["kv_cache_flops"] == ref_rec["kv_cache_flops"]
    )
    return {
        "budget": int(budget),
        "n_decisions": total,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "allclose": all_close,
        "argmax_equal": argmax_equal,
        "atol": float(atol),
        "rtol": float(rtol),
        "prefill_max_abs_diff": prefill_max_abs,
        "prefill_allclose": prefill_close,
        "outputs_match": bool(outputs_match),
        "cached_trace_len": int(cached_rec["trace_len"]),
        "nocache_trace_len": int(ref_rec["trace_len"]),
        "cached_marker_emitted": bool(cached_rec["marker_emitted"]),
        "nocache_marker_emitted": bool(ref_rec["marker_emitted"]),
        "per_decision": per_decision,
    }


def compare_cot_outputs(out_a: dict[str, Any], out_b: dict[str, Any], indices: np.ndarray | None = None) -> dict[str, Any]:
    """Exact-match comparison of two CoT output dicts on ``indices`` (default all)."""
    if indices is None:
        indices = np.arange(len(out_a["trace_tokens"]), dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    n = int(indices.size)
    if n == 0:
        return {
            "n": 0,
            "answers_match": 0,
            "trace_tokens_match": 0,
            "trace_len_match": 0,
            "markers_match": 0,
            "all_match": 0,
            "first_mismatch_index": None,
            "match_rate": 1.0,
        }
    answers = 0
    traces = 0
    lens = 0
    markers = 0
    all_m = 0
    first_bad: int | None = None
    for i in indices:
        ii = int(i)
        ans_ok = int(out_a["final_tokens"][ii]) == int(out_b["final_tokens"][ii]) and int(out_a["predictions"][ii]) == int(out_b["predictions"][ii])
        tr_ok = list(out_a["trace_tokens"][ii]) == list(out_b["trace_tokens"][ii])
        ln_ok = int(out_a["trace_len"][ii]) == int(out_b["trace_len"][ii])
        mk_ok = bool(out_a["marker_emitted"][ii]) == bool(out_b["marker_emitted"][ii]) and bool(out_a["forced_marker"][ii]) == bool(out_b["forced_marker"][ii])
        ok = ans_ok and tr_ok and ln_ok and mk_ok
        answers += int(ans_ok)
        traces += int(tr_ok)
        lens += int(ln_ok)
        markers += int(mk_ok)
        all_m += int(ok)
        if not ok and first_bad is None:
            first_bad = ii
    return {
        "n": n,
        "answers_match": answers,
        "trace_tokens_match": traces,
        "trace_len_match": lens,
        "markers_match": markers,
        "all_match": all_m,
        "first_mismatch_index": first_bad,
        "match_rate": float(all_m / n),
    }
