"""Tiny causal decoder-only Transformers for Phase 2.

Architecture:
* Pre-LN decoder block with manual multi-head causal self-attention, GELU FFN,
  dropout 0 by default.
* Fixed sinusoidal positional encodings (no learned positional embeddings), so
  prompts longer than those seen in training are defined.
* ``looped``: one shared block applied R times per forward. Before each block
  application a fixed sinusoidal loop-step encoding for step index t (0-based)
  is added, so arbitrary test-time loop counts (e.g. 1..16) are defined even
  when trained with R_train < 16. No per-loop parameters.
* ``standard``: R untied standard blocks (same width/FFN). Supports early exit
  after the first t blocks.
* Tie-free LM head (head.weight is independent of token embeddings).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0


@dataclass(frozen=True)
class ModelSpec:
    task: str = "pointer_chasing"
    variant: str = "looped"  # "looped" or "standard"
    vocab_size: int = 50
    max_seq_len: int = 48
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 8  # loops (R_train) for looped; blocks for standard
    dropout: float = 0.0
    loop_enc_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def spec_from_dict(d: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        task=str(d.get("task", "pointer_chasing")),
        variant=str(d["variant"]),
        vocab_size=int(d["vocab_size"]),
        max_seq_len=int(d["max_seq_len"]),
        d_model=int(d["d_model"]),
        n_heads=int(d["n_heads"]),
        d_ff=int(d["d_ff"]),
        n_layers=int(d["n_layers"]),
        dropout=float(d.get("dropout", 0.0)),
        loop_enc_scale=float(d.get("loop_enc_scale", 1.0)),
    )


def sinusoidal_encoding(
    steps: Any,
    d_model: int,
    base: float = 10000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fixed Transformer sinusoidal encoding.

    ``steps`` may be an int, a 1-D tensor/sequence of indices, or a 0-D tensor.
    Returns ``(*steps.shape, d_model)`` for tensor/sequence input, or a single
    vector of shape ``(d_model,)`` for an int / 0-D tensor input.

    Channel ``2k`` is ``sin(pos / base^(2k/d))`` and channel ``2k+1`` is
    ``cos(pos / base^(2k/d))``. Values for index ``p`` depend only on ``p``, so
    encodings extrapolate to arbitrary lengths deterministically.
    """
    scalar_input = isinstance(steps, int) or (isinstance(steps, torch.Tensor) and steps.ndim == 0)
    pos = torch.as_tensor(steps, dtype=dtype, device=device)
    if pos.ndim == 0:
        pos = pos.reshape(1)
    orig_shape = pos.shape
    pos_flat = pos.reshape(-1)
    d = int(d_model)
    if d < 1:
        raise ValueError("d_model must be >= 1")
    half = (d + 1) // 2
    k = torch.arange(half, dtype=dtype, device=device)
    div = torch.exp(-math.log(float(base)) * (2.0 * k) / float(d))
    angles = pos_flat[:, None] * div[None, :]  # (N, half)
    out = torch.zeros((pos_flat.shape[0], d), dtype=dtype, device=device)
    n_even = out[:, 0::2].shape[1]
    n_odd = out[:, 1::2].shape[1]
    out[:, 0::2] = torch.sin(angles[:, :n_even])
    if n_odd > 0:
        out[:, 1::2] = torch.cos(angles[:, :n_odd])
    if scalar_input:
        return out[0]
    return out.reshape(*orig_shape, d)


def _causal_key_mask(attention_mask: torch.Tensor | None, seq_len: int, device: torch.device) -> torch.Tensor:
    """Bool mask where True means attend; shape (B or 1, 1, S, S)."""
    tril = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool).tril()
    causal = tril.view(1, 1, seq_len, seq_len)
    if attention_mask is None:
        return causal
    key_mask = attention_mask.to(device=device, dtype=torch.bool).view(-1, 1, 1, seq_len)
    return causal & key_mask


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, return_attn: bool = False):
        B, S, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        att = att.masked_fill(~attn_mask, torch.finfo(att.dtype).min)
        att = F.softmax(att, dim=-1)
        att_probs = att
        att = self.attn_dropout(att)
        y = torch.matmul(att, v)
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        out = self.resid_dropout(self.proj(y))
        if return_attn:
            return out, att_probs
        return out


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with manual multi-head self-attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, return_attn: bool = False):
        if return_attn:
            a_out, att = self.attn(self.ln_1(x), attn_mask, return_attn=True)
            x = x + a_out
            x = x + self.mlp(self.ln_2(x))
            return x, att
        x = x + self.attn(self.ln_1(x), attn_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


class _TransformerBase(nn.Module):
    spec: ModelSpec

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings + fixed sinusoidal positional encodings."""
        B, S = input_ids.shape
        if S > self.spec.max_seq_len:
            raise ValueError(f"sequence length {S} exceeds max_seq_len {self.spec.max_seq_len}")
        pos = torch.arange(S, device=input_ids.device)
        tok = self.token_emb(input_ids)
        pe = sinusoidal_encoding(pos, self.spec.d_model, device=input_ids.device, dtype=tok.dtype)
        return self.drop(tok + pe)

    def _head(self, x: torch.Tensor, return_hidden: bool):
        hidden = self.ln_f(x)
        logits = self.head(hidden)
        if return_hidden:
            return logits, hidden
        return logits

    @property
    def num_blocks(self) -> int:
        """Default number of block passes (R_train for looped, depth for standard)."""
        return int(self.spec.n_layers)

    @property
    def n_parameters(self) -> int:
        return count_parameters(self)


class LoopedTransformer(_TransformerBase):
    """One shared block applied t times with fixed sinusoidal loop-step encodings."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.variant != "looped":
            raise ValueError("LoopedTransformer requires variant='looped'")
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.block = TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout)
        self.ln_f = nn.LayerNorm(spec.d_model)
        self.head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.apply(_init_weights)

    def loop_step_encoding(self, step: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        enc = sinusoidal_encoding(int(step), self.spec.d_model, device=device, dtype=dtype)
        return enc * float(self.spec.loop_enc_scale)

    def _run_loops(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        n_steps: int | torch.Tensor | None,
        return_attn: bool = False,
        return_residuals: bool = False,
    ):
        x = self.embed(input_ids)
        mask = _causal_key_mask(attention_mask, input_ids.shape[1], input_ids.device)
        attns: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []

        if n_steps is None:
            n_steps_int = int(self.spec.n_layers)
        else:
            n_steps_int = None

        if n_steps_int is not None or isinstance(n_steps, int):
            steps = int(n_steps_int if n_steps_int is not None else n_steps)
            if steps < 1:
                raise ValueError("number of loop steps must be >= 1")
            enc = sinusoidal_encoding(
                torch.arange(steps, device=input_ids.device),
                self.spec.d_model,
                device=input_ids.device,
                dtype=x.dtype,
            ) * float(self.spec.loop_enc_scale)
            for t in range(steps):
                if return_attn:
                    x, att = self.block(x + enc[t], mask, return_attn=True)
                    attns.append(att)
                else:
                    x = self.block(x + enc[t], mask)
                if return_residuals:
                    residuals.append(x)
        else:
            steps_t = torch.as_tensor(n_steps, dtype=torch.long, device=input_ids.device).reshape(-1)
            if steps_t.numel() != input_ids.shape[0]:
                raise ValueError("n_steps tensor must have one entry per batch row")
            if int(steps_t.min().item()) < 1:
                raise ValueError("all per-row loop counts must be >= 1")
            if return_attn:
                raise NotImplementedError("return_attn is only supported for a scalar loop count")
            max_steps = int(steps_t.max().item())
            enc_all = sinusoidal_encoding(
                torch.arange(max_steps, device=input_ids.device),
                self.spec.d_model,
                device=input_ids.device,
                dtype=x.dtype,
            ) * float(self.spec.loop_enc_scale)
            for t in range(max_steps):
                active = torch.nonzero(steps_t > t, as_tuple=False).squeeze(1)
                if active.numel() == 0:
                    break
                if mask.shape[0] == 1:
                    sub_mask = mask
                else:
                    sub_mask = mask[active]
                x_new = self.block(x[active] + enc_all[t], sub_mask)
                x = x.index_copy(0, active, x_new)
                if return_residuals:
                    residuals.append(x)
            # Note: residuals for per-row horizons are the full-batch states at
            # each global step; callers needing per-row final states use x itself.

        return x, attns, residuals

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_steps: int | torch.Tensor | None = None,
        return_hidden: bool = False,
    ):
        x, _, _ = self._run_loops(input_ids, attention_mask, n_steps)
        return self._head(x, return_hidden)

    def forward_trace(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_steps: int | None = None,
    ) -> dict[str, Any]:
        """Run loops and return per-loop residuals, hidden states, logits and attentions."""
        x, attns, residuals = self._run_loops(
            input_ids, attention_mask, n_steps if n_steps is not None else int(self.spec.n_layers),
            return_attn=True, return_residuals=True,
        )
        hidden = self.ln_f(x)
        logits = self.head(hidden)
        return {
            "logits": logits,
            "hidden": hidden,
            "attn": attns,  # list of (B, H, S, S) per loop step
            "loop_residual": residuals,  # list of (B, S, D) after each loop
        }


class StandardTransformer(_TransformerBase):
    """Untied Transformer with ``n_layers`` blocks; supports early exit at t <= n_layers."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.variant != "standard":
            raise ValueError("StandardTransformer requires variant='standard'")
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout) for _ in range(spec.n_layers)]
        )
        self.ln_f = nn.LayerNorm(spec.d_model)
        self.head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.apply(_init_weights)

    @property
    def max_steps(self) -> int:
        return len(self.blocks)

    def _run_blocks(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        n_steps: int | None,
        return_attn: bool = False,
    ):
        x = self.embed(input_ids)
        mask = _causal_key_mask(attention_mask, input_ids.shape[1], input_ids.device)
        if isinstance(n_steps, torch.Tensor):
            raise ValueError("per-row n_steps is only supported for looped models")
        steps = len(self.blocks) if n_steps is None else int(n_steps)
        if steps < 1 or steps > len(self.blocks):
            raise ValueError(f"n_steps={steps} must be in [1, {len(self.blocks)}] for standard model")
        attns: list[torch.Tensor] = []
        for i in range(steps):
            if return_attn:
                x, att = self.blocks[i](x, mask, return_attn=True)
                attns.append(att)
            else:
                x = self.blocks[i](x, mask)
        return x, attns

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_steps: int | None = None,
        return_hidden: bool = False,
    ):
        x, _ = self._run_blocks(input_ids, attention_mask, n_steps)
        return self._head(x, return_hidden)


def build_model(spec: ModelSpec, device: torch.device | str | None = None) -> nn.Module:
    if spec.d_model % spec.n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")
    if spec.n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    if spec.loop_enc_scale < 0:
        raise ValueError("loop_enc_scale must be >= 0")
    if spec.variant == "looped":
        model: nn.Module = LoopedTransformer(spec)
    elif spec.variant == "standard":
        model = StandardTransformer(spec)
    else:
        raise ValueError(f"Unknown variant: {spec.variant}")
    if device is not None:
        model = model.to(device)
    return model


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def find_param_matched_standard(
    target_params: int,
    model_cfg: dict[str, Any],
    vocab_size: int = 50,
    max_seq_len: int = 48,
    n_heads: int = 4,
    dropout: float = 0.0,
    d_model_candidates: Iterable[int] = (32, 40, 48, 56, 64, 72, 80, 96, 112, 128),
    d_ff_candidates: Iterable[int] = range(64, 513, 16),
) -> dict[str, Any]:
    """Search a one-block standard model closest to ``target_params``.

    Ties favour the smaller model. With fixed parameter-free sinusoidal
    encodings, Looped-R and Std depth-1 have identical parameter counts, so the
    exact match for the default Looped-R8 is usually d_model=64, d_ff=128.
    """
    best: dict[str, Any] | None = None
    n_checked = 0
    for d_model in d_model_candidates:
        if int(d_model) % n_heads != 0:
            continue
        for d_ff in d_ff_candidates:
            if int(d_ff) < int(d_model):
                continue
            spec = ModelSpec(
                task="pointer_chasing",
                variant="standard",
                vocab_size=int(vocab_size),
                max_seq_len=int(max_seq_len),
                d_model=int(d_model),
                n_heads=int(n_heads),
                d_ff=int(d_ff),
                n_layers=1,
                dropout=float(dropout),
            )
            params = count_parameters(build_model(spec))
            n_checked += 1
            key = (abs(params - int(target_params)), params)
            if best is None or key < best["_key"]:
                best = {
                    "_key": key,
                    "spec": spec.to_dict(),
                    "params": params,
                    "absolute_diff": abs(params - int(target_params)),
                    "rel_diff": abs(params - int(target_params)) / float(target_params),
                }
    if best is None:
        raise RuntimeError("No parameter-matching candidates were evaluated")
    best.pop("_key", None)
    best["target_params"] = int(target_params)
    best["n_candidates_checked"] = int(n_checked)
    best["relative_diff_percent"] = 100.0 * float(best["rel_diff"])
    return best
