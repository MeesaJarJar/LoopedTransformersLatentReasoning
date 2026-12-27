"""Tiny causal decoder-only Transformers: weight-looped and standard."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0


@dataclass(frozen=True)
class ModelSpec:
    task: str
    variant: str  # "looped" or "standard"
    vocab_size: int
    max_seq_len: int
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int  # loops (effective depth) for looped; blocks for standard
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _causal_mask(attention_mask: torch.Tensor | None, seq_len: int, device: torch.device) -> torch.Tensor:
    """Return bool mask (B or 1, 1, S, S) where True means attend."""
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

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        att = att.masked_fill(~attn_mask, torch.finfo(att.dtype).min)
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = torch.matmul(att, v)  # (B, H, S, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with manual multi-head self-attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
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

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        if S > self.spec.max_seq_len:
            raise ValueError(f"sequence length {S} exceeds max_seq_len {self.spec.max_seq_len}")
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
        return self.drop(self.token_emb(input_ids) + self.pos_emb(pos))

    def _head(self, x: torch.Tensor, return_hidden: bool):
        hidden = self.ln_f(x)
        logits = self.head(hidden)
        if return_hidden:
            return logits, hidden
        return logits

    @property
    def num_blocks(self) -> int:
        return self.spec.n_layers


class LoopedTransformer(_TransformerBase):
    """One shared Transformer block applied R times with per-step embeddings.

    Loop embeddings are zero-initialised, so a freshly initialised R=1 looped
    model is exactly a standard one-block Transformer with the same weights.
    """

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.variant != "looped":
            raise ValueError("LoopedTransformer requires variant='looped'")
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.pos_emb = nn.Embedding(spec.max_seq_len, spec.d_model)
        self.loop_emb = nn.Embedding(spec.n_layers, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.block = TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout)
        self.ln_f = nn.LayerNorm(spec.d_model)
        self.head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.apply(_init_weights)
        nn.init.zeros_(self.loop_emb.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
    ):
        x = self._embed(input_ids)
        mask = _causal_mask(attention_mask, input_ids.shape[1], input_ids.device)
        for step in range(self.spec.n_layers):
            x = self.block(x + self.loop_emb.weight[step], mask)
        return self._head(x, return_hidden)


class StandardTransformer(_TransformerBase):
    """Untied Transformer with ``n_layers`` blocks."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.variant != "standard":
            raise ValueError("StandardTransformer requires variant='standard'")
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.pos_emb = nn.Embedding(spec.max_seq_len, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout) for _ in range(spec.n_layers)]
        )
        self.ln_f = nn.LayerNorm(spec.d_model)
        self.head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.apply(_init_weights)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
    ):
        x = self._embed(input_ids)
        mask = _causal_mask(attention_mask, input_ids.shape[1], input_ids.device)
        for block in self.blocks:
            x = block(x, mask)
        return self._head(x, return_hidden)


def build_model(spec: ModelSpec, device: torch.device | str | None = None) -> nn.Module:
    if spec.d_model % spec.n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")
    if spec.n_layers < 1:
        raise ValueError("n_layers must be >= 1")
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


def spec_from_dict(d: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        task=str(d["task"]),
        variant=str(d["variant"]),
        vocab_size=int(d["vocab_size"]),
        max_seq_len=int(d["max_seq_len"]),
        d_model=int(d["d_model"]),
        n_heads=int(d["n_heads"]),
        d_ff=int(d["d_ff"]),
        n_layers=int(d["n_layers"]),
        dropout=float(d.get("dropout", 0.0)),
    )


def find_param_matched_standard(
    target_params: int,
    task: str,
    vocab_size: int,
    max_seq_len: int,
    n_heads: int = 4,
    dropout: float = 0.0,
    d_model_candidates: Iterable[int] = (48, 56, 64, 72, 80, 96),
    d_ff_candidates: Iterable[int] = range(64, 385, 16),
) -> dict[str, Any]:
    """Search one-block standard widths/FFN sizes closest to target parameter count.

    Returns the selected ModelSpec dict plus match diagnostics. Ties favour the
    smaller model (fewer parameters).
    """
    best: dict[str, Any] | None = None
    n_checked = 0
    for d_model in d_model_candidates:
        if d_model % n_heads != 0:
            continue
        for d_ff in d_ff_candidates:
            if d_ff < d_model:
                continue
            spec = ModelSpec(
                task=task,
                variant="standard",
                vocab_size=vocab_size,
                max_seq_len=max_seq_len,
                d_model=int(d_model),
                n_heads=int(n_heads),
                d_ff=int(d_ff),
                n_layers=1,
                dropout=float(dropout),
            )
            params = count_parameters(build_model(spec))
            n_checked += 1
            key = (abs(params - target_params), params)
            if best is None or key < best["_key"]:
                best = {
                    "_key": key,
                    "spec": spec.to_dict(),
                    "params": params,
                    "absolute_diff": abs(params - target_params),
                    "rel_diff": abs(params - target_params) / float(target_params),
                }
    if best is None:
        raise RuntimeError("No parameter-matching candidates were evaluated")
    best.pop("_key", None)
    best["target_params"] = int(target_params)
    best["n_candidates_checked"] = n_checked
    best["relative_diff_percent"] = 100.0 * best["rel_diff"]
    return best
