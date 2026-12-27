"""Tiny causal Transformer models for implicit-depth target-stop pointer chasing.

Architecture conventions follow Phase 2:
* Pre-LN decoder block, manual causal multi-head self-attention, GELU FFN, dropout 0.
* Fixed sinusoidal positional encodings (no learned positional embeddings).
* Looped backbone: ONE shared block applied t times; before each block pass a
  fixed sinusoidal loop-step encoding (0-based block index) scaled by
  ``loop_enc_scale`` (0.1) is added.
* Prompt readout at the fixed QUERY position (index 12) after shared ``ln_f``.
* Count readout uses the QUERY hidden state plus a fixed sinusoidal readout
  time feature for the 1-based loop step t (also scaled by ``loop_enc_scale``),
  followed by a small GELU MLP producing COUNT_1..COUNT_5 logits.
* Halting head (PonderNet-style / BCE) is a linear logit on the same
  time-featured readout vector.
* ``standard`` variant: untied stack of blocks, no loop encoding; final readout
  at QUERY. Used only as an optional compute-matched standard baseline.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tasks import MAX_SEQ_LEN, N_COUNTS, QUERY_POS, VOCAB_SIZE

PAD_ID = 0


@dataclass(frozen=True)
class ModelSpec:
    task: str = "implicit_target_stop_pointer_chasing"
    variant: str = "looped"  # "looped" or "standard"
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 12  # nominal/train loop horizon for looped; blocks for standard
    dropout: float = 0.0
    loop_enc_scale: float = 0.1
    t_max: int = 12  # max loops for halting/fixed models
    n_counts: int = N_COUNTS
    query_pos: int = QUERY_POS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def spec_from_dict(d: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        task=str(d.get("task", "implicit_target_stop_pointer_chasing")),
        variant=str(d["variant"]),
        vocab_size=int(d["vocab_size"]),
        max_seq_len=int(d["max_seq_len"]),
        d_model=int(d["d_model"]),
        n_heads=int(d["n_heads"]),
        d_ff=int(d["d_ff"]),
        n_layers=int(d["n_layers"]),
        dropout=float(d.get("dropout", 0.0)),
        loop_enc_scale=float(d.get("loop_enc_scale", 0.1)),
        t_max=int(d.get("t_max", 12)),
        n_counts=int(d.get("n_counts", N_COUNTS)),
        query_pos=int(d.get("query_pos", QUERY_POS)),
    )


def sinusoidal_encoding(
    steps: Any,
    d_model: int,
    base: float = 10000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fixed Transformer sinusoidal encoding (same formula as Phase 2)."""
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
    angles = pos_flat[:, None] * div[None, :]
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
        y = torch.matmul(att, v)
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        return self.resid_dropout(self.proj(y))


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


class AnswerReadout(nn.Module):
    """Small GELU MLP mapping a readout vector to COUNT logits."""

    def __init__(self, d_model: int, n_counts: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model, n_counts)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(z)))


class ImplicitLoopedModel(nn.Module):
    """One shared causal block + count readout (+ optional halting head)."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.variant != "looped":
            raise ValueError("ImplicitLoopedModel requires variant='looped'")
        if spec.query_pos >= spec.max_seq_len:
            raise ValueError("query_pos must be < max_seq_len")
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.block = TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout)
        self.ln_f = nn.LayerNorm(spec.d_model)
        self.answer_head = AnswerReadout(spec.d_model, spec.n_counts)
        self.halt_head = nn.Linear(spec.d_model, 1)
        self.apply(_init_weights)

    @property
    def n_parameters(self) -> int:
        return count_parameters(self)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        if S > self.spec.max_seq_len:
            raise ValueError(f"sequence length {S} exceeds max_seq_len {self.spec.max_seq_len}")
        pos = torch.arange(S, device=input_ids.device)
        tok = self.token_emb(input_ids)
        pe = sinusoidal_encoding(pos, self.spec.d_model, device=input_ids.device, dtype=tok.dtype)
        return self.drop(tok + pe)

    def _loop_step_enc(self, n_steps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return (
            sinusoidal_encoding(torch.arange(n_steps, device=device), self.spec.d_model, device=device, dtype=dtype)
            * float(self.spec.loop_enc_scale)
        )

    def _time_feature(self, t_index: int | torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Fixed readout time feature for 1-based loop step t (scalar or per-row tensor)."""
        if isinstance(t_index, torch.Tensor):
            return sinusoidal_encoding(t_index, self.spec.d_model, device=device, dtype=dtype) * float(
                self.spec.loop_enc_scale
            )
        return sinusoidal_encoding(int(t_index), self.spec.d_model, device=device, dtype=dtype) * float(
            self.spec.loop_enc_scale
        )

    def _readout_z(self, x_query: torch.Tensor, t_index: int | torch.Tensor) -> torch.Tensor:
        h = self.ln_f(x_query)
        return h + self._time_feature(t_index, x_query.device, x_query.dtype)

    def forward_all(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        return_all: bool = False,
        return_halt: bool = False,
    ):
        """Run a uniform number of loops for all rows.

        return_all=True:  answer logits shape (B, T, C); halt logits shape (B, T)
                          (loop index t-1 = loop step t, t=1..T).
        return_all=False: answer logits shape (B, C) at loop T; halt logit (B,)
                          if return_halt.
        """
        T = int(self.spec.t_max if n_loops is None else n_loops)
        if T < 1:
            raise ValueError("n_loops must be >= 1")
        x = self.embed(input_ids)
        mask = _causal_key_mask(attention_mask, input_ids.shape[1], input_ids.device)
        enc_all = self._loop_step_enc(T, input_ids.device, x.dtype)
        ans_list: list[torch.Tensor] = []
        halt_list: list[torch.Tensor] = []
        final_ans: torch.Tensor | None = None
        final_halt: torch.Tensor | None = None
        for t in range(T):
            x = self.block(x + enc_all[t], mask)
            if return_all or t == T - 1:
                xq = x[:, self.spec.query_pos, :]
                z = self._readout_z(xq, t + 1)
                logits = self.answer_head(z)
                if return_halt:
                    hlogit = self.halt_head(z).squeeze(-1)
                if return_all:
                    ans_list.append(logits)
                    if return_halt:
                        halt_list.append(hlogit)
                else:
                    final_ans = logits
                    if return_halt:
                        final_halt = hlogit
        if return_all:
            ans = torch.stack(ans_list, dim=1)
            if return_halt:
                return ans, torch.stack(halt_list, dim=1)
            return ans
        if return_halt:
            return final_ans, final_halt
        return final_ans

    def forward_per_row(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        n_steps: torch.Tensor | list[int],
    ) -> torch.Tensor:
        """Run each row exactly n_steps[i] loops and read out at its final loop."""
        B, S = input_ids.shape
        if isinstance(n_steps, torch.Tensor):
            steps_t = n_steps.to(device=input_ids.device, dtype=torch.long).reshape(-1)
        else:
            steps_t = torch.as_tensor(n_steps, dtype=torch.long, device=input_ids.device).reshape(-1)
        if steps_t.numel() != B:
            raise ValueError("n_steps must have one entry per batch row")
        if int(steps_t.min().item()) < 1:
            raise ValueError("all per-row n_steps must be >= 1")
        max_steps = int(steps_t.max().item())
        x = self.embed(input_ids)
        mask = _causal_key_mask(attention_mask, S, input_ids.device)
        enc_all = self._loop_step_enc(max_steps, input_ids.device, x.dtype)
        final_logits = torch.zeros((B, self.spec.n_counts), dtype=x.dtype, device=input_ids.device)
        recorded = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        for t in range(max_steps):
            active = torch.nonzero(steps_t > t, as_tuple=False).squeeze(1)
            if active.numel() == 0:
                break
            sub_mask = mask if mask.shape[0] == 1 else mask[active]
            x_new = self.block(x[active] + enc_all[t], sub_mask)
            x = x.index_copy(0, active, x_new)
            done = active[steps_t[active] == (t + 1)]
            if done.numel() > 0:
                xq = x[done, self.spec.query_pos, :]
                z = self._readout_z(xq, t + 1)
                final_logits = final_logits.index_copy(0, done, self.answer_head(z))
                recorded[done] = True
        if not bool(recorded.all()):
            raise AssertionError("not all rows received a final readout")
        return final_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        return self.forward_all(input_ids, attention_mask, n_loops=n_loops)


class ImplicitStandardModel(nn.Module):
    """Untied standard transformer baseline (optional std_c_r12 control)."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.variant != "standard":
            raise ValueError("ImplicitStandardModel requires variant='standard'")
        if spec.query_pos >= spec.max_seq_len:
            raise ValueError("query_pos must be < max_seq_len")
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout) for _ in range(spec.n_layers)]
        )
        self.ln_f = nn.LayerNorm(spec.d_model)
        self.answer_head = AnswerReadout(spec.d_model, spec.n_counts)
        self.apply(_init_weights)

    @property
    def n_parameters(self) -> int:
        return count_parameters(self)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        if S > self.spec.max_seq_len:
            raise ValueError(f"sequence length {S} exceeds max_seq_len {self.spec.max_seq_len}")
        pos = torch.arange(S, device=input_ids.device)
        tok = self.token_emb(input_ids)
        pe = sinusoidal_encoding(pos, self.spec.d_model, device=input_ids.device, dtype=tok.dtype)
        return self.drop(tok + pe)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        x = self.embed(input_ids)
        mask = _causal_key_mask(attention_mask, input_ids.shape[1], input_ids.device)
        for block in self.blocks:
            x = block(x, mask)
        xq = x[:, self.spec.query_pos, :]
        return self.answer_head(self.ln_f(xq))


def build_model(spec: ModelSpec, device: torch.device | str | None = None) -> nn.Module:
    if spec.d_model % spec.n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")
    if spec.n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    if spec.loop_enc_scale < 0:
        raise ValueError("loop_enc_scale must be >= 0")
    if spec.t_max < 1:
        raise ValueError("t_max must be >= 1")
    if spec.variant == "looped":
        model: nn.Module = ImplicitLoopedModel(spec)
    elif spec.variant == "standard":
        model = ImplicitStandardModel(spec)
    else:
        raise ValueError(f"Unknown variant: {spec.variant}")
    if device is not None:
        model = model.to(device)
    return model


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
