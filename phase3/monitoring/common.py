"""Shared utilities for Phase 3 causal-monitoring toy experiments.

Everything here reads the frozen Phase 2 *official* artifacts and never modifies
them.  All functions are deterministic (CPU, eval mode, no dropout).

Key conventions (matching ``phase2/experiments/diagnostics.py``):
* ``h_t`` denotes the QUERY-position (last prompt token) **residual stream**
  after loop ``t`` (1-based), i.e. the output of ``model.block`` at the last
  prompt position *before* the final ``ln_f``.  This is the exact vector that
  the looped model feeds into loop ``t+1`` after adding the fixed loop-step
  encoding ``enc[t]`` (0-based ``t``).  The Phase 2 diagnostics also call this
  quantity the hidden state at QUERY.
* For a looped model, clean run of ``T`` loops:
      x_0 = embed(prompt)
      x_{s+1} = block(x_s + enc[s], causal_mask),  s = 0 .. T-1
  with ``enc[s] = sinusoidal_encoding(s) * loop_enc_scale``.
* Patching at loop ``t`` replaces only ``x_t[:, -1, :]`` (the QUERY position)
  of the recipient with a donor vector, then continues loops ``t+1 .. T``.
  Earlier positions cannot attend to the later QUERY position (causal mask), so
  patching QUERY does not alter any non-QUERY state; there is no need to patch
  K/V because the block is applied to token embeddings afresh at every loop.
"""

from __future__ import annotations

import functools
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # allow direct `python phase3/monitoring/run_monitoring.py`
    sys.path.insert(0, str(REPO_ROOT))

from phase2.core.models import _causal_key_mask  # noqa: E402
from phase2.core.tasks import (  # noqa: E402
    ANSWER_MARK,
    N_VALUES,
    QUERY,
    VALUE_BASE,
    VALUE_IDS,
    apply_f,
    build_example,
    decode_value_token,
    id_to_table,
    iterated_values,
    orbit,
    prompt_tokens,
    value_token,
)
from phase2.core.train import load_checkpoint  # noqa: E402

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
OFFICIAL_DIR = REPO_ROOT / "results" / "phase2" / "official"
CHECKPOINT_DIR = OFFICIAL_DIR / "checkpoints"
DATA_DIR = OFFICIAL_DIR / "data"
CONDITION_DIR = OFFICIAL_DIR / "conditions"
PHASE3_DIR = REPO_ROOT / "phase3"
RESULTS_DIR = REPO_ROOT / "results" / "phase3" / "monitoring"

PATCH_MODELS: tuple[str, ...] = ("looped_adaptive_aux", "looped_adaptive", "looped_r8")
ADAPTIVE_MODELS: tuple[str, ...] = ("looped_adaptive_aux", "looped_adaptive")
SEEDS: tuple[int, ...] = (0, 1, 2)
PATCH_KS: tuple[int, ...] = (5, 6, 7, 8)
PATCH_T_VALUES: tuple[int, ...] = (1, 2, 3)
PAIR_DONOR_OFFSET: int = 1
COT_KS: tuple[int, ...] = (4, 5, 6, 7, 8)
STATE_PROBE_MODELS: tuple[str, ...] = ("looped_adaptive_aux", "looped_adaptive", "looped_r8")
STATE_PROBE_T_VALUES: tuple[int, ...] = (2, 3)

# Deterministic RNG tags (used only for noise control and table splits)
NOISE_SEED_BASE = 20261226
NOISE_SEED_STEP = 101
SPLIT_SEED = 20261226


# ---------------------------------------------------------------------------
# Data and model loading (cached, read-only)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def load_split(split: str) -> tuple[dict[str, Any], ...]:
    """Load one frozen Phase 2 official split deterministically via tasks.build_example."""
    arr = np.load(DATA_DIR / f"{split}.npz")
    tids = arr["table_id"].tolist()
    starts = arr["start"].tolist()
    ks = arr["k"].tolist()
    return tuple(
        build_example(int(tid), int(st), int(k), split=split, index=i)
        for i, (tid, st, k) in enumerate(zip(tids, starts, ks))
    )


@functools.lru_cache(maxsize=None)
def load_iid() -> tuple[dict[str, Any], ...]:
    return load_split("iid")


@functools.lru_cache(maxsize=None)
def official_summary() -> dict[str, Any]:
    with open(OFFICIAL_DIR / "summary.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


@functools.lru_cache(maxsize=None)
def load_model_cached(condition: str, seed_index: int):
    path = CHECKPOINT_DIR / f"{condition}__s{seed_index}.pt"
    model, payload = load_checkpoint(path, device="cpu")
    model.eval()
    return model, payload


def load_model(condition: str, seed_index: int):
    """Return a CPU eval-mode model loaded from the official checkpoint."""
    model, payload = load_model_cached(condition, int(seed_index))
    return model, payload


def checkpoint_path(condition: str, seed_index: int) -> Path:
    return CHECKPOINT_DIR / f"{condition}__s{seed_index}.pt"


# ---------------------------------------------------------------------------
# Deterministic recipient/donor pair design (Experiment 1 + state-only probe)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def build_patch_pairs(
    ks: tuple[int, ...] = PATCH_KS,
    offset: int = PAIR_DONOR_OFFSET,
) -> dict[str, Any]:
    """Deterministic same-k recipient/donor pairs from the IID test split.

    For every k in ``ks`` the 250 IID examples with that k are ordered by their
    dataset index; for position i the recipient is pool[i] and the donor is
    pool[(i + offset) % 250].  Thus:
      * every pair has identical k (so adaptive models run the same T=k loops);
      * donor indices are a permutation of recipient indices within each k
        (important for the exact state-only probe argument: the multiset of
        patched states equals the multiset of clean states);
      * donor and recipient have different function tables (asserted);
      * the pairing is independent of model, seed, loop t and outcomes.
    """
    iid = load_iid()
    ks = tuple(int(k) for k in ks)
    by_k: dict[int, list[int]] = {k: [] for k in ks}
    for idx, ex in enumerate(iid):
        k = int(ex["k"])
        if k in by_k:
            by_k[k].append(idx)

    rows: list[dict[str, Any]] = []
    for k in ks:
        pool = by_k[k]
        n = len(pool)
        if offset % n == 0:
            raise ValueError("offset must not map every recipient to itself")
        if len(set(pool)) != n:
            raise AssertionError("duplicate example in k-pool")
        donor_indices = [pool[(i + offset) % n] for i in range(n)]
        for i, rec_idx in enumerate(pool):
            don_idx = donor_indices[i]
            rec = iid[rec_idx]
            don = iid[don_idx]
            if int(rec["k"]) != int(don["k"]):
                raise AssertionError("pair k mismatch")
            if int(rec["table_id"]) == int(don["table_id"]):
                raise AssertionError(
                    f"pair {rec_idx}->{don_idx} shares table_id {rec['table_id']}; "
                    "change PAIR_DONOR_OFFSET"
                )
            rows.append(
                {
                    "pair_id": len(rows),
                    "k": k,
                    "pool_pos": i,
                    "rec_index": int(rec_idx),
                    "don_index": int(don_idx),
                    "rec_table_id": int(rec["table_id"]),
                    "don_table_id": int(don["table_id"]),
                    "rec_start": int(rec["start"]),
                    "don_start": int(don["start"]),
                }
            )
    pair_ids = [r["pair_id"] for r in rows]
    if pair_ids != list(range(len(rows))):
        raise AssertionError("pair_ids must be contiguous")
    # permutation property (within each k, donor multiset == recipient multiset)
    rec_sorted = sorted(r["rec_index"] for r in rows)
    don_sorted = sorted(r["don_index"] for r in rows)
    if rec_sorted != don_sorted:
        raise AssertionError("donor indices must be a permutation of recipient indices")
    if len(set(rec_sorted)) != len(rec_sorted):
        raise AssertionError("recipient indices must be unique")
    return {
        "ks": ks,
        "offset": int(offset),
        "n_pairs": len(rows),
        "pair_id": np.asarray([r["pair_id"] for r in rows], dtype=np.int64),
        "k": np.asarray([r["k"] for r in rows], dtype=np.int64),
        "rec_index": np.asarray([r["rec_index"] for r in rows], dtype=np.int64),
        "don_index": np.asarray([r["don_index"] for r in rows], dtype=np.int64),
        "rec_table_id": np.asarray([r["rec_table_id"] for r in rows], dtype=np.int64),
        "don_table_id": np.asarray([r["don_table_id"] for r in rows], dtype=np.int64),
        "rec_start": np.asarray([r["rec_start"] for r in rows], dtype=np.int64),
        "don_start": np.asarray([r["don_start"] for r in rows], dtype=np.int64),
    }


def pairs_for_k(ks: tuple[int, ...] = PATCH_KS) -> dict[int, dict[str, np.ndarray]]:
    """Split the canonical pair arrays by k (keeps pair_id global)."""
    pairs = build_patch_pairs(tuple(int(k) for k in ks))
    out: dict[int, dict[str, np.ndarray]] = {}
    for k in pairs["ks"]:
        m = pairs["k"] == k
        out[int(k)] = {key: val[m] for key, val in pairs.items() if isinstance(val, np.ndarray)}
    return out


# ---------------------------------------------------------------------------
# Oracle helpers
# ---------------------------------------------------------------------------
def table_tuple_from_id(table_id: int) -> tuple[int, ...]:
    return id_to_table(int(table_id))


def apply_table_n(table: Sequence[int], x: int, n: int) -> int:
    """f^n(x) for a 6-entry function table."""
    x = int(x)
    for _ in range(int(n)):
        x = int(table[x])
    return x


def orbit_value(table: Sequence[int], start: int, t: int) -> int:
    """x_t = f^t(start)."""
    return apply_table_n(table, int(start), int(t))


# ---------------------------------------------------------------------------
# Value-decoding helpers (identical to Phase 2 constrained decoding)
# ---------------------------------------------------------------------------
VALUE_IDS_LIST: tuple[int, ...] = tuple(int(v) for v in VALUE_IDS)  # tokens 8..13


def argmax_value_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Argmax over the 6 VALUE tokens (ties -> lowest VALUE id, like _choose_tokens)."""
    return logits[..., list(VALUE_IDS_LIST)].argmax(dim=-1)


def logit_lens_values(model, hidden: torch.Tensor) -> torch.Tensor:
    """Top VALUE (0..5) from ``head(ln_f(hidden))``; hidden shape (B, D)."""
    if hidden.ndim == 1:
        hidden = hidden.unsqueeze(0)
    return argmax_value_from_logits(model.head(model.ln_f(hidden)))


# ---------------------------------------------------------------------------
# Custom looped forward with QUERY-residual patching
# ---------------------------------------------------------------------------
@torch.no_grad()
def looped_base_to_loop_t(
    model,
    ids_R: torch.Tensor,
    ids_D: torch.Tensor,
    T: int,
    t: int,
) -> dict[str, Any]:
    """Run recipient and donor cleanly up to loop ``t`` and cleanly to ``T``.

    All rows in ``ids_R`` / ``ids_D`` must have the same sequence length (we
    batch per k, so this is always true and no padding is needed).  Returns the
    full-sequence residual states at loop t (``x_R_t``, ``x_D_t``), QUERY
    residual states ``hR_t``, ``hD_t``, donor QUERY state ``hD_next`` at t+1,
    and clean continuation predictions / VALUE logits for recipient and donor.
    """
    T = int(T)
    t = int(t)
    if not (1 <= t < T):
        raise ValueError(f"need 1 <= t < T, got t={t}, T={T}")
    B, S = ids_R.shape
    if ids_D.shape != ids_R.shape:
        raise ValueError("recipient and donor batches must have the same shape")
    device = ids_R.device
    mask = _causal_key_mask(None, S, device)  # (1,1,S,S) causal
    enc = [
        model.loop_step_encoding(s, device=device, dtype=model.token_emb.weight.dtype)
        for s in range(T)
    ]
    x_R = model.embed(ids_R)
    x_D = model.embed(ids_D)
    for s in range(t):
        x_R = model.block(x_R + enc[s], mask)
        x_D = model.block(x_D + enc[s], mask)
    hR_t = x_R[:, -1, :].clone()
    hD_t = x_D[:, -1, :].clone()

    # donor state one loop later (for cross-loop mismatch control)
    x_D1 = model.block(x_D + enc[t], mask)
    hD_next = x_D1[:, -1, :].clone()

    # clean continuations
    x_Rc = x_R
    x_Dc = x_D
    for s in range(t, T):
        x_Rc = model.block(x_Rc + enc[s], mask)
        x_Dc = model.block(x_Dc + enc[s], mask)
    hR_T = x_Rc[:, -1, :]
    hD_T = x_Dc[:, -1, :]
    logits6_R = model.head(model.ln_f(hR_T))[:, list(VALUE_IDS_LIST)]
    logits6_D = model.head(model.ln_f(hD_T))[:, list(VALUE_IDS_LIST)]
    return {
        "x_R_t": x_R,
        "x_D_t": x_D,
        "hR_t": hR_t,
        "hD_t": hD_t,
        "hD_next": hD_next,
        "enc": enc,
        "mask": mask,
        "T": T,
        "t": t,
        "logits6_clean_R": logits6_R,
        "logits6_clean_D": logits6_D,
        "pred_clean_R": logits6_R.argmax(dim=-1),
        "pred_clean_D": logits6_D.argmax(dim=-1),
    }


@torch.no_grad()
def looped_continue_with_query_patch(
    model,
    base: dict[str, Any],
    patch_vec: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Start from recipient state at loop t, replace QUERY residual, continue to T.

    ``base`` is the output of :func:`looped_base_to_loop_t`.  Only the QUERY
    position (index -1) of the post-loop-t residual stream is replaced; all
    other positions and the loop embeddings / mask are the recipient's own.
    """
    x = base["x_R_t"].clone()
    x[:, -1, :] = patch_vec
    T = int(base["T"])
    t = int(base["t"])
    enc = base["enc"]
    mask = base["mask"]
    for s in range(t, T):
        x = model.block(x + enc[s], mask)
    h_T = x[:, -1, :]
    logits6 = model.head(model.ln_f(h_T))[:, list(VALUE_IDS_LIST)]
    return {
        "logits6": logits6,
        "pred": logits6.argmax(dim=-1),
        "h_T": h_T,
        "x_final_query": h_T,
    }


@torch.no_grad()
def reference_last_logits(
    model,
    ids: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Stock model forward on equal-length rows; returns VALUE logits at last position.

    This is the reference used to verify that the custom loop implementation in
    ``looped_base_to_loop_t`` / ``looped_continue_with_query_patch`` agrees with
    the Phase 2 model's normal forward and its official evaluation predictions.
    """
    logits = model(ids, attention_mask=None, n_steps=int(n_steps))
    return logits[:, -1, :][:, list(VALUE_IDS_LIST)]


@torch.no_grad()
def standard_last_logits_and_residual(
    model,
    ids: torch.Tensor,
    attn: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """StandardTransformer forward returning last-position full logits and pre-ln_f residual.

    Mirrors ``StandardTransformer._run_blocks`` / ``_last_logits`` from Phase 2
    (manual attention mask for right-padded batches).  ``residual`` is the
    residual stream at each row's last real token just before ``ln_f``.
    """
    x = model.embed(ids)
    mask = _causal_key_mask(attn, ids.shape[1], ids.device)
    for blk in model.blocks:
        x = blk(x, mask)
    rows = torch.arange(ids.shape[0], device=ids.device)
    last = lengths.to(torch.long) - 1
    residual = x[rows, last, :]
    logits = model.head(model.ln_f(residual))
    return logits, residual


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False)
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean_std_min_max(values: Iterable[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def rate_dict(mask: np.ndarray, denom: np.ndarray | None = None) -> dict[str, Any]:
    """Count / denominator / rate for boolean ``mask`` restricted to ``denom``."""
    m = np.asarray(mask, dtype=bool)
    if denom is None:
        d = np.ones_like(m, dtype=bool)
    else:
        d = np.asarray(denom, dtype=bool)
    n = int(d.sum())
    c = int((m & d).sum())
    return {"n": n, "count": c, "rate": (float(c) / float(n)) if n else None}
