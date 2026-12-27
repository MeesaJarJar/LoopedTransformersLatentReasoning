"""Iterated finite function (latent pointer chasing) task, m = 6.

Domain / values: 0..5.
Vocabulary (size 50):
    PAD=0, BOS=1, TABLE=2, START=3, STEPS=4, STEP=5, QUERY=6, ANSWER_MARK=7,
    VALUE(v)   = 8  + v            for v in 0..5   (6 tokens)
    EDGE(i,v)  = 14 + i*6 + v      for i,v in 0..5 (36 tokens; encodes f(i)=v)

Prompt (length 12 + k):
    BOS TABLE EDGE(0,f(0)) ... EDGE(5,f(5)) START VALUE(s) STEPS STEP*k QUERY

Direct target: VALUE(f^k(s))  (one token, no written trace)
CoT target:    VALUE(x_1) ... VALUE(x_{k-1}) ANSWER_MARK VALUE(x_k),  x_t = f^t(s)
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .utils import ensure_dir, load_json, save_json

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
PAD = 0
BOS = 1
TABLE = 2
START = 3
STEPS = 4
STEP = 5
QUERY = 6
ANSWER_MARK = 7
VALUE_BASE = 8
EDGE_BASE = 14
N_VALUES = 6
VOCAB_SIZE = 50  # 0..49

VALUE_IDS: tuple[int, ...] = tuple(VALUE_BASE + v for v in range(N_VALUES))
EDGE_IDS: tuple[int, ...] = tuple(range(EDGE_BASE, EDGE_BASE + N_VALUES * N_VALUES))
TRACE_ALLOWED: tuple[int, ...] = VALUE_IDS + (ANSWER_MARK,)

# Sequence length: prompt(12+k) + CoT target(k+1) = 13+2k tokens.
# k=16 CoT: 45 tokens total; 44-token training input; 45-token inference context.
# MAX_SEQ_LEN=48 covers train/eval/inference with headroom.
MAX_SEQ_LEN = 48
PROMPT_BASE_LEN = 12  # prompt length is 12 + k

# Absolute prompt positions (fixed for every k)
BOS_POS = 0
TABLE_MARK_POS = 1
TABLE_POSITIONS: tuple[int, ...] = tuple(2 + i for i in range(N_VALUES))  # 2..7
START_MARK_POS = 8
START_VALUE_POS = 9
STEPS_MARK_POS = 10
FIRST_STEP_POS = 11
QUERY_OFFSET = 11  # QUERY position is 11 + k, i.e. prompt length - 1

VALUE_SYMBOLS: dict[int, str] = {
    PAD: "PAD",
    BOS: "BOS",
    TABLE: "TABLE",
    START: "START",
    STEPS: "STEPS",
    STEP: "STEP",
    QUERY: "QUERY",
    ANSWER_MARK: "ANSWER_MARK",
}


def value_token(v: int) -> int:
    v = int(v)
    if not 0 <= v < N_VALUES:
        raise ValueError(f"value out of range: {v}")
    return VALUE_BASE + v


def edge_token(i: int, v: int) -> int:
    i, v = int(i), int(v)
    if not (0 <= i < N_VALUES and 0 <= v < N_VALUES):
        raise ValueError(f"edge index/value out of range: {i}, {v}")
    return EDGE_BASE + i * N_VALUES + v


def decode_value_token(token: int) -> int | None:
    token = int(token)
    if VALUE_BASE <= token < VALUE_BASE + N_VALUES:
        return token - VALUE_BASE
    return None


def decode_edge_token(token: int) -> tuple[int, int] | None:
    token = int(token)
    if EDGE_BASE <= token < EDGE_BASE + N_VALUES * N_VALUES:
        idx = token - EDGE_BASE
        return idx // N_VALUES, idx % N_VALUES
    return None


def token_label(token: int) -> str:
    token = int(token)
    if token in VALUE_SYMBOLS:
        return VALUE_SYMBOLS[token]
    v = decode_value_token(token)
    if v is not None:
        return f"VALUE({v})"
    e = decode_edge_token(token)
    if e is not None:
        return f"EDGE({e[0]},{e[1]})"
    return f"TOKEN({token})"


# ---------------------------------------------------------------------------
# Function tables and oracle
# ---------------------------------------------------------------------------
def table_to_id(table: Iterable[int]) -> int:
    out = 0
    mul = 1
    n = 0
    for v in table:
        v = int(v)
        if not 0 <= v < N_VALUES:
            raise ValueError(f"table value out of range: {v}")
        out += v * mul
        mul *= N_VALUES
        n += 1
    if n != N_VALUES:
        raise ValueError(f"table must have {N_VALUES} entries, got {n}")
    return out


def id_to_table(table_id: int) -> tuple[int, ...]:
    table_id = int(table_id)
    if not 0 <= table_id < N_VALUES**N_VALUES:
        raise ValueError(f"table_id out of range: {table_id}")
    vals = []
    x = table_id
    for _ in range(N_VALUES):
        vals.append(x % N_VALUES)
        x //= N_VALUES
    return tuple(vals)


N_TABLES = N_VALUES**N_VALUES  # 46,656


def apply_f(table: Iterable[int], x: int) -> int:
    return int(tuple(table)[int(x)])


def orbit(table: Iterable[int], start: int, n_steps: int) -> list[int]:
    """Return [x_0 = start, x_1 = f(start), ..., x_n_steps = f^n_steps(start)]."""
    table = tuple(int(v) for v in table)
    x = int(start)
    out = [x]
    for _ in range(int(n_steps)):
        x = table[x]
        out.append(x)
    return out


def iterated_values(table: Iterable[int], start: int, k: int) -> list[int]:
    """Return [x_1, ..., x_k] where x_t = f^t(start)."""
    return orbit(table, start, k)[1:]


def cycle_info(table: Iterable[int], start: int) -> dict[str, Any]:
    """Functional-graph cycle metadata for the orbit starting at ``start``."""
    table = tuple(int(v) for v in table)
    seen: dict[int, int] = {}
    seq: list[int] = []
    x = int(start)
    while x not in seen:
        seen[x] = len(seq)
        seq.append(x)
        x = table[x]
    tail_len = seen[x]
    cycle_len = len(seq) - tail_len
    return {
        "tail_len": int(tail_len),
        "cycle_len": int(cycle_len),
        "on_cycle": bool(tail_len == 0),
        "cycle_type": f"c{cycle_len}_{'oncycle' if tail_len == 0 else 'tail'}",
        "cycle_class": f"c{cycle_len}",
    }


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
def prompt_tokens(table: Iterable[int], start: int, k: int) -> list[int]:
    table = tuple(int(v) for v in table)
    k = int(k)
    start = int(start)
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(table) != N_VALUES:
        raise ValueError("table must have 6 entries")
    toks = [BOS, TABLE]
    toks.extend(edge_token(i, table[i]) for i in range(N_VALUES))
    toks.extend([START, value_token(start), STEPS])
    toks.extend([STEP] * k)
    toks.append(QUERY)
    assert len(toks) == PROMPT_BASE_LEN + k
    return toks


def decode_prompt_tokens(tokens: Iterable[int]) -> dict[str, Any]:
    """Inverse of ``prompt_tokens`` (for tests and diagnostics)."""
    toks = [int(t) for t in tokens]
    if len(toks) < PROMPT_BASE_LEN + 1:
        raise ValueError("prompt too short")
    if toks[0] != BOS or toks[1] != TABLE:
        raise ValueError("prompt must start with BOS TABLE")
    table = []
    for i in range(N_VALUES):
        e = decode_edge_token(toks[2 + i])
        if e is None or e[0] != i:
            raise ValueError(f"bad edge token at position {2 + i}")
        table.append(e[1])
    if toks[START_MARK_POS] != START or toks[STEPS_MARK_POS] != STEPS:
        raise ValueError("missing START/STEPS markers")
    start = decode_value_token(toks[START_VALUE_POS])
    if start is None:
        raise ValueError("bad start value token")
    k = len(toks) - PROMPT_BASE_LEN
    if k < 1:
        raise ValueError("k must be >= 1")
    if any(t != STEP for t in toks[FIRST_STEP_POS : QUERY_OFFSET + k]):
        raise ValueError("expected k STEP tokens")
    if toks[-1] != QUERY:
        raise ValueError("prompt must end with QUERY")
    return {"table": tuple(table), "start": start, "k": k}


def direct_target_tokens(table: Iterable[int], start: int, k: int) -> list[int]:
    traj = iterated_values(table, start, k)
    return [value_token(traj[-1])]


def cot_target_tokens(table: Iterable[int], start: int, k: int) -> list[int]:
    traj = iterated_values(table, start, k)
    return [value_token(v) for v in traj[:-1]] + [ANSWER_MARK, value_token(traj[-1])]


def make_causal_sample(prompt: list[int], target: list[int], loss_start: int = 0) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) for next-token prediction.

    Loss is applied to target positions j >= loss_start. Earlier target tokens
    after the prompt are context-only (labels = -100), e.g. a truncated trace
    followed by a forced ANSWER_MARK.
    """
    loss_start = int(loss_start)
    full = list(prompt) + list(target)
    input_ids = full[:-1]
    labels = [-100] * len(input_ids)
    base = len(prompt)
    for j in range(loss_start, len(target)):
        labels[base + j - 1] = target[j]
    if len(input_ids) != len(labels):
        raise AssertionError("input/label length mismatch")
    return input_ids, labels


# ---------------------------------------------------------------------------
# Examples and deterministic datasets
# ---------------------------------------------------------------------------
def build_example(table_id: int, start: int, k: int, *, split: str | None = None, index: int | None = None) -> dict[str, Any]:
    table = id_to_table(table_id)
    start = int(start)
    k = int(k)
    traj = iterated_values(table, start, k)
    cyc = cycle_info(table, start)
    return {
        "table_id": int(table_id),
        "table": table,
        "start": start,
        "k": k,
        "split": split,
        "index": index,
        "prompt": prompt_tokens(table, start, k),
        "trajectory": traj,  # [x_1, ..., x_k]
        "answer_value": int(traj[-1]),
        "direct_target": [value_token(traj[-1])],
        "cot_target": [value_token(v) for v in traj[:-1]] + [ANSWER_MARK, value_token(traj[-1])],
        "cycle": cyc,
    }


def _keys_hash(keys: Iterable[tuple[int, int, int]]) -> str:
    payload = json.dumps(sorted(keys), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _k_list_from_range(rng_range: Iterable[int]) -> list[int]:
    lo, hi = int(rng_range[0]), int(rng_range[1])
    if lo < 1 or hi < lo:
        raise ValueError(f"invalid k range: {rng_range}")
    return list(range(lo, hi + 1))


def build_datasets(data_cfg: dict[str, Any], base_seed: int) -> dict[str, Any]:
    """Deterministically build train and disjoint evaluation splits.

    Split k ranges:
        iid      k in [1, 8]  (balanced across k)
        ood_mid  k in [9, 12] (balanced across k)
        ood_long k in [13, 16] (balanced across k)
        train    k drawn uniformly from train_k (default 1..8)

    Prompt uniqueness key is (table_id, start, k); no key may appear in more
    than one split. Evaluation splits are generated first with independent RNG
    streams so that different train sizes share identical eval sets.
    """
    train_k = [int(k) for k in data_cfg.get("train_k", list(range(1, 9)))]
    if not train_k:
        raise ValueError("train_k must not be empty")
    train_size = int(data_cfg["train_size"])
    eval_sizes = {k: int(v) for k, v in data_cfg["eval_sizes"].items()}
    eval_k_ranges = data_cfg.get(
        "eval_k_ranges", {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]}
    )
    offsets = {"iid": 101, "ood_mid": 102, "ood_long": 103, "train": 104}

    evals: dict[str, list[tuple[int, int, int]]] = {}
    used_eval: set[tuple[int, int, int]] = set()
    split_hashes: dict[str, str] = {}

    for split in ("iid", "ood_mid", "ood_long"):
        n = eval_sizes.get(split, 0)
        ks_allowed = _k_list_from_range(eval_k_ranges[split])
        rng = random.Random(int(base_seed) + offsets[split])
        # balanced k schedule
        ks = [ks_allowed[i % len(ks_allowed)] for i in range(n)]
        rng.shuffle(ks)
        keys: list[tuple[int, int, int]] = []
        seen_local: set[tuple[int, int, int]] = set()
        for k in ks:
            while True:
                table_id = rng.randrange(N_TABLES)
                start = rng.randrange(N_VALUES)
                key = (table_id, start, int(k))
                if key not in used_eval and key not in seen_local:
                    break
            seen_local.add(key)
            keys.append(key)
        used_eval |= seen_local
        evals[split] = keys
        split_hashes[split] = _keys_hash(keys)

    rng_train = random.Random(int(base_seed) + offsets["train"])
    train_keys: list[tuple[int, int, int]] = []
    seen_train: set[tuple[int, int, int]] = set()
    for _ in range(train_size):
        while True:
            k = int(train_k[rng_train.randrange(len(train_k))])
            table_id = rng_train.randrange(N_TABLES)
            start = rng_train.randrange(N_VALUES)
            key = (table_id, start, k)
            if key not in used_eval and key not in seen_train:
                break
        seen_train.add(key)
        train_keys.append(key)
    split_hashes["train"] = _keys_hash(train_keys)

    all_keys: dict[str, list[tuple[int, int, int]]] = {"train": train_keys, **evals}
    key_sets = {s: set(k) for s, k in all_keys.items()}
    overlap_counts = {
        "train__iid": len(key_sets["train"] & key_sets["iid"]),
        "train__ood_mid": len(key_sets["train"] & key_sets["ood_mid"]),
        "train__ood_long": len(key_sets["train"] & key_sets["ood_long"]),
        "iid__ood_mid": len(key_sets["iid"] & key_sets["ood_mid"]),
        "iid__ood_long": len(key_sets["iid"] & key_sets["ood_long"]),
        "ood_mid__ood_long": len(key_sets["ood_mid"] & key_sets["ood_long"]),
    }
    if any(overlap_counts.values()):
        raise RuntimeError(f"Dataset overlap detected: {overlap_counts}")

    splits: dict[str, list[dict[str, Any]]] = {}
    k_histograms: dict[str, dict[str, int]] = {}
    cycle_histograms: dict[str, dict[str, int]] = {}
    unique_tables: dict[str, int] = {}
    for split, keys in all_keys.items():
        exs = [build_example(tid, st, k, split=split, index=i) for i, (tid, st, k) in enumerate(keys)]
        splits[split] = exs
        kh: dict[str, int] = {}
        ch: dict[str, int] = {}
        for ex in exs:
            kh[str(ex["k"])] = kh.get(str(ex["k"]), 0) + 1
            ct = ex["cycle"]["cycle_class"]
            ch[ct] = ch.get(ct, 0) + 1
        k_histograms[split] = dict(sorted(kh.items(), key=lambda kv: int(kv[0])))
        cycle_histograms[split] = dict(sorted(ch.items()))
        unique_tables[split] = len({e["table_id"] for e in exs})

    meta: dict[str, Any] = {
        "task": "iterated_finite_function_m6",
        "base_seed": int(base_seed),
        "rng_offsets": offsets,
        "m": N_VALUES,
        "n_tables": N_TABLES,
        "vocab_size": VOCAB_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "train_k": train_k,
        "eval_k_ranges": {k: [int(v[0]), int(v[1])] for k, v in eval_k_ranges.items()},
        "requested_sizes": {"train": train_size, **eval_sizes},
        "sizes": {s: len(v) for s, v in splits.items()},
        "k_histograms": k_histograms,
        "cycle_class_histograms": cycle_histograms,
        "unique_tables": unique_tables,
        "prompt_key": ["table_id", "start", "k"],
        "split_key_sha256": split_hashes,
        "overlap_counts": overlap_counts,
        "config_signature": {
            "train_size": train_size,
            "train_k": train_k,
            "eval_sizes": eval_sizes,
            "eval_k_ranges": {k: [int(v[0]), int(v[1])] for k, v in eval_k_ranges.items()},
            "base_seed": int(base_seed),
        },
    }
    return {"splits": splits, "meta": meta}


def save_dataset(out_dir: str | Path, data: dict[str, Any]) -> Path:
    data_dir = ensure_dir(Path(out_dir) / "data")
    for split, exs in data["splits"].items():
        table_id = np.asarray([e["table_id"] for e in exs], dtype=np.int32)
        start = np.asarray([e["start"] for e in exs], dtype=np.int8)
        k = np.asarray([e["k"] for e in exs], dtype=np.int8)
        np.savez_compressed(data_dir / f"{split}.npz", table_id=table_id, start=start, k=k)
    save_json(data_dir / "split_meta.json", data["meta"])
    return data_dir


def load_dataset(out_dir: str | Path) -> dict[str, Any]:
    data_dir = Path(out_dir) / "data"
    meta = load_json(data_dir / "split_meta.json")
    splits: dict[str, list[dict[str, Any]]] = {}
    for split in meta["sizes"]:
        arr = np.load(data_dir / f"{split}.npz")
        tids = arr["table_id"].tolist()
        starts = arr["start"].tolist()
        ks = arr["k"].tolist()
        splits[split] = [
            build_example(int(tid), int(st), int(k), split=split, index=i)
            for i, (tid, st, k) in enumerate(zip(tids, starts, ks))
        ]
    return {"splits": splits, "meta": meta}


def load_or_build_dataset(out_dir: str | Path, data_cfg: dict[str, Any], base_seed: int) -> dict[str, Any]:
    """Load saved splits when the signature matches, otherwise rebuild and save."""
    data_dir = Path(out_dir) / "data"
    sig = {
        "train_size": int(data_cfg["train_size"]),
        "train_k": [int(k) for k in data_cfg.get("train_k", list(range(1, 9)))],
        "eval_sizes": {k: int(v) for k, v in data_cfg["eval_sizes"].items()},
        "eval_k_ranges": {
            k: [int(v[0]), int(v[1])]
            for k, v in data_cfg.get(
                "eval_k_ranges", {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]}
            ).items()
        },
        "base_seed": int(base_seed),
    }
    meta_path = data_dir / "split_meta.json"
    if meta_path.exists():
        try:
            meta = load_json(meta_path)
            needed = ["train", "iid", "ood_mid", "ood_long"]
            if meta.get("config_signature") == sig and all((data_dir / f"{s}.npz").exists() for s in needed):
                return load_dataset(out_dir)
        except Exception:
            pass
    data = build_datasets(data_cfg, base_seed)
    save_dataset(out_dir, data)
    return data
