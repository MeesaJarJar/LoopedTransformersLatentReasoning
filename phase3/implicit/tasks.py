"""Implicit-depth target-stop pointer chasing ("follow until target, report step count").

Task definition
---------------
m = 6 values (0..5).  A random function table f: {0..5} -> {0..5} (46,656
possible tables).  Prompt (fixed length 13, NO k / STEP / STEPS tokens):

    BOS TABLE EDGE(0,f(0)) ... EDGE(5,f(5)) START VALUE(s) TARGET VALUE(g) QUERY

The prompt asks: follow arrows from s until first reaching g; report the
number of steps.  The answer is a special COUNT_k token.

Feasibility note (important)
----------------------------
A unique first hitting time K for target g requires the K+1 states
s, f(s), ..., f^K(s) to be distinct (g must not be in {s, ..., f^{K-1}(s)}).
With m=6 states, at most 6 distinct states exist, so K <= 5.  K in {6,7,8}
is mathematically impossible under the requested uniqueness condition.  We
therefore use balanced K in {1..5} and COUNT_1..COUNT_5 (no unseen count
tokens).  A proof/test is included in the test suite.

Vocabulary (size 53):
    PAD=0, BOS=1, TABLE=2, START=3, TARGET=4, QUERY=5,
    VALUE(v) = 6 + v                 (v in 0..5; ids 6..11)
    EDGE(i,v)= 12 + 6*i + v          (i,v in 0..5; ids 12..47)
    COUNT_k  = 48 + (k-1)            (k in 1..5; ids 48..52)
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# ---------------------------------------------------------------------------
# Vocabulary and fixed layout
# ---------------------------------------------------------------------------
PAD = 0
BOS = 1
TABLE = 2
START = 3
TARGET = 4
QUERY = 5
VALUE_BASE = 6
EDGE_BASE = 12
COUNT_BASE = 48
N_VALUES = 6
REQUESTED_MAX_COUNT = 8
MAX_COUNT = 5  # feasible max unique first-hitting time for m=6
N_COUNTS = MAX_COUNT
VOCAB_SIZE = COUNT_BASE + N_COUNTS  # 53
COUNT_IDS: tuple[int, ...] = tuple(range(COUNT_BASE, COUNT_BASE + N_COUNTS))
VALUE_IDS: tuple[int, ...] = tuple(VALUE_BASE + v for v in range(N_VALUES))
EDGE_IDS: tuple[int, ...] = tuple(range(EDGE_BASE, EDGE_BASE + N_VALUES * N_VALUES))

PROMPT_LEN = 13
QUERY_POS = 12
BOS_POS = 0
TABLE_MARK_POS = 1
TABLE_POSITIONS: tuple[int, ...] = tuple(2 + i for i in range(N_VALUES))  # 2..7
START_MARK_POS = 8
START_VALUE_POS = 9
TARGET_MARK_POS = 10
TARGET_VALUE_POS = 11
QUERY_POS = 12
MAX_SEQ_LEN = 16

N_TABLES = N_VALUES**N_VALUES  # 46,656

TABLE_SPLIT_OFFSET = 9001
EVAL_RNG_OFFSET = 9101
TRAIN_RNG_OFFSET = 9102
DEFAULT_TRAIN_FRAC = 0.8

VALUE_SYMBOLS: dict[int, str] = {
    PAD: "PAD",
    BOS: "BOS",
    TABLE: "TABLE",
    START: "START",
    TARGET: "TARGET",
    QUERY: "QUERY",
}

FEASIBILITY_NOTE = (
    "Requested K in {1..8} with g not in {s, f(s), ..., f^{K-1}(s)} is impossible for m=6 "
    "when K >= 6: K+1 distinct orbit states are required but only 6 values exist. "
    "We use the maximal feasible balanced range K in {1..5} and COUNT_1..COUNT_5; "
    "no unseen count tokens are used."
)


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


def count_token(k: int) -> int:
    k = int(k)
    if not 1 <= k <= N_COUNTS:
        raise ValueError(f"count out of feasible range 1..{N_COUNTS}: {k}")
    return COUNT_BASE + (k - 1)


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


def decode_count_token(token: int) -> int | None:
    token = int(token)
    if COUNT_BASE <= token < COUNT_BASE + N_COUNTS:
        return token - COUNT_BASE + 1
    return None


def token_label(token: int) -> str:
    token = int(token)
    if token in VALUE_SYMBOLS:
        return VALUE_SYMBOLS[token]
    p = decode_value_token(token)
    if p is not None:
        return f"VALUE({p})"
    e = decode_edge_token(token)
    if e is not None:
        return f"EDGE({e[0]},{e[1]})"
    c = decode_count_token(token)
    if c is not None:
        return f"COUNT_{c}"
    return f"TOKEN({token})"


# ---------------------------------------------------------------------------
# Tables and orbits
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
    if not 0 <= table_id < N_TABLES:
        raise ValueError(f"table_id out of range: {table_id}")
    vals = []
    x = table_id
    for _ in range(N_VALUES):
        vals.append(x % N_VALUES)
        x //= N_VALUES
    return tuple(vals)


def orbit_until_repeat(table: Iterable[int], start: int) -> list[int]:
    """Distinct prefix [x_0=start, x_1, ..., x_{r-1}] before the first repeat."""
    table = tuple(int(v) for v in table)
    seen = {int(start)}
    seq = [int(start)]
    x = int(start)
    while True:
        x = table[x]
        if x in seen:
            return seq
        seq.append(x)
        seen.add(x)


def first_hit_time(table: Iterable[int], start: int, target: int) -> int | None:
    """First t >= 0 with f^t(start) == target, or None if never reached."""
    table = tuple(int(v) for v in table)
    x = int(start)
    target = int(target)
    seen: set[int] = set()
    t = 0
    while x not in seen:
        if x == target:
            return t
        seen.add(x)
        x = table[x]
        t += 1
    return None


# ---------------------------------------------------------------------------
# Prompt encoding (fixed length, no k/STEP token)
# ---------------------------------------------------------------------------
def prompt_tokens(table: Iterable[int], start: int, target: int) -> list[int]:
    table = tuple(int(v) for v in table)
    start, target = int(start), int(target)
    if len(table) != N_VALUES:
        raise ValueError(f"table must have {N_VALUES} entries")
    if not 0 <= start < N_VALUES or not 0 <= target < N_VALUES:
        raise ValueError("start/target out of range")
    toks = [BOS, TABLE]
    toks.extend(edge_token(i, table[i]) for i in range(N_VALUES))
    toks.extend([START, value_token(start), TARGET, value_token(target), QUERY])
    assert len(toks) == PROMPT_LEN
    assert toks[-1] == QUERY and toks[QUERY_POS] == QUERY
    return toks


def decode_prompt_tokens(tokens: Iterable[int]) -> dict[str, Any]:
    toks = [int(t) for t in tokens]
    if len(toks) != PROMPT_LEN:
        raise ValueError(f"prompt must have length {PROMPT_LEN}, got {len(toks)}")
    if toks[0] != BOS or toks[1] != TABLE:
        raise ValueError("prompt must start with BOS TABLE")
    table = []
    for i in range(N_VALUES):
        e = decode_edge_token(toks[2 + i])
        if e is None or e[0] != i:
            raise ValueError(f"bad edge token at position {2 + i}")
        table.append(e[1])
    if toks[START_MARK_POS] != START or toks[TARGET_MARK_POS] != TARGET:
        raise ValueError("missing START/TARGET markers")
    start = decode_value_token(toks[START_VALUE_POS])
    target = decode_value_token(toks[TARGET_VALUE_POS])
    if start is None or target is None:
        raise ValueError("bad start/target value token")
    if toks[QUERY_POS] != QUERY:
        raise ValueError("prompt must end with QUERY")
    return {"table": tuple(table), "start": start, "target": target}


# ---------------------------------------------------------------------------
# Examples and deterministic table-disjoint datasets
# ---------------------------------------------------------------------------
def build_example(
    table_id: int,
    start: int,
    target: int,
    k: int,
    *,
    split: str | None = None,
    index: int | None = None,
) -> dict[str, Any]:
    table_id = int(table_id)
    start, target, k = int(start), int(target), int(k)
    table = id_to_table(table_id)
    if not 1 <= k <= MAX_COUNT:
        raise ValueError(f"k={k} outside feasible unique-first-hit range 1..{MAX_COUNT}")
    orbit = orbit_until_repeat(table, start)
    if k >= len(orbit):
        raise ValueError("target is not a unique first hit at step k for this table/start")
    if orbit[k] != target:
        raise ValueError(f"target mismatch: f^{k}({start})={orbit[k]}, got {target}")
    prefix = orbit[: k + 1]
    traj = prefix[1:]  # x_1..x_k
    prev_states = prefix[:-1]
    if target in prev_states or len(set(prefix)) != k + 1:
        raise AssertionError("unique first-hit condition violated")
    hit = first_hit_time(table, start, target)
    if hit != k:
        raise AssertionError(f"first_hit_time={hit} != k={k}")
    return {
        "table_id": table_id,
        "table": table,
        "start": start,
        "target": target,
        "k": k,
        "count_idx": k - 1,
        "count_token": count_token(k),
        "split": split,
        "index": index,
        "prompt": prompt_tokens(table, start, target),
        "orbit": list(prefix),  # x_0, x_1, ..., x_k
        "trajectory": traj,  # x_1, ..., x_k
        "first_hit_time": int(hit),
        "answer_token": int(count_token(k)),
    }


def partition_table_ids(seed: int, train_frac: float = DEFAULT_TRAIN_FRAC) -> tuple[list[int], list[int]]:
    """Deterministically partition all 46,656 table IDs into disjoint pools."""
    train_frac = float(train_frac)
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must lie in (0, 1)")
    ids = list(range(N_TABLES))
    rng = random.Random(int(seed) + TABLE_SPLIT_OFFSET)
    rng.shuffle(ids)
    n_train = int(round(N_TABLES * train_frac))
    return ids[:n_train], ids[n_train:]


def _keys_hash(keys: Iterable[Iterable[int]]) -> str:
    payload = json.dumps([list(k) for k in sorted(tuple(int(x) for x in k) for k in keys)], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ids_hash(ids: Iterable[int]) -> str:
    payload = json.dumps(sorted(int(x) for x in ids), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sample_split(
    split: str,
    n: int,
    k_values: list[int],
    pool: list[int],
    rng: random.Random,
    used_keys: set[tuple[int, int, int]],
) -> tuple[list[dict[str, Any]], int]:
    if n < 0:
        raise ValueError("split size must be >= 0")
    ks = [int(k_values[i % len(k_values)]) for i in range(n)]
    rng.shuffle(ks)
    exs: list[dict[str, Any]] = []
    rejection_draws = 0
    for idx, k in enumerate(ks):
        while True:
            rejection_draws += 1
            tid = pool[rng.randrange(len(pool))]
            start = rng.randrange(N_VALUES)
            table = id_to_table(tid)
            orbit = orbit_until_repeat(table, start)
            if k < len(orbit):
                target = orbit[k]
                key = (tid, start, target)
                if key not in used_keys:
                    used_keys.add(key)
                    break
        exs.append(build_example(tid, start, target, k, split=split, index=idx))
    return exs, int(rejection_draws)


def build_datasets(
    data_cfg: dict[str, Any],
    base_seed: int,
    *,
    return_pools: bool = False,
) -> dict[str, Any]:
    """Deterministically build table-disjoint train and held-out IID eval splits.

    All 46,656 table IDs are partitioned into a train pool and an eval pool.
    Train prompts are sampled only from train-pool tables, eval prompts only
    from eval-pool tables.  Prompt key = (table_id, start, target), unique.
    K is balanced over {1..5} per split.
    """
    data_seed = int(data_cfg.get("data_seed", base_seed))
    train_size = int(data_cfg["train_size"])
    eval_size = int(data_cfg["eval_size"])
    k_values = [int(k) for k in data_cfg.get("k_values", list(range(1, MAX_COUNT + 1)))]
    if any(k < 1 or k > MAX_COUNT for k in k_values):
        raise ValueError(f"k_values must be within feasible range 1..{MAX_COUNT}: {k_values}")
    if len(set(k_values)) != len(k_values):
        raise ValueError("k_values must be unique")
    train_frac = float(data_cfg.get("train_frac", DEFAULT_TRAIN_FRAC))
    table_split_seed = int(data_cfg.get("table_split_seed", data_seed))
    train_pool, eval_pool = partition_table_ids(table_split_seed, train_frac)

    used_keys: set[tuple[int, int, int]] = set()
    rng_eval = random.Random(int(data_seed) + EVAL_RNG_OFFSET)
    eval_exs, eval_draws = _sample_split("iid", eval_size, k_values, eval_pool, rng_eval, used_keys)
    rng_train = random.Random(int(data_seed) + TRAIN_RNG_OFFSET)
    train_exs, train_draws = _sample_split("train", train_size, k_values, train_pool, rng_train, used_keys)
    splits = {"train": train_exs, "iid": eval_exs}

    key_sets = {
        s: {(int(e["table_id"]), int(e["start"]), int(e["target"])) for e in exs}
        for s, exs in splits.items()
    }
    table_sets = {s: {int(e["table_id"]) for e in exs} for s, exs in splits.items()}
    overlap = {
        "train__iid_prompt_keys": len(key_sets["train"] & key_sets["iid"]),
        "train__iid_tables": len(table_sets["train"] & table_sets["iid"]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"Dataset overlap detected: {overlap}")
    pool_overlap = len(set(train_pool) & set(eval_pool))
    pool_union = len(set(train_pool) | set(eval_pool))
    if pool_overlap != 0 or pool_union != N_TABLES:
        raise RuntimeError("table pool partition invalid")

    k_hist: dict[str, dict[str, int]] = {}
    unique_tables: dict[str, int] = {}
    unique_prompts: dict[str, int] = {}
    split_hashes: dict[str, str] = {}
    table_hist: dict[str, dict[str, int]] = {}
    for s, exs in splits.items():
        kh: dict[str, int] = {}
        th: dict[str, int] = {}
        for ex in exs:
            kh[str(ex["k"])] = kh.get(str(ex["k"]), 0) + 1
            th[str(ex["target"])] = th.get(str(ex["target"]), 0) + 1
        k_hist[s] = dict(sorted(kh.items(), key=lambda kv: int(kv[0])))
        table_hist[s] = dict(sorted(th.items(), key=lambda kv: int(kv[0])))
        unique_tables[s] = len(table_sets[s])
        unique_prompts[s] = len(key_sets[s])
        if unique_prompts[s] != len(exs):
            raise RuntimeError(f"duplicate prompt key in split {s}")
        split_hashes[s] = _keys_hash(key_sets[s])

    meta: dict[str, Any] = {
        "task": "implicit_target_stop_pointer_chasing_m6",
        "m": N_VALUES,
        "n_tables": N_TABLES,
        "vocab_size": VOCAB_SIZE,
        "n_values": N_VALUES,
        "max_count": MAX_COUNT,
        "n_counts": N_COUNTS,
        "requested_max_count": REQUESTED_MAX_COUNT,
        "feasible_max_count": MAX_COUNT,
        "feasibility_note": FEASIBILITY_NOTE,
        "prompt_len": PROMPT_LEN,
        "query_pos": QUERY_POS,
        "max_seq_len": MAX_SEQ_LEN,
        "base_seed": int(base_seed),
        "data_seed": data_seed,
        "table_split_seed": table_split_seed,
        "train_frac": train_frac,
        "train_pool_size": len(train_pool),
        "eval_pool_size": len(eval_pool),
        "train_pool_sha256": _ids_hash(train_pool),
        "eval_pool_sha256": _ids_hash(eval_pool),
        "pool_partition": {
            "union_size": pool_union,
            "intersection_size": pool_overlap,
            "covers_all_tables": bool(pool_union == N_TABLES and pool_overlap == 0),
        },
        "k_values": k_values,
        "requested_sizes": {"train": train_size, "iid": eval_size},
        "sizes": {s: len(exs) for s, exs in splits.items()},
        "k_histograms": k_hist,
        "target_histograms": table_hist,
        "unique_tables": unique_tables,
        "unique_prompts": unique_prompts,
        "prompt_key": ["table_id", "start", "target"],
        "split_key_sha256": split_hashes,
        "overlap_counts": overlap,
        "pool_overlap_count": int(pool_overlap),
        "first_hit_verified_all": True,
        "rejection_draws": {"train": train_draws, "iid": eval_draws},
        "config_signature": {
            "train_size": train_size,
            "eval_size": eval_size,
            "k_values": k_values,
            "train_frac": train_frac,
            "data_seed": data_seed,
            "table_split_seed": table_split_seed,
            "base_seed": int(base_seed),
        },
    }
    out: dict[str, Any] = {"splits": splits, "meta": meta}
    if return_pools:
        out["pools"] = {"train": train_pool, "eval": eval_pool}
    return out


def save_dataset(out_dir: str | Path, data: dict[str, Any], pools: dict[str, list[int]] | None = None) -> Path:
    data_dir = Path(out_dir) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, exs in data["splits"].items():
        np.savez_compressed(
            data_dir / f"{split}.npz",
            table_id=np.asarray([e["table_id"] for e in exs], dtype=np.int32),
            start=np.asarray([e["start"] for e in exs], dtype=np.int8),
            target=np.asarray([e["target"] for e in exs], dtype=np.int8),
            k=np.asarray([e["k"] for e in exs], dtype=np.int8),
        )
    if pools is not None:
        np.savez_compressed(
            data_dir / "table_pools.npz",
            train=np.asarray(pools["train"], dtype=np.int32),
            eval=np.asarray(pools["eval"], dtype=np.int32),
        )
    with (data_dir / "split_meta.json").open("w", encoding="utf-8") as f:
        json.dump(data["meta"], f, indent=2)
        f.write("\n")
    return data_dir


def load_dataset(out_dir: str | Path) -> dict[str, Any]:
    data_dir = Path(out_dir) / "data"
    with (data_dir / "split_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    splits: dict[str, list[dict[str, Any]]] = {}
    for split in meta["sizes"]:
        arr = np.load(data_dir / f"{split}.npz")
        splits[split] = [
            build_example(int(tid), int(st), int(tg), int(k), split=split, index=i)
            for i, (tid, st, tg, k) in enumerate(
                zip(arr["table_id"].tolist(), arr["start"].tolist(), arr["target"].tolist(), arr["k"].tolist())
            )
        ]
    return {"splits": splits, "meta": meta}


def load_or_build_dataset(out_dir: str | Path, data_cfg: dict[str, Any], base_seed: int) -> dict[str, Any]:
    data_dir = Path(out_dir) / "data"
    meta_path = data_dir / "split_meta.json"
    data_seed = int(data_cfg.get("data_seed", base_seed))
    train_size = int(data_cfg["train_size"])
    eval_size = int(data_cfg["eval_size"])
    k_values = [int(k) for k in data_cfg.get("k_values", list(range(1, MAX_COUNT + 1)))]
    train_frac = float(data_cfg.get("train_frac", DEFAULT_TRAIN_FRAC))
    table_split_seed = int(data_cfg.get("table_split_seed", data_seed))
    sig = {
        "train_size": train_size,
        "eval_size": eval_size,
        "k_values": k_values,
        "train_frac": train_frac,
        "data_seed": data_seed,
        "table_split_seed": table_split_seed,
        "base_seed": int(base_seed),
    }
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            needed = ["train", "iid"]
            if meta.get("config_signature") == sig and all((data_dir / f"{s}.npz").exists() for s in needed):
                return load_dataset(out_dir)
        except Exception:
            pass
    data = build_datasets(data_cfg, base_seed, return_pools=True)
    save_dataset(out_dir, data, pools=data["pools"])
    return {"splits": data["splits"], "meta": data["meta"]}
