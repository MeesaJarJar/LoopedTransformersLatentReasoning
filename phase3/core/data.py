"""Clean table-disjoint benchmark data for Phase 3.

Same task/tokenization/encoding as Phase 2 (m=6 iterated finite function),
but the 46,656 function-table IDs are deterministically partitioned into a
disjoint TRAIN pool and EVAL pool:

    ids = list(range(46656)); random.Random(pool_seed).shuffle(ids)
    train_pool = sorted(ids[:train_pool_size])     # default 31,104 = 2/3
    eval_pool  = sorted(ids[train_pool_size:])     # default 15,552 = 1/3
    pool_seed  = base_seed + data.pool_seed_offset (default offset 9001)

All train prompts are sampled only from train_pool tables; IID / OOD_MID /
OOD_LONG prompts only from eval_pool tables. Prompt keys (table_id, start, k)
are unique within each split and globally (train rejects eval keys). Eval
splits are generated with independent RNG streams before train, so eval splits
are identical across train sizes; the train RNG stream is sequential, so a
smaller train_size yields an exact prefix of a larger one.

Design difference vs Phase 2: Phase 2 only enforced prompt-key disjointness;
table IDs could repeat across train/eval with a different start/k. Phase 3
enforces table-ID disjointness as well, so OOD/ID accuracy measures transfer to
unseen function tables.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from phase2.core import tasks as T
from phase2.core.utils import ensure_dir, load_json, save_json

N_TABLES = T.N_TABLES  # 46,656
DEFAULT_TRAIN_POOL_SIZE = 31104  # 2/3 of 46,656
DEFAULT_POOL_SEED_OFFSET = 9001
DEFAULT_RNG_OFFSETS = {"iid": 101, "ood_mid": 102, "ood_long": 103, "train": 104}
DEFAULT_EVAL_K_RANGES = {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]}
SPLITS = ("iid", "ood_mid", "ood_long")


def _ids_hash(ids: Iterable[int]) -> str:
    arr = np.asarray(sorted(int(x) for x in ids), dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _keys_hash(keys: Iterable[tuple[int, int, int]]) -> str:
    payload = json.dumps(sorted((int(a), int(b), int(c)) for a, b, c in keys), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_table_pools(pool_seed: int, train_pool_size: int = DEFAULT_TRAIN_POOL_SIZE) -> dict[str, Any]:
    """Deterministically partition table IDs into disjoint train/eval pools."""
    pool_seed = int(pool_seed)
    train_pool_size = int(train_pool_size)
    if not 1 <= train_pool_size < N_TABLES:
        raise ValueError(f"train_pool_size must be in [1, {N_TABLES - 1}], got {train_pool_size}")
    ids = list(range(N_TABLES))
    rng = random.Random(pool_seed)
    rng.shuffle(ids)
    train_pool = tuple(sorted(ids[:train_pool_size]))
    eval_pool = tuple(sorted(ids[train_pool_size:]))
    if set(train_pool) & set(eval_pool):
        raise RuntimeError("table pool overlap detected")
    return {
        "pool_seed": pool_seed,
        "train_pool_size": len(train_pool),
        "eval_pool_size": len(eval_pool),
        "train_pool": train_pool,
        "eval_pool": eval_pool,
        "train_pool_sha256": _ids_hash(train_pool),
        "eval_pool_sha256": _ids_hash(eval_pool),
    }


def _balanced_ks(ks_allowed: list[int], n: int, rng: random.Random) -> list[int]:
    n = int(n)
    m = len(ks_allowed)
    if m == 0:
        raise ValueError("empty k range")
    base, rem = divmod(n, m)
    ks = [k for i, k in enumerate(ks_allowed) for _ in range(base + (1 if i < rem else 0))]
    rng.shuffle(ks)
    return ks


def _sample_keys(
    rng: random.Random,
    ks: list[int],
    pool: tuple[int, ...],
    forbidden: set[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    keys: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    pool_size = len(pool)
    for k in ks:
        while True:
            table_id = int(pool[rng.randrange(pool_size)])
            start = rng.randrange(T.N_VALUES)
            key = (table_id, start, int(k))
            if key not in forbidden and key not in seen:
                break
        seen.add(key)
        keys.append(key)
    return keys


def _split_reuse_stats(examples: list[dict[str, Any]]) -> dict[str, Any]:
    table_counts = Counter(int(ex["table_id"]) for ex in examples)
    pair_counts = Counter((int(ex["table_id"]), int(ex["start"])) for ex in examples)
    n = len(examples)
    uniq_t = len(table_counts)
    return {
        "n_prompts": n,
        "unique_tables": uniq_t,
        "unique_table_start_pairs": len(pair_counts),
        "mean_prompts_per_unique_table": (float(n / uniq_t) if uniq_t else None),
        "max_prompts_per_table": (int(max(table_counts.values())) if table_counts else 0),
        "tables_with_multiple_prompts": int(sum(1 for c in table_counts.values() if c > 1)),
        "mean_prompts_per_table_start_pair": (float(n / len(pair_counts)) if pair_counts else None),
    }


def build_clean_datasets(data_cfg: dict[str, Any], base_seed: int) -> dict[str, Any]:
    """Build clean train and eval splits with table- and prompt-key disjointness."""
    base_seed = int(base_seed)
    pool_seed_offset = int(data_cfg.get("pool_seed_offset", DEFAULT_POOL_SEED_OFFSET))
    pool_seed = base_seed + pool_seed_offset
    train_pool_size = int(data_cfg.get("train_pool_size", DEFAULT_TRAIN_POOL_SIZE))
    pools = build_table_pools(pool_seed, train_pool_size)
    train_pool, eval_pool = pools["train_pool"], pools["eval_pool"]
    train_set, eval_set = set(train_pool), set(eval_pool)
    train_k = [int(k) for k in data_cfg.get("train_k", list(range(1, 9)))]
    train_size = int(data_cfg["train_size"])
    eval_sizes = {s: int(data_cfg["eval_sizes"][s]) for s in SPLITS}
    eval_k_ranges = data_cfg.get("eval_k_ranges", DEFAULT_EVAL_K_RANGES)
    rng_offsets = dict(DEFAULT_RNG_OFFSETS)
    rng_offsets.update({k: int(v) for k, v in data_cfg.get("rng_offsets", {}).items()})

    eval_keys: dict[str, list[tuple[int, int, int]]] = {}
    used_eval: set[tuple[int, int, int]] = set()
    for split in SPLITS:
        lo, hi = int(eval_k_ranges[split][0]), int(eval_k_ranges[split][1])
        if lo < 1 or hi < lo:
            raise ValueError(f"invalid eval k range for {split}: {eval_k_ranges[split]}")
        ks_allowed = list(range(lo, hi + 1))
        rng = random.Random(base_seed + rng_offsets[split])
        ks = _balanced_ks(ks_allowed, eval_sizes[split], rng)
        keys = _sample_keys(rng, ks, eval_pool, used_eval)
        used_eval |= set(keys)
        eval_keys[split] = keys

    # Separate RNG streams for the k schedule and for table/start draws so that a smaller
    # train_size yields an exact prefix of a larger train_size (the k stream and the key
    # stream are consumed in the same order regardless of the requested total size).
    rng_train_k = random.Random(base_seed + rng_offsets["train"])
    rng_train_keys = random.Random(base_seed + rng_offsets["train"] + 500)
    ks_train = [int(train_k[rng_train_k.randrange(len(train_k))]) for _ in range(train_size)]
    train_keys = _sample_keys(rng_train_keys, ks_train, train_pool, used_eval)

    all_keys: dict[str, list[tuple[int, int, int]]] = {"train": train_keys, **eval_keys}
    splits: dict[str, list[dict[str, Any]]] = {}
    for split, keys in all_keys.items():
        splits[split] = [
            T.build_example(tid, st, k, split=split, index=i)
            for i, (tid, st, k) in enumerate(keys)
        ]

    # ---- verification and metadata ----
    key_sets = {s: set(k) for s, k in all_keys.items()}
    table_sets = {s: {int(e["table_id"]) for e in exs} for s, exs in splits.items()}
    pair_sets = {s: {(int(e["table_id"]), int(e["start"])) for e in exs} for s, exs in splits.items()}
    overlap_names = [
        ("train", "iid"), ("train", "ood_mid"), ("train", "ood_long"),
        ("iid", "ood_mid"), ("iid", "ood_long"), ("ood_mid", "ood_long"),
    ]
    prompt_overlap = {f"{a}__{b}": len(key_sets[a] & key_sets[b]) for a, b in overlap_names}
    table_overlap_all = {f"{a}__{b}": len(table_sets[a] & table_sets[b]) for a, b in overlap_names}
    # Requirement: zero table-ID overlap between TRAIN and every eval split. Eval splits all draw from the
    # common eval pool, so eval-eval table reuse is allowed and reported separately as informational.
    train_eval_pairs = [("train", "iid"), ("train", "ood_mid"), ("train", "ood_long")]
    table_overlap_train_eval = {f"{a}__{b}": table_overlap_all[f"{a}__{b}"] for a, b in train_eval_pairs}
    eval_eval_pairs = [("iid", "ood_mid"), ("iid", "ood_long"), ("ood_mid", "ood_long")]
    table_overlap_eval_eval = {f"{a}__{b}": table_overlap_all[f"{a}__{b}"] for a, b in eval_eval_pairs}
    if any(prompt_overlap.values()):
        raise RuntimeError(f"prompt-key overlap detected: {prompt_overlap}")
    if any(table_overlap_train_eval.values()):
        raise RuntimeError(f"train/eval table-ID overlap detected: {table_overlap_train_eval}")
    for split, exs in splits.items():
        keys = all_keys[split]
        if len(set(keys)) != len(keys) or len(exs) != len(keys):
            raise RuntimeError(f"duplicate prompts within split {split}")
        tids = {int(e["table_id"]) for e in exs}
        if split == "train":
            if not tids <= train_set:
                raise RuntimeError("train split contains eval-pool table(s)")
        else:
            if not tids <= eval_set:
                raise RuntimeError(f"eval split {split} contains train-pool table(s)")

    k_histograms: dict[str, dict[str, int]] = {}
    reuse: dict[str, dict[str, Any]] = {}
    for split, exs in splits.items():
        kh: dict[str, int] = {}
        for ex in exs:
            kh[str(int(ex["k"]))] = kh.get(str(int(ex["k"])), 0) + 1
        k_histograms[split] = dict(sorted(kh.items(), key=lambda kv: int(kv[0])))
        reuse[split] = _split_reuse_stats(exs)

    # train table overlap with each eval split and with union of eval pools
    train_tables = table_sets["train"]
    eval_union = table_sets["iid"] | table_sets["ood_mid"] | table_sets["ood_long"]
    eval_pool_unused = len(eval_set - eval_union)
    train_pool_unused = len(train_set - train_tables)

    meta: dict[str, Any] = {
        "dataset_schema": "phase3-clean-table-disjoint-v1",
        "task": "iterated_finite_function_m6",
        "base_seed": base_seed,
        "pool_seed": pool_seed,
        "pool_seed_offset": pool_seed_offset,
        "pool_rule": (
            "random.Random(base_seed + pool_seed_offset).shuffle(list(range(46656))); "
            "first train_pool_size IDs sorted -> train pool, remaining sorted -> eval pool"
        ),
        "train_pool_size": pools["train_pool_size"],
        "eval_pool_size": pools["eval_pool_size"],
        "train_pool_sha256": pools["train_pool_sha256"],
        "eval_pool_sha256": pools["eval_pool_sha256"],
        "rng_offsets": rng_offsets,
        "m": T.N_VALUES,
        "n_tables": N_TABLES,
        "vocab_size": T.VOCAB_SIZE,
        "max_seq_len": T.MAX_SEQ_LEN,
        "train_k": train_k,
        "eval_k_ranges": {k: [int(v[0]), int(v[1])] for k, v in eval_k_ranges.items()},
        "requested_sizes": {"train": train_size, **eval_sizes},
        "sizes": {s: len(v) for s, v in splits.items()},
        "k_histograms": k_histograms,
        "unique_tables": {s: reuse[s]["unique_tables"] for s in splits},
        "table_reuse": reuse,
        "table_pool_usage": {
            "train_tables_used": len(train_tables),
            "train_pool_unused": int(train_pool_unused),
            "eval_tables_used_union": int(len(eval_union)),
            "eval_pool_unused": int(eval_pool_unused),
            "train_table_ids_inside_train_pool": int(len(train_tables & train_set)),
            "eval_table_ids_inside_eval_pool": int(len(eval_union & eval_set)),
            "train_table_ids_inside_eval_pool": int(len(train_tables & eval_set)),
            "eval_table_ids_inside_train_pool": int(len(eval_union & train_set)),
        },
        "overlap_counts": {
            "prompt_key": prompt_overlap,
            "table_id": table_overlap_train_eval,
            "table_id_eval_eval_informational": table_overlap_eval_eval,
        },
        "prompt_key": ["table_id", "start", "k"],
        "split_key_sha256": {s: _keys_hash(all_keys[s]) for s in all_keys},
        "train_size_prefix_rule": "train RNG stream is sequential; smaller train_size is an exact prefix of larger train_size (same eval config)",
        "config_signature": {
            "train_size": train_size,
            "train_k": train_k,
            "eval_sizes": eval_sizes,
            "eval_k_ranges": {k: [int(v[0]), int(v[1])] for k, v in eval_k_ranges.items()},
            "base_seed": base_seed,
            "pool_seed": pool_seed,
            "train_pool_size": train_pool_size,
            "rng_offsets": rng_offsets,
        },
    }
    # pool membership hashes are stored without leaking the full pool lists into every run
    return {"splits": splits, "meta": meta}


def save_clean_dataset(out_dir: str | Path, data: dict[str, Any]) -> Path:
    data_dir = ensure_dir(Path(out_dir) / "data")
    for split, exs in data["splits"].items():
        np.savez_compressed(
            data_dir / f"{split}.npz",
            table_id=np.asarray([e["table_id"] for e in exs], dtype=np.int32),
            start=np.asarray([e["start"] for e in exs], dtype=np.int8),
            k=np.asarray([e["k"] for e in exs], dtype=np.int8),
        )
    save_json(data_dir / "split_meta.json", data["meta"])
    return data_dir


def load_clean_dataset(out_dir: str | Path) -> dict[str, Any]:
    data_dir = Path(out_dir) / "data"
    meta = load_json(data_dir / "split_meta.json")
    if meta.get("dataset_schema") != "phase3-clean-table-disjoint-v1":
        raise ValueError(f"unexpected dataset schema: {meta.get('dataset_schema')!r}")
    splits: dict[str, list[dict[str, Any]]] = {}
    for split in meta["sizes"]:
        arr = np.load(data_dir / f"{split}.npz")
        tids = arr["table_id"].tolist()
        starts = arr["start"].tolist()
        ks = arr["k"].tolist()
        arr.close()
        splits[split] = [
            T.build_example(int(tid), int(st), int(k), split=split, index=i)
            for i, (tid, st, k) in enumerate(zip(tids, starts, ks))
        ]
    return {"splits": splits, "meta": meta}


def load_or_build_clean_dataset(out_dir: str | Path, data_cfg: dict[str, Any], base_seed: int) -> dict[str, Any]:
    """Load saved clean splits if config signature matches; otherwise rebuild and save."""
    data_dir = Path(out_dir) / "data"
    base_seed = int(base_seed)
    train_k = [int(k) for k in data_cfg.get("train_k", list(range(1, 9)))]
    eval_sizes = {s: int(data_cfg["eval_sizes"][s]) for s in SPLITS}
    eval_k_ranges = data_cfg.get("eval_k_ranges", DEFAULT_EVAL_K_RANGES)
    rng_offsets = dict(DEFAULT_RNG_OFFSETS)
    rng_offsets.update({k: int(v) for k, v in data_cfg.get("rng_offsets", {}).items()})
    pool_seed_offset = int(data_cfg.get("pool_seed_offset", DEFAULT_POOL_SEED_OFFSET))
    train_pool_size = int(data_cfg.get("train_pool_size", DEFAULT_TRAIN_POOL_SIZE))
    sig = {
        "train_size": int(data_cfg["train_size"]),
        "train_k": train_k,
        "eval_sizes": eval_sizes,
        "eval_k_ranges": {k: [int(v[0]), int(v[1])] for k, v in eval_k_ranges.items()},
        "base_seed": base_seed,
        "pool_seed": base_seed + pool_seed_offset,
        "train_pool_size": train_pool_size,
        "rng_offsets": rng_offsets,
    }
    meta_path = data_dir / "split_meta.json"
    if meta_path.exists():
        try:
            meta = load_json(meta_path)
            needed = ["train", "iid", "ood_mid", "ood_long"]
            if meta.get("config_signature") == sig and all((data_dir / f"{s}.npz").exists() for s in needed):
                return load_clean_dataset(out_dir)
        except Exception:
            pass
    data = build_clean_datasets(data_cfg, base_seed)
    save_clean_dataset(out_dir, data)
    return data
