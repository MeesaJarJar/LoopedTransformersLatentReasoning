"""Shared helpers for Phase 3 cost scripts (paths, subsetting, JSON/CSV, env)."""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OFFICIAL_DIR = REPO_ROOT / "results" / "phase2" / "official"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "phase3" / "cost"
SPLITS: tuple[str, ...] = ("iid", "ood_mid", "ood_long")
TARGET_SPLIT_LABELS = {"iid": "IID", "ood_mid": "OOD_MID", "ood_long": "OOD_LONG"}
TASK_ROOT = REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: str | Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    rows = list(rows)
    if fieldnames is None:
        fields: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        fieldnames = fields
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _csv_cell(row.get(k)) for k in fieldnames})


def _csv_cell(val: Any) -> Any:
    if isinstance(val, (list, tuple, dict)):
        return json.dumps(to_jsonable(val), separators=(",", ":"))
    if isinstance(val, (np.floating, np.integer, np.bool_)):
        return to_jsonable(val)
    if isinstance(val, float) and not math.isfinite(val):
        return ""
    return val


def parse_int_list(text: str) -> list[int]:
    out = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def parse_str_list(text: str) -> list[str]:
    return [p.strip() for p in str(text).split(",") if p.strip()]


def load_eval_splits(official_dir: str | Path, splits: Sequence[str] = SPLITS) -> dict[str, list[dict[str, Any]]]:
    """Load only evaluation splits from the Phase 2 official data directory.

    Mirrors ``phase2.core.tasks.load_dataset`` for iid/ood_mid/ood_long without
    rebuilding the 12k training split.
    """
    from phase2.core.tasks import build_example

    official_dir = Path(official_dir)
    data_dir = official_dir / "data"
    out: dict[str, list[dict[str, Any]]] = {}
    for split in splits:
        arr = np.load(data_dir / f"{split}.npz")
        tids = arr["table_id"].tolist()
        starts = arr["start"].tolist()
        ks = arr["k"].tolist()
        out[split] = [
            build_example(int(tid), int(st), int(k), split=split, index=i)
            for i, (tid, st, k) in enumerate(zip(tids, starts, ks))
        ]
    return out


def stratified_subset_indices(examples: Sequence[dict[str, Any]], n: int, seed: int = 0) -> list[int]:
    """Deterministic k-stratified subset indices (sorted global indices).

    Quotas across distinct k values are as equal as possible (balanced k, like
    the official splits).  Within each k, indices are sampled without
    replacement with a local RNG seeded from ``seed`` and k, then sorted so the
    original split order is preserved.  ``n <= 0`` or ``n >= len(examples)``
    selects everything.
    """
    N = len(examples)
    n = int(n)
    if n <= 0 or n >= N:
        return list(range(N))
    groups: dict[int, list[int]] = defaultdict(list)
    for i, ex in enumerate(examples):
        groups[int(ex["k"])].append(i)
    ks = sorted(groups.keys())
    K = len(ks)
    base = n // K
    rem = n % K
    quotas = {k: base + (1 if j < rem else 0) for j, k in enumerate(ks)}
    chosen: list[int] = []
    for k in ks:
        idxs = groups[k]
        q = min(int(quotas[k]), len(idxs))
        rng = random.Random(int(seed) * 1000003 + int(k) * 9176 + 17)
        picked = rng.sample(idxs, q)
        chosen.extend(picked)
    # If some k had fewer examples than its quota (not the case for official
    # splits), top up deterministically from remaining indices.
    if len(chosen) < n:
        chosen_set = set(chosen)
        remaining = [i for i in range(N) if i not in chosen_set]
        rng = random.Random(int(seed) * 1000003 + 991)
        chosen.extend(rng.sample(remaining, n - len(chosen)))
    return sorted(int(i) for i in chosen[:n])


def ms_stats(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def cpu_load_snapshot(note: str = "") -> dict[str, Any]:
    info: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "note": note,
        "cpu_percent": None,
        "load_avg_1m": None,
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        import psutil

        info["cpu_percent"] = float(psutil.cpu_percent(interval=0.25))
        info["cpu_count_logical"] = int(psutil.cpu_count(logical=True) or os.cpu_count() or 0)
        info["memory_percent"] = float(psutil.virtual_memory().percent)
        info["process_cpu_percent"] = float(psutil.Process().cpu_percent(interval=None))
    except Exception:
        pass
    try:
        if hasattr(os, "getloadavg"):
            info["load_avg_1m"] = float(os.getloadavg()[0])
    except Exception:
        pass
    return info


def collect_env(device: str, num_threads: int) -> dict[str, Any]:
    import torch

    env: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "device": str(device),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "requested_num_threads": int(num_threads),
        "cpu_count": os.cpu_count(),
        "processor": platform.processor(),
        "processor_identifier": os.environ.get("PROCESSOR_IDENTIFIER"),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        import psutil

        env["cpu_freq_mhz"] = None
        try:
            f = psutil.cpu_freq()
            if f is not None:
                env["cpu_freq_mhz"] = float(f.current)
        except Exception:
            pass
        env["memory_total_gb"] = float(psutil.virtual_memory().total / (1024**3))
    except Exception:
        pass
    return env


def configure_torch_threads(num_threads: int) -> dict[str, int]:
    import torch

    n = max(1, int(num_threads))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Interop threads can only be set before parallel work starts; harmless
        # to skip if something already initialized the pool.
        pass
    return {"torch_num_threads": int(torch.get_num_threads()), "torch_num_interop_threads": int(torch.get_num_interop_threads())}


def load_official_summary(official_dir: str | Path) -> dict[str, Any]:
    return load_json(Path(official_dir) / "summary.json")


def official_cot_lookup(summary: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
    """(split, condition_id, budget) -> aggregate row."""
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in summary.get("aggregates", {}).get("cot", []):
        out[(str(row["split"]), str(row["condition_id"]), int(row["budget"]))] = row
    return out


def official_direct_seed0_lookup(summary: dict[str, Any]) -> dict[tuple[str, str, str], float]:
    """(split, condition_id, t_key) -> seed-0 accuracy from official per-seed rows.

    Key ``t_key`` is ``str(t)`` for integer t and ``"k"`` for adaptive headline.
    """
    out: dict[tuple[str, str, str, str], float] = {}
    for row in summary.get("direct_rows", []):
        if int(row.get("seed_index", 0)) != 0:
            continue
        out[(str(row["split"]), str(row["condition_id"]), str(row["t"]))] = float(row["accuracy"])
    return out


def official_direct_sweep_lookup(summary: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """(split, condition_id, t_key) -> aggregate sweep row (3-seed stats)."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in summary.get("aggregates", {}).get("direct_loop_sweep", []):
        out[(str(row["split"]), str(row["condition_id"]), str(row["t"]))] = row
    return out


def official_direct_headline_lookup(summary: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in summary.get("aggregates", {}).get("direct_headline", []):
        out[(str(row["split"]), str(row["condition_id"]))] = row
    return out


def print_progress(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
