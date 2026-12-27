"""Shared utilities: seeding, device selection, JSON IO, timing, OOM fallback."""

from __future__ import annotations

import json
import math
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import torch

T = TypeVar("T")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA if available)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        try:
            torch.cuda.manual_seed_all(seed)
        except Exception:
            pass


def _cuda_memory_info() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(0)
        return int(free), int(total)
    except Exception:
        try:
            free, total = torch.cuda.mem_get_info()
            return int(free), int(total)
        except Exception:
            return None


def resolve_device(requested: str = "auto", min_free_gb: float = 2.0) -> tuple[torch.device, dict[str, Any]]:
    """Select a device.

    auto: use CUDA only when available and the GPU currently has at least
    ``min_free_gb`` GiB free; otherwise CPU. Explicit ``cpu``/``cuda`` override.
    """
    requested = (requested or "auto").lower()
    info: dict[str, Any] = {
        "requested": requested,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": None,
        "cuda_free_gb": None,
        "cuda_total_gb": None,
        "min_free_gb": float(min_free_gb),
        "reason": "",
    }
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unknown device option: {requested!r}")

    if torch.cuda.is_available():
        try:
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
        except Exception:
            info["cuda_device_name"] = "unknown"
        mem = _cuda_memory_info()
        if mem is not None:
            free, total = mem
            info["cuda_free_gb"] = round(free / (1024**3), 3)
            info["cuda_total_gb"] = round(total / (1024**3), 3)

    if requested == "cpu":
        info["reason"] = "explicit cpu requested"
        return torch.device("cpu"), info

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available")
        info["reason"] = "explicit cuda requested"
        return torch.device("cuda"), info

    # auto
    if not torch.cuda.is_available():
        info["reason"] = "CUDA not available"
        return torch.device("cpu"), info
    if info["cuda_free_gb"] is None:
        info["reason"] = "CUDA free-memory query failed"
        return torch.device("cpu"), info
    if info["cuda_free_gb"] >= float(min_free_gb):
        info["reason"] = (
            f"CUDA free memory {info['cuda_free_gb']:.2f} GiB >= threshold {min_free_gb:.2f} GiB"
        )
        return torch.device("cuda"), info
    info["reason"] = (
        f"CUDA free memory {info['cuda_free_gb']:.2f} GiB < threshold {min_free_gb:.2f} GiB; using CPU"
    )
    return torch.device("cpu"), info


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):  # type: ignore[attr-defined]
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "gpu" in msg or "cublas" in msg or "cudnn" in msg)


def run_with_oom_fallback(
    fn: Callable[[torch.device], T],
    device: torch.device,
    label: str,
) -> tuple[T, torch.device]:
    """Run ``fn(device)``; on CUDA OOM retry the whole call on CPU."""
    try:
        return fn(device), device
    except BaseException as exc:  # noqa: BLE001 - re-raised unless OOM on CUDA
        if device.type == "cuda" and is_oom_error(exc):
            print(f"[oom] {label}: CUDA OOM ({exc}); clearing cache and retrying on CPU", flush=True)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return fn(torch.device("cpu")), torch.device("cpu")
        raise


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/torch/path objects into JSON-friendly values."""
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
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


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


@contextmanager
def timer():
    start = time.perf_counter()
    box = {"seconds": 0.0}
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def fmt_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{seconds / 60:.1f}m"
