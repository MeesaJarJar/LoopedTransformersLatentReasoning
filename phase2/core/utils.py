"""Shared utilities for Phase 2: seeding, device selection, IO, timing, logging."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import torch

T = TypeVar("T")

# phase2/core/utils.py -> parents[2] is the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE2_ROOT = Path(__file__).resolve().parents[1]


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _cuda_utilization_pct() -> float | None:
    """Best-effort nvidia-smi GPU utilization query (None if unavailable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode != 0:
            return None
        first = out.stdout.strip().splitlines()[0].split(",")[0].strip()
        return float(first)
    except Exception:
        return None


def _tiny_loop_speed_check() -> dict[str, Any]:
    """Compare a tiny 4-loop train step on CPU vs CUDA without disturbing RNG state.

    Tiny models spend most time in Python/kernel launch overhead; a GPU that is
    'free' by memory can still be slower than a multi-core CPU. Auto device
    selection uses this measured speedup as an additional 'reasonably free'
    check.
    """
    try:
        from .models import ModelSpec, build_model

        spec = ModelSpec(
            task="pointer_chasing", variant="looped", vocab_size=50, max_seq_len=48,
            d_model=64, n_heads=4, d_ff=128, n_layers=4, dropout=0.0,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        ids = torch.randint(0, 50, (64, 20), generator=gen)
        tgt = torch.randint(0, 50, (64 * 20,), generator=gen)

        cpu_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            def bench(dev: torch.device, warmup: int, iters: int) -> float:
                model = build_model(spec, device=dev)
                model.train()
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
                inp = ids.to(dev)
                target = tgt.to(dev)
                for _ in range(warmup + iters):
                    opt.zero_grad(set_to_none=True)
                    logits = model(inp)
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 50), target)
                    loss.backward()
                    opt.step()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(iters):
                    opt.zero_grad(set_to_none=True)
                    logits = model(inp)
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 50), target)
                    loss.backward()
                    opt.step()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                return time.perf_counter() - t0

            cpu_t = bench(torch.device("cpu"), warmup=1, iters=2)
            cuda_t = bench(torch.device("cuda"), warmup=2, iters=2)
        finally:
            torch.random.set_rng_state(cpu_state)
            if cuda_states is not None:
                try:
                    torch.cuda.set_rng_state_all(cuda_states)
                except Exception:
                    pass
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return {
            "cpu_seconds": round(cpu_t, 4),
            "cuda_seconds": round(cuda_t, 4),
            "cuda_speedup": round(cpu_t / max(cuda_t, 1e-9), 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def resolve_device(
    requested: str = "auto",
    min_free_gb: float = 1.0,
    max_utilization_pct: float = 30.0,
    speed_check: bool = True,
    min_cuda_speedup: float = 1.0,
) -> tuple[torch.device, dict[str, Any]]:
    """Select a device.

    auto: use CUDA only when available, the GPU currently has at least
    ``min_free_gb`` GiB free, and (if nvidia-smi is available) its utilization
    is at most ``max_utilization_pct`` -- i.e. the GPU is reasonably free.
    Otherwise CPU. Shared/contended GPUs make tiny-model training and
    generation slower than CPU due to launch overhead and contention.
    Explicit cpu/cuda override.
    """
    requested = (requested or "auto").lower()
    info: dict[str, Any] = {
        "requested": requested,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
        "cuda_device_name": None,
        "cuda_free_gb": None,
        "cuda_total_gb": None,
        "cuda_utilization_pct": None,
        "min_free_gb": float(min_free_gb),
        "max_utilization_pct": float(max_utilization_pct),
        "speed_check": bool(speed_check),
        "tiny_speed_check": None,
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
        info["cuda_utilization_pct"] = _cuda_utilization_pct()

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
    if info["cuda_free_gb"] < float(min_free_gb):
        info["reason"] = (
            f"CUDA free memory {info['cuda_free_gb']:.2f} GiB < threshold {min_free_gb:.2f} GiB; using CPU"
        )
        return torch.device("cpu"), info
    util = info.get("cuda_utilization_pct")
    if util is not None and float(util) > float(max_utilization_pct):
        info["reason"] = (
            f"CUDA utilization {float(util):.0f}% > threshold {float(max_utilization_pct):.0f}% (GPU busy); using CPU"
        )
        return torch.device("cpu"), info
    util_txt = "unknown" if util is None else f"{float(util):.0f}%"
    if speed_check:
        sc = _tiny_loop_speed_check()
        info["tiny_speed_check"] = sc
        if "error" in sc:
            info["reason"] = (
                f"CUDA free memory {info['cuda_free_gb']:.2f} GiB, utilization {util_txt}, but tiny speed check failed "
                f"({sc['error']}); using CPU"
            )
            return torch.device("cpu"), info
        if float(sc["cuda_speedup"]) < float(min_cuda_speedup):
            info["reason"] = (
                f"CUDA free memory {info['cuda_free_gb']:.2f} GiB, utilization {util_txt}, but tiny-model CUDA step is "
                f"not faster than CPU (CUDA {sc['cuda_seconds']*1e3:.1f} ms vs CPU {sc['cpu_seconds']*1e3:.1f} ms, "
                f"speedup {sc['cuda_speedup']:.2f}x < {float(min_cuda_speedup):.2f}x); using CPU"
            )
            return torch.device("cpu"), info
        info["reason"] = (
            f"CUDA free memory {info['cuda_free_gb']:.2f} GiB >= threshold {min_free_gb:.2f} GiB, utilization "
            f"{util_txt} <= {float(max_utilization_pct):.0f}%, tiny-model speedup {sc['cuda_speedup']:.2f}x >= "
            f"{float(min_cuda_speedup):.2f}x"
        )
        return torch.device("cuda"), info
    info["reason"] = (
        f"CUDA free memory {info['cuda_free_gb']:.2f} GiB >= threshold {min_free_gb:.2f} GiB and "
        f"utilization {util_txt} <= {float(max_utilization_pct):.0f}%"
    )
    return torch.device("cuda"), info


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):  # type: ignore[attr-defined]
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "gpu" in msg or "cublas" in msg or "cudnn" in msg)


def run_with_oom_fallback(
    fn: Callable[[torch.device], T],
    device: torch.device,
    label: str,
    log_fn: Callable[[str], None] = print,
) -> tuple[T, torch.device]:
    """Run ``fn(device)``; on CUDA OOM retry the whole call on CPU."""
    try:
        return fn(device), device
    except BaseException as exc:  # noqa: BLE001 - re-raised unless OOM on CUDA
        if device.type == "cuda" and is_oom_error(exc):
            log_fn(f"[oom] {label}: CUDA OOM ({exc}); clearing cache and retrying on CPU")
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
    minutes = seconds / 60.0
    if minutes < 60:
        return f"{minutes:.1f}m"
    return f"{minutes / 60.0:.2f}h"


class RunLogger:
    """Print to stdout and append the same lines to a log file."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            ensure_dir(self.log_path.parent)

    def log(self, msg: str) -> None:
        line = str(msg)
        print(line, flush=True)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
