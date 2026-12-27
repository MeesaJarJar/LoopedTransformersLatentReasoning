"""Device selection following Phase 2 auto policy (CPU unless GPU is genuinely free)."""

from __future__ import annotations

import subprocess
import time
from typing import Any

import torch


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
    """Compare a tiny 4-loop train step on CPU vs CUDA without disturbing RNG state."""
    try:
        from .models import ModelSpec, build_model

        spec = ModelSpec(
            variant="looped", vocab_size=53, max_seq_len=16, d_model=64, n_heads=4, d_ff=128,
            n_layers=4, t_max=4, dropout=0.0,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        ids = torch.randint(0, 53, (64, 13), generator=gen)
        tgt = torch.randint(0, 5, (64,), generator=gen)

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
                    logits = model(inp, n_loops=4)
                    loss = torch.nn.functional.cross_entropy(logits, target)
                    loss.backward()
                    opt.step()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(iters):
                    opt.zero_grad(set_to_none=True)
                    logits = model(inp, n_loops=4)
                    loss = torch.nn.functional.cross_entropy(logits, target)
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
    min_free_gb: float = 8.0,
    max_utilization_pct: float = 10.0,
    speed_check: bool = True,
) -> tuple[torch.device, dict[str, Any]]:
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
            info["reason"] = f"tiny speed check failed ({sc['error']}); using CPU"
            return torch.device("cpu"), info
        if float(sc["cuda_speedup"]) < 1.0:
            info["reason"] = (
                f"tiny-model CUDA step not faster than CPU (speedup {sc['cuda_speedup']:.2f}x < 1.0x); using CPU"
            )
            return torch.device("cpu"), info
    info["reason"] = (
        f"CUDA free memory {info['cuda_free_gb']:.2f} GiB >= threshold {min_free_gb:.2f} GiB, "
        f"utilization {util_txt} <= {max_utilization_pct:.0f}%; using CUDA"
    )
    return torch.device("cuda"), info
