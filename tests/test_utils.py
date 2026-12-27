from __future__ import annotations

import pytest
import torch

from src.utils import is_oom_error, run_with_oom_fallback


def test_is_oom_error_detects_cuda_oom_messages():
    assert is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_oom_error(RuntimeError("cuBLAS failed: out of memory"))
    assert not is_oom_error(RuntimeError("shape mismatch"))
    assert not is_oom_error(ValueError("out of memory"))  # no cuda/gpu cue


def test_run_with_oom_fallback_retries_whole_call_on_cpu():
    calls: list[str] = []

    def fn(dev: torch.device) -> str:
        calls.append(dev.type)
        if dev.type == "cuda":
            raise RuntimeError("CUDA out of memory. Tried to allocate 512 MiB")
        return "ok"

    result, used = run_with_oom_fallback(fn, torch.device("cuda"), label="unit-test")
    assert result == "ok"
    assert used.type == "cpu"
    assert calls == ["cuda", "cpu"]


def test_run_with_oom_fallback_does_not_swallow_other_errors():
    calls: list[str] = []

    def fn(dev: torch.device) -> str:
        calls.append(dev.type)
        raise ValueError("real bug")

    with pytest.raises(ValueError, match="real bug"):
        run_with_oom_fallback(fn, torch.device("cuda"), label="unit-test")
    assert calls == ["cuda"]
