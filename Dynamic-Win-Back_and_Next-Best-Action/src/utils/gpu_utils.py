"""CUDA device management, AMP helpers, telemetry and latency timing."""
from __future__ import annotations

import contextlib
import time
from typing import Any, Iterator

import numpy as np
import torch

_DEVICE: torch.device | None = None


def get_device(force_cpu: bool = False) -> torch.device:
    """CUDA if available (cached) else CPU."""
    global _DEVICE
    if force_cpu:
        return torch.device("cpu")
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE


def xgb_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def amp_dtype() -> torch.dtype:
    """bfloat16 on Ampere+, else float16 on CUDA."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@contextlib.contextmanager
def amp_context(device: torch.device, enabled: bool = True) -> Iterator[None]:
    """Autocast on CUDA, no-op on CPU."""
    if device.type == "cuda" and enabled:
        with torch.autocast(device_type="cuda", dtype=amp_dtype()):
            yield
    else:
        yield


def gpu_telemetry() -> dict[str, Any]:
    """Device name, VRAM and CUDA stack info (safe on CPU-only hosts)."""
    info: dict[str, Any] = {"cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
                            "device": "cpu", "amp_dtype": None}
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free, total = torch.cuda.mem_get_info(idx)
        info.update({
            "device": f"cuda:{idx}", "name": props.name, "cuda_version": torch.version.cuda,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_total_gb": round(total / 1e9, 2), "vram_free_gb": round(free / 1e9, 2),
            "vram_used_gb": round((total - free) / 1e9, 2),
            "torch_allocated_mb": round(torch.cuda.memory_allocated(idx) / 1e6, 1),
            "torch_reserved_mb": round(torch.cuda.memory_reserved(idx) / 1e6, 1),
            "amp_dtype": str(amp_dtype()).replace("torch.", ""),
        })
    return info


def vram_mb() -> float:
    return round(torch.cuda.memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


class LatencyTimer:
    """Context manager measuring wall-clock ms with CUDA synchronisation."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or get_device()
        self.ms = 0.0

    def __enter__(self) -> "LatencyTimer":
        sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        sync(self.device)
        self.ms = (time.perf_counter() - self._t0) * 1000.0


def percentiles(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "mean": float(a.mean()), "n": int(a.size)}


def print_telemetry(logger: Any | None = None) -> dict[str, Any]:
    t = gpu_telemetry()
    msg = (f"GPU telemetry: {t.get('name', 'CPU only')} | CUDA {t.get('cuda_version')} | "
           f"VRAM {t.get('vram_used_gb', 0)}/{t.get('vram_total_gb', 0)} GB | AMP {t.get('amp_dtype')}")
    (logger.info if logger else print)(msg)
    return t
