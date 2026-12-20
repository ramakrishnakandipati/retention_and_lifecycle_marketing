r"""CUDA detection, mixed-precision helpers and VRAM telemetry.

Mixed precision keeps the forward pass in fp16/bf16 while the DeepSurv loss
$\mathcal{L}(\theta)$ is accumulated in fp32 for numerical stability.
"""
from __future__ import annotations

import contextlib
from typing import Any

import torch

from src.utils.logger import get_logger

log = get_logger("gpu")


def cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_cuda and cuda_available() else "cpu")


def xgb_device(prefer_cuda: bool = True) -> str:
    return "cuda" if prefer_cuda and cuda_available() else "cpu"


def gpu_status() -> dict[str, Any]:
    """Return a JSON-serialisable GPU/VRAM snapshot (never raises)."""
    info: dict[str, Any] = {
        "cuda_available": cuda_available(),
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": "cpu",
        "fallback": not cuda_available(),
    }
    if cuda_available():
        try:
            props = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
            info.update(
                device="cuda",
                name=torch.cuda.get_device_name(0),
                capability=f"{props.major}.{props.minor}",
                vram_total_mb=round(total / 2**20),
                vram_free_mb=round(free / 2**20),
                vram_allocated_mb=round(torch.cuda.memory_allocated(0) / 2**20, 1),
            )
        except Exception as exc:  # pragma: no cover
            info["error"] = str(exc)
    return info


def log_gpu_telemetry(tag: str = "startup") -> dict[str, Any]:
    s = gpu_status()
    if s["cuda_available"]:
        log.info("[%s] GPU: %s | VRAM free/total: %s/%s MB | torch %s (CUDA %s)",
                 tag, s.get("name"), s.get("vram_free_mb"), s.get("vram_total_mb"), s["torch_version"], s["torch_cuda"])
    else:
        log.warning("[%s] CUDA unavailable -> CPU fallback active", tag)
    return s


def amp_dtype() -> torch.dtype:
    return torch.bfloat16 if cuda_available() and torch.cuda.is_bf16_supported() else torch.float16


def autocast_ctx(device: torch.device, enabled: bool = True):
    """Mixed-precision context (``torch.amp.autocast``); no-op on CPU."""
    if device.type == "cuda" and enabled:
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool = True):
    return torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and enabled))
