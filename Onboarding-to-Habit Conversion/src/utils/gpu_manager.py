"""CUDA detection, VRAM telemetry and mixed-precision helpers.

Mixed precision: forward passes run under bf16 autocast, i.e. activations are
$\\tilde{x}=\\mathrm{bf16}(x)$ while master weights stay fp32.
"""
from __future__ import annotations

import contextlib

import torch

from src.utils.logger import get_logger

log = get_logger("gpu")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def xgb_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu", "torch": torch.__version__}
    i = torch.cuda.current_device()
    p = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    return {
        "cuda_available": True,
        "device": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "vram_total_gb": round(total / 1e9, 2),
        "vram_free_gb": round(free / 1e9, 2),
        "vram_used_gb": round((total - free) / 1e9, 2),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def log_gpu() -> dict:
    info = gpu_info()
    if info["cuda_available"]:
        log.info(f"GPU: {info['device']} | VRAM {info['vram_total_gb']} GB | cc {info['compute_capability']} | CUDA {info['cuda_runtime']}")
    else:
        log.warning("CUDA not available -> CPU fallback")
    return info


def autocast_ctx():
    """bf16 autocast on CUDA, no-op on CPU."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def maybe_compile(model: torch.nn.Module, enabled: bool = True) -> torch.nn.Module:
    """torch.compile where supported (needs Triton); otherwise return eager model."""
    if not enabled or not torch.cuda.is_available():
        return model
    try:
        import triton  # noqa: F401
        return torch.compile(model)
    except Exception as e:  # Windows without triton etc.
        log.info(f"torch.compile skipped ({type(e).__name__}); using eager")
        return model
