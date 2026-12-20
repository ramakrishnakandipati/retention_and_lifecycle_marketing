"""CUDA detection, memory logging and deterministic seeding."""
from __future__ import annotations

import os
import random

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def cuda_available() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def get_device() -> "torch.device":
    return torch.device("cuda" if cuda_available() else "cpu")


def xgb_device() -> str:
    """XGBoost `device` argument: 'cuda' when a GPU is usable else 'cpu'."""
    return "cuda" if cuda_available() else "cpu"


def xgb_params(**extra) -> dict:
    p = {"tree_method": "hist", "device": xgb_device(), "n_jobs": 4, "verbosity": 0}
    p.update(extra)
    return p


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if cuda_available() else "cpu (CUDA unavailable)"


def cuda_info() -> dict:
    if not cuda_available():
        return {"cuda": False, "device": "cpu", "torch": getattr(torch, "__version__", None)}
    free, total = torch.cuda.mem_get_info()
    return {
        "cuda": True,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "memory_total_gb": round(total / 1e9, 2),
        "memory_free_gb": round(free / 1e9, 2),
        "bf16": bool(torch.cuda.is_bf16_supported()),
    }


def log_memory(logger=None, tag: str = "") -> dict:
    info = {"tag": tag}
    if cuda_available():
        info["allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
        info["peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    if logger is not None:
        logger.info("gpu_memory", extra={"ctx": info})
    return info


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def force_xgb_cpu(obj, _seen: set | None = None) -> int:
    """Switch every XGBoost estimator reachable from ``obj`` to CPU inference.

    XGBoost-CUDA predictions issued from *worker threads* (Flask request threads, Streamlit script
    threads) crash the process on Windows at thread/interpreter teardown. Training stays on the GPU
    (single main thread); serving a 10-feature model on CPU is cheap and thread-safe.
    """
    from xgboost import XGBModel
    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    n = 0
    if isinstance(obj, XGBModel):
        obj.set_params(device="cpu")
        return 1
    if isinstance(obj, dict):
        for v in obj.values():
            n += force_xgb_cpu(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            n += force_xgb_cpu(v, seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for v in vars(obj).values():
            n += force_xgb_cpu(v, seen)
    return n
