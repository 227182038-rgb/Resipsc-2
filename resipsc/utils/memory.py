"""Cross-platform memory and thread-cap utilities for CPU/low-RAM safety."""

from __future__ import annotations

import ctypes
import os
from typing import Dict


def enforce_cpu_limits(max_threads: int = 4, cache_root: str = ".cache") -> None:
    """Pin BLAS/OpenMP/PyTorch threads and keep caches on the project drive."""
    t_str = str(max(1, int(max_threads)))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, t_str)
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

    # Redirect any model/pip caches away from C:\ to the project drive (E:)
    abs_cache = os.path.abspath(cache_root)
    os.makedirs(abs_cache, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", os.path.join(abs_cache, "torch"))
    os.environ.setdefault("HF_HOME", os.path.join(abs_cache, "hf"))
    os.environ.setdefault("PIP_CACHE_DIR", os.path.join(abs_cache, "pip"))

    try:
        import torch

        if hasattr(torch, "set_num_threads"):
            torch.set_num_threads(int(t_str))
    except Exception:  # noqa: BLE001
        pass


def memory_status_mb() -> Dict[str, float]:
    """Return {'total_mb', 'available_mb', 'used_pct'} on Windows or Linux."""
    # Windows Win32 API
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = stat.ullTotalPhys / (1024.0 * 1024.0)
                avail_mb = stat.ullAvailPhys / (1024.0 * 1024.0)
                return {
                    "total_mb": round(total_mb, 1),
                    "available_mb": round(avail_mb, 1),
                    "used_pct": float(stat.dwMemoryLoad),
                }
        except Exception:  # noqa: BLE001
            pass

    # Linux /proc/meminfo fallback
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        total_mb = info.get("MemTotal", 8 * 1024 * 1024) / 1024.0
        avail_mb = info.get("MemAvailable", info.get("MemFree", 4 * 1024 * 1024)) / 1024.0
        used_pct = 100.0 * (1.0 - avail_mb / max(1.0, total_mb))
        return {
            "total_mb": round(total_mb, 1),
            "available_mb": round(avail_mb, 1),
            "used_pct": round(used_pct, 1),
        }
    except Exception:  # noqa: BLE001
        return {"total_mb": 8192.0, "available_mb": 4096.0, "used_pct": 50.0}


def available_ram_mb() -> float:
    return float(memory_status_mb()["available_mb"])


def total_ram_gb() -> float:
    return float(memory_status_mb()["total_mb"]) / 1024.0
