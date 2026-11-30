"""Lightweight latency and memory profiling: named timers, a run fingerprint (git, GPU, library versions) and
a report with percentiles and peak GPU memory.
"""

import gc
import os
import platform
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import faiss
import torch
from factor_pipeline.metrics.aggregation import LatencyMetrics

TIMINGS = defaultdict(list)
BASELINE = {"bytes": 0}


def _sync():
    """Wait for queued GPU work, so timings include it."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def timer(name):
    """Context manager that records the wall time of its block under ``name``."""
    _sync()
    start = time.perf_counter()
    yield
    _sync()
    TIMINGS[name].append((time.perf_counter() - start) * 1000)


def timed(name):
    """Decorator form of ``timer``."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            with timer(name):
                return fn(*args, **kwargs)
        return wrapper
    return decorator


def reset():
    """Clear timings, free cached GPU memory and set the memory baseline for the peak measurement."""
    TIMINGS.clear()
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        BASELINE["bytes"] = torch.cuda.memory_allocated()


def _git(*args):
    """Output of a git command, or None outside a repository."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def fingerprint():
    """Git commit and dirty state, GPU, CUDA and library versions of this run."""
    cuda = torch.cuda.is_available()
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "faiss": faiss.__version__,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "faiss_threads": faiss.omp_get_max_threads(),
    }


def report(warmup=0):
    """Latency statistics per timer (skipping ``warmup`` calls), peak GPU memory above the baseline and the
    fingerprint.
    """
    timings = {name: {**LatencyMetrics().compute({"latencies_ms": v[warmup:] or v}), "calls": len(v), "total_ms": sum(v)} for name, v in TIMINGS.items()}
    peak = (torch.cuda.max_memory_allocated() - BASELINE["bytes"]) / 2**20 if torch.cuda.is_available() else None
    return {"timings": timings, "peak_gpu_mem_mb": peak, "hardware": fingerprint()}
