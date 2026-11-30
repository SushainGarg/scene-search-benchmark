"""GPU planner: measure a model's memory use, then launch as many parallel ranks as fit on the free GPUs.

A child process loads the models and runs two batch sizes; the peak memory gives a fixed cost plus a
per-item cost. With the free memory per GPU (from ``nvidia-smi``), the planner picks the largest batch
size that fits and the number of ranks per GPU (bounded by CPU cores), then starts every rank with
``RANK`` / ``WORLD_SIZE`` / ``CUDA_VISIBLE_DEVICES`` and its batch size.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image

CONTEXT_MIB = 600
PROBE_TAG = "GPU_PLAN_PROBE "


def free_gpus():
    """Free memory per GPU in MiB, honouring ``CUDA_VISIBLE_DEVICES``."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    free = {int(i): int(m) for i, m in (line.split(",") for line in out.strip().splitlines())}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return {g: m for g, m in free.items() if not visible or str(g) in visible.split(",")}


def synthetic_image(side=1280):
    """A random 16:9 RGB image for memory probing."""
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (side * 9 // 16, side, 3), dtype=np.uint8))


def probe(encode, sizes, make_input, batch_keys=("batch_size",)):
    """Measure peak GPU memory at each batch size in ``sizes`` (after one warm-up) and print fixed and
    per-item MiB as a ``GPU_PLAN_PROBE`` line. Prints ``local: false`` when nothing runs on a local GPU.
    """
    if not batch_keys:
        print(PROBE_TAG + json.dumps({"local": False}), flush=True)
        return
    import torch
    encode(make_input(sizes[0]))
    peaks = []
    for b in sizes:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        encode(make_input(b))
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_reserved() / 2**20)
    per_item = max((peaks[1] - peaks[0]) / (sizes[1] - sizes[0]), 1.0)
    print(PROBE_TAG + json.dumps({"local": True, "fixed_mib": peaks[0] - per_item * sizes[0], "per_item_mib": per_item, "peaks_mib": dict(zip(sizes, peaks)), "batch_keys": list(batch_keys)}), flush=True)


def plan(fixed, per_item, free, batch_sizes, fraction, cpus_per_rank, max_ranks):
    """Ranks per GPU and batch size: for each GPU, the largest batch size that fits in ``fraction`` of its
    free memory, and as many ranks as fit, limited by CPU cores and ``max_ranks``.
    """
    usable = {g: m * fraction for g, m in free.items()}
    # MiB one rank needs at batch size b, including the CUDA context
    need = lambda b: fixed + per_item * b + CONTEXT_MIB
    fits = [b for b in sorted(batch_sizes) if need(b) <= max(usable.values())]
    if not fits:
        raise RuntimeError(f"smallest batch needs {need(min(batch_sizes)):.0f} MiB, largest free GPU has {max(usable.values()):.0f} MiB usable")
    b = fits[-1]
    ranks = {g: int(u // need(b)) for g, u in usable.items()}
    cap = min(max_ranks or sys.maxsize, max(1, (os.cpu_count() or 1) // cpus_per_rank))
    while sum(ranks.values()) > cap:
        ranks[max(ranks, key=ranks.get)] -= 1
    return b, [g for g, n in sorted(ranks.items()) for _ in range(n)], need(b)


def _child(script, overrides, extra, env, run_dir, name, capture=False):
    """Start (or run and capture) the same script with extra overrides and environment, in its own Hydra folder."""
    args = [sys.executable, str(script), *overrides, *extra, f"hydra.run.dir={run_dir / name}"]
    env = os.environ | env
    if capture:
        return subprocess.run(args, env=env, capture_output=True, text=True)
    return subprocess.Popen(args, env=env, stdout=open(run_dir / f"{name}.log", "w"), stderr=subprocess.STDOUT)


def run_planned(cfg, script, run_dir):
    """Probe in a child process, plan, launch all ranks and wait. Raises if the probe or any rank fails."""
    from hydra.core.hydra_config import HydraConfig
    gp, run_dir = cfg.gpu_plan, Path(run_dir)
    overrides = [o for o in HydraConfig.get().overrides.task if not o.lstrip("+~").startswith(("gpu_plan.", "hydra."))]
    free = free_gpus()
    best = max(free, key=free.get)
    out = _child(script, overrides, ["gpu_plan.enabled=false", "gpu_plan.probe=true"], {"CUDA_VISIBLE_DEVICES": str(best)}, run_dir, "probe", capture=True)
    line = next((l for l in out.stdout.splitlines() if l.startswith(PROBE_TAG)), None)
    if line is None:
        print(out.stdout[-3000:], out.stderr[-3000:])
        raise RuntimeError("GPU probe failed, see output above")
    p = json.loads(line[len(PROBE_TAG):])
    if p["local"]:
        b, gpus, need = plan(p["fixed_mib"], p["per_item_mib"], free, list(gp.batch_sizes), gp.memory_fraction, gp.cpus_per_rank, gp.max_ranks)
        keys = p["batch_keys"]
        overrides = [o for o in overrides if o.lstrip("+~").split("=")[0] not in keys]
        summary = {"free_mib": free, "probe": p, "batch_size": b, "mib_per_rank": round(need), "rank_gpus": gpus}
    else:
        b, gpus, keys = None, [""] * (gp.max_ranks or 1), []
        summary = {"probe": p, "note": "no local GPU models: ranks = gpu_plan.max_ranks, GPUs hidden", "ranks": len(gpus)}
    (run_dir / "gpu_plan.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if gp.dry_run:
        return
    procs = []
    for r, g in enumerate(gpus):
        procs.append(_child(script, overrides, [*(f"++{k}={b}" for k in keys), "gpu_plan.enabled=false"], {"RANK": str(r), "WORLD_SIZE": str(len(gpus)), "CUDA_VISIBLE_DEVICES": str(g)}, run_dir, f"rank{r}"))
        print(f"rank {r}: GPU {g or 'none'}, {', '.join(f'{k}={b}' for k in keys) or 'batch sizes unchanged'}, log {run_dir}/rank{r}.log", flush=True)
    codes = [proc.wait() for proc in procs]
    for r, c in enumerate(codes):
        print(f"rank {r}: {'ok' if c == 0 else f'failed (exit {c})'}")
    if any(codes):
        sys.exit(1)
