"""Adapter registry and shared helpers."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ADAPTERS = {}


def register_adapter(name):
    """Decorator that registers a loader function under ``name``."""
    def decorator(fn):
        ADAPTERS[name] = fn
        return fn
    return decorator


def load(name, **params):
    """Run the adapter registered as ``name`` with ``params``."""
    if name not in ADAPTERS:
        raise KeyError(f"no adapter registered as '{name}'")
    return ADAPTERS[name](**params)


def parse_many(fn, paths, workers=16):
    """Apply a per-file parser in a thread pool and collect the rows into a DataFrame."""
    with ThreadPoolExecutor(workers) as pool:
        return pd.DataFrame(pool.map(fn, paths))


def count_row(categories, mapping, road_users):
    """Object counts per class (``n_car``, ``n_pedestrian``, ...) and the number of road users from a list of
    category names.
    """
    row = dict.fromkeys(mapping.values(), 0)
    for c in categories:
        if c in mapping:
            row[mapping[c]] += 1
    return {**row, "n_objects": sum(c.startswith(road_users) for c in categories)}


def keep_present(df, root, col="camera_file"):
    """Rows whose image file exists on disk (one directory listing per folder, not one stat per file)."""
    parts = df[col].str.rsplit("/", n=1, expand=True)
    listed = {d: set(os.listdir(Path(root) / d)) if (Path(root) / d).is_dir() else set() for d in parts[0].unique()}
    return df[[f in listed[d] for d, f in zip(parts[0], parts[1])]]
