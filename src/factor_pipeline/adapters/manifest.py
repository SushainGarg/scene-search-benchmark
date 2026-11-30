"""Generic manifest adapter: any CSV / JSONL with ``item_id`` and a file path column."""

from pathlib import Path
import pandas as pd
from factor_pipeline.adapters.base import register_adapter


@register_adapter("manifest")
def load_manifest(path):
    """Read a manifest and add a ``split`` column if it has none."""
    df = pd.read_json(path, lines=True) if Path(path).suffix == ".jsonl" else pd.read_csv(path)
    df["item_id"] = df["item_id"].astype(str)
    if "split" not in df:
        df["split"] = "all"
    if "sequence_id" not in df:
        df["sequence_id"] = df["item_id"]
    return df
