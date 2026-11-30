"""Mapillary Vistas (street-level images with polygon labels; object counts only)."""

import json
from pathlib import Path
from factor_pipeline.adapters.base import count_row, parse_many, register_adapter

COUNTS = {"object--vehicle--car": "n_car", "object--vehicle--truck": "n_truck", "object--vehicle--bus": "n_bus", "object--vehicle--motorcycle": "n_motorcycle", "object--vehicle--bicycle": "n_bicycle", "human--person--individual": "n_pedestrian"}


def _row(path):
    """One row from a Mapillary polygon file: split, paths and object counts."""
    split = path.parents[2].name
    labels = [o["label"] for o in json.loads(path.read_text())["objects"]]
    return {"item_id": path.stem, "split": split, "sequence_id": path.stem, "camera_file": f"{split}/images/{path.stem}.jpg", **count_row(labels, COUNTS, ("human--", "object--vehicle--"))}


@register_adapter("mapillary")
def load_mapillary(root, splits=("training", "validation"), version="v2.0"):
    """One row per Mapillary image across the given splits."""
    return parse_many(_row, [p for s in splits for p in sorted((Path(root) / s / version / "polygons").glob("*.json"))])
