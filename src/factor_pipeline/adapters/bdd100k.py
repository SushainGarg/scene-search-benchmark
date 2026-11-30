"""BDD100K (100k images with weather, scene, time of day and box labels)."""

import json
from pathlib import Path
from factor_pipeline.adapters.base import count_row, parse_many, register_adapter

COUNTS = {"car": "n_car", "truck": "n_truck", "bus": "n_bus", "person": "n_pedestrian", "bike": "n_bicycle", "motor": "n_motorcycle"}
ROAD_USERS = tuple(COUNTS) + ("rider", "train")


def _row(path):
    """One row from a BDD100K label file: attributes and object counts."""
    d = json.loads(path.read_text())
    split, frames = path.parent.name, d.get("frames") or []
    counts = count_row([o["category"] for o in frames[0].get("objects", [])], COUNTS, ROAD_USERS) if frames else {}
    return {"item_id": d["name"], "split": split, "sequence_id": d["name"], "camera_file": f"images/100k/{split}/{d['name']}.jpg", **d.get("attributes", {}), **counts}


@register_adapter("bdd100k")
def load_bdd100k(root, splits=("train", "val", "test")):
    """One row per BDD100K image across the given splits."""
    return parse_many(_row, [p for s in splits for p in sorted((Path(root) / "labels" / "100k" / s).glob("*.json"))])
