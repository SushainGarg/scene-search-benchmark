"""ACDC (adverse conditions: fog, night, rain, snow) with reference images and COCO-style object counts where
available.
"""

import json
from pathlib import Path
import pandas as pd
from factor_pipeline.adapters.base import count_row, register_adapter

COUNTS = {"car": "n_car", "truck": "n_truck", "bus": "n_bus", "person": "n_pedestrian", "bicycle": "n_bicycle", "motorcycle": "n_motorcycle"}
ROAD_USERS = tuple(COUNTS) + ("rider", "train")


def _coco_categories(path):
    """Category names per image file from a COCO annotation file."""
    d = json.loads(path.read_text())
    cats, files = {c["id"]: c["name"] for c in d["categories"]}, {i["id"]: i["file_name"] for i in d["images"]}
    out = {f: [] for f in files.values()}
    for a in d.get("annotations", []):
        out[files[a["image_id"]]].append(cats[a["category_id"]])
    return out


@register_adapter("acdc")
def load_acdc(root, splits=("train", "val", "test")):
    """One row per ACDC image with its condition, split, sequence, reference image and object counts (counts
    are missing for the unlabelled test split).
    """
    root = Path(root)
    labelled = {}
    for s in splits:
        path = root / "gt_detection" / f"instancesonly_{s}_gt_detection.json"
        if path.exists():
            labelled |= _coco_categories(path)
    rows = []
    for s in splits:
        for img in sorted((root / "rgb_anon").glob(f"*/{s}/*/*_rgb_anon.png")):
            rel = img.relative_to(root / "rgb_anon").as_posix()
            cond, _, seq, name = rel.split("/")
            ref = f"{cond}/{s}_ref/{seq}/{name.replace('_rgb_anon', '_rgb_ref_anon')}"
            counts = count_row(labelled[rel], COUNTS, ROAD_USERS) if rel in labelled else {}
            rows.append({"item_id": f"{cond}_{img.stem}", "split": s, "sequence_id": f"{cond}_{seq}", "condition": cond, "camera_file": f"rgb_anon/{rel}", "ref_id": f"{cond}_{Path(ref).stem}", "ref_file": f"rgb_anon/{ref}", **counts})
    return pd.DataFrame(rows)
