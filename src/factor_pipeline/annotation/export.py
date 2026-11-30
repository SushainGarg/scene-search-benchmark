"""Export annotations: ``voxel`` (JSON lines for FiftyOne / Voxel51, images and per-video events) or
``table`` (flat CSV).
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from factor_pipeline.annotation.envelope import read_annotations

PROVENANCE = ("prompt_set", "schema", "captioners", "detector", "structurer", "gt_source")


def flatten(output, prefix=""):
    """Flatten a nested annotation into ``a.b`` columns; lists are JSON-encoded."""
    row = {}
    for key, value in (output or {}).items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            row |= flatten(value, f"{name}.")
        elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            row[name] = json.dumps(value)
            for v in value:
                if "class" in v and isinstance(v.get("count"), (int, float)):
                    row[f"n_{v['class']}"] = row.get(f"n_{v['class']}", 0) + v["count"]
        elif isinstance(value, list):
            row[name] = ";".join(map(str, value))
        else:
            row[name] = value
    return row


def caption_text(output):
    """One searchable text for an annotation: its summary followed by the known field values. Used as the
    document text for caption retrieval.
    """
    parts = [output.get("summary") or ""]
    for key, value in output.items():
        if key in ("summary", "source_disagreements") or value in (None, "", "unknown", [], ["unknown"]):
            continue
        parts.append(f"{key.replace('_', ' ')}: {value if isinstance(value, str) else json.dumps(value)}")
    return ". ".join(p for p in parts if p)


def _write_jsonl(rows, path):
    """Write rows as JSON lines."""
    Path(path).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def _write_csv(rows, path):
    """Write rows as CSV with the union of all keys as columns."""
    columns = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export(directory, fmt, out=None):
    """Export image and event annotations from a folder in format ``fmt``. Returns the files written."""
    directory = Path(directory)
    images = read_annotations(directory)
    events = read_annotations(directory, "events", "event_key")
    written = []
    if images:
        if fmt == "voxel":
            rows = [{"item_id": r["item_id"], "filepath": r["location"], "auto_scene_caption": (r["output"] or {}).get("summary"), "auto_scene": r["output"], "annotation": {k: r.get(k) for k in PROVENANCE}} for r in images.values()]
            path = Path(out or directory / "export_voxel_images.jsonl")
            _write_jsonl(rows, path)
        else:
            rows = [{"item_id": r["item_id"], "location": r["location"], **flatten(r["output"]), **{k: json.dumps(r.get(k)) if isinstance(r.get(k), list) else r.get(k) for k in PROVENANCE}} for r in images.values()]
            path = Path(out or directory / "export_table_images.csv")
            _write_csv(rows, path)
        written.append(path)
    if events:
        if fmt == "voxel":
            per_video = defaultdict(list)
            for r in sorted(events.values(), key=lambda r: (r["video_id"], r["t_start"])):
                per_video[r["video_id"]].append(r)
            rows = [{"video_id": v, "source": rs[0]["source"], "t0": rs[0]["t0"], "auto_events": [{"t_start": r["t_start"], "t_end": r["t_end"], "summary": (r["output"] or {}).get("summary"), "event": r["output"], "chunk_ids": r["chunk_ids"]} for r in rs], "annotation": {k: rs[0].get(k) for k in PROVENANCE}} for v, rs in per_video.items()]
            path = Path(out or directory / "export_voxel_events.jsonl")
            _write_jsonl(rows, path)
        else:
            rows = [{"video_id": r["video_id"], "source": r["source"], "t0": r["t0"], "event_id": r["event_id"], "t_start": r["t_start"], "t_end": r["t_end"], "chunk_ids": ";".join(map(str, r["chunk_ids"])), **flatten(r["output"]), **{k: json.dumps(r.get(k)) if isinstance(r.get(k), list) else r.get(k) for k in PROVENANCE}} for r in events.values()]
            path = Path(out or directory / "export_table_events.csv")
            _write_csv(rows, path)
        written.append(path)
    return written
