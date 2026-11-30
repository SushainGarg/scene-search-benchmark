"""Clip (short video window) construction from timestamped frames, and attachment of clip labels to a
dataset.
"""

import json
from pathlib import Path
from factor_pipeline.annotation.video import resample, windows
from factor_pipeline.core.types import Corpus, Item


def clip_rows(df, spec):
    """Cut every sequence into fixed-length, overlapping windows.

    Frames are resampled to ``spec['fps']`` and grouped into ``chunk_s``-second windows every
    ``stride_s`` seconds. Returns one dict per clip with its id (``<sequence>#<index>``), video id,
    start and end time relative to the sequence start, and frame ids.
    """
    rows = []
    for seq, group in df.groupby(spec["sequence_col"], sort=True):
        group = group.dropna(subset=[spec["time_col"]]).sort_values(spec["time_col"])
        if group.empty:
            continue
        times = group[spec["time_col"]].astype(float) * spec.get("time_scale", 1.0)
        t0 = float(times.iloc[0])
        timed = resample(((t - t0, str(i)) for t, i in zip(times, group[spec["frame_id_col"]])), spec["fps"])
        for idx, t_start, t_end, frame_ids in windows(timed, spec["fps"], spec["chunk_s"], spec["stride_s"]):
            rows.append({"clip_id": f"{seq}#{idx}", "video_id": str(seq), "t0": t0, "t_start": t_start, "t_end": t_end, "frame_ids": frame_ids})
    return rows


def load_labels(path):
    """Clip labels from a JSON-lines file, keyed by clip id (empty if the file is missing)."""
    return {r["clip_id"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r} if path and Path(path).exists() else {}


def attach_clips(dataset, spec):
    """Add a clip corpus to ``dataset``: build the windows, merge any clip labels into their metadata, and link frames to clips (``contains``) and clips to sequences (``parent``).
    """
    view = dataset.views[spec["view"]]
    frames = dataset.corpora[spec["frame_view"]]
    labels = load_labels(spec.get("labels"))
    df = dataset.metadata.assign(**{spec["frame_id_col"]: dataset.metadata[spec["frame_id_col"]].astype(str)})
    df = df[df[spec["frame_id_col"]].isin({i.item_id for i in frames if i.sources})]
    items = []
    for row in clip_rows(df, spec):
        first = frames.get(row["frame_ids"][0])
        row |= {k: v for k, v in labels.get(row["clip_id"], {}).items() if k != "clip_id"}
        items.append(Item(row["clip_id"], view.granularity, row["t_start"], row["t_end"], parent_id=row["video_id"], sources=dict(first.sources), meta=row))
        for f in row["frame_ids"]:
            dataset.graph.add(spec["frame_view"], view.name, "contains", f, row["clip_id"])
        if spec.get("sequence_view"):
            dataset.graph.add(view.name, spec["sequence_view"], "parent", row["clip_id"], row["video_id"])
    dataset.corpora[view.name] = Corpus(view, items)
    return dataset
