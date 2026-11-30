"""Folders of video files as a dataset: frames are extracted at ``fps`` into ``root/<video>/`` and listed as
items, so ingestion and retrieval work on raw videos without labels.
"""

import glob
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from factor_pipeline.adapters.base import register_adapter
from factor_pipeline.annotation.video import _shrink, decode_file


def _frames(path, root, fps, max_side):
    """Extract one video's frames and return their rows."""
    stem, rows = Path(path).stem, []
    (Path(root) / stem).mkdir(parents=True, exist_ok=True)
    for i, (t, image) in enumerate(decode_file(path, fps)):
        name = f"{stem}/{i:06d}.jpg"
        if not (Path(root) / name).exists():
            _shrink(image, max_side).save(Path(root) / name, quality=90)
        rows.append({"item_id": f"{stem}/{i:06d}", "sequence_id": stem, "timestamp": t, "camera_file": name, "video_file": str(path)})
    return rows


@register_adapter("video_files")
def load_video_files(paths, root, fps=1, max_side=1280, workers=8):
    """Frames of every video matching ``paths`` (glob patterns). Raises if two videos share a file name."""
    files = sorted({p for pattern in paths for p in glob.glob(pattern, recursive=True)})
    duplicates = sorted(s for s, n in Counter(Path(p).stem for p in files).items() if n > 1)
    if duplicates:
        raise ValueError(f"video file names must be unique (they become video ids): {duplicates}")
    with ThreadPoolExecutor(workers) as pool:
        rows = [r for rs in pool.map(lambda p: _frames(p, root, fps, max_side), files) for r in rs]
    return pd.DataFrame(rows).assign(split="all")
