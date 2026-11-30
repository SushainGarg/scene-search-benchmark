"""Annotation output files: one JSON-lines file per rank (``<prefix>-<rank>.jsonl``), appended to as work
finishes so runs can resume.
"""

import json
import os
from pathlib import Path


def rank():
    """This process's (RANK, WORLD_SIZE) from the environment (0, 1 when unset)."""
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


class PartWriter:
    """Appends records to this rank's file. ``done`` holds the keys already written by any rank, so a restart
    (with any number of ranks) skips finished work.
    """

    def __init__(self, directory, prefix="part", key="item_id"):
        r, _ = rank()
        self.path = Path(directory) / f"{prefix}-{r}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key = key
        self.done = {json.loads(line)[key] for p in self.path.parent.glob(f"{prefix}-*.jsonl") for line in p.read_text().splitlines() if line}

    def write(self, rows):
        """Append records and mark their keys as done."""
        with self.path.open("a") as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + "\n")
                self.done.add(row[self.key])
            f.flush()


def chunk_outputs(directory):
    """Structured output per chunk key. A chunk dropped as a near-duplicate takes the output of the chunk
    that represents it.
    """
    rows = read_annotations(directory, "chunks", "chunk_key")
    own = {k: r.get("output") for k, r in rows.items()}
    return {k: own.get(k) or own.get(f"{r['video_id']}#{r.get('represented_by')}") for k, r in rows.items()}


def read_annotations(directory, prefix="part", key="item_id"):
    """All records from ``<prefix>-*.jsonl`` in a folder, keyed by ``key`` (the last record wins)."""
    rows = {}
    for path in sorted(Path(directory).glob(f"{prefix}-*.jsonl")):
        for line in path.read_text().splitlines():
            if line:
                row = json.loads(line)
                rows[row[key]] = row
    return rows
