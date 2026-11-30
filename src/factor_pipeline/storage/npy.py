"""Vector store on plain NumPy files: one folder per collection, one ``.npy`` + ``.json`` shard per upsert.
No server needed, safe for many writers (shards are named by time and process id), and resumable.
"""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from factor_pipeline.storage.base import VectorStore


class NpyVectorStore(VectorStore):
    """Collections of vectors with ids and payloads, stored as shards. When an id appears in several shards,
    the newest shard wins.
    """

    def __init__(self, root):
        self.root = Path(root)

    def _dir(self, collection_name):
        """Folder of a collection."""
        return self.root / collection_name

    def _shards(self, collection_name):
        """Vector shards of a collection, oldest first (names start with a nanosecond timestamp)."""
        return sorted(self._dir(collection_name).glob("*.npy"))

    def create_collection(self, collection_name, vector_dim, metric="cosine"):
        """Create the folder and write its dimension and metric."""
        self._dir(collection_name).mkdir(parents=True, exist_ok=True)
        (self._dir(collection_name) / "meta.json").write_text(json.dumps({"vector_dim": vector_dim, "metric": metric}))

    def collection_info(self, collection_name):
        """Stored collection metadata (dimension, metric)."""
        return json.loads((self._dir(collection_name) / "meta.json").read_text())

    def vector_dim(self, collection_name):
        """Vector dimension of a collection."""
        return self.collection_info(collection_name)["vector_dim"]

    def _latest(self, collection_name):
        """For every id, the index of the newest shard that contains it."""
        return {d: i for i, p in enumerate(self._shards(collection_name)) for d in json.loads(p.with_suffix(".json").read_text())["ids"]}

    def count(self, collection_name):
        """Number of distinct ids."""
        return len(self._latest(collection_name))

    def upsert(self, collection_name, ids, vectors, payloads=None):
        """Write one new shard with these vectors, ids and payloads."""
        vectors = vectors.cpu().numpy() if hasattr(vectors, "cpu") else vectors
        # time-ordered, per-process name: concurrent writers never collide and the newest shard wins
        stem = self._dir(collection_name) / f"{time.time_ns():020d}-{os.getpid()}"
        np.save(stem.with_suffix(".npy"), np.asarray(vectors, dtype=np.float32))
        stem.with_suffix(".json").write_text(json.dumps({"ids": list(ids), "payloads": payloads or [{} for _ in ids]}))

    def delete(self, collection_name, ids):
        """Not supported: write a newer shard instead."""
        raise NotImplementedError()

    def exists(self, collection_name):
        """Whether the collection has been created."""
        return (self._dir(collection_name) / "meta.json").exists()

    def scroll(self, collection_name, offset=None, limit=1024):
        """Page through a collection shard by shard, skipping vectors superseded by a newer shard. Returns
        (points, next offset), the offset being None at the end.
        """
        shards = self._shards(collection_name)
        i = offset or 0
        if i == 0:
            self._last = self._latest(collection_name)
        while i < len(shards):
            meta = json.loads(shards[i].with_suffix(".json").read_text())
            points = [SimpleNamespace(vector=v, payload=p) for d, v, p in zip(meta["ids"], np.load(shards[i]), meta["payloads"]) if self._last[d] == i]
            i += 1
            if points:
                return points, i if i < len(shards) else None
        return [], None
