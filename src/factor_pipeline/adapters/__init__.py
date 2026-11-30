"""Dataset adapters: read a dataset's raw labels into one table per frame (``item_id``, file paths, sequence,
time, labels, object counts) for ``prepare.py``.
"""

from factor_pipeline.adapters.base import ADAPTERS, load, register_adapter
from factor_pipeline.adapters import acdc, bdd100k, manifest, mapillary, nuscenes, video_files

__all__ = ["ADAPTERS", "load", "register_adapter", "acdc", "bdd100k", "manifest", "mapillary", "nuscenes", "video_files"]
