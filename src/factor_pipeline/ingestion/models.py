"""Ingestion record and batch types."""

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from factor_pipeline.core.types import Item, SensorRef


def DataRecord(id, location, modality="camera", granularity="frame"):
    """An ``Item`` with one sensor source (the shape ingestion works with)."""
    return Item(str(id), granularity, sources={modality: SensorRef(modality, str(location), fmt=PurePosixPath(str(location)).suffix.lstrip(".") or None)})


@dataclass(slots=True)
class ImageBatch:
    """Records with their decoded images, as passed to encoders."""
    records: list[Item]
    images: list[Any]
