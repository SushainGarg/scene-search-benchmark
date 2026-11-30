"""Batching of data records for ingestion."""

from collections.abc import Iterator
from itertools import islice
import math

from factor_pipeline.data.base import DataIterator
import logging

log = logging.getLogger(__name__)


class ImageBatchIterator(DataIterator):
    """Groups a stream of records into lists of ``batch_size``."""

    def __init__(
        self,
        records,
        batch_size: int,
    ):

        self.records = iter(records)
        self.batch_size = batch_size

    def __iter__(self) -> Iterator:
        """Yield record batches until the stream ends."""
        while True:
            log.debug(f"Creating Batch of size {self.batch_size}")
            batch = list(
                islice(
                    self.records,
                    self.batch_size
                )
            )
            if not batch:
                break
            yield batch

    def __len__(self):
        """Number of batches (needs a sized record list)."""
        return math.ceil(len(self.records)/ self.batch_size)