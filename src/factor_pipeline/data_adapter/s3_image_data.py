"""S3 image source with parallel downloads."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import boto3
from botocore.config import Config
from PIL import Image
from factor_pipeline.ingestion.models import ImageBatch
from .base import ImageSource
import logging

log = logging.getLogger(__name__)


class S3ImageSource(ImageSource):
    """Downloads images for record batches from S3 in a thread pool, one batch ahead."""

    def __init__(self, iterator, max_workers=16):
        self.iterator = iterator
        self.client = boto3.client("s3", config=Config(retries={"mode": "adaptive", "max_attempts": 10}, max_pool_connections=max_workers))
        self.pool = ThreadPoolExecutor(max_workers)

    def size(self):
        """Unknown (streams)."""
        return None

    def load_single(self, path):
        """Download and decode one ``s3://`` image."""
        bucket, key = path.removeprefix("s3://").split("/", 1)
        body = self.client.get_object(Bucket=bucket, Key=key)["Body"].read()
        return Image.open(BytesIO(body)).convert("RGB")

    def _submit(self, batch):
        """Start downloads for a batch."""
        return batch and [(rec, self.pool.submit(self.load_single, rec.location)) for rec in batch]

    def _collect(self, pending):
        """Wait for a batch's downloads and build an ``ImageBatch`` (failed downloads are skipped)."""
        records, images = [], []
        for rec, fut in pending:
            try:
                images.append(fut.result())
                records.append(rec)
            except Exception as e:
                log.warning(f"Skipping {rec.location}: {e}")
        return ImageBatch(records=records, images=images)

    def iter_batches(self):
        """Yield image batches, downloading the next batch while the current one is processed."""
        batches = iter(self.iterator)
        pending = self._submit(next(batches, None))
        while pending:
            nxt = self._submit(next(batches, None))
            yield self._collect(pending)
            pending = nxt
