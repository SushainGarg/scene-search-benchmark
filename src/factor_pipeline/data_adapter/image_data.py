"""Local image source with parallel decoding."""

from concurrent.futures import ThreadPoolExecutor
from .base import ImageSource
from factor_pipeline.ingestion.models import ImageBatch
from PIL import Image

class LocalImageSource(ImageSource):
    """Loads local images for record batches in a thread pool, prefetching the next batch while the current
    one is encoded.
    """
    def __init__(self, iterator, num_workers=16):
        self.iterator = iterator
        self.num_workers = num_workers


    def size(self):
        """Unknown (streams)."""
        return None

    def load_single(self, path):
        """Open one image as RGB."""
        with Image.open(path) as img:
            return img.convert("RGB")

    def iter_batches(self):
        """Yield ``ImageBatch`` objects; images that fail to load are skipped."""
        with ThreadPoolExecutor(self.num_workers) as pool:
            submit = lambda batch: (batch, [pool.submit(self.load_single, rec.location) for rec in batch]) if batch else None
            batches = iter(self.iterator)
            pending = submit(next(batches, None))
            while pending:
                ahead = submit(next(batches, None))
                batch, futures = pending
                yield ImageBatch(records=batch, images=[f.result() for f in futures])
                pending = ahead
