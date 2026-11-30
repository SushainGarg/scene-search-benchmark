"""Embedding source over a folder of ``.npy`` files."""

import numpy as np
from factor_pipeline.data_adapter.base import EmbeddingSource


class NpyDirLazyEmbedding(EmbeddingSource):
    """Streams embedding batches from a folder of ``.npy`` files."""

    def __init__(self, dataloader):
        self.dataloader = dataloader

    def iter_batches(self):
        """Yield batches from the underlying loader."""
        yield from self.dataloader

    def embedding_dim(self):
        """Dimension read from the first file (memory-mapped)."""
        sample = np.load(self.dataloader.fl[0], mmap_mode='r')
        return sample.shape[-1]

    def size(self):
        """Number of files."""
        return len(self.dataloader.fl)