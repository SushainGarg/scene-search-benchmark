"""Data-source interfaces."""

from abc import ABC, abstractmethod
import numpy as np
from typing import Iterator


class DataSource(ABC):
    """Something that yields batches."""
    
    @abstractmethod
    def size(self) -> int:
        """Number of items, or None if unknown."""
        pass
    
    @abstractmethod
    def iter_batches(self):
        """Yield batches."""
        pass

class EmbeddingSource(DataSource, ABC):
    """A source of precomputed embedding batches."""

    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimension of the embeddings."""
        pass
    
class ImageSource(DataSource):
    """A source of image batches."""
    
    @abstractmethod
    def load_single(self, path):
        """Load one image by path."""
        pass