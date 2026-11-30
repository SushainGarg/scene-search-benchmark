"""Iterator interface."""

from abc import ABC, abstractmethod

class DataIterator(ABC):
    """An iterable with a length."""
    
    @abstractmethod
    def __iter__(self):
        """Iterate over batches."""
        pass
    
    @abstractmethod
    def __len__(self):
        """Number of batches."""
        pass