"""Discovery interface: where ingestion finds its items."""

from abc import ABC, abstractmethod

class Discovery(ABC):
    """Yields data records to ingest."""
    
    @abstractmethod
    def discover(self):
        """Yield records (id, location, modality)."""
        pass