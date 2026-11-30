"""Similarity backend interface: index embeddings, search, and return each item's neighbours."""

from abc import ABC,  abstractmethod
import numpy as np
from typing import Optional , Dict

class SimilarityBackend(ABC):
    """
    Defines the structure of data over which
    similarity is represented
    """
    @abstractmethod
    def fit(self , X: np.ndarray) -> None:
        """Index a set of embeddings."""
        pass
    
    @abstractmethod
    def neighborhood(
        self,
        k: Optional[int]= None,
        radius: Optional[float] = None
        ) -> Dict:
        """
        Returns the neighbor structure 
        (indexes , dists , edges , angles etc..)
        heh heh heh
        """
        pass