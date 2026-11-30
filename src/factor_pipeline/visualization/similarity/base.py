"""Base class for similarity visualisers."""

from abc import ABC , abstractmethod
import numpy as np
from typing import Dict , Any

class SimilarityVisualizer(ABC):
    """
    Base Similarity Visualisation Class
    """
    
    def __init__(self, artefcts: Dict[str, Any]):
        """
        Outputs of Similarity stage.run()
        , results from the defined analyzers
        """
        self.objs = artefcts
    
    @abstractmethod
    def plot_obj(self, **kwargs):
        """
        Visualize Similarity graph with obj annotations
        """
        pass