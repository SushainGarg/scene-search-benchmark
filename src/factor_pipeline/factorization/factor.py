"""A single factor from a factorisation: id, method and its direction in embedding space, used by the visualisers."""

from dataclasses import dataclass , field
import numpy as np
from typing import Dict, Any

@dataclass(frozen=True)
class Factor:
    """
    Representation of a factor
    """
    id: int
    method: str # pca , nmf etc...
    direction: np.ndarray # embedding sub-component,/
    # eigenvector , primitive, projection etc..
    activations: np.ndarray # shape -> [n_samples],/
    # quantity measure per sample
    stats: Dict[str, float]=field(default_factory=dict)
    metadata: Dict[str, Any]=field(default_factory=dict)