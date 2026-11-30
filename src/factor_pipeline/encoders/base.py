"""Base class and output contract for all encoders."""

from abc import ABC, abstractmethod
from functools import wraps
from typing import Any
import numpy as np
from factor_pipeline.ingestion.models import ImageBatch


def _contract(fn):
    """Wrap an encode method so it always returns a float32 NumPy array of shape (n, d) with unit-norm rows,
    whatever the model returned (tensor, list, array).
    """
    @wraps(fn)
    def wrapper(*args, **kwargs):
        out = fn(*args, **kwargs)
        out = out.detach().float().cpu().numpy() if hasattr(out, "detach") else out
        out = np.asarray(out, dtype=np.float32).reshape(len(out), -1)
        return out / np.linalg.norm(out, axis=1, keepdims=True)
    return wrapper


class BaseEncoder(ABC):
    """
    Base abstraction for all embedding models.

    Responsibilities:
    - Model lifecycle management
    - Input → embedding conversion
    """

    def __init__(self, **kwargs):
        self.model = None
        self.tokenizer = None
        self.load_model(**kwargs)

    def __init_subclass__(cls, **kwargs):
        """Apply the output contract to ``encode_txt`` / ``encode_img`` of every subclass automatically."""
        super().__init_subclass__(**kwargs)
        for name in ("encode_txt", "encode_img"):
            if name in cls.__dict__:
                setattr(cls, name, _contract(cls.__dict__[name]))

    @abstractmethod
    def load_model(self, **kwargs) -> None:
        """
        Load and initialize the underlying model.
        """

    @abstractmethod
    def encode_txt(self, data: Any) -> np.ndarray:
        """
        Convert input into an embedding.

        Examples:
        - image path
        - PIL image
        - video clip
        - text query
        """
    
    @abstractmethod
    def encode_img(self, data: ImageBatch) -> np.ndarray:
        """
        Convert input into an embedding.

        Examples:
        - image path
        - PIL image
        - video clip
        - text query
        """

    modalities = ("text", "camera")

    def encode(self, modality: str, data: Any) -> np.ndarray:
        """Encode ``data`` of the given modality (``text`` or an image modality). Video encoders override
        this for ``video``.
        """
        if modality not in self.modalities:
            raise ValueError(f"{type(self).__name__} cannot encode modality '{modality}'")
        return self.encode_txt(data) if modality == "text" else self.encode_img(data)

    @property
    def embedding_dim(self) -> int:
        """Output dimension, found by encoding one short text unless a subclass knows it."""
        return self.encode_txt(["a"]).shape[-1]
