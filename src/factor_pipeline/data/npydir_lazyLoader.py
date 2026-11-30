"""Batches of embeddings from a folder of ``.npy`` files, loaded lazily."""

from pathlib import Path
from typing import List
import math
from collections.abc import Iterator
import numpy as np
from factor_pipeline.data.base import DataIterator
from factor_pipeline.similarity.models import EmbeddingBatch

class NpyBatchIterator(DataIterator):
    """
    Iterates over Items in Directory of .npy files
    and loads them lazily
    
    Assumes:
    each .npy files contains a consitent number of embeddings >=1
    """
    def __init__(
        self,
        dir_path: str|Path,
        batch_size: int,
        shuffle: bool=False,
        seed: int=42
        ):
        """List the ``.npy`` files of a folder, optionally shuffled."""
        
        self.dir = Path(dir_path)
        self.b_s = batch_size
        self.sh = shuffle
        self.seed = seed
        self.fl: List[Path] =sorted(self.dir.glob("*.npy"))
        self.ind_to_fname = [p.stem for p in self.fl]
        if not self.fl:
            raise ValueError(f"No .npy files found in {self.dir}")
        if shuffle:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(self.fl)
        
    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield arrays stacked from ``batch_size`` files at a time."""
        batch_x = []
        for pth in self.fl:
            emb = np.load(pth).astype("float32")
            emb = np.concatenate((emb , np.expand_dims(np.array(pth) , -1)))
            if emb.ndim == 1:
                emb = emb.reshape(1,-1)
            batch_x.append(emb)

            if len(batch_x) == self.b_s:
                yield EmbeddingBatch(vectors= np.vstack(batch_x))
                batch_x = []
        if batch_x:
            yield EmbeddingBatch(vectors= np.vstack(batch_x))
            
    def __len__(self):
        """Number of batches."""
        return math.ceil(len(self.fl) / self.b_s)