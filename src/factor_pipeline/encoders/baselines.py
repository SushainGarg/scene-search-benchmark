"""Control encoders."""

import numpy as np
from factor_pipeline.encoders.base import BaseEncoder


class RandomEncoder(BaseEncoder):
    """Random Gaussian vectors for every input: the chance-level control in every benchmark."""

    def load_model(self, **kwargs):
        """Set the dimension and seed."""
        self.dim = kwargs["dim"]
        self.rng = np.random.default_rng(kwargs.get("seed", 0))

    def encode_txt(self, data):
        """One random vector per text."""
        return self.rng.standard_normal((1 if isinstance(data, str) else len(data), self.dim))

    def encode_img(self, data):
        """One random vector per image."""
        return self.rng.standard_normal((len(data.images), self.dim))

    @property
    def embedding_dim(self):
        """Configured dimension."""
        return self.dim
