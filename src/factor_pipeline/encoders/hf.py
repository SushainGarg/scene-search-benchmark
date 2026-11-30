"""Generic Hugging Face dual encoder (any model with ``get_text_features`` / ``get_image_features``, for
example MetaCLIP 2).
"""

import torch
from transformers import AutoModel, AutoProcessor
from factor_pipeline.encoders.base import BaseEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class HFEncoder(BaseEncoder):
    """Text and image embeddings from a transformers model with CLIP-style feature methods."""

    def load_model(self, **kwargs):
        """Load the model and processor (``dtype``, text tokenizer options)."""
        self.device = kwargs.get("device", DEVICE)
        self.text_kwargs = dict(kwargs.get("text_kwargs") or {"padding": True})
        self.model = AutoModel.from_pretrained(kwargs["backbone_weights"]).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(kwargs["backbone_weights"])

    def _features(self, out):
        """Embedding tensor from a feature call that returns either a tensor or an output object."""
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    def encode_txt(self, data):
        """Text embeddings."""
        data = [data] if isinstance(data, str) else list(data)
        inputs = self.processor(text=data, truncation=True, return_tensors="pt", **self.text_kwargs).to(self.device)
        with torch.no_grad():
            return self._features(self.model.get_text_features(**inputs))

    def encode_img(self, data):
        """Image embeddings."""
        inputs = self.processor(images=data.images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            return self._features(self.model.get_image_features(**inputs))
