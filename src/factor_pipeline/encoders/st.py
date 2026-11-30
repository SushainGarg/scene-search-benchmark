"""Encoders served through sentence-transformers (Qwen3-VL-Embedding, jina, GME, Ovis, EmbeddingGemma,
Qwen3-Embedding).

Multimodal models in sentence-transformers differ in how they want images and video: ``image_format``
selects ``dict`` ({"image": img}), ``list`` ({"image": [img]}), ``raw`` (the PIL image) or ``null``
(text-only model); ``video_format`` selects ``array`` (frames as one array) or ``dict`` ({"video":
array}).
"""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from factor_pipeline.encoders.base import BaseEncoder, _contract

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class STEncoder(BaseEncoder):
    """A sentence-transformers model with configurable prompts and input formats per modality."""

    def load_model(self, **kwargs):
        """Load the model (``trust_remote_code``, ``model_kwargs``) and the prompt / format settings."""
        self.model = SentenceTransformer(kwargs["model_path"], device=kwargs.get("device", DEVICE), trust_remote_code=kwargs.get("trust_remote_code", False), model_kwargs=dict(kwargs.get("model_kwargs") or {}))
        self.query_prompt = kwargs.get("query_prompt")
        self.prompt_in_input = kwargs.get("prompt_in_input", False)
        self.batch_size = kwargs.get("batch_size", 16)
        self.text_kwargs = dict(kwargs.get("text_kwargs") or {})
        self.image_kwargs = dict(kwargs.get("image_kwargs") or {})
        self.image_format = kwargs.get("image_format", "dict")
        self.video_format = kwargs.get("video_format")
        self.modalities = ("text", "camera", "video") if self.video_format else (("text", "camera") if self.image_format else ("text",))

    def encode_txt(self, data):
        """Text embeddings with the query prompt, given as a prompt argument or inside the input
        (``prompt_in_input``).
        """
        data = [data] if isinstance(data, str) else list(data)
        if self.query_prompt and self.prompt_in_input:
            return self.model.encode([{"text": t, "prompt": self.query_prompt} for t in data], batch_size=self.batch_size, normalize_embeddings=True, **self.text_kwargs)
        return self.model.encode(data, batch_size=self.batch_size, normalize_embeddings=True, **({"prompt": self.query_prompt} if self.query_prompt else {}), **self.text_kwargs)

    def encode_img(self, data):
        """Image embeddings in the model's expected input format."""
        items = list(data.images) if self.image_format == "raw" else [{"image": [im] if self.image_format == "list" else im} for im in data.images]
        return self.model.encode(items, batch_size=self.batch_size, normalize_embeddings=True, **self.image_kwargs)

    @_contract
    def _video(self, clips):
        """Video embeddings from frames, in the model's expected format."""
        arrays = [np.stack([np.asarray(f.convert("RGB")) for f in clip]) for clip in clips]
        items = arrays if self.video_format == "array" else [{"video": a} for a in arrays]
        return self.model.encode(items, batch_size=self.batch_size, normalize_embeddings=True, **self.image_kwargs)

    def encode(self, modality, data):
        """Route ``video`` to the video path, other modalities to the base class."""
        return self._video(data) if modality == "video" else super().encode(modality, data)
