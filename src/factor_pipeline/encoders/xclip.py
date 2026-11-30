"""Microsoft X-CLIP video-text encoder. Images are encoded as a static clip of repeated frames."""

import numpy as np
import torch
from transformers import XCLIPModel, XCLIPProcessor
from factor_pipeline.encoders.base import BaseEncoder, _contract

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class XCLIPEncoder(BaseEncoder):
    """X-CLIP: text and 8-frame video embeddings in one space."""

    modalities = ("text", "camera", "video")

    def load_model(self, **kwargs):
        """Load the model and processor (frames per clip)."""
        self.device = kwargs.get("device", DEVICE)
        self.model = XCLIPModel.from_pretrained(kwargs["model_path"]).to(self.device).eval()
        self.processor = XCLIPProcessor.from_pretrained(kwargs["model_path"])
        self.frames = kwargs.get("frames", 8)

    def _features(self, out):
        """Embedding from a feature call that returns a tensor, an output object or a tuple (transformers
        versions differ).
        """
        if isinstance(out, torch.Tensor):
            return out
        if getattr(out, "pooler_output", None) is not None:
            return out.pooler_output
        return next(t for t in out if isinstance(t, torch.Tensor) and t.dim() == 2 and t.shape[-1] == self.model.config.projection_dim)

    def encode_txt(self, data):
        """Text embeddings."""
        data = [data] if isinstance(data, str) else list(data)
        inputs = self.processor(text=data, padding=True, truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            return self._features(self.model.get_text_features(**inputs))

    @_contract
    def _video(self, clips):
        """Video embeddings.

        Frames go through X-CLIP's image processor directly, and the embedding is taken from the full
        forward pass (``video_embeds``) with a dummy text, because ``get_video_features`` is broken in
        transformers 4.57. The video embedding does not depend on the text.
        """
        clips = [[clip[i] for i in np.linspace(0, len(clip) - 1, self.frames).round().astype(int)] for clip in clips]
        pixel = self.processor.image_processor([[np.asarray(f.convert("RGB")) for f in clip] for clip in clips], return_tensors="pt")["pixel_values"].to(self.device)
        with torch.no_grad():
            text = self.processor.tokenizer(["a video"], return_tensors="pt").to(self.device)
            return self.model(input_ids=text["input_ids"], attention_mask=text["attention_mask"], pixel_values=pixel).video_embeds

    def encode_img(self, data):
        """Image embeddings via a clip of the image repeated."""
        return self._video([[im] * self.frames for im in data.images])

    def encode(self, modality, data):
        """Route ``video`` to the video path, other modalities to the base class."""
        return self._video(data) if modality == "video" else super().encode(modality, data)
