"""NVIDIA Cosmos-Embed1 video-text encoder. Images are encoded as a static clip of repeated frames."""

import numpy as np
import torch
import transformers.pytorch_utils as pytorch_utils
from transformers import AutoModel, AutoProcessor
from factor_pipeline.encoders.base import BaseEncoder, _contract

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    """Back-port of a transformers helper removed in newer versions; Cosmos-Embed1's remote code still imports it."""
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads
    for head in heads:
        mask[head - sum(1 for h in already_pruned_heads if h < head)] = 0
    return heads, torch.arange(n_heads * head_size)[mask.view(-1).eq(1)].long()


if not hasattr(pytorch_utils, "find_pruneable_heads_and_indices"):
    pytorch_utils.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices
    

class CosmosEmbedEncoder(BaseEncoder):
    """Cosmos-Embed1: text, image and native video embeddings in one space."""

    modalities = ("text", "camera", "video")

    def load_model(self, **kwargs):
        """Load the model and processor (``dtype``, number of frames per clip)."""
        self.device = kwargs.get("device", DEVICE)
        self.dtype = getattr(torch, kwargs.get("dtype", "bfloat16"))
        self.model = AutoModel.from_pretrained(kwargs["model_path"], trust_remote_code=True).to(self.device, dtype=self.dtype).eval()
        self.processor = AutoProcessor.from_pretrained(kwargs["model_path"], trust_remote_code=True)
        self.frames = kwargs.get("frames", 8)

    def encode_txt(self, data):
        """Text embeddings."""
        data = [data] if isinstance(data, str) else list(data)
        inputs = self.processor(text=data).to(self.device, dtype=self.dtype)
        with torch.no_grad():
            return self.model.get_text_embeddings(**inputs).text_proj

    @_contract
    def _video(self, clips):
        """Video embeddings; each clip is resampled to the model's frame count."""
        clips = [[clip[i] for i in np.linspace(0, len(clip) - 1, self.frames).round().astype(int)] for clip in clips]
        batch = np.stack([np.stack([np.asarray(f.convert("RGB")) for f in clip]) for clip in clips]).transpose(0, 1, 4, 2, 3)
        inputs = self.processor(videos=batch).to(self.device, dtype=self.dtype)
        with torch.no_grad():
            return self.model.get_video_embeddings(**inputs).visual_proj

    def encode_img(self, data):
        """Image embeddings via a clip of the image repeated."""
        return self._video([[im] * self.frames for im in data.images])

    def encode(self, modality, data):
        """Route ``video`` to the video path, other modalities to the base class."""
        return self._video(data) if modality == "video" else super().encode(modality, data)
