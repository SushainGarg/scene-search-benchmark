"""GVE (general video embedder, Qwen2.5-VL based) for text, images and video, using last-token embeddings."""

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor
from factor_pipeline.encoders.base import BaseEncoder, _contract

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class GVEEncoder(BaseEncoder):
    """GVE-3B / 7B: each input is wrapped in the Qwen chat template and the last hidden state of the final
    token is the embedding. Needs transformers 4.51 (its remote code predates the 4.52 Qwen2.5-VL
    refactor).
    """

    modalities = ("text", "camera", "video")

    def load_model(self, **kwargs):
        """Load the model and processor. Also restores a docstring constant that newer transformers removed,
        which GVE's remote code imports.
        """
        import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen25
        qwen25.QWEN2_5_VL_INPUTS_DOCSTRING = getattr(qwen25, "QWEN2_5_VL_INPUTS_DOCSTRING", "")
        self.model = AutoModel.from_pretrained(kwargs["model_path"], trust_remote_code=True, torch_dtype=getattr(torch, kwargs.get("dtype", "bfloat16")), low_cpu_mem_usage=True).to(kwargs.get("device", DEVICE)).eval()
        self.processor = AutoProcessor.from_pretrained(kwargs["model_path"], trust_remote_code=True, use_fast=True)
        self.processor.tokenizer.padding_side = "left"
        self.batch_size = kwargs.get("batch_size", 8)
        self.max_pixels = kwargs.get("max_pixels", 200 * 28 * 28)
        self.max_length = kwargs.get("max_length", 1200)

    def _embed(self, contents):
        """Embed a list of chat contents (text, image or video parts) in batches."""
        from qwen_vl_utils import process_vision_info
        out = []
        for i in range(0, len(contents), self.batch_size):
            messages = [[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": c}] for c in contents[i:i + self.batch_size]]
            texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
            images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
            inputs = self.processor(text=texts, images=images, videos=videos, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt", **video_kwargs).to(self.model.device)
            with torch.no_grad():
                out.append(F.normalize(self.model(**inputs)["last_hidden_state"][:, -1, :].float(), p=2, dim=1).cpu())
        return torch.cat(out)

    def encode_txt(self, data):
        """Text embeddings."""
        data = [data] if isinstance(data, str) else list(data)
        return self._embed([[{"type": "text", "text": t}] for t in data])

    def encode_img(self, data):
        """Image embeddings (resized to at most ``max_pixels``)."""
        return self._embed([[{"type": "image", "image": im.convert("RGB"), "max_pixels": self.max_pixels}] for im in data.images])

    @_contract
    def _video(self, clips):
        """Video embeddings from a list of PIL frames per clip."""
        return self._embed([[{"type": "video", "video": [f.convert("RGB") for f in clip], "max_pixels": self.max_pixels}] for clip in clips])

    def encode(self, modality, data):
        """Route ``video`` to the video path, other modalities to the base class."""
        return self._video(data) if modality == "video" else super().encode(modality, data)
