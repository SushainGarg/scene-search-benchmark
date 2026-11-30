"""Meta Perception Encoder (PE-Core) via the ``perception_models`` repository (must be on ``PYTHONPATH``)."""

import torch
from factor_pipeline.encoders.base import BaseEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class PECoreEncoder(BaseEncoder):
    """PE-Core L/14 or G/14: CLIP-style text and image embeddings."""

    def load_model(self, **kwargs):
        """Build the model from its config and checkpoint, plus the image and text preprocessors."""
        import core.vision_encoder.pe as pe
        import core.vision_encoder.transforms as transforms
        self.device = kwargs.get("device", DEVICE)
        self.model = pe.CLIP.from_config(kwargs["config"], pretrained=True, checkpoint_path=kwargs.get("checkpoint_path")).to(self.device).eval()
        self.preprocess = transforms.get_image_transform(self.model.image_size)
        self.tokenizer = transforms.get_text_tokenizer(self.model.context_length)
        self.dtype = getattr(torch, kwargs.get("dtype", "float16"))

    def encode_txt(self, data):
        """Text embeddings (autocast on GPU)."""
        data = [data] if isinstance(data, str) else list(data)
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, enabled=self.device.startswith("cuda")):
            return self.model.encode_text(self.tokenizer(data).to(self.device))

    def encode_img(self, data):
        """Image embeddings (autocast on GPU)."""
        pixels = torch.stack([self.preprocess(im.convert("RGB")) for im in data.images]).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, enabled=self.device.startswith("cuda")):
            return self.model.encode_image(pixels)
