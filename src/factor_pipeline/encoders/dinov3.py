"""DINOv3 encoders: dino.txt (DINOv3 with its aligned text tower) and a DINOv3 image backbone with a trained
adapter into CLIP's text space.
"""

import torch.nn as nn
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from transformers import AutoModel , AutoImageProcessor
from .transforms import build_dino_transforms
from factor_pipeline.encoders.base import BaseEncoder
from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class DinoEncoder(BaseEncoder):
    """DINOv3 ViT-L/16 with the dino.txt text tower; text and image share one 2048-d space."""
    
    def load_model(self, **kwargs):
        """Build the backbone and text tower from the checkpoint paths and the image transforms."""
        self.tfs = build_dino_transforms()
        self.model , self.tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
            weights = kwargs.get("text_weights" , None),
            backbone_weights= kwargs.get("backbone_weights" , None),
            bpe_path_or_url=kwargs.get("bpe_path_or_url" , None)
        )
        self.model.to(DEVICE)
    def encode_txt(self, data) -> np.ndarray:
        """Text embeddings."""
        with torch.no_grad():
            return self.model.encode_text(self.tokenizer.tokenize(data).to(DEVICE))
    
    def encode_img(self, data):
        """Image embeddings."""
        px = torch.stack([self.tfs(img) for img in data.images]).to(DEVICE)
        with torch.no_grad():
            out = self.model.encode_image(px)
        return nn.functional.normalize(out, dim=-1)
    
    @property
    def embedding_dim(self):
        """2048."""
        return 2048

class DinoClipImageEncoder(BaseEncoder):
    """DINOv3 ViT-B/16 image features mapped into CLIP's 768-d space by a trained adapter, so a
    self-supervised image model can be queried with CLIP text. Image-only.
    """
    
    def load_model(self, **kwargs):
        """Load the DINOv3 backbone and the adapter checkpoint."""
        self.processor = AutoImageProcessor.from_pretrained(kwargs.get("backbone_weights", "dinov3-vitb16-pretrain-lvd1689m"))
        self.model = AutoModel.from_pretrained(kwargs.get("backbone_weights", "dinov3-vitb16-pretrain-lvd1689m"))
        self.adapter_ckpt = torch.load(kwargs.get("ckpt_path"), DEVICE)
        # self.tfs = build_dino_transforms()
        self.adapter = Adapter(self.adapter_ckpt["in_dim"] , self.adapter_ckpt["clip_dim"] , self.adapter_ckpt.get("config", {}).get("adapter_width", 0))
        self.adapter.load_state_dict(self.adapter_ckpt["adapter"])
        self.model.to(kwargs.get("device", DEVICE)).eval().requires_grad_(False)
        self.adapter.to(kwargs.get("device", DEVICE))


    def encode_img(self, data) -> np.ndarray:
        # px = torch.stack([self.tfs(img) for img in data.images]).to(DEVICE)
        """Adapter output for the backbone's pooled image features, normalised."""
        px = self.processor(images=data.images, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = self.model(**px)
            cls_embeddings = out.pooler_output
            adapted_embeddings = self.adapter(cls_embeddings)
        return nn.functional.normalize(adapted_embeddings, dim=-1).cpu().numpy()

    def encode_txt(self, data):
        """Not supported: pair this encoder with a CLIP text encoder."""
        raise NotImplementedError()
    
    @property
    def embedding_dim(self):
        """768 (CLIP ViT-L/14 text space)."""
        return 768
    
class Adapter(nn.Module):
    """Linear (or one-hidden-layer MLP) projection with LayerNorm from DINOv3 features to the CLIP space."""
    def __init__(self, in_dim, out_dim, width=0):
        super().__init__()

        if width <= 0:
            self.net = nn.Sequential(nn.Linear(in_dim, out_dim), 
                                     nn.LayerNorm(out_dim))
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, width), 
                nn.GELU(),
                nn.Linear(width, out_dim), 
                nn.LayerNorm(out_dim)
            )

    def forward(self, x): 
        """Project a batch of features."""
        return self.net(x)