"""CLIP and SigLIP encoders via Hugging Face transformers."""

import torch
import numpy as np
from factor_pipeline.encoders.base import BaseEncoder
from transformers import CLIPModel, CLIPTokenizer, AutoModel, AutoProcessor , CLIPProcessor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
class ClipEncoder(BaseEncoder):
    """OpenAI / LAION CLIP: projected text and image embeddings."""
    
    def load_model(self, **kwargs):
        """Load the model, tokenizer and processor from ``backbone_weights``."""
        model_path = kwargs.get("backbone_weights")
        self.device = kwargs.get("device", DEVICE)
        self.model = CLIPModel.from_pretrained(model_path).to(self.device)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_path)
        self.processor = CLIPProcessor.from_pretrained(model_path)
    
    def encode_txt(self, data) -> np.ndarray:
        """Text embeddings."""
        if isinstance(data,str): data=[data]
        inputs = self.tokenizer(
            data,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
            if hasattr(outputs, "pooler_output"):
                feats = outputs.pooler_output
            else:
                feats = outputs[0] if not isinstance(outputs, torch.Tensor) else outputs
            return torch.nn.functional.normalize(feats, dim=-1).cpu().numpy()
    
    @property
    def embedding_dim(self):
        """Projection dimension of the model."""
        return self.model.config.projection_dim
    
    def encode_img(self, data):
        """Image embeddings."""
        with torch.no_grad():
            inputs = self.processor(images=data.images, return_tensors="pt", padding=True).to(self.device)
            layer_obj = self.model.get_image_features(**inputs)
            outputs = layer_obj if isinstance(layer_obj, torch.Tensor) else layer_obj.pooler_output
            outputs /= outputs.norm(p=2, dim=-1, keepdim=True)
            embeddings = outputs.cpu().numpy()
        return embeddings
    
    
    
class SigLipEncoder(BaseEncoder):
    """SigLIP / SigLIP 2 (base, large, so400m, giant): projected text and image embeddings."""
    
    def load_model(self, **kwargs):
        """Load the model and processor from ``backbone_weights``."""
        model_path = kwargs.get("backbone_weights")
        self.device = kwargs.get("device", DEVICE)
        self.model = AutoModel.from_pretrained(model_path)
        self.tokenizer = AutoProcessor.from_pretrained(model_path)
        self.model.to(self.device).eval().requires_grad_(False)
    
    def encode_txt(self, data):
        """Text embeddings (padded to the model's fixed text length, as SigLIP expects)."""
        if isinstance(data,str): data=[data]
        inputs = self.tokenizer(
            text=data,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
            if hasattr(outputs, "pooler_output"):
                feats = outputs.pooler_output
            else:
                feats = outputs[0] if not isinstance(outputs, torch.Tensor) else outputs
            
        return torch.nn.functional.normalize(feats, dim=-1).cpu()
        
    def encode_img(self, data):
        """Image embeddings."""
        if isinstance(data,str): data=[data]
        inputs = self.tokenizer(images=data.images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            embeddings = self.model.get_image_features(**inputs)
            embeddings = embeddings if isinstance(embeddings, torch.Tensor) else embeddings.pooler_output
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        return embeddings.cpu().numpy()

class SigLiPEncoderBase(SigLipEncoder):
    """Alias kept for old model configs."""
    pass