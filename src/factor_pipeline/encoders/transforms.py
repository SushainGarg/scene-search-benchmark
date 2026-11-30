"""Image preprocessing shared by encoders."""

from torchvision import transforms

def build_dino_transforms(size=224):
    """Resize, tensor conversion and ImageNet normalisation for DINOv3."""
    return transforms.Compose([
        transforms.Resize((size, size),antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406), # Have to verify if there is dependency on size here
            std=(0.229, 0.224, 0.225),# Have to verify if there is dependency on size here
        ),
    ])