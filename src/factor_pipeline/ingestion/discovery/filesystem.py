"""Discovery of images on a local file system."""

from pathlib import Path
from factor_pipeline.ingestion.models import DataRecord
from .base import Discovery
import logging

log = logging.getLogger(__name__)


class LocalIFileSystemDiscoveryV1(Discovery):
    # IMAGE_EXTS = {
    #     ".jpg",
    #     ".png",
    #     ".jpeg",
    #     ".bmp",
    #     ".webp"
    # }
    """Images under ``<root>/<sequence>/<data_relative_path>/``, optionally resuming after a path."""
    
    IMAGE_EXTS = {
        ".jpg",
    }
    
    def __init__(self, root_dir, data_relative_path, start_after=None):
        self.root = Path(root_dir)
        self.rel = Path(data_relative_path)
        self.start_after = start_after
        
    def discover(self):
        """Yield one record per image file."""
        for dat_dir in self.root.iterdir():
            if not dat_dir.is_dir():
                continue
            
            image_dir = (dat_dir / self.rel)
            
            if not image_dir.exists():
                continue
            
            for ext in self.IMAGE_EXTS:
                log.info(f"Running Discovery over directory {dat_dir}")
                for img in image_dir.glob(f"*{ext}"):
                    yield DataRecord(
                        id=img.stem,
                        location=str(img),
                    )
        