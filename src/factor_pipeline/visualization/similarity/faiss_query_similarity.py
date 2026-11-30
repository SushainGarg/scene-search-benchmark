"""Query-result plots for a FAISS index."""

from pathlib import Path
from factor_pipeline.visualization.similarity.base import SimilarityVisualizer
from factor_pipeline.visualization.similarity.visual_registry import VisualContext
from .visual_registry import query_registry
import logging

log = logging.getLogger(__name__)

class FaissQuerySimilarityVisualiser(SimilarityVisualizer):
    """_summary_

    Args:
        SimilarityVisualizer (_type_): _description_
    """
    def __init__(self, artefcts, img_root, save_path: Path):
        super().__init__(artefcts)

        self.save_path: Path = Path(save_path)
                
        self.ctx = VisualContext(self.objs, img_root)
        self.registry = query_registry

    
    def plot_obj(self):
        """Draw the query galleries and distance curves."""
        for task in self.registry.tasks:
            if all(self.ctx.get(req) is not None for req in task.requirements):
                task_path = self.save_path / task.name.lower().replace(" ", "_")
                task_path.mkdir(parents=True, exist_ok=True)
                
                log.info(f"Running Task: {task.name}")
                task.func(self.ctx, task_path)
            
            else:
                missing = [r for r in task.requirements if self.ctx.get(r) is None]
                log.warning(f"[SKIP] {task.name}: missing {missing}")
