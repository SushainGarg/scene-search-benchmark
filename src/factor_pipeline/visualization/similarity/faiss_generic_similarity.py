"""Generic neighbour-graph plots for a FAISS index."""


from pathlib import Path
from factor_pipeline.visualization.similarity.base import SimilarityVisualizer
from factor_pipeline.visualization.similarity.visual_registry import VisualContext
from .visual_registry import registry
import logging

log = logging.getLogger(__name__)


class FaissGenericSimilarityVisualiser(SimilarityVisualizer):
    """_summary_

    Args:
        SimilarityVisualizer (_type_): _description_
    """
    def __init__(self, artefcts, img_root, save_path: Path, k_graph: int = 4):
        super().__init__(artefcts)
        
        metrics = self.objs.pop("metrics", {})
        self.objs.update(metrics)
        self.objs['k_graph'] = k_graph
        self.save_path: Path = Path(save_path)
                
        self.ctx = VisualContext(self.objs, img_root)
        self.registry = registry

    
    def plot_obj(self):
        """Draw every registered plot whose data is available."""
        for task in self.registry.tasks:
            if all(self.ctx.get(req) is not None for req in task.requirements):
                task_path = self.save_path / task.name.lower().replace(" ", "_")
                task_path.mkdir(parents=True, exist_ok=True)
                
                log.info(f"Running Task: {task.name}")
                task.func(self.ctx, task_path)
            
            else:
                missing = [r for r in task.requirements if self.ctx.get(r) is None]
                log.warning(f"[SKIP] {task.name}: missing {missing}")
