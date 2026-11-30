"""Near-duplicate pairs."""

from factor_pipeline.similarity.analyzers.base import SimilarityAnalyzer
import numpy as np
class DuplicateAnalyzer(SimilarityAnalyzer):
    """Pairs of items closer than ``threshold``."""
    
    output_key = "duplicates"
    
    def run(self , config: dict):
        """Number and list of duplicate pairs."""
        threshold = config.get("threshold" , 1e-4)
        nn = config.get("nn")
        d = nn['distances'][:, 1]
        duplicates = np.where(d<threshold)[0]
        
        return {
            "duplicate_indices": duplicates.tolist(),
            "duplicate_fraction": float(len(duplicates) / len(d)),
            "duplicate_samples": np.asarray(nn["images"], dtype=object)[nn["indexes"][duplicates]].tolist() if len(nn["images"]) else []
        }
        