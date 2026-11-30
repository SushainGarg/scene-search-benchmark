"""Pass-through analyzer for the raw neighbour graph."""

from factor_pipeline.similarity.analyzers.base import SimilarityAnalyzer

class FaissGenericAnalyzer(SimilarityAnalyzer):
    """Returns the neighbour graph unchanged."""
    
    output_key = "knn"
    def run(self , config: dict | None = None):
        """The neighbour graph from ``config``."""
        return config.get("nn")