"""Neighbour-graph similarity metrics (rank symmetry, overlap, ...)."""

from factor_pipeline.similarity.analyzers.base import SimilarityAnalyzer, neighbours_without_self
from factor_pipeline.metrics.similarity_metrics import DistanceStats, KnnStability, MutualNNMetric, NeighborhoodOverlap, RankSymmetry


class SimilarityMetricsAnalyzer(SimilarityAnalyzer):
    """Runs the configured metrics from the metric registry on the neighbour graph."""

    output_key = "metrics"
    METRIC_REGISTRY = {
        "mutual_nn": MutualNNMetric,
        "overlap": NeighborhoodOverlap,
        "rank_symmetry": RankSymmetry,
        "stability": KnnStability,
        "distance_stats": DistanceStats,
    }

    def __init__(self, backend, metrics):
        super().__init__(backend)
        self.eval_map = {m: self.METRIC_REGISTRY[m]() for m in metrics if m in self.METRIC_REGISTRY}

    def run(self, config: dict):
        """Value of each metric."""
        neighbors, distances = neighbours_without_self(config.get("nn"))
        if neighbors.size and neighbors.max() >= len(neighbors):
            raise ValueError(f"structural metrics need every indexed item as a query: {len(neighbors)} queries but neighbour ids up to {neighbors.max()}; set faiss.sample_size >= the index size")
        data = {"neighbors": neighbors, "distances": distances}
        return {name: metric.compute(data) for name, metric in self.eval_map.items()}
