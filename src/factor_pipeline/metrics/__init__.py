"""
Metrics module for embedding analysis and evaluation.

Organized into categories (see docs/evaluation.md for what each one tells you):
- retrieval: P@K, R@K, MRR, nDCG reference implementations (benchmark runs use ranx)
- classification: Accuracy, Precision, Recall, F1, Confusion Matrix, per-class accuracy
- similarity_metrics: mutual NN, Jaccard neighbourhood overlap, rank symmetry, kNN stability, NN distance stats
- embedding: local intrinsic dimensionality, isotropy
- diversity: coverage, intra-list diversity, redundancy, positional bias
- aggregation: bootstrap CIs, cross-run ranking, significance, latency
"""

from .base import Metric

from .retrieval import (
    PrecisionAtK,
    RecallAtK,
    ReciprocalRank,
    NDCGAtK,
)

from .classification import (
    Accuracy,
    Precision,
    Recall,
    F1Score,
    ConfusionMatrix,
    PerClassAccuracy,
    TopKAccuracy,
    ClassImbalanceRatio,
    PredictionDistribution,
    TopConfusions,
)

from .similarity_metrics import (
    MutualNNMetric,
    NeighborhoodOverlap,
    RankSymmetry,
    KnnStability,
    DistanceStats,
)

from .embedding import (
    LocalIntrinsicDimensionality,
    IsotropyScore,
)

from .diversity import (
    CatalogCoverage,
    IntraListDiversity,
    RedundancyScore,
    SemanticDiversity,
    QueryCoverageConsistency,
    PositionalBias,
)

from .aggregation import (
    BootstrapConfidenceInterval,
    CrossRunComparison,
    StatisticalSignificance,
    LatencyMetrics,
)


__all__ = [
    "Metric",
    "PrecisionAtK",
    "RecallAtK",
    "ReciprocalRank",
    "NDCGAtK",
    "Accuracy",
    "Precision",
    "Recall",
    "F1Score",
    "ConfusionMatrix",
    "PerClassAccuracy",
    "TopKAccuracy",
    "ClassImbalanceRatio",
    "PredictionDistribution",
    "TopConfusions",
    "MutualNNMetric",
    "NeighborhoodOverlap",
    "RankSymmetry",
    "KnnStability",
    "DistanceStats",
    "LocalIntrinsicDimensionality",
    "IsotropyScore",
    "CatalogCoverage",
    "IntraListDiversity",
    "RedundancyScore",
    "SemanticDiversity",
    "QueryCoverageConsistency",
    "PositionalBias",
    "BootstrapConfidenceInterval",
    "CrossRunComparison",
    "StatisticalSignificance",
    "LatencyMetrics",
]
