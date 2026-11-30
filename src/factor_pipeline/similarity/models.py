"""Result and batch types for similarity search, retrieval benchmarks and zero-shot classification."""

from dataclasses import dataclass, field
from typing import Any, Dict, List
import numpy as np

@dataclass(slots=True)
class QuerySearchResult:
    """Neighbours of one query: indexes, distances, paths and dataset ids."""
    query_idx: int
    query_data: str
    query_embeddings: np.ndarray
    distances: np.ndarray
    indexes: np.ndarray
    paths: list[str]
    dataset_ids: list[str] | None = None
    category: str |None = None
    notes: str| None=None

@dataclass(slots=True)
class EmbeddingBatch:
    """Vectors with their dataset ids and locations, for indexing."""
    vectors: np.ndarray
    locations: list[Any] | None = None
    dataset_ids: list[Any] | None = None
    

@dataclass(slots=True)
class SemanticPrediction:
    """A predicted label for one item."""
    image_id: str
    image_path: str
    predicted_label: str
    distances: np.ndarray
    indexes: np.ndarray
    
    
@dataclass
class SemanticClassificationResult:
    """Classification metrics of one field."""
    category: str
    accuracy: float
    precision: float
    f1: float
    support: int
    confusion_matrix: np.ndarray
    labels: list[str]
    balanced_accuracy: float | None = None


@dataclass
class SemanticBiasResult:
    """Per-class accuracy, support, prediction distribution and top confusions of one field."""
    category: str
    class_accuracy: Dict[str, float]
    class_support: Dict[str, int]
    prediction_distribution: Dict[str, float]
    confusion_pairs: Dict[str, int]
    
@dataclass
class QueryBenchmarkResult:
    """Result container for a single query's retrieval evaluation."""
    query: str
    query_fields: List[str]
    meta_constraints: Dict[str, List[str]]
    retrieved_ids: Dict[int, List[str]] = field(default_factory=dict)
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)
    true_counts: Dict[int, int] = field(default_factory=dict)
    false_counts: Dict[int, int] = field(default_factory=dict)
    reciprocal_rank: float = 0.0
    average_precision: float | None = None
    matches: List[bool] | None = None
    full_distances: List[float] | None= None
    base_rate: float | None = None
    total_relevant: int | None = None
    extra: Dict[str, float] = field(default_factory=dict)
