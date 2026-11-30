"""Record types of the original (v1) benchmark format, kept for older result files."""

from dataclasses import dataclass
from typing import Any, Dict, List

@dataclass
class SemQuery:
    """A v1 semantic query with its label constraints."""
    data: str
    meta: Dict[str, List[str]]
    
@dataclass
class RetrievalRun:
    """Results of one model on a v1 query set."""
    model_name: str
    query_results: list

@dataclass
class BenchmarkRun:
    """Retrieval and classification results of one model on a v1 benchmark."""
    model_name: str
    retrieval: Any | None = None
    classification: Any | None = None
    bias: Any | None = None
    knn: Any | None = None
    latency: Any | None = None
    analysis: Any | None = None