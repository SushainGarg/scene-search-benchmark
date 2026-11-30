"""
Retrieval metrics for evaluating search/ranking quality.

Reference implementations used to pin ranx in tests; benchmark runs use ranx.
"""

from typing import List, Dict, Any
import numpy as np

from .base import Metric


class PrecisionAtK(Metric):
    """
    Precision@K: Fraction of retrieved items that are relevant.
    
    P@K = (# relevant in top-K) / K
    
    Example:
        >>> metric = PrecisionAtK()
        >>> metric.compute({"true_count": 3, "k": 5})
        {"precision": 0.6}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        true_count = data["true_count"]
        k = data["k"]
        return {"precision": true_count / k if k > 0 else 0.0}


class RecallAtK(Metric):
    """
    Recall@K: Fraction of all relevant items that are retrieved in top-K.
    
    R@K = (# relevant in top-K) / (total relevant)
    
    Example:>> metric = RecallAtK()
        >>> metric.compute({"true_count": 3, "total_relevant": 10, "k": 5})
        {"recall": 0.3}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        true_count = data["true_count"]
        total_relevant = data["total_relevant"]
        return {"recall": (true_count / total_relevant) if total_relevant > 0 else 0.0}


class ReciprocalRank(Metric):
    """
    Reciprocal Rank: 1 / (rank of first relevant item).
    
    Used to compute Mean Reciprocal Rank (MRR) across queries.
    
    Example:
        >>> metric = ReciprocalRank()
        >>> metric.compute({"matches": [False, False, True, True]})
        {"mrr": 0.333}  # First hit at position 3
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        matches = data["matches"]  # List of booleans
        for idx, hit in enumerate(matches, start=1):
            if hit:
                return {"mrr": 1.0 / idx}
        return {"mrr": 0.0}


class NDCGAtK(Metric):
    """
    Normalized Discounted Cumulative Gain@K.
    
    Measures ranking quality with position-based discounting.
    Relevant items appearing earlier contribute more to the score.
    
    DCG@K = sum(rel_i / log2(i + 1)) for i=1..K
    nDCG@K = DCG@K / IDCG@K (ideal DCG with perfect ranking)
    
    Example:
        >>> metric = NDCGAtK()
        >>> metric.compute({"matches": [True, False, True, False, True]})
        {"ndcg": 0.876}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        matches = data["matches"]  # List of booleans
        
        if not matches:
            return {"ndcg": 0.0}
        
        # DCG: sum of relevance / log2(position + 1)
        dcg = sum(
            (1.0 if rel else 0.0) / np.log2(i + 2)
            for i, rel in enumerate(matches)
        )
        
        # Ideal DCG: all relevant items at top positions
        n_relevant = sum(matches)
        if n_relevant == 0:
            return {"ndcg": 0.0}
        
        n_ideal = min(data.get("total_relevant", n_relevant), len(matches))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(n_ideal))
        
        return {"ndcg": dcg / idcg if idcg > 0 else 0.0}


