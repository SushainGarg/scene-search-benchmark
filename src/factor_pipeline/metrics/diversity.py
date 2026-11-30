"""
Diversity metrics for evaluating retrieval result diversity and coverage.

Metrics for measuring how diverse and representative retrieval results are,
detecting redundancy, low catalog coverage and positional bias (hubness lives in HubnessAnalyzer).
"""

from typing import Dict, Any, List, Set
from collections import Counter
import numpy as np

from .base import Metric


class CatalogCoverage(Metric):
    """
    Catalog Coverage: Fraction of corpus that appears in retrieval results.
    
    Measures what percentage of the total catalog/corpus is ever retrieved
    across all queries. Low coverage indicates the model only retrieves
    a small subset of items (potential collapse or hubness).
    
    Example:
        >>> metric = CatalogCoverage()
        >>> metric.compute({
        ...     "all_retrieved_ids": {"img1", "img2", "img3"},
        ...     "corpus_size": 1000
        ... })
        {"coverage": 0.003}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        all_retrieved = data["all_retrieved_ids"]  # Set of all retrieved IDs
        corpus_size = data["corpus_size"]
        
        if corpus_size == 0:
            return {"coverage": 0.0}
        
        coverage = len(all_retrieved) / corpus_size
        
        return {
            "coverage": coverage,
            "n_unique_retrieved": len(all_retrieved),
            "corpus_size": corpus_size
        }


class IntraListDiversity(Metric):
    """
    Intra-List Diversity (ILD): Average pairwise distance within result list.
    
    Measures how diverse the items in a single result list are.
    Higher ILD means more variety in results (different scenes, conditions).
    Lower ILD means results are very similar to each other (near-duplicates).
    
    Uses cosine distance by default.
    
    Example:
        >>> metric = IntraListDiversity()
        >>> metric.compute({"retrieved_embeddings": result_vectors})
        {"ild": 0.45}
    """
    
    def __init__(self, metric: str = "cosine"):
        self.metric = metric
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        embeddings = data["retrieved_embeddings"]  # [K, D] array
        
        if len(embeddings) < 2:
            return {"ild": 0.0, "min_pairwise": 0.0, "max_pairwise": 0.0}
        
        K = len(embeddings)
        
        if self.metric == "cosine":
            # Normalize for cosine
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            normalized = embeddings / (norms + 1e-10)
            
            # Pairwise cosine similarity
            similarities = normalized @ normalized.T
            
            # Convert to distance (1 - similarity)
            distances = 1 - similarities
        else:
            # Euclidean distance
            diff = embeddings[:, np.newaxis, :] - embeddings[np.newaxis, :, :]
            distances = np.sqrt((diff ** 2).sum(axis=2))
        
        # Get upper triangle (exclude diagonal and duplicates)
        upper_triangle = distances[np.triu_indices(K, k=1)]
        
        return {
            "ild": float(upper_triangle.mean()),
            "min_pairwise": float(upper_triangle.min()),
            "max_pairwise": float(upper_triangle.max()),
            "std_pairwise": float(upper_triangle.std())
        }


class RedundancyScore(Metric):
    """
    Redundancy Score: Measures duplicate/near-duplicate items in results.
    
    Identifies when the same or very similar items appear multiple times
    in a result list, wasting result slots.
    
    Example:
        >>> metric = RedundancyScore(similarity_threshold=0.95)
        >>> metric.compute({"retrieved_embeddings": result_vectors})
        {"redundancy_ratio": 0.15, "n_redundant_pairs": 3}
    """
    
    def __init__(self, similarity_threshold: float = 0.95):
        self.threshold = similarity_threshold
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        embeddings = data["retrieved_embeddings"]  # [K, D]
        
        if len(embeddings) < 2:
            return {"redundancy_ratio": 0.0, "n_redundant_pairs": 0}
        
        K = len(embeddings)
        
        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-10)
        
        # Pairwise similarity
        similarities = normalized @ normalized.T
        
        # Count pairs above threshold (upper triangle only)
        upper_triangle = similarities[np.triu_indices(K, k=1)]
        n_redundant = (upper_triangle >= self.threshold).sum()
        
        # Total possible pairs
        total_pairs = K * (K - 1) // 2
        
        return {
            "redundancy_ratio": float(n_redundant / total_pairs) if total_pairs > 0 else 0.0,
            "n_redundant_pairs": int(n_redundant),
            "total_pairs": total_pairs,
            "mean_pairwise_similarity": float(upper_triangle.mean()),
            "max_pairwise_similarity": float(upper_triangle.max())
        }


class SemanticDiversity(Metric):
    """
    Semantic Diversity: Diversity of semantic attributes in results.
    
    Measures how many unique values of semantic attributes (weather,
    environment, etc.) appear in results. High diversity means results
    span many categories.
    
    Example:
        >>> metric = SemanticDiversity()
        >>> metadata = [{"weather": "Cloudy"}, {"weather": "Clear"}, {"weather": "Cloudy"}]
        >>> metric.compute({"retrieved_metadata": metadata, "attributes": ["weather"]})
        {"weather_diversity": 0.67, "weather_unique": 2}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        metadata = data["retrieved_metadata"]  # List of dicts
        attributes = data.get("attributes", [])  # Which attributes to check
        
        if not metadata or not attributes:
            return {}
        
        results = {}
        K = len(metadata)
        
        for attr in attributes:
            values = [m.get(attr) for m in metadata if m.get(attr) is not None]
            unique_values = set(values)
            
            # Diversity = unique / total
            diversity = len(unique_values) / len(values) if values else 0.0
            
            # Shannon entropy
            if values:
                counts = Counter(values)
                probs = np.array(list(counts.values())) / len(values)
                entropy = -np.sum(probs * np.log2(probs + 1e-10))
                max_entropy = np.log2(len(unique_values)) if len(unique_values) > 1 else 1
                normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
            else:
                entropy = 0
                normalized_entropy = 0
            
            results[f"{attr}_diversity"] = diversity
            results[f"{attr}_unique"] = len(unique_values)
            results[f"{attr}_entropy"] = float(entropy)
            results[f"{attr}_normalized_entropy"] = float(normalized_entropy)
        
        return results


class QueryCoverageConsistency(Metric):
    """
    Query Coverage Consistency: How consistently does each query retrieve unique items?
    
    Measures whether different queries retrieve different parts of the corpus
    or if they all retrieve the same items.
    
    Example:
        >>> metric = QueryCoverageConsistency()
        >>> # results_per_query: list of sets of retrieved IDs
        >>> metric.compute({"results_per_query": [{"a","b"}, {"b","c"}, {"a","c"}]})
        {"mean_query_overlap": 0.33}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        results_per_query = data["results_per_query"]  # List of sets
        
        if len(results_per_query) < 2:
            return {"mean_query_overlap": 0.0, "query_independence": 1.0}
        
        n_queries = len(results_per_query)
        overlaps = []
        
        # Pairwise Jaccard similarity between query results
        for i in range(n_queries):
            for j in range(i + 1, n_queries):
                set_i = set(results_per_query[i])
                set_j = set(results_per_query[j])
                
                intersection = len(set_i & set_j)
                union = len(set_i | set_j)
                
                if union > 0:
                    overlaps.append(intersection / union)
        
        mean_overlap = np.mean(overlaps) if overlaps else 0.0
        
        return {
            "mean_query_overlap": float(mean_overlap),
            "std_query_overlap": float(np.std(overlaps)) if overlaps else 0.0,
            "query_independence": float(1 - mean_overlap),  # Higher = more independent results
            "n_query_pairs": len(overlaps)
        }


class PositionalBias(Metric):
    """
    Positional Bias: Do certain items always appear at specific positions?
    
    Detects if the ranking has systematic biases where some items
    consistently rank higher regardless of query relevance.
    
    Example:
        >>> metric = PositionalBias()
        >>> # positions: dict mapping item_id -> list of positions it appeared at
        >>> metric.compute({"item_positions": {"img1": [1,1,2], "img2": [5,6,7]}})
        {"position_variance": 0.8, "top_biased_items": [...]}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        item_positions = data["item_positions"]  # Dict[item_id, List[positions]]
        
        if not item_positions:
            return {"position_variance": 0.0, "mean_position_std": 0.0}
        
        # For each item, compute variance of its positions
        position_stds = []
        mean_positions = {}
        
        for item_id, positions in item_positions.items():
            if len(positions) > 1:
                position_stds.append(np.std(positions))
                mean_positions[item_id] = np.mean(positions)
        
        # Items with low position variance are potentially biased
        # (always appear at similar ranks)
        
        # Find items that consistently appear in top positions
        top_biased = [
            (item_id, mean_pos) 
            for item_id, mean_pos in mean_positions.items()
            if mean_pos < 3  # Top 3 average position
        ]
        top_biased.sort(key=lambda x: x[1])
        
        return {
            "mean_position_std": float(np.mean(position_stds)) if position_stds else 0.0,
            "position_variance": float(np.var(position_stds)) if position_stds else 0.0,
            "n_items_tracked": len(item_positions),
            "top_biased_items": top_biased[:10]
        }


