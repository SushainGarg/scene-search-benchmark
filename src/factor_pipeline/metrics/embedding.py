"""
Embedding quality metrics for evaluating vector space properties.

Metrics for analyzing the quality and structure of learned embedding spaces,
including local intrinsic dimensionality and isotropy.
"""

from typing import Dict, Any
import numpy as np

from .base import Metric


class LocalIntrinsicDimensionality(Metric):
    """
    Local Intrinsic Dimensionality (LID): Estimated local dimension around each point.
    
    High LID indicates the embedding lies in a high-dimensional subspace locally.
    Useful for detecting hubness and understanding embedding geometry.
    
    Uses Maximum Likelihood Estimation based on k-NN distances.
    
    Example:
        >>> metric = LocalIntrinsicDimensionality()
        >>> metric.compute({"distances": knn_distances})
        {"mean_lid": 12.5, "std_lid": 3.2}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        distances = data["distances"]  # [N, k]
        N, k = distances.shape
        
        # MLE estimate of LID
        # LID_i = -k / sum(log(d_ij / d_ik)) where d_ik is the k-th NN distance
        
        lids = np.zeros(N)
        for i in range(N):
            dists = distances[i]
            max_dist = dists[-1]
            
            if max_dist <= 0:
                lids[i] = 0
                continue
            
            # Avoid log(0)
            ratios = dists[dists > 0] / max_dist
            ratios = ratios[ratios < 1]  # Exclude the max distance itself
            
            if len(ratios) == 0:
                lids[i] = 0
            else:
                lids[i] = -len(ratios) / np.sum(np.log(ratios + 1e-10))
        
        return {
            "mean_lid": float(lids.mean()),
            "std_lid": float(lids.std()),
            "min_lid": float(lids.min()),
            "max_lid": float(lids.max()),
            "median_lid": float(np.median(lids))
        }


class IsotropyScore(Metric):
    """
    Isotropy Score: Measures how uniformly distributed embeddings are in space.
    
    Based on eigenvalue analysis of the covariance matrix. Isotropic
    embeddings have similar variance in all directions. Anisotropic
    embeddings are clustered along few directions.
    
    Score = min(eigenvalues) / max(eigenvalues)
    
    Example:
        >>> metric = IsotropyScore()
        >>> metric.compute({"embeddings": vectors})
        {"isotropy": 0.45, "effective_dim": 128}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        embeddings = data["embeddings"]  # [N, D]
        
        # Center the embeddings
        centered = embeddings - embeddings.mean(axis=0)
        
        # Covariance matrix (or use SVD for efficiency)
        # For large D, compute top eigenvalues only
        N, D = embeddings.shape
        
        if N < D:
            # Compute N x N gram matrix
            gram = centered @ centered.T / N
            eigenvalues = np.linalg.eigvalsh(gram)
        else:
            cov = centered.T @ centered / N
            eigenvalues = np.linalg.eigvalsh(cov)
        
        eigenvalues = np.sort(eigenvalues)[::-1]  # Descending
        eigenvalues = eigenvalues[eigenvalues > 1e-10]  # Remove near-zero
        
        if len(eigenvalues) < 2:
            return {"isotropy": 1.0, "effective_dim": len(eigenvalues)}
        
        # Isotropy ratio
        isotropy = eigenvalues[-1] / eigenvalues[0]
        
        # Effective dimensionality (participation ratio)
        total = eigenvalues.sum()
        if total > 0:
            normalized = eigenvalues / total
            effective_dim = 1.0 / (normalized ** 2).sum()
        else:
            effective_dim = 0
        
        return {
            "isotropy": float(isotropy),
            "effective_dim": float(effective_dim),
            "top_eigenvalue": float(eigenvalues[0]),
            "eigenvalue_ratio_top10": float(eigenvalues[:10].sum() / total) if len(eigenvalues) >= 10 else 1.0
        }
