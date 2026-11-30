"""Metrics on a k-nearest-neighbour graph (``neighbors``: N x k indexes, ``distances``: N x k)."""

import numpy as np
from .base import Metric


def _edge_codes(neighbors):
    """Integer code of every directed edge i -> j and of its reverse j -> i, for fast membership tests."""
    N, k = neighbors.shape
    rows = np.repeat(np.arange(N, dtype=np.int64), k)
    cols = neighbors.ravel().astype(np.int64)
    M = max(N, int(cols.max()) + 1) if cols.size else N
    return rows * M + cols, cols * M + rows


class MutualNNMetric(Metric):
    """Share of neighbour links that are mutual (j is in i's list and i is in j's)."""
    def compute(self, data):
        """``mutual_nn``."""
        fwd, rev = _edge_codes(data['neighbors'])
        return {
            "mutual_nn": float(np.isin(rev, fwd).mean()) if fwd.size else 0.0
        }

class NeighborhoodOverlap(Metric):
    """Jaccard overlap between an item's neighbour list and the lists of its neighbours."""
    def compute(self, data):
        """Mean and spread of the overlap, plus per-pair values."""
        neigh = data['neighbors']
        N, K = neigh.shape

        neigh_of_neigh = neigh[neigh]
        
        intersections = np.zeros((N, K))
        for i in range(N):
            intersections[i] = np.isin(neigh_of_neigh[i], neigh[i]).sum(axis=1)

        unions = 2 * K - intersections
        overlaps = np.divide(intersections, unions, 
                             out=np.zeros_like(intersections, dtype=float), 
                             where=unions != 0)
        
        return {
            "mean_overlap": float(overlaps.mean()),
            "std_overlap": float(overlaps.std()),
            "data": overlaps
        }
        
class RankSymmetry(Metric):
    """How similarly ranked each link is in both directions: 1 / (1 + |rank of j in i's list - rank of i in
    j's list|), with missing reverse links counted as far apart.
    """
    def compute(self, data):
        """Mean and spread of the symmetry, plus per-link values and rank differences."""
        neighs = data['neighbors']
        N, k = neighs.shape
        fwd, rev = _edge_codes(neighs)
        rij = np.tile(np.arange(k), N)
        order = np.argsort(fwd)
        pos = np.minimum(np.searchsorted(fwd[order], rev), len(fwd) - 1)
        # rank of i in j's list, -1 when j does not list i
        rji = np.where(fwd[order][pos] == rev, rij[order][pos], -1)
        diff = np.abs(rij - rji)
        sym = 1.0 / (1.0 + diff)
        return {
            "mean_rank_symmetry": float(sym.mean()),
            "std_rank_symmetry": float(sym.std()),
            "data": sym.reshape(N, k),
            "diff": diff
        }

class KnnStability(Metric):
    """Overlap between two neighbour graphs of the same items (``neighbors`` and ``neighbors_alt``), for
    example two index types.
    """
    def compute(self, data):
        """Mean and spread of the per-item overlap."""
        neigh1 = data['neighbors']
        neigh2 = data['neighbors_alt']
        N, k = neigh1.shape
        overlaps = np.zeros(N)
        for i in range(N):
            overlaps[i] = len(set(neigh1[i] & neigh2[i])) / k
        return {  
            "mean_stability": float(overlaps.mean()),
            "std_stability": float(overlaps.std()),
            "data": overlaps
        }        

class DistanceStats(Metric):
    """Statistics of the distance to each item's nearest neighbour."""
    def compute(self, data):
        """Mean, spread, minimum and maximum nearest-neighbour distance."""
        d = data['distances'][: , 0]
        return{    
        "mean_nn_distance": float(d.mean()),
        "std_nn_distance": float(d.std()),
        "min_nn_distance": float(d.min()),
        "max_nn_distance": float(d.max())
        }
        
        
