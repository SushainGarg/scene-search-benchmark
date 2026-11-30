"""Groups of near-duplicate items."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from factor_pipeline.similarity.analyzers.base import SimilarityAnalyzer, neighbours_without_self


class DuplicateGroupAnalyzer(SimilarityAnalyzer):
    """Connected groups of items whose neighbour distance is below ``threshold``."""

    output_key = "duplicate_groups"

    def run(self, config: dict):
        """Group sizes and members."""
        nn, threshold = config["nn"], config.get("threshold", 1e-4)
        neighbors, distances = neighbours_without_self(nn)
        n = self.backend.index.ntotal
        rows = np.repeat(np.arange(len(neighbors)), neighbors.shape[1])
        cols, dists = neighbors.ravel(), distances.ravel()
        keep = (cols >= 0) & (dists < threshold)
        _, labels = connected_components(coo_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(n, n)), directed=False)
        members = {}
        for i in np.unique(np.concatenate([rows[keep], cols[keep]])):
            members.setdefault(int(labels[i]), []).append(int(i))
        groups = sorted(members.values(), key=len, reverse=True)
        images = nn["images"]
        removable = sum(len(g) - 1 for g in groups)
        return {
            "threshold": threshold,
            "n_groups": len(groups),
            "largest_group": len(groups[0]) if groups else 0,
            "removable": removable,
            "removable_fraction": removable / n if n else 0.0,
            "groups": [[images[i] if i < len(images) else i for i in g] for g in groups],
        }
