"""Hubness: whether a few items appear in very many neighbour lists."""

import numpy as np
from factor_pipeline.similarity.analyzers.base import SimilarityAnalyzer, neighbours_without_self


class HubnessAnalyzer(SimilarityAnalyzer):
    """k-occurrence distribution, its skewness and the top hubs."""

    output_key = "hubness"

    def run(self, config: dict):
        """Hubness statistics of the neighbour graph."""
        nn = config["nn"]
        neighbors, _ = neighbours_without_self(nn)
        counts = np.bincount(neighbors[neighbors >= 0], minlength=self.backend.index.ntotal)
        mean, std = counts.mean(), counts.std()
        hubs = np.flatnonzero(counts >= config.get("hub_factor", 3) * mean)
        ordered = np.sort(counts)
        gini = float((2 * np.arange(1, len(ordered) + 1) - len(ordered) - 1).dot(ordered) / (len(ordered) * ordered.sum())) if ordered.sum() else 0.0
        duplicates = set(config.get("duplicates", {}).get("duplicate_indices", []))
        images = nn["images"]
        return {
            "k": int(neighbors.shape[1]),
            "skewness": float(((counts - mean) ** 3).mean() / std ** 3) if std > 0 else 0.0,
            "gini": gini,
            "mean_k_occurrence": float(mean),
            "max_k_occurrence": int(counts.max()),
            "anti_hub_fraction": float((counts == 0).mean()),
            "hub_fraction": float(len(hubs) / len(counts)),
            "duplicates_that_are_hubs": float(len(duplicates & set(hubs.tolist())) / len(duplicates)) if duplicates else 0.0,
            "top_hubs": [{"index": int(i), "image": images[i] if i < len(images) else None, "k_occurrence": int(counts[i])} for i in np.argsort(counts)[::-1][: config.get("top_n", 20)]],
            "k_occurrence": counts,
        }
