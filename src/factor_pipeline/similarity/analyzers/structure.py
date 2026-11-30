"""Summary of embedding-space structure (hubness, anisotropy, duplicates, rank symmetry) with rule-based
flags and a Markdown report.
"""

import faiss
import numpy as np
import pandas as pd
from factor_pipeline.metrics.embedding import IsotropyScore, LocalIntrinsicDimensionality
from factor_pipeline.similarity.analyzers.base import SimilarityAnalyzer, neighbours_without_self

RULES = {
    "hubness_skewness": 1.0,
    "mean_random_cosine": 0.3,
    "mutual_nn": 0.3,
    "mean_rank_symmetry": 0.5,
    "mean_overlap": 0.18,
    "removable_fraction": 0.05,
}


class StructuralInsightsAnalyzer(SimilarityAnalyzer):
    """Combines the outputs of the other analyzers into one summary with plots data and flags."""

    output_key = "structure"

    def run(self, config: dict):
        """Summary statistics, plot series and flagged problems."""
        nn = config["nn"]
        metrics, hubness, groups = config.get("metrics", {}), config.get("hubness", {}), config.get("duplicate_groups", {})
        rng = np.random.default_rng(config.get("seed", 0))
        vectors = np.asarray(self.backend.sample_buffer, dtype=np.float32)
        _, distances = neighbours_without_self(nn)
        if self.backend.metric == faiss.METRIC_L2:
            distances = np.sqrt(np.maximum(distances, 0))
        pairs = rng.integers(0, len(vectors), size=(config.get("n_pairs", 10000), 2))
        random_cosine = np.einsum("ij,ij->i", vectors[pairs[:, 0]], vectors[pairs[:, 1]])
        subset = vectors[rng.choice(len(vectors), min(len(vectors), config.get("isotropy_samples", 5000)), replace=False)]
        isotropy = IsotropyScore().compute({"embeddings": subset})
        lid = LocalIntrinsicDimensionality().compute({"distances": distances})
        overlap = metrics.get("overlap", {}).get("data")
        symmetry = metrics.get("rank_symmetry", {}).get("data")
        summary = {
            "mutual_nn": metrics.get("mutual_nn", {}).get("mutual_nn"),
            "mean_overlap": metrics.get("overlap", {}).get("mean_overlap"),
            "mean_rank_symmetry": metrics.get("rank_symmetry", {}).get("mean_rank_symmetry"),
            "mean_random_cosine": float(random_cosine.mean()),
            "isotropy": isotropy["isotropy"],
            "effective_dim": isotropy["effective_dim"],
            "top10_variance_share": isotropy["eigenvalue_ratio_top10"],
            "mean_lid": lid["mean_lid"],
            "median_lid": lid["median_lid"],
            "hubness_skewness": hubness.get("skewness"),
            "anti_hub_fraction": hubness.get("anti_hub_fraction"),
            "duplicates_that_are_hubs": hubness.get("duplicates_that_are_hubs"),
            "removable_fraction": groups.get("removable_fraction"),
        }
        images, n = nn["images"], config.get("top_n", 20)
        worst = lambda scores: [{"index": int(i), "image": images[i] if i < len(images) else None, "score": float(scores[i])} for i in np.argsort(scores)[:n]]
        return {
            "summary": summary,
            "insights": insights(summary, {**RULES, **config.get("rules", {})}),
            "flags": {
                "low_overlap": worst(overlap.mean(axis=1)) if overlap is not None else [],
                "asymmetric": worst(symmetry.mean(axis=1)) if symmetry is not None else [],
                "hubs": hubness.get("top_hubs", []),
            },
            "plots": {
                "random_pair_cosine": random_cosine,
                "k_occurrence": hubness.get("k_occurrence"),
                "item_overlap": overlap.mean(axis=1) if overlap is not None else None,
                "item_rank_symmetry": symmetry.mean(axis=1) if symmetry is not None else None,
            },
        }


def insights(s, rules):
    """Human-readable flags for statistics beyond the thresholds in ``rules``."""
    out = []
    if s["hubness_skewness"] is not None and s["hubness_skewness"] > rules["hubness_skewness"]:
        out.append(f"Strong hubness (k-occurrence skewness {s['hubness_skewness']:.2f} > {rules['hubness_skewness']}): a few items dominate neighbour lists; consider CSLS or query-bank normalisation before retrieval or dedup.")
    if s["mean_random_cosine"] > rules["mean_random_cosine"]:
        out.append(f"Anisotropic space (mean cosine between random pairs {s['mean_random_cosine']:.2f} > {rules['mean_random_cosine']}): embeddings occupy a narrow cone; mean-centring or whitening may improve contrast.")
    if s["mutual_nn"] is not None and s["mutual_nn"] < rules["mutual_nn"]:
        out.append(f"Asymmetric neighbourhoods (mutual NN {s['mutual_nn']:.2f} < {rules['mutual_nn']}): most neighbour relations are one-way, so one-directional duplicate decisions are unreliable.")
    if s["mean_rank_symmetry"] is not None and s["mean_rank_symmetry"] < rules["mean_rank_symmetry"]:
        out.append(f"Unstable neighbour ranks (rank symmetry {s['mean_rank_symmetry']:.2f} < {rules['mean_rank_symmetry']}): neighbour orderings disagree between the two sides of a pair.")
    if s["mean_overlap"] is not None and s["mean_overlap"] < rules["mean_overlap"]:
        out.append(f"Noisy local structure (neighbourhood Jaccard overlap {s['mean_overlap']:.2f} < {rules['mean_overlap']}): neighbours of neighbours rarely overlap; use a tighter duplicate threshold.")
    if s["removable_fraction"] is not None and s["removable_fraction"] > rules["removable_fraction"]:
        out.append(f"{s['removable_fraction']:.1%} of the corpus is removable as near-duplicates (keep one item per duplicate group).")
    return out or ["No structural issues above the configured thresholds."]


def to_markdown(structure, title):
    """Markdown report of a structure summary and its flags."""
    rows = pd.DataFrame([{"metric": k, "value": v} for k, v in structure["summary"].items() if v is not None])
    flags = [f"### {name}\n\n" + pd.DataFrame(items).to_markdown(index=False) for name, items in structure["flags"].items() if items]
    return "\n\n".join([f"# Structural quality: {title}", "## Insights", "\n".join(f"- {line}" for line in structure["insights"]), "## Summary", rows.to_markdown(index=False, floatfmt=".4f"), "## Flagged items", *flags])
