# Artifact Contract: factor_pipeline

This document defines the explicit artifact contract for similarity, evaluation, and visualization. It ensures semantic consistency: downstream code depends on artifact **meaning**, not **origin**.

---

## Design Principles

*   **Semantic Keys:** Artifacts are keyed by capability (e.g., `knn`, `overlap`), never by backend (e.g., `FAISS`).
*   **Capability-Based Consumption:** Consumers (plots/evaluators) declare requirements; missing artifacts are handled gracefully.
*   **Raw + Summary:** Artifacts provide both raw matrices and summary statistics.
*   **No Rigid Schemas:** Standards apply to keys and meanings, not class hierarchies.

---

## Canonical Artifact Map
The pipeline produces a single dictionary: `artefacts: Dict[str, Dict]`.

### 1. knn
Nearest-neighbor structure from any similarity backend.
```python
knn = {
    "type": str,               # "knn", "lsh", "graph"
    "indexes": np.ndarray,     # (N, K)
    "distances": np.ndarray,   # (N, K)
    "images": np.ndarray,      # (N,) index → image_id mapping
}
```
### 2. duplicates
Candidates identified via thresholding or connectivity.

```python
duplicates = {
    "duplicate_indices": np.ndarray,   # (M,) indices flagged as duplicates
    "duplicate_fraction": float,       # M / N
    "duplicate_samples": np.ndarray,   # (M, K) image_ids for inspection
}
```
### 3. distance_stats
Global nearest-neighbour distance diagnostics (self excluded).

```python
distance_stats = {
    "mean_nn_distance": float,
    "std_nn_distance": float,
    "min_nn_distance": float,
    "max_nn_distance": float,
}
```

### 4. overlap
Neighbourhood Jaccard overlap: |N(i) ∩ N(j)| / |N(i) ∪ N(j)| for each neighbour j of i.

```python
overlap = {
    "data": np.ndarray,        # (N, K) overlap matrix
    "mean_overlap": float,
    "std_overlap": float,
}
```
Neighbourhood consistency (|N(i) ∩ N(j)| / K) was removed: it is a fixed transform of the same intersection count as `overlap` (see `evaluation.md`, removed metrics).

### 5. rank_symmetry
Rank reciprocity and ordering stability.

```python
rank_symmetry = {
    "data": np.ndarray,    # (N, K) symmetry scores
    "diff": np.ndarray,    # flattened |r_ij - r_ji|
    "mean": float,
    "std": float,
}
```
### Usage & Requirements
Tasks declare dependencies explicitly using the registry. Plots are skipped automatically if required artifacts are missing.

```python
@registry.add_plot(
    name="Overlap Analysis",
    requirements=["overlap", "knn"]
)