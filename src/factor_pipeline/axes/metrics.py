"""Scores for decompositions and embedding spaces: axis-attribute AUROC, coverage, purity, compactness,
stability, retrieval preservation, CKA and neighbourhood structure (UMAP / t-SNE).
"""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from factor_pipeline.axes.data import normalize


def auroc_matrix(Z, Y):
    """AUROC of every axis (column of ``Z``) for every binary target (column of ``Y``), computed from
    ranks; NaN targets are skipped per column. Returns an axes x targets array.
    """
    out = np.full((Z.shape[1], Y.shape[1]), np.nan)
    for j, c in enumerate(Y.columns):
        m = Y[c].notna().to_numpy()
        y = Y[c].to_numpy()[m] > 0.5
        p, n = int(y.sum()), int((~y).sum())
        if p and n:
            r = rankdata(Z[m], axis=0)
            out[:, j] = (r[y].sum(axis=0) - p * (p + 1) / 2) / (p * n)
    return out


def r2(X, Xh):
    """Reconstruction R2 of ``Xh`` against ``X`` (NaN if the method has no reconstruction)."""
    return float(1 - ((X - Xh) ** 2).sum() / ((X - X.mean(axis=0)) ** 2).sum()) if Xh is not None else np.nan


def probe_auroc(Xtr, ytr, Xte, yte):
    """Held-out AUROC of a balanced logistic probe trained on the train items, and its weight vector."""
    mtr, mte = ytr.notna().to_numpy(), yte.notna().to_numpy()
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr[mtr], ytr.to_numpy()[mtr])
    return float(roc_auc_score(yte.to_numpy()[mte], clf.decision_function(Xte[mte]))), clf.coef_[0]


def compactness(Ztr, Ytr, Zte, Yte, Atr, sizes):
    """Test AUROC of a probe on the best m axes (ranked by train AUROC), for each m in ``sizes`` and each
    target: how many axes an attribute needs.
    """
    out = {}
    scale = StandardScaler().fit(Ztr)
    Ztr, Zte = scale.transform(Ztr), scale.transform(Zte)
    for j, c in enumerate(Ytr.columns):
        order = np.argsort(-np.nan_to_num(np.abs(Atr[:, j] - 0.5)))
        mtr, mte = Ytr[c].notna().to_numpy(), Yte[c].notna().to_numpy()
        out[c] = {}
        for s in sizes:
            cols = order[:min(s, Ztr.shape[1])]
            clf = LogisticRegression(class_weight="balanced", max_iter=500).fit(Ztr[mtr][:, cols], Ytr[c].to_numpy()[mtr])
            out[c][s] = float(roc_auc_score(Yte[c].to_numpy()[mte], clf.decision_function(Zte[mte][:, cols])))
    return out


def axes_needed(curve, target):
    """Smallest m whose AUROC reaches ``target`` (infinity if none does)."""
    return next((s for s, a in sorted(curve.items()) if a >= target), np.inf)


def purity(A):
    """Per axis: its largest AUROC gap to 0.5 over all targets divided by the sum of its gaps. 1 means the
    axis tracks a single attribute.
    """
    s = np.nan_to_num(np.abs(A - 0.5))
    tot = s.sum(axis=1)
    return np.where(tot > 0, s.max(axis=1) / np.maximum(tot, 1e-12), np.nan)


def sparsity(Z):
    """Share of code entries that are non-zero (1.0 for dense methods)."""
    return float((np.abs(Z) > 1e-6 * np.abs(Z).max()).mean()) if Z.size else np.nan


def name_axes(components, concepts, words, top=3):
    """Name each axis by the concept words whose centred text vectors are most aligned with it (sign
    shown).
    """
    if concepts is None:
        return [""] * len(components)
    sims = normalize(components) @ normalize(concepts - concepts.mean(axis=0)).T
    return [", ".join(f"{'+' if sims[i, j] > 0 else '-'}{words[j]}" for j in np.argsort(-np.abs(sims[i]))[:top]) for i in range(len(components))]


def stability(make, X, refits, seed):
    """Mean matched absolute cosine between the components of refits on random halves of the data
    (Hungarian matching). 1 means the same axes come back every time.
    """
    rng = np.random.default_rng(seed)
    comps = [normalize(make().fit(X[rng.choice(len(X), len(X) // 2, replace=False)]).components) for _ in range(refits + 1)]
    scores = []
    for a, b in combinations(comps, 2):
        c = np.abs(a @ b.T)
        r, k = linear_sum_assignment(-c)
        scores.append(c[r, k].mean())
    return float(np.mean(scores)) if scores else np.nan


def query_ap(X, qv, labels):
    """Average precision of each text query vector against the rows of ``X``."""
    out = []
    for v, y in zip(qv, labels):
        m = y.notna().to_numpy()
        out.append(float(average_precision_score(y.to_numpy()[m], X[m] @ v)) if m.any() and y[m].nunique() == 2 else np.nan)
    return np.array(out)


def linear_cka(A, B):
    """Linear CKA between two representations of the same items (1 = identical up to rotation and scale).
    """
    A, B = A - A.mean(axis=0), B - B.mean(axis=0)
    return float(np.linalg.norm(A.T @ B) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B)))


def knn_recall(X, E, k):
    """Share of each item's k nearest neighbours in the full space that are still among its k nearest in
    the 2-D embedding.
    """
    a = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X).kneighbors(X, return_distance=False)[:, 1:]
    b = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E, return_distance=False)[:, 1:]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def silhouettes(X, E, labels, metric="cosine"):
    """Silhouette score of each labelling, in the full space (cosine) and, if given, in the 2-D embedding.
    """
    out = {}
    for name, lab in labels.items():
        m = lab.notna().to_numpy()
        if m.sum() > 10 and lab[m].nunique() > 1:
            out[f"silhouette_full:{name}"] = float(silhouette_score(X[m], lab[m].astype(str), metric=metric))
            if E is not None:
                out[f"silhouette_2d:{name}"] = float(silhouette_score(E[m], lab[m].astype(str)))
    return out


def embed_2d(X, method, seed):
    """2-D t-SNE or UMAP embedding."""
    if method == "tsne":
        return TSNE(n_components=2, init="pca", perplexity=30, metric="cosine", random_state=seed).fit_transform(X)
    import umap
    return umap.UMAP(n_components=2, n_neighbors=15, metric="cosine", random_state=seed).fit_transform(X)


def structure(X, labels, methods, k, seed):
    """Trustworthiness, kNN recall and silhouettes for each 2-D method, plus the coordinates."""
    rows, coords = [], {}
    for method in methods:
        E = embed_2d(X, method, seed)
        coords[method] = E
        rows.append({"method": method, "trustworthiness": float(trustworthiness(X, E, n_neighbors=k, metric="cosine")), f"knn_recall@{k}": knn_recall(X, E, k), **silhouettes(X, E, labels)})
    return pd.DataFrame(rows), coords
