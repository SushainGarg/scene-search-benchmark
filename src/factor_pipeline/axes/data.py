"""Data access for the axes analysis: stored vectors, a train/test split shared by all models, and binary
attribute targets.
"""

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import GroupShuffleSplit
from factor_pipeline.core.types import apply_filter


def to_numpy(x):
    """float32 NumPy array from a tensor or array-like."""
    x = x.detach().float().cpu().numpy() if hasattr(x, "detach") else x
    return np.asarray(x, dtype=np.float32)


def normalize(X):
    """Rows scaled to unit L2 norm."""
    X = to_numpy(X)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def load_vectors(store, collection):
    """All vectors of a collection with their item ids, L2-normalised (latest vector per id)."""
    ids, vecs, offset = [], [], None
    while True:
        points, offset = store.scroll(collection, offset=offset, limit=4096)
        ids += [str(p.payload["dataset_id"]) for p in points]
        vecs += [p.vector for p in points]
        if offset is None:
            break
    if not ids:
        return pd.Index([]), np.zeros((0, 0), dtype=np.float32)
    return pd.Index(ids), normalize(np.vstack(vecs))


def aligned(ids, X, keep):
    """The rows of ``X`` for the ids in ``keep`` that exist in ``ids``, in ``keep`` order."""
    pos = pd.Series(np.arange(len(ids)), index=ids)
    keep = pd.Index(keep).intersection(ids, sort=False)
    return keep, X[pos.loc[keep].to_numpy()]


def model_config(cfg, name, conf_dir):
    """Model config ``conf/model/<name>.yaml`` resolved against the site settings in ``cfg``."""
    return OmegaConf.merge(OmegaConf.masked_copy(cfg, ["site"]), {"model": OmegaConf.load(conf_dir / f"{name}.yaml")}).model


def dataset_config(cfg, name, conf_dir):
    """Dataset config ``conf/dataset/<name>.yaml`` resolved against the site settings in ``cfg``."""
    return OmegaConf.merge(OmegaConf.masked_copy(cfg, ["site"]), {"dataset": OmegaConf.load(conf_dir / f"{name}.yaml")}).dataset


def split(meta, spec, seed):
    """Train and test item ids: a group split by ``spec.group_col`` (so a sequence never appears in both),
    then a random sample of ``spec.train`` / ``spec.test`` ids. Same seed, same split for every model.
    """
    groups = meta[spec.group_col].astype(str) if spec.group_col in meta.columns else pd.Series(meta.index, index=meta.index)
    tr, te = next(GroupShuffleSplit(1, test_size=spec.test_fraction, random_state=seed).split(meta, groups=groups))
    rng = np.random.default_rng(seed)
    pick = lambda idx, n: meta.index[np.sort(rng.choice(idx, min(n, len(idx)), replace=False))]
    return pick(tr, spec.train), pick(te, spec.test)


def attributes(meta, spec):
    """One binary target per label value (``weather=rainy``, group ``static``) and per count threshold
    (``n_car>=8``, group ``count``). Items with an unknown label are NaN for that target. Returns the
    target table and per-target info (group, field, filter).
    """
    cols, info = {}, {}
    for f in spec.categorical:
        if f in meta.columns:
            for v in sorted(meta[f].dropna().astype(str).unique()):
                cols[f"{f}={v}"] = (meta[f].astype(str) == v).astype(float).where(meta[f].notna())
                info[f"{f}={v}"] = {"group": "static", "field": f, "filter": {f: [v]}}
    for f, cuts in (spec.counts or {}).items():
        if f in meta.columns:
            n = pd.to_numeric(meta[f], errors="coerce")
            for c in cuts:
                cols[f"{f}>={c}"] = (n >= c).astype(float).where(n.notna())
                info[f"{f}>={c}"] = {"group": "count", "field": f, "filter": {f: {"min": c}}}
    return pd.DataFrame(cols, index=meta.index), info


def supported(Y, parts, minimum):
    """Targets with at least ``minimum`` positives and negatives in every part of the split."""
    return [c for c in Y.columns if all(min((Y.loc[p, c] == 1).sum(), (Y.loc[p, c] == 0).sum()) >= minimum for p in parts)]


def filter_labels(meta, flt):
    """Binary relevance of every item for a query filter (NaN where a queried field is unknown)."""
    known = meta[list(flt)].notna().all(axis=1) if all(f in meta.columns for f in flt) else pd.Series(False, index=meta.index)
    y = pd.Series(meta.index.isin(apply_filter(meta, flt)), index=meta.index, dtype=float)
    return y.where(known)
