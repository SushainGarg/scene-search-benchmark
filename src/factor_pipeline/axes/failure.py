"""Why a text query fails: recoverability (can a probe find the concept in the image vectors?) against
alignment (does the text vector point where the concept lies?), plus steering and ablation
interventions.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from factor_pipeline.axes.data import filter_labels, normalize
from factor_pipeline.axes.metrics import probe_auroc


def _scores(y, s):
    """AP and AUROC of scores ``s`` for the known entries of ``y``."""
    m = y.notna().to_numpy()
    t = y.to_numpy()[m]
    return float(average_precision_score(t, s[m])), float(roc_auc_score(t, s[m]))


def direction(X, y):
    """Unit concept direction: mean of positive train items minus mean of negatives."""
    m = y.notna().to_numpy()
    t = y.to_numpy()[m] > 0.5
    return normalize(X[m][t].mean(axis=0) - X[m][~t].mean(axis=0))


def steer(v, c, Xtr, ytr, alphas):
    """Move the query vector along the concept direction: q' = norm(q + alpha c), with alpha chosen on the
    train items.
    """
    best = max(alphas, key=lambda a: _scores(ytr, Xtr @ normalize(v + a * c))[0])
    return best, normalize(v + best * c)


def queries(model, task, qs, qv, Xtr, mtr, Xte, mte, cfg):
    """One row per query with enough positives: text AP / AUROC, probe AUROC (recoverability),
    concept-direction AP, cosine of the query with the probe and the concept direction (alignment),
    steered AP, and a failure class (``encoding`` if the probe fails, ``alignment`` if the probe works
    but the text query is clearly worse, otherwise ``ok``). Also returns the queries kept, for the
    ablation.
    """
    rows, keep = [], []
    for q, v in zip(qs, normalize(qv)):
        flt = q.meta.get("filter")
        if not flt:
            continue
        ytr, yte = filter_labels(mtr, flt), filter_labels(mte, flt)
        if min((ytr == 1).sum(), (ytr == 0).sum(), (yte == 1).sum(), (yte == 0).sum()) < cfg.min_positives:
            continue
        ap_text, auc_text = _scores(yte, Xte @ v)
        auc_probe, w = probe_auroc(Xtr, ytr, Xte, yte)
        c = direction(Xtr, ytr)
        ap_dir, auc_dir = _scores(yte, Xte @ c)
        alpha, vs = steer(v, c, Xtr, ytr, list(cfg.alphas))
        ap_steer, auc_steer = _scores(yte, Xte @ vs)
        kind = "encoding" if auc_probe < cfg.recoverable else "alignment" if auc_text < auc_probe - cfg.aligned_gap else "ok"
        text = q.content[0] if isinstance(q.content, (list, tuple)) else q.content
        rows.append({"model": model, "task": task, "query_id": q.query_id, "text": text, "fields": "+".join(flt), "n_fields": len(flt), "kind": q.meta.get("kind", ""),
                     "n_pos_test": int((yte == 1).sum()), "base_rate": float((yte == 1).sum() / yte.notna().sum()),
                     "ap_text": ap_text, "auroc_text": auc_text, "auroc_probe": auc_probe, "ap_direction": ap_dir, "auroc_direction": auc_dir,
                     "cos_probe": float(v @ normalize(w)), "cos_direction": float(v @ c), "alpha": alpha, "ap_steered": ap_steer, "auroc_steered": auc_steer, "failure": kind})
        keep.append((q, v, yte))
    return pd.DataFrame(rows), keep


def ablation(model, kept, Xtr, Ytr, Xte, info):
    """For every attribute: project its concept direction out of the test vectors and record each query's
    AP before and after, flagged by whether the query uses that attribute (``same_concept``) or that
    field (``same_field``).
    """
    rows = []
    for attr in Ytr.columns:
        d = direction(Xtr, Ytr[attr])
        Xa = normalize(Xte - np.outer(Xte @ d, d))
        for q, v, yte in kept:
            flt = q.meta["filter"]
            before, after = _scores(yte, Xte @ v)[0], _scores(yte, Xa @ v)[0]
            rows.append({"model": model, "ablated": attr, "ablated_group": info[attr]["group"], "query_id": q.query_id, "same_field": info[attr]["field"] in flt,
                         "same_concept": all(flt.get(k) == val for k, val in info[attr]["filter"].items()), "ap_before": before, "ap_after": after})
    return pd.DataFrame(rows)
