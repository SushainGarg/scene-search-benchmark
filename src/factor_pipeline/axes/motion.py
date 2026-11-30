"""Ego-motion recoverability from clip vectors: kinematics from vehicle pose, binary motion targets,
scene-grouped probes and zero-shot motion phrases.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict


def kinematics(frames):
    """Speed, maximum speed, change of speed (second half minus first half, per second) and heading change
    (degrees, positive = left) over a clip's frames.
    """
    if len(frames) < 3:
        return {}
    t, x, y, yaw = (frames[c].to_numpy(float) for c in ("t", "ego_x", "ego_y", "ego_yaw"))
    v = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t), 1e-3)
    h = len(v) // 2
    return {"speed": float(v.mean()), "speed_max": float(v.max()), "dspeed": float((v[h:].mean() - v[:h].mean()) / max((t[-1] - t[0]) / 2, 1e-3)), "yaw_deg": float(np.degrees(np.unwrap(yaw)[-1] - np.unwrap(yaw)[0]))}


def binary_targets(k, spec):
    """Motion classes from kinematics: left vs right turn, turning vs straight, stopped vs moving,
    accelerating vs braking (NaN where a clip is ambiguous).
    """
    moving = k["speed_max"] >= spec.stopped_speed
    return {
        "left_vs_right": float(k["yaw_deg"] > 0) if abs(k["yaw_deg"]) > spec.turn_deg else np.nan,
        "turning_vs_straight": float(abs(k["yaw_deg"]) > spec.turn_deg) if abs(k["yaw_deg"]) > spec.turn_deg or abs(k["yaw_deg"]) < spec.straight_deg else np.nan,
        "stopped_vs_moving": float(not moving),
        "accel_vs_brake": float(k["dspeed"] > 0) if moving and abs(k["dspeed"]) > spec.accel else np.nan,
    }


def evaluate(X, table, groups, folds, seed):
    """Ridge R2 for the continuous targets and logistic AUROC for the binary ones, with cross-validation
    grouped by scene so no scene is in both train and test.
    """
    rows = []
    cv = GroupKFold(n_splits=folds)
    for target in ("speed", "dspeed", "yaw_deg", "abs_yaw_deg"):
        y = table[target].to_numpy(float)
        m = np.isfinite(y)
        pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), X[m], y[m], groups=groups[m], cv=cv)
        rows.append({"target": target, "metric": "r2", "value": float(r2_score(y[m], pred)), "n": int(m.sum())})
    for target in ("left_vs_right", "turning_vs_straight", "stopped_vs_moving", "accel_vs_brake"):
        y = table[target].to_numpy(float)
        m = np.isfinite(y)
        if m.sum() < 2 * folds or len(np.unique(y[m])) < 2 or min((y[m] == 1).sum(), (y[m] == 0).sum()) < folds:
            continue
        pred = cross_val_predict(LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed), X[m], y[m], groups=groups[m], cv=cv, method="decision_function")
        rows.append({"target": target, "metric": "auroc", "value": float(roc_auc_score(y[m], pred)), "n": int(m.sum()), "positives": int((y[m] == 1).sum())})
    return rows


def text_alignment(X, T, table, pairs):
    """Zero-shot AUROC of each binary target using the difference of two motion phrases' text vectors.
    """
    rows = []
    for target, (pos, neg) in pairs.items():
        y = table[target].to_numpy(float)
        m = np.isfinite(y)
        if m.sum() and len(np.unique(y[m])) == 2:
            s = X[m] @ (T[pos] - T[neg])
            rows.append({"target": target, "metric": "text_auroc", "value": float(roc_auc_score(y[m], s)), "n": int(m.sum())})
    return rows


def frame_features(frame_ids, ids, X):
    """Mean of a clip's frame vectors and its middle frame vector, plus a mask of clips whose frames were
    found.
    """
    pos = pd.Series(np.arange(len(ids)), index=ids)
    mean, mid, ok = [], [], []
    for f in frame_ids:
        idx = pos.reindex(f).dropna().astype(int).to_numpy()
        ok.append(len(idx) > 0)
        mean.append(X[idx].mean(axis=0) if len(idx) else np.zeros(X.shape[1], dtype=np.float32))
        mid.append(X[idx[len(idx) // 2]] if len(idx) else np.zeros(X.shape[1], dtype=np.float32))
    return np.vstack(mean), np.vstack(mid), np.array(ok)
