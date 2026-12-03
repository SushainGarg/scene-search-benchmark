"""Which way do driving-scene embeddings think the car turns? A natural experiment on nuScenes, which was
recorded in a right-hand-traffic city (Boston) and a left-hand-traffic city (Singapore).

For every turning clip it probes three labels: the geometric direction (left vs right), the
traffic-relative direction (a turn across oncoming traffic: left in right-hand traffic, right in
left-hand traffic) and the city (control). Across-traffic is the XOR of direction and city, so a linear
probe can only decode it if the embedding represents it directly, not as two separate features. It also
trains left/right and across-traffic probes in one city and tests them in the other: a geometric
representation transfers left/right; a traffic-relative one inverts it (AUROC below 0.5).

Probes are standardised logistic regressions whose regularisation is chosen by nested cross-validation,
with clips grouped by scene so no scene is in both training and test data. Reads stored vectors only.
Writes ``turn_clips.csv`` and ``turn_probes.csv`` under ``out_dir``.
"""

from pathlib import Path
import hydra
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from factor_pipeline.axes.data import aligned, load_vectors, model_config, normalize
from factor_pipeline.axes.motion import binary_targets, frame_features, kinematics
from factor_pipeline.core.builders import dataset_from_config
from factor_pipeline.core.tasks import collection_name

CONF = Path(__file__).resolve().parents[1] / "conf"


def turn_table(cfg):
    """Turning clips with their kinematics, frames, scene, city and labels."""
    dcfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    spec = dcfg["clips"] = {k: v for k, v in dcfg["clips"].items() if k != "labels"}
    dataset = dataset_from_config(dcfg)
    frames = dataset.metadata.assign(**{spec["frame_id_col"]: dataset.metadata[spec["frame_id_col"]].astype(str)}).set_index(spec["frame_id_col"])
    frames = frames.assign(t=frames[spec["time_col"]].astype(float) * spec.get("time_scale", 1.0))
    rows = []
    for clip in dataset.corpora[spec["view"]]:
        fids = [str(f) for f in clip.meta["frame_ids"]]
        k = kinematics(frames.loc[fids])
        left = binary_targets(k, cfg.pose)["left_vs_right"] if k else np.nan
        if np.isfinite(left):
            location = str(frames.loc[fids[0], "location"])
            lht = any(location.startswith(p) for p in cfg.left_hand_traffic)
            rows.append({"clip_id": clip.item_id, "video_id": clip.meta["video_id"], "location": location, "left_hand_traffic": float(lht),
                         "yaw_deg": k["yaw_deg"], "left": left, "across_traffic": float(bool(left) != lht), "frame_ids": fids})
    return pd.DataFrame(rows).set_index("clip_id"), spec


def fit(X, y, groups, cfg):
    """Standardised logistic regression with C chosen by scene-grouped inner cross-validation."""
    inner = GroupKFold(n_splits=min(cfg.inner_folds, len(np.unique(groups))))
    best, best_score = None, -np.inf
    for C in cfg.Cs:
        scores = []
        for tr, va in inner.split(X, y, groups):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=cfg.seed)).fit(X[tr], y[tr])
            scores.append(roc_auc_score(y[va], model.decision_function(X[va])))
        if scores and np.mean(scores) > best_score:
            best, best_score = C, float(np.mean(scores))
    best = best if best is not None else 1.0
    return make_pipeline(StandardScaler(), LogisticRegression(C=best, class_weight="balanced", max_iter=2000, random_state=cfg.seed)).fit(X, y), best


def cross_validated(X, y, groups, cfg):
    """Scene-grouped outer cross-validation AUROC with nested choice of C."""
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=cfg.folds).split(X, y, groups):
        model, _ = fit(X[tr], y[tr], groups[tr], cfg)
        pred[te] = model.decision_function(X[te])
    return float(roc_auc_score(y, pred))


def transfer(X, y, groups, train, test, cfg):
    """Train on one city, test on the other."""
    model, C = fit(X[train], y[train], groups[train], cfg)
    return float(roc_auc_score(y[test], model.decision_function(X[test]))), C


def probes(X, t, cfg):
    """All probe AUROCs for one feature set of one model."""
    groups = t.video_id.to_numpy()
    lht = t.left_hand_traffic.to_numpy() == 1
    rhd = ~lht
    left, across, city = t.left.to_numpy(int), t.across_traffic.to_numpy(int), t.left_hand_traffic.to_numpy(int)
    out = {
        "left_vs_right": cross_validated(X, left, groups, cfg),
        "across_traffic": cross_validated(X, across, groups, cfg),
        "city": cross_validated(X, city, groups, cfg),
        "left_vs_right_boston": cross_validated(X[rhd], left[rhd], groups[rhd], cfg),
        "left_vs_right_singapore": cross_validated(X[lht], left[lht], groups[lht], cfg),
    }
    for label, y in (("left_vs_right", left), ("across_traffic", across)):
        out[f"{label}_boston_to_singapore"], _ = transfer(X, y, groups, rhd, lht, cfg)
        out[f"{label}_singapore_to_boston"], _ = transfer(X, y, groups, lht, rhd, cfg)
    return out


@hydra.main(version_base=None, config_path="../conf", config_name="turn_probes")
def main(cfg):
    """Build the turning-clip table, then probe every model's clip and frame features."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = instantiate(cfg.store)
    t, spec = turn_table(cfg)
    t.drop(columns="frame_ids").to_csv(out / "turn_clips.csv")
    print({"turn_clips": len(t), "scenes": t.video_id.nunique(), "left": int(t.left.sum()), "across_traffic": int(t.across_traffic.sum()), "left_hand_traffic": int(t.left_hand_traffic.sum())})
    rows = []
    for name in cfg.models:
        mcfg = model_config(cfg, name, CONF / "model")
        feats = {}
        clip_coll = collection_name(mcfg, cfg.dataset, spec["view"])
        if store.exists(clip_coll):
            keep, X = aligned(*load_vectors(store, clip_coll), t.index)
            feats["clip"] = (keep, X)
        frame_coll = collection_name(mcfg, cfg.dataset, spec["frame_view"])
        if store.exists(frame_coll):
            ids, X = load_vectors(store, frame_coll)
            mean, mid, ok = frame_features(t["frame_ids"], ids, X)
            feats["frames_mean"] = (t.index[ok], normalize(mean[ok]))
            feats["frame_mid"] = (t.index[ok], mid[ok])
        if not feats:
            print(f"[SKIP] {name}: no clip or frame collection")
            continue
        for fname, (keep, X) in feats.items():
            sub = t.loc[keep]
            res = probes(X, sub, cfg)
            rows += [{"model": mcfg.name, "features": fname, "native_video": name in cfg.native_video and fname == "clip", "probe": k, "auroc": v, "n": len(sub)} for k, v in res.items()]
            print(f"[{mcfg.name}/{fname}] " + ", ".join(f"{k} {v:.2f}" for k, v in res.items()))
        pd.DataFrame(rows).to_csv(out / "turn_probes.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
