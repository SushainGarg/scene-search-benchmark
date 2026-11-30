"""Ground-truth labels for clips from two sources: agreement between VLM annotations and ego motion from
vehicle pose.

VLM labels are kept only where all annotation sources agree; ego-motion labels (stopped, accelerating,
braking, turning) come from pose alone. Also writes a reliability report: Cohen's kappa between sources
and VLM ego labels against pose.
"""

import json
from itertools import combinations
from pathlib import Path
import hydra
import numpy as np
from omegaconf import OmegaConf
from sklearn.metrics import cohen_kappa_score
from factor_pipeline.annotation.envelope import chunk_outputs
from factor_pipeline.core.builders import dataset_from_config

DROP = {"unknown", "none", "other", "None"}
SETS = {
    "ego_action": lambda o: o.get("ego_action") or [],
    "agent": lambda o: [f"{e.get('actor')}:{e.get('action')}" for e in o.get("agent_events") or [] if e.get("action") not in DROP],
    "env_change": lambda o: o.get("environment_changes") or [],
}
SINGLES = {"event_type": "event_type", "risk": "risk"}


def vlm_labels(output):
    """Label sets (ego action, agent events, environment changes) and single labels (event type, risk) from
    one structured annotation, without unknown values.
    """
    return {k: sorted({str(v) for v in f(output)} - DROP) for k, f in SETS.items()} | {k: output.get(f) for k, f in SINGLES.items()}


def agree(labels):
    """Labels every source agrees on: set intersection for list fields, the common value (else None) for
    single fields.
    """
    out = {k: sorted(set.intersection(*(set(s[k]) for s in labels))) for k in SETS}
    return out | {k: labels[0][k] if len({s[k] for s in labels}) == 1 else None for k in SINGLES}


def pose_labels(frames, cfg):
    """Ego-motion labels from pose: stopped, accelerating / braking (change of mean speed between halves) and
    turning left / right (heading change beyond ``turn_deg``).
    """
    if len(frames) < 3:
        return []
    t, x, y, yaw = (frames[c].to_numpy(float) for c in ("t", "ego_x", "ego_y", "ego_yaw"))
    v = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t), 1e-3)
    out = []
    if v.max() < cfg.stopped_speed:
        out.append("stopped")
    else:
        h = len(v) // 2
        accel = (v[h:].mean() - v[:h].mean()) / max((t[-1] - t[0]) / 2, 1e-3)
        out += ["accelerating"] if accel > cfg.accel else ["braking"] if accel < -cfg.accel else []
    turn = np.degrees(np.unwrap(yaw)[-1] - np.unwrap(yaw)[0])
    out += ["turning_left"] if turn > cfg.turn_deg else ["turning_right"] if turn < -cfg.turn_deg else []
    return out


def pair_value(values, a, b):
    """``a`` or ``b`` if exactly one of them is in ``values``, otherwise None (for two-way tasks such as left
    vs right).
    """
    if values is None:
        return None
    return a if a in values and b not in values else b if b in values and a not in values else None


def report(rows, sources, per_source):
    """Per-value counts per source and agreed, kappa between every pair of sources, and precision / recall of
    VLM ego labels against pose.
    """
    out = {"clips": len(rows), "labelled": sum(r["vlm_labelled"] for r in rows), "fields": {}, "kappa": {}, "vs_pose": {}}
    labelled = [r for r in rows if r["vlm_labelled"]]
    for k in SETS:
        values = sorted({v for r in labelled for s in sources for v in per_source[s][r["clip_id"]][k]})
        out["fields"][k] = {v: {**{s: sum(v in per_source[s][r["clip_id"]][k] for r in labelled) for s in sources}, "agreed": sum(v in r[f"vlm_{k}"] for r in labelled)} for v in values}
        for a, b in combinations(sources, 2):
            out["kappa"][f"{k}|{a}|{b}"] = {v: float(cohen_kappa_score([v in per_source[a][r["clip_id"]][k] for r in labelled], [v in per_source[b][r["clip_id"]][k] for r in labelled])) for v in values}
    posed = [r for r in labelled if r["pose_ego_action"] is not None]
    for name, get in [*((s, lambda r, s=s: per_source[s][r["clip_id"]]["ego_action"]) for s in sources), ("agreed", lambda r: r["vlm_ego_action"])]:
        out["vs_pose"][name] = {}
        for v in ("stopped", "accelerating", "braking", "turning_left", "turning_right"):
            said, true = [v in get(r) for r in posed], [v in r["pose_ego_action"] for r in posed]
            tp = sum(a and b for a, b in zip(said, true))
            out["vs_pose"][name][v] = {"vlm": sum(said), "pose": sum(true), "precision": tp / sum(said) if sum(said) else None, "recall": tp / sum(true) if sum(true) else None}
    return out


@hydra.main(version_base=None, config_path="../conf", config_name="clip_labels")
def main(cfg):
    """Write one label row per clip and the reliability report."""
    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    spec = dataset_cfg["clips"] = {k: v for k, v in dataset_cfg["clips"].items() if k != "labels"}
    dataset = dataset_from_config(dataset_cfg)
    clips = dataset.corpora[spec["view"]]
    frames = dataset.metadata.assign(**{spec["frame_id_col"]: dataset.metadata[spec["frame_id_col"]].astype(str)}).set_index(spec["frame_id_col"])
    has_pose = {"ego_x", "ego_y", "ego_yaw"} <= set(frames.columns)
    if has_pose:
        frames = frames.assign(t=frames[spec["time_col"]].astype(float) * spec.get("time_scale", 1.0))
    sources = list(cfg.annotations)
    outputs = {s: chunk_outputs(cfg.annotations[s]) for s in sources}
    per_source = {s: {} for s in sources}
    rows = []
    for clip in clips:
        found = {s: outputs[s].get(clip.item_id) for s in sources}
        for s, o in found.items():
            per_source[s][clip.item_id] = vlm_labels(o) if o else None
        labelled = all(found.values())
        vlm = agree([per_source[s][clip.item_id] for s in sources]) if labelled else dict.fromkeys([*SETS, *SINGLES])
        pose = pose_labels(frames.loc[clip.meta["frame_ids"]], cfg.pose) if has_pose else None
        row = {"clip_id": clip.item_id, "vlm_labelled": labelled, **{f"vlm_{k}": v for k, v in vlm.items()}, "pose_ego_action": pose}
        for a, b in cfg.pairs:
            row[f"pair_vlm_{a}_vs_{b}"] = pair_value(row["vlm_ego_action"], a, b)
            row[f"pair_pose_{a}_vs_{b}"] = pair_value(pose, a, b)
        rows.append(row)
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for s in sources:
        per_source[s] = {k: v for k, v in per_source[s].items() if v is not None}
    summary = report(rows, sources, per_source)
    (out.parent / "clip_label_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("clips", "labelled")} | {"vs_pose_agreed": summary["vs_pose"].get("agreed")}, indent=2))


if __name__ == "__main__":
    main()
