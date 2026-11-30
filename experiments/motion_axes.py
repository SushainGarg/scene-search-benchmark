"""Ego-motion recoverability on clips: native clip vectors vs the mean of frame vectors vs the middle
frame, scored against pose-derived kinematics. Writes ``clip_kinematics.csv`` and ``motion.csv`` under
``out_dir``.
"""

from pathlib import Path
import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.axes.data import aligned, load_vectors, model_config, normalize
from factor_pipeline.axes.motion import binary_targets, evaluate, frame_features, kinematics, text_alignment
from factor_pipeline.core.builders import dataset_from_config
from factor_pipeline.core.retrieval import encode_text
from factor_pipeline.core.tasks import collection_name

CONF = Path(__file__).resolve().parents[1] / "conf"


@hydra.main(version_base=None, config_path="../conf", config_name="motion_axes")
def main(cfg):
    """Compute clip kinematics, then score every model's available feature sets."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = instantiate(cfg.store)
    dcfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    spec = dcfg["clips"] = {k: v for k, v in dcfg["clips"].items() if k != "labels"}
    dataset = dataset_from_config(dcfg)
    frames = dataset.metadata.assign(**{spec["frame_id_col"]: dataset.metadata[spec["frame_id_col"]].astype(str)}).set_index(spec["frame_id_col"])
    frames = frames.assign(t=frames[spec["time_col"]].astype(float) * spec.get("time_scale", 1.0))
    rows = []
    for clip in dataset.corpora[spec["view"]]:
        fids = [str(f) for f in clip.meta["frame_ids"]]
        k = kinematics(frames.loc[fids])
        if k:
            rows.append({"clip_id": clip.item_id, "video_id": clip.meta["video_id"], "t_start": clip.t_start, "t_end": clip.t_end, "frame_ids": fids, **k, "abs_yaw_deg": abs(k["yaw_deg"]), **binary_targets(k, cfg.pose)})
    table = pd.DataFrame(rows).set_index("clip_id")
    table.drop(columns="frame_ids").to_csv(out / "clip_kinematics.csv")
    print({"clips": len(table), **{c: int((table[c] == 1).sum()) for c in ("left_vs_right", "turning_vs_straight", "stopped_vs_moving", "accel_vs_brake")}})
    results = []
    for name in cfg.models:
        mcfg = model_config(cfg, name, CONF / "model")
        feats = {}
        clip_coll = collection_name(mcfg, cfg.dataset, spec["view"])
        if store.exists(clip_coll):
            keep, X = aligned(*load_vectors(store, clip_coll), table.index)
            feats["clip"] = (keep, X)
        frame_coll = collection_name(mcfg, cfg.dataset, spec["frame_view"])
        if store.exists(frame_coll):
            ids, X = load_vectors(store, frame_coll)
            mean, mid, ok = frame_features(table["frame_ids"], ids, X)
            feats["frames_mean"] = (table.index[ok], normalize(mean[ok]))
            feats["frame_mid"] = (table.index[ok], mid[ok])
        if not feats:
            print(f"[SKIP] {name}: no clip or frame collection")
            continue
        T = None
        if "text" in mcfg.encoders and cfg.text_pairs:
            enc = instantiate(mcfg.encoders.text)
            names = list(cfg.phrases)
            T = dict(zip(names, normalize(encode_text(enc, [cfg.phrases[n] for n in names], False))))
            del enc
            torch.cuda.empty_cache()
        pairs = {t: tuple(p) for t, p in cfg.text_pairs.items()}
        for fname, (keep, F) in feats.items():
            sub = table.loc[keep]
            base = {"model": mcfg.name, "features": fname, "native_video": name in cfg.native_video and fname == "clip", "dim": F.shape[1]}
            for r in evaluate(F, sub, sub["video_id"].to_numpy(), cfg.folds, cfg.seed):
                results.append(base | r)
            for r in text_alignment(F, T, sub, pairs) if T else []:
                results.append(base | r)
            print(f"[{mcfg.name}/{fname}] " + ", ".join(f"{r['target']} {r['metric']} {r['value']:.2f}" for r in results if r["model"] == mcfg.name and r["features"] == fname))
    pd.DataFrame(results).to_csv(out / "motion.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
