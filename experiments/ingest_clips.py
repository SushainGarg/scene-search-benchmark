"""Encode the clips of a dataset (``clips`` section of the dataset config) with one or more models.

Video models encode each clip natively; image models store the mean of their frame vectors (``pooling``).
Ranks and GPU planning work as in ``ingest.py``.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.annotation.envelope import rank
from factor_pipeline.annotation.video import _shrink, clip_vectors
from factor_pipeline.core.builders import dataset_from_config
from factor_pipeline.core.loaders import MIRRORS, load
from factor_pipeline.core.tasks import collection_name
from factor_pipeline.gpu_plan import probe, run_planned, synthetic_image
from factor_pipeline.profiling import report, reset, timer

MODEL_CONF = Path(__file__).resolve().parents[1] / "conf" / "model"


@hydra.main(version_base=None, config_path="../conf", config_name="ingest_clips")
def main(cfg):
    """Build the clips, then encode and store this rank's share with every model."""
    reset()
    if cfg.gpu_plan.enabled:
        return run_planned(cfg, Path(__file__).resolve(), HydraConfig.get().runtime.output_dir)
    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    MIRRORS[:] = dataset_cfg.get("mirrors", [])
    spec = dataset_cfg["clips"]
    dataset = dataset_from_config(dataset_cfg)
    clips, frames = dataset.corpora[spec["view"]], dataset.corpora[spec["frame_view"]]
    store = instantiate(cfg.store)
    targets = []
    for name in cfg.ingest_models:
        model = OmegaConf.merge(OmegaConf.masked_copy(cfg, ["site"]), {"model": OmegaConf.load(MODEL_CONF / f"{name}.yaml")}).model
        node = model.encoders.get("video") or model.encoders.get("camera")
        if node is None:
            print(f"[SKIP] model '{model.name}' has no video or camera encoder")
            continue
        with timer(f"{model.name}.model_load"):
            encoder = instantiate(node)
        collection = collection_name(model, cfg.dataset, spec["view"])
        if not store.exists(collection):
            store.create_collection(collection, encoder.embedding_dim)
        targets.append((encoder, collection, "video" if "video" in model.encoders else "mean_of_frames"))
    if cfg.gpu_plan.probe:
        image = _shrink(synthetic_image(), cfg.max_side)
        return probe(lambda c: [clip_vectors(e, c) for e, _, _ in targets], list(cfg.gpu_plan.probe_sizes), lambda n: [[image] * 8 for _ in range(n)])
    r, world = rank()
    items = (list(clips)[: cfg.limit] if cfg.limit else list(clips))[r::world]
    frame = lambda f: _shrink(load(next(iter(frames.get(f).sources.values()))), cfg.max_side)
    with ThreadPoolExecutor(cfg.max_workers) as pool:
        for i in range(0, len(items), cfg.batch_size):
            batch = items[i:i + cfg.batch_size]
            with timer("load_frames"):
                clip_frames = [list(pool.map(frame, c.meta["frame_ids"])) for c in batch]
            ids = [c.item_id for c in batch]
            for encoder, collection, pooling in targets:
                payloads = [{"path": next(iter(c.sources.values())).uri if c.sources else None, "dataset_id": c.item_id, "view": spec["view"], "granularity": c.granularity, "modality": "video", "pooling": pooling, "video_id": c.meta["video_id"], "t_start": c.t_start, "t_end": c.t_end} for c in batch]
                with timer(f"{collection}.encode"):
                    vectors = clip_vectors(encoder, clip_frames)
                with timer(f"{collection}.upsert"):
                    store.upsert(collection, ids, vectors, payloads)
            print(f"{i + len(batch)}/{len(items)} clips")
    (Path(HydraConfig.get().runtime.output_dir) / "latency.json").write_text(json.dumps({**report(), "n_clips": len(items)}, indent=2))


if __name__ == "__main__":
    main()
