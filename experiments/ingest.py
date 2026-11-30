"""Encode the frames (or other items) of a dataset with one or more models and store the vectors.

Items come from the configured source; each process handles every ``WORLD_SIZE``-th item for its ``RANK``,
so several processes or pods can share the work. With ``gpu_plan.enabled`` the script first probes memory
use and then launches as many ranks as fit on the free GPUs.

Usage: ``python experiments/ingest.py source=dataset dataset=acdc
'ingest_models=[clip_b32,siglip2_base]'``
"""

import json
from pathlib import Path
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.annotation.envelope import rank
from factor_pipeline.core.tasks import collection_name
from factor_pipeline.data.image_iter import ImageBatchIterator
from factor_pipeline.gpu_plan import probe, run_planned, synthetic_image
from factor_pipeline.ingestion.models import ImageBatch
from factor_pipeline.profiling import TIMINGS, report, reset, timer

MODEL_CONF = Path(__file__).resolve().parents[1] / "conf" / "model"


@hydra.main(version_base=None, config_path="../conf", config_name="ingest")
def main(cfg):
    """Load the encoders, create the collections, and encode and store every item of this rank (or probe
    memory / plan GPUs).
    """
    reset()
    if cfg.gpu_plan.enabled:
        return run_planned(cfg, Path(__file__).resolve(), HydraConfig.get().runtime.output_dir)
    store = instantiate(cfg.store)
    modality = cfg.source.modality
    views = [v for v in cfg.ingest_views if cfg.dataset.views[v].modality == modality]
    pairs = []
    for name in cfg.ingest_models:
        model = OmegaConf.merge(OmegaConf.masked_copy(cfg, ["site"]), {"model": OmegaConf.load(MODEL_CONF / f"{name}.yaml")}).model
        if modality not in model.encoders:
            print(f"[SKIP] model '{model.name}' has no '{modality}' encoder")
            continue
        with timer(f"{model.name}.model_load"):
            encoder = instantiate(model.encoders[modality])
        for view in views:
            collection = collection_name(model, cfg.dataset, view)
            if not store.exists(collection):
                store.create_collection(collection, encoder.embedding_dim)
            pairs.append((encoder, collection, view))
    if cfg.gpu_plan.probe:
        image = synthetic_image()
        return probe(lambda b: [e.encode(modality, b) for e in {id(e): e for e, _, _ in pairs}.values()], list(cfg.gpu_plan.probe_sizes), lambda n: ImageBatch(records=[], images=[image] * n))
    r, world = rank()
    items = (it for i, it in enumerate(instantiate(cfg.source.discovery).discover()) if i % world == r)
    loader = instantiate(cfg.source.loader)(ImageBatchIterator(items, cfg.batch_size))
    batches = loader.iter_batches()
    n_images = 0
    while True:
        with timer("s3_wait"):
            batch = next(batches, None)
        if batch is None:
            break
        if not batch.records:
            continue
        n_images += len(batch.records)
        ids = [r.item_id for r in batch.records]
        for encoder, collection, view in pairs:
            payloads = [{"path": r.location, "dataset_id": r.item_id, "view": view, "granularity": r.granularity, "modality": modality} for r in batch.records]
            with timer(f"{collection}.encode_img"):
                embeddings = encoder.encode(modality, batch)
            with timer(f"{collection}.upsert"):
                store.upsert(collection, ids, embeddings, payloads)
        last = batch.records[-1].location
        print(f"last_key={last.split('/', 3)[-1] if last.startswith('s3://') else last}")
    latency = {**report(), "n_images": n_images, "images_per_s": {c: n_images / (sum(TIMINGS[f"{c}.encode_img"]) / 1000) for _, c, _ in pairs if TIMINGS[f"{c}.encode_img"]}}
    (Path(HydraConfig.get().runtime.output_dir) / "latency.json").write_text(json.dumps(latency, indent=2))
    print(json.dumps(latency["images_per_s"], indent=2))


if __name__ == "__main__":
    main()
