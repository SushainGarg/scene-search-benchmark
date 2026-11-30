"""Smoke test for an inference backend: caption a few images and print the outputs and timings."""

import json
from pathlib import Path
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.data.image_iter import ImageBatchIterator
from factor_pipeline.profiling import report, reset, timer


@hydra.main(version_base=None, config_path="../conf", config_name="smoke")
def main(cfg):
    """Load the backend and run it on ``n`` images from the configured source."""
    reset()
    with timer("load_backend"):
        backend = instantiate(cfg.backend.client)
    batch = next(instantiate(cfg.source.loader)(ImageBatchIterator(instantiate(cfg.source.discovery).discover(), cfg.n)).iter_batches())
    schema = OmegaConf.to_container(cfg.schema, resolve=True) if cfg.schema else None
    with timer("call"):
        outputs = backend.detect(batch.images, list(cfg.classes)) if cfg.classes else backend.generate(batch.images, cfg.prompt, schema)
    rows = [{"item_id": r.item_id, "output": o, "latency_ms": ms} for r, o, ms in zip(batch.records, outputs, backend.latency_ms)]
    out = Path(HydraConfig.get().runtime.output_dir)
    (out / "smoke.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "latency.json").write_text(json.dumps(report(), indent=2))
    for r in rows:
        print(json.dumps(r)[:400])


if __name__ == "__main__":
    main()
