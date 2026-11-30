"""Prepare a dataset: read its raw labels with an adapter, map them onto the shared vocabulary, and write
``metadata.csv.gz``, the dataset graph and a taxonomy coverage report.
"""

import json
from pathlib import Path
import hydra
from omegaconf import OmegaConf
from factor_pipeline.adapters import load
from factor_pipeline.adapters.base import keep_present
from factor_pipeline.core.taxonomy import normalise
from factor_pipeline.profiling import report, reset, timer

TAXONOMY = Path(__file__).resolve().parents[1] / "conf" / "taxonomy"


@hydra.main(version_base=None, config_path="../conf", config_name="prepare")
def main(cfg):
    """Load, normalise and save one dataset."""
    reset()
    shared = OmegaConf.to_container(OmegaConf.load(TAXONOMY / "shared.yaml"))
    mapping = OmegaConf.to_container(OmegaConf.load(TAXONOMY / f"{cfg.adapter.name}.yaml"))
    with timer("load_raw"):
        raw = load(cfg.adapter.name, **cfg.adapter.params)
    n_raw = len(raw)
    if "root" in cfg.adapter.params and "camera_file" in raw:
        with timer("keep_present"):
            raw = keep_present(raw, cfg.adapter.params.root)
    with timer("normalise"):
        df, coverage = normalise(raw, mapping, shared)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with timer("write"):
        df.to_csv(out / "metadata.csv.gz", index=False)
    (out / "taxonomy_report.json").write_text(json.dumps({"rows": len(df), "rows_missing_images": n_raw - len(df), "fields": coverage}, indent=2))
    (out / "prepare_latency.json").write_text(json.dumps(report(), indent=2))
    print(json.dumps({"rows": len(df), "unmapped": {f: c["unmapped"] for f, c in coverage.items() if c["unmapped"]}}, indent=2))


if __name__ == "__main__":
    main()
