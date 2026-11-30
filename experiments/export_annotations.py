"""Export annotation records to another format (see ``factor_pipeline.annotation.export``)."""

import hydra
from factor_pipeline.annotation.export import export


@hydra.main(version_base=None, config_path="../conf", config_name="export")
def main(cfg):
    """Write the export and print the files written."""
    for path in export(cfg.path, cfg.format, cfg.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
