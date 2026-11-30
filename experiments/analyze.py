"""Rebuild analytics and the leaderboard (and composite score) from saved benchmark results."""

import hydra
from factor_pipeline.analytics.report import run_all
from factor_pipeline.tracking.experiment import ExperimentTracker


@hydra.main(version_base=None, config_path="../conf", config_name="analyze")
def main(cfg):
    """Run all analytics under ``results_root``."""
    ExperimentTracker.ENABLED = cfg.site.tracking
    run_all(cfg.results_root, cfg.get("composite"), cfg.get("composite_video"), cfg.plots)


if __name__ == "__main__":
    main()
