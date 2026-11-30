"""Entry point for analytics: per-benchmark reports and plots, then the leaderboard. Also a Hydra callback
that runs it after a multirun.
"""

from pathlib import Path
from hydra.experimental.callback import Callback
from omegaconf import OmegaConf
from factor_pipeline.analytics import bias, classification, leaderboard, retrieval


def run_all(results_root, composite_cfg=None, video_cfg=None, plots=False):
    """Run retrieval / classification / bias reports for every benchmark folder under ``results_root`` (and
    its ``video`` subfolder), then build the leaderboard. Plots are drawn by ``visualize.py`` unless ``plots``.
    """
    if (Path(results_root) / "video").is_dir():
        run_all(Path(results_root) / "video", video_cfg, plots=plots)
    for result_dir in sorted(Path(results_root).glob("*_benchmark")):
        runs = retrieval.load_runs(result_dir)
        modules = {"retrieval": retrieval} if any(r.retrieval for r in runs) else {}
        if any(r.classification for r in runs):
            modules |= {"semantic_classification": classification, "semantic_bias": bias}
        for name, module in modules.items():
            out = Path(results_root) / "analytics" / result_dir.name.removesuffix("_benchmark") / name
            out.mkdir(parents=True, exist_ok=True)
            module.main(result_dir, out, plots) if module is retrieval else module.main(result_dir, out)
    leaderboard.build(results_root, OmegaConf.to_container(composite_cfg, resolve=True) if OmegaConf.is_config(composite_cfg) else composite_cfg)


class AnalyticsCallback(Callback):
    """Hydra callback: rebuild analytics and the leaderboard when ``run.py -m`` finishes."""

    def on_multirun_end(self, config, **kwargs):
        """Run ``run_all`` on the configured results folder."""
        run_all(config.results_root, config.get("composite"), config.get("composite_video"), config.get("plots", False))
