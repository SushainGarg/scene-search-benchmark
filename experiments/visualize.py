"""Draw figures from results already on disk: benchmark results and leaderboards (``run.py`` /
``analyze.py``), the video track, query galleries, cross-dataset comparisons and semantic-axes tables
(``axes.py`` / ``motion_axes.py``). Nothing is re-encoded; groups whose inputs are missing are skipped.

Usage: ``python experiments/visualize.py "${P[@]}" dataset=bdd100k composite=frame_v2``
"""

from collections import Counter
from pathlib import Path
import hydra
from omegaconf import OmegaConf
from factor_pipeline.visualization.axes import axes_figures
from factor_pipeline.visualization.gallery import gallery, image_index
from factor_pipeline.visualization.results import Saver, benchmark_figures, fig_cross_dataset


def _plain(node):
    """Resolved plain container of a config node (None if unset)."""
    return OmegaConf.to_container(node, resolve=True) if node is not None else None


@hydra.main(version_base=None, config_path="../conf", config_name="visualize")
def main(cfg):
    """Draw every requested figure group and print where the files went."""
    root = Path(cfg.results_root)
    out = Path(cfg.out_dir) if cfg.out_dir else root / "figures"
    groups, models, benchmarks = set(cfg.groups), _plain(cfg.models), _plain(cfg.benchmarks)
    save, vsave = Saver(out, cfg.format, cfg.dpi), Saver(out / "video", cfg.format, cfg.dpi)
    sets = [(save, benchmark_figures(save, root, groups, cfg, _plain(cfg.get("composite")), models, benchmarks, cfg.top))]
    if (root / "video").is_dir():
        sets.append((vsave, benchmark_figures(vsave, root / "video", groups, cfg, _plain(cfg.get("composite_video")), models, benchmarks, cfg.top)))
    if "galleries" in groups and any(d for _, d in sets):
        try:
            uris = image_index(_plain(cfg.dataset))
        except Exception as e:
            print(f"[SKIP] galleries: cannot read the dataset ({e!r})")
            uris = None
        for saver, data in sets if uris else []:
            for b, runs in data.items():
                if not cfg.gallery.benchmarks or b in cfg.gallery.benchmarks:
                    try:
                        gallery(saver, b, runs, uris, cfg.gallery.n_queries, cfg.gallery.models, cfg.gallery.k, cfg.gallery.thumb)
                    except Exception as e:
                        print(f"[FAIL] galleries/{b}: {e!r}")
    if "cross_dataset" in groups and cfg.compare_roots:
        fig_cross_dataset(save, list(cfg.compare_roots), models)
    if "axes" in groups:
        for d in cfg.axes_dirs:
            axes_figures(save, d, models)
    written = save.written + vsave.written
    for g, n in sorted(Counter(str(p.relative_to(out)).split("/")[0] if p.is_relative_to(out) else "other" for p in written).items()):
        print(f"  {g}: {n} files")
    print(f"wrote {len(written)} figures under {out}")


if __name__ == "__main__":
    main()
