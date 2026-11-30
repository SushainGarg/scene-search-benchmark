"""Query galleries: for selected queries, the top-k images of several models side by side, with relevant
results framed green and the rest red. Clips are shown by their middle frame.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from factor_pipeline.analytics.leaderboard import K, _answerable
from factor_pipeline.core.builders import dataset_from_config
from factor_pipeline.visualization.results import _ap, _retrieval


def image_index(dataset_cfg):
    """Local image path for every item id of the dataset (clips: their middle frame)."""
    cfg = {k: v for k, v in dataset_cfg.items()}
    if cfg.get("clips"):
        cfg["clips"] = {k: v for k, v in cfg["clips"].items() if k != "labels"}
    dataset = dataset_from_config(cfg)
    uris, clips = {}, {}
    for corpus in dataset.corpora.values():
        for item in corpus:
            src = next(iter(item.sources.values()), None)
            if item.meta.get("frame_ids") is not None and len(item.meta["frame_ids"]):
                clips[item.item_id] = (item.meta["frame_ids"], src.uri if src else None)
            elif src:
                uris[item.item_id] = src.uri
    for cid, (frames, first) in clips.items():
        uris[cid] = uris.get(str(frames[len(frames) // 2]), first)
    return uris


def _thumb(uri, size):
    """Thumbnail of a local image, or None if it cannot be read."""
    try:
        if not uri or uri.startswith("s3://"):
            return None
        with Image.open(uri) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            return np.asarray(im)
    except OSError:
        return None


def pick_queries(runs, n, n_models):
    """Queries worth showing: half where the top models disagree most, half the hardest for all of them."""
    ap = _ap(runs)
    best = [m for m in ap.mean().sort_values(ascending=False).index if m != "random"][:n_models]
    sub = ap[best].dropna()
    disputed = list(sub.std(axis=1).sort_values(ascending=False).index[: n - n // 2])
    hardest = [q for q in sub.mean(axis=1).sort_values().index if q not in disputed][: n // 2]
    return disputed + hardest, best


def gallery(save, benchmark, runs, uris, n_queries=6, n_models=4, k=K, thumb=160, group="galleries"):
    """One figure per selected query: rows are models (best first), columns their top-k results."""
    runs = _retrieval(runs)
    if not runs:
        return
    queries, best = pick_queries(runs, n_queries, n_models)
    by = {r.model_name: {q.query: q for q in _answerable(r.retrieval)} for r in runs}
    for qi, text in enumerate(queries):
        fig, axes = plt.subplots(len(best), k, figsize=(1.35 * k, 1.25 * len(best) + 0.5), squeeze=False)
        for row, model in enumerate(best):
            q = by[model].get(text)
            ids = list((q.retrieved_ids or {}).get(k, []))[:k] if q else []
            matches = list(q.matches or []) if q else []
            for col in range(k):
                ax = axes[row][col]
                ax.set_xticks([])
                ax.set_yticks([])
                if col < len(ids):
                    img = _thumb(uris.get(str(ids[col])), thumb)
                    ax.imshow(img if img is not None else np.full((thumb, thumb, 3), 220, np.uint8))
                    hit = col < len(matches) and matches[col]
                    for sp in ax.spines.values():
                        sp.set_edgecolor("tab:green" if hit else "tab:red")
                        sp.set_linewidth(2.5)
                else:
                    ax.axis("off")
            axes[row][0].set_ylabel(f"{model[:18]}\nAP {q.average_precision or 0:.2f}" if q else model[:18], fontsize=6)
        rate = next((by[m][text].base_rate for m in best if text in by[m]), None)
        fig.suptitle(f"{benchmark}: \"{text[:90]}\"" + (f"  (base rate {rate:.2%})" if rate else ""), fontsize=8)
        save(fig, f"{group}/{benchmark}", f"q{qi:02d}")
    pd.DataFrame({"figure": [f"q{i:02d}" for i in range(len(queries))], "query": queries}).to_csv(save.root / group / benchmark / "queries.csv", index=False)
