"""Figures from saved benchmark results (``<results_root>/*_benchmark/*.pkl`` and the CSVs written by
``analyze.py``): leaderboard, significance tiers, base-rate buckets, attributes, queries, abstention, sets,
agreement, composite, cost, prompt sensitivity, zero-shot classification, video baselines and cross-dataset
transfer. Nothing is recomputed from embeddings.
"""

import json
from pathlib import Path
import matplotlib
import matplotlib.ticker
import logging

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from factor_pipeline.analytics import composite, leaderboard
from factor_pipeline.analytics.leaderboard import K, _answerable, _holm, _x
from factor_pipeline.analytics.retrieval import generate_plots, load_runs
from factor_pipeline.metrics.aggregation import StatisticalSignificance

log = logging.getLogger(__name__)

REFS = ("Random (expected)", "Oracle (ceiling)", "Metadata prior (shortcut)")


class Saver:
    """Writes figures to ``<root>/<group>/<name>.<fmt>`` and keeps the list of files written."""

    def __init__(self, root, fmt="png", dpi=150):
        self.root, self.fmt, self.dpi, self.written = Path(root), fmt, dpi, []

    def __call__(self, fig, group, name):
        """Save and close ``fig``."""
        path = self.root / group / f"{name}.{self.fmt}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        self.written.append(path)


def _num(v):
    """Point value of a leaderboard cell (``"0.540 [0.510, 0.570]"`` or a number) with its CI bounds."""
    if isinstance(v, str):
        try:
            head, _, rest = v.partition(" [")
            lo, hi = rest.rstrip("]").split(", ") if rest else (np.nan, np.nan)
            return float(head), float(lo), float(hi)
        except ValueError:
            return np.nan, np.nan, np.nan
    return (float(v), np.nan, np.nan) if v is not None and pd.notna(v) else (np.nan, np.nan, np.nan)


def _heatmap(ax, df, fmt=".2f", cmap="viridis", vmin=None, vmax=None, label=None, annotate=True):
    """Annotated heatmap of a DataFrame on ``ax``."""
    data = df.to_numpy(dtype=float)
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(df.shape[1]), [str(c)[:32] for c in df.columns], rotation=45, ha="right")
    ax.set_yticks(range(df.shape[0]), [str(i)[:28] for i in df.index])
    if annotate and data.size <= 600:
        for (i, j), v in np.ndenumerate(data):
            if np.isfinite(v):
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6, color="w" if im.norm(v) < 0.5 else "k")
    plt.colorbar(im, ax=ax, label=label, fraction=0.04)


def _size(rows, cols, w=0.45, h=0.3):
    """Figure size for a heatmap of ``rows`` x ``cols`` cells."""
    return (max(5, 2.5 + w * cols), max(3, 1.5 + h * rows))


def _order(sim):
    """Row order that groups similar rows (average-linkage on 1 - similarity)."""
    if len(sim) < 3:
        return list(range(len(sim)))
    d = np.clip(1 - sim, 0, None)
    return list(leaves_list(linkage(d[np.triu_indices(len(d), 1)], "average")))


def load(results_root, models=None, benchmarks=None):
    """Saved runs per benchmark folder: ``{benchmark: [run, ...]}``, optionally restricted to some models
    and benchmarks.
    """
    out = {}
    for path in sorted(Path(results_root).glob("*_benchmark")):
        name = path.name.removesuffix("_benchmark")
        if benchmarks and name not in benchmarks:
            continue
        runs = [r for r in load_runs(path) if not models or r.model_name in models]
        if runs:
            out[name] = sorted(runs, key=lambda r: r.model_name)
    return out


def _retrieval(runs):
    """Runs that carry ranking results."""
    return [r for r in runs if r.retrieval and hasattr(r.retrieval[0], "precision_at_k")]


def _ap(runs):
    """Answerable-query AP table: queries x models."""
    return pd.DataFrame({r.model_name: {q.query: q.average_precision or 0.0 for q in _answerable(r.retrieval)} for r in runs})


def _lb(results_root, models=None):
    """``leaderboard.csv`` with numeric ``mAP``/``P@8`` and CI columns, model rows only."""
    path = Path(results_root) / "leaderboard.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[~df.model.isin(REFS)]
    if models:
        df = df[df.model.isin(models)]
    for col in ("mAP", "P@8", "Lift@8 (median)"):
        if col in df:
            parsed = df[col].map(_num)
            df[col], df[f"{col}_lo"], df[f"{col}_hi"] = [parsed.map(lambda t, i=i: t[i]) for i in range(3)]
    return df


def fig_leaderboard(save, lb, group="leaderboard"):
    """mAP with bootstrap CI per split, model x split mAP heatmap and per-split rank chart."""
    if lb is None or lb.empty:
        return
    for b, g in lb.groupby("benchmark", sort=False):
        g = g.dropna(subset=["mAP"]).sort_values("mAP")
        if g.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 0.3 * len(g) + 1.2))
        err = np.vstack([g.mAP - g.mAP_lo, g.mAP_hi - g.mAP]).clip(0)
        colors = ["0.6" if m == "random" else "C0" for m in g.model]
        ax.barh(g.model, g.mAP, xerr=np.nan_to_num(err), color=colors, capsize=2)
        ax.set_xlabel("mAP (95% bootstrap CI)")
        ax.set_title(f"{b} ({int(g.n_queries.max())} answerable queries)")
        save(fig, group, f"map_ci_{b}")
    pivot = lb.pivot_table(index="model", columns="benchmark", values="mAP", sort=False)
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=_size(*pivot.shape))
    _heatmap(ax, pivot, label="mAP")
    ax.set_title("mAP by split")
    save(fig, group, "map_heatmap")
    ranks = pivot.rank(ascending=False)
    if ranks.shape[1] > 1:
        fig, ax = plt.subplots(figsize=(1.2 * ranks.shape[1] + 3, 0.3 * len(ranks) + 2))
        for i, (m, row) in enumerate(ranks.iterrows()):
            ax.plot(range(len(row)), row.values, marker="o", color=plt.cm.tab20(i % 20), lw=1.5 if i < 5 else 0.8)
            ax.text(len(row) - 0.9, row.values[-1], m[:24], va="center", fontsize=7, color=plt.cm.tab20(i % 20))
        ax.set_xticks(range(ranks.shape[1]), ranks.columns, rotation=30, ha="right")
        ax.invert_yaxis()
        ax.set_ylabel("rank by mAP")
        ax.set_xlim(-0.3, ranks.shape[1] + 1.5)
        ax.set_title("Rank stability across splits")
        save(fig, group, "rank_bump")


def fig_significance(save, data, pool, alpha=0.05, group="significance"):
    """Pooled Wilcoxon p-values (Holm) between all models over the splits in ``pool``, and the tiers of
    models that are not significantly different from the tier's best model.
    """
    tables = [_ap(_retrieval(data[b])).dropna().rename(index=lambda q, b=b: f"{b}|{q}") for b in pool if b in data and _retrieval(data[b])]
    if not tables:
        return
    ap = pd.concat(tables).dropna(axis=1)
    if ap.shape[1] < 2:
        return
    order = list(ap.mean().sort_values(ascending=False).index)
    raw = {(a, b): StatisticalSignificance().compute({"run_a_values": ap[a].to_numpy(), "run_b_values": ap[b].to_numpy()}).get("p_value", 1.0) for i, a in enumerate(order) for b in order[i + 1:]}
    adj = _holm(raw)
    p = pd.DataFrame([[1.0 if a == b else adj.get((a, b), adj.get((b, a))) for b in order] for a in order], index=order, columns=order)
    fig, ax = plt.subplots(figsize=_size(len(order), len(order)))
    _heatmap(ax, -np.log10(p.clip(lower=1e-12)), fmt=".1f", cmap="magma", vmin=0, label="-log10 p (Holm)")
    ax.set_title(f"Pooled pairwise significance ({len(ap)} queries; >{-np.log10(alpha):.1f} = significant)")
    save(fig, group, "pooled_pvalues")
    tiers, tier, leader = {}, 0, order[0]
    for m in order:
        if m != leader and p.loc[leader, m] < alpha:
            tier, leader = tier + 1, m
        tiers[m] = tier
    means = ap[order].mean()
    lo = [np.percentile([ap[m].sample(frac=1, replace=True, random_state=s).mean() for s in range(300)], [2.5, 97.5]) for m in order]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(order) + 1.2))
    ax.barh(order[::-1], means[order[::-1]], xerr=np.abs(np.array(lo[::-1]).T - means[order[::-1]].to_numpy()), color=[plt.cm.Set2(tiers[m] % 8) for m in order[::-1]], capsize=2)
    for y, m in enumerate(order[::-1]):
        ax.text(0.005, y, f"T{tiers[m] + 1}", va="center", fontsize=7, color="k")
    ax.set_xlabel(f"pooled mAP over {', '.join(b for b in pool if b in data)}")
    ax.set_title("Significance tiers (same colour: not separable)")
    save(fig, group, "tiers")
    pd.DataFrame({"model": order, "pooled_mAP": means[order].to_numpy(), "tier": [tiers[m] + 1 for m in order]}).to_csv(save.root / group / "tiers.csv", index=False)


def fig_buckets(save, results_root, models=None, group="buckets"):
    """mAP and median Lift@8 for rare / medium / common queries (by base rate), averaged over splits."""
    path = Path(results_root) / "leaderboard_buckets.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df = df[df.model.isin(models)] if models else df
    if df.empty:
        return
    for metric in ("mAP", "Lift@8"):
        g = df.assign(w=df[metric] * df.n_queries).groupby(["model", "bucket"])[["w", "n_queries"]].sum()
        pivot = (g.w / g.n_queries).unstack()
        pivot = pivot[[c for c in ("rare", "medium", "common") if c in pivot]].sort_values(pivot.columns[0], ascending=False)
        fig, ax = plt.subplots(figsize=_size(len(pivot), 3, w=0.9))
        _heatmap(ax, np.log10(pivot) if metric == "Lift@8" else pivot, label=f"log10 {metric}" if metric == "Lift@8" else metric)
        ax.set_title(f"{metric} by base rate (rare <1%, common >10%)")
        save(fig, group, f"{metric.replace('@', '')}_by_base_rate")


def _fields(runs, by_value=False):
    """Mean AP per model and queried attribute (or attribute=value) over answerable queries."""
    rows = []
    for r in runs:
        for q in _answerable(r.retrieval):
            keys = [f"{f}={v}" for f, vs in (q.meta_constraints or {}).items() for v in (vs if isinstance(vs, list) else [vs])] if by_value else list(q.meta_constraints or q.query_fields or [])
            rows += [{"model": r.model_name, "key": k, "ap": q.average_precision or 0.0} for k in keys]
    return pd.DataFrame(rows).pivot_table(index="model", columns="key", values="ap") if rows else None


def fig_fields(save, data, pool, group="fields"):
    """Model x attribute mean AP over the pooled splits, and model x concept for each single-attribute split."""
    runs = [r for b in pool if b in data for r in _retrieval(data[b])]
    pivot = _fields(runs)
    if pivot is not None and pivot.shape[1] > 0:
        pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=_size(*pivot.shape))
        _heatmap(ax, pivot, label="mean AP")
        ax.set_title("AP by queried attribute (queries that constrain it)")
        save(fig, group, "attribute_heatmap")
    for b, runs in data.items():
        runs = _retrieval(runs)
        if not runs or not all(len(q.meta_constraints or {}) == 1 for q in runs[0].retrieval if not _x(q).get("null")):
            continue
        pivot = _fields(runs, by_value=True)
        if pivot is None:
            continue
        pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index, pivot.mean().sort_values().index]
        fig, ax = plt.subplots(figsize=_size(*pivot.shape))
        _heatmap(ax, pivot, label="AP")
        ax.set_title(f"{b}: AP per concept (hardest concepts left)")
        save(fig, group, f"concepts_{b}")


def fig_queries(save, data, pool, top=6, group="queries"):
    """AP against base rate, the hardest queries and the queries the models disagree on most."""
    for b in [b for b in pool if b in data]:
        runs = _retrieval(data[b])
        if not runs:
            continue
        ap = _ap(runs)
        best = [m for m in ap.mean().sort_values(ascending=False).index if m != "random"][:top]
        rate = {q.query: q.base_rate for q in _answerable(runs[0].retrieval) if q.base_rate}
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, m in enumerate(best + (["random"] if "random" in ap and "random" not in best else [])):
            qs = [q for q in ap.index if q in rate and pd.notna(ap.loc[q, m])]
            ax.scatter([rate[q] for q in qs], ap.loc[qs, m], s=10, alpha=0.6, label=m[:24], color="0.6" if m == "random" else plt.cm.tab10(i))
        xs = np.logspace(np.log10(max(min(rate.values(), default=1e-4), 1e-5)), 0, 50)
        ax.plot(xs, xs, "k:", lw=0.8, label="AP = base rate")
        ax.set_xscale("log")
        ax.set_xlabel("query base rate")
        ax.set_ylabel("AP")
        ax.legend(fontsize=6, frameon=False)
        ax.set_title(f"{b}: AP vs how common the concept is")
        save(fig, group, f"ap_vs_base_rate_{b}")
        sub = ap[best].dropna()
        for name, key in (("hardest", sub.mean(axis=1).sort_values()), ("disputed", sub.std(axis=1).sort_values(ascending=False))):
            qs = list(key.index[:20])
            if not qs:
                continue
            fig, ax = plt.subplots(figsize=(7, 0.32 * len(qs) + 1.2))
            for i, m in enumerate(best):
                ax.scatter(sub.loc[qs, m], range(len(qs)), s=14, label=m[:24], color=plt.cm.tab10(i), zorder=3)
            ax.hlines(range(len(qs)), sub.loc[qs].min(axis=1), sub.loc[qs].max(axis=1), color="0.8", zorder=1)
            ax.set_yticks(range(len(qs)), [q[:55] for q in qs], fontsize=6)
            ax.invert_yaxis()
            ax.set_xlabel("AP")
            ax.legend(fontsize=6, frameon=False, loc="lower right")
            ax.set_title(f"{b}: {'hardest queries (lowest mean AP)' if name == 'hardest' else 'queries the top models disagree on'}")
            save(fig, group, f"{name}_{b}")


def fig_abstention(save, data, lb, top=6, group="abstention"):
    """Top-1 score of answerable vs null queries, AUROC / FPR@95 per model and set-retrieval gain vs its
    oracle.
    """
    for b, runs in data.items():
        runs = [r for r in _retrieval(runs) if any(_x(q).get("null") for q in r.retrieval)]
        if not runs:
            continue
        order = list(lb[lb.benchmark == b].sort_values("mAP", ascending=False).model) if lb is not None else []
        runs = sorted(runs, key=lambda r: order.index(r.model_name) if r.model_name in order else 99)[:top]
        fig, axes = plt.subplots(1, len(runs), figsize=(2.2 * len(runs), 2.6), squeeze=False)
        for ax, r in zip(axes[0], runs):
            pos = [_x(q)["top1_score"] for q in _answerable(r.retrieval) if "top1_score" in _x(q)]
            neg = [_x(q)["top1_score"] for q in r.retrieval if _x(q).get("null") and "top1_score" in _x(q)]
            bins = np.histogram_bin_edges(pos + neg, 20) if pos + neg else 10
            ax.hist(pos, bins, alpha=0.6, density=True, label="answerable")
            ax.hist(neg, bins, alpha=0.6, density=True, label="null")
            ax.set_title(r.model_name[:22], fontsize=7)
            ax.set_yticks([])
        axes[0][0].legend(fontsize=6, frameon=False)
        fig.suptitle(f"{b}: top-1 similarity, answerable vs null queries", fontsize=9)
        save(fig, group, f"top1_scores_{b}")
    if lb is None:
        return
    for cols, name, title in ((["AUROC", "FPR@95", "recall@tau"], "abstention", "Abstention (AUROC up, FPR@95 down)"), (["set_gain", "set_gain*"], "sets", "Set retrieval: gain over returning everything vs the oracle threshold")):
        cols = [c for c in cols if c in lb]
        sub = lb.dropna(subset=cols, how="all") if cols else None
        if sub is None or sub.empty:
            continue
        for b, g in sub.groupby("benchmark"):
            g = g.set_index("model")[cols].astype(float).sort_values(cols[0], ascending=False)
            fig, ax = plt.subplots(figsize=(7, 0.3 * len(g) + 1.5))
            g[::-1].plot.barh(ax=ax, width=0.8)
            ax.set_title(f"{b}: {title}", fontsize=8)
            ax.legend(fontsize=6, frameon=False)
            save(fig, group, f"{name}_{b}")


def fig_agreement(save, data, group="agreement"):
    """Top-8 Jaccard and rank-biased overlap between models, clustered, per split."""
    for b, runs in data.items():
        runs = _retrieval(runs)
        if len(runs) < 2:
            continue
        matrix, auroc = leaderboard._agreement(runs)
        matrix = matrix.set_index("model")
        for i, name in enumerate(("jaccard", "rbo")):
            m = matrix.apply(lambda col, i=i: col.map(lambda v: float(v.split(" / ")[i]) if isinstance(v, str) else np.nan))
            idx = _order(np.nan_to_num(m.to_numpy(), nan=0.0))
            m = m.iloc[idx, idx]
            fig, ax = plt.subplots(figsize=_size(len(m), len(m)))
            _heatmap(ax, m, vmin=0, vmax=1, label=name)
            note = f"; low agreement flags null queries with AUROC {auroc:.2f}" if auroc is not None else ""
            ax.set_title(f"{b}: top-{K} {name} between models{note}", fontsize=8)
            save(fig, group, f"{name}_{b}")


def fig_composite(save, results_root, cfg, models=None, group="composite"):
    """Composite score with CI and rank stability, metric weights, and each model's z-score per metric."""
    path = Path(results_root) / "composite.csv"
    if path.exists():
        df = pd.read_csv(path)
        df = df[df.model.isin(models)] if models else df
        parsed = df.composite.map(_num)
        df = df.assign(score=parsed.map(lambda t: t[0]), lo=parsed.map(lambda t: t[1]), hi=parsed.map(lambda t: t[2])).sort_values("score")
        fig, ax = plt.subplots(figsize=(6, 0.3 * len(df) + 1.2))
        ax.barh(df.model, df.score, xerr=np.nan_to_num(np.vstack([df.score - df.lo, df.hi - df.score]).clip(0)), color=plt.cm.viridis(df.rank_stability), capsize=2)
        for y, (s, st) in enumerate(zip(df.score, df.rank_stability)):
            ax.text(s, y, f"  {st:.2f}", va="center", fontsize=6)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("composite (weighted mean z-score; label = rank stability)")
        save(fig, group, "composite")
    wpath = Path(results_root) / "composite_weights.json"
    if not wpath.exists():
        return
    w = pd.DataFrame(json.loads(wpath.read_text()))
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(w) + 1.2))
    groups = list(dict.fromkeys(w.group))
    ax.barh(w.metric[::-1], w.weight[::-1], color=[plt.cm.Set2(groups.index(g)) for g in w.group[::-1]])
    for g in groups:
        ax.bar(0, 0, color=plt.cm.Set2(groups.index(g)), label=g)
    ax.legend(fontsize=6, frameon=False)
    ax.set_xlabel("weight (discriminative power x uniqueness, within group budget)")
    save(fig, group, "weights")
    if not cfg:
        return
    values, _ = composite._collect(results_root, {**cfg, "bootstrap": 1}, cfg.get("report_half"), np.random.default_rng(0))
    z = pd.DataFrame(values)
    z = z[[c for c in w.metric if c in z]]
    if models:
        z = z[z.index.isin(models)]
    if z.empty:
        return
    z = (z - z.mean()) / z.std(ddof=0).replace(0, np.nan)
    weights = w.set_index("metric").weight
    z = z.loc[(z * weights[z.columns]).sum(axis=1).sort_values(ascending=False).index]
    z.columns = [f"{c} ({weights[c]:.2f})" for c in z.columns]
    fig, ax = plt.subplots(figsize=_size(*z.shape))
    _heatmap(ax, z, fmt=".1f", cmap="RdBu_r", vmin=-2.5, vmax=2.5, label="z-score (sign: higher is better)")
    ax.set_title("What drives the composite (column = metric (weight))", fontsize=8)
    save(fig, group, "metric_z_scores")


def fig_efficiency(save, lb, group="efficiency"):
    """Mean mAP over splits against query latency, index size and peak GPU memory, with the Pareto front."""
    if lb is None:
        return
    cost = {"query_p50_ms": "query latency p50 (ms)", "index_mb": "index size (MB)", "peak_gpu_mb": "peak GPU memory (MB)"}
    agg = lb.groupby("model").agg(mAP=("mAP", "mean"), **{c: (c, "max") for c in cost if c in lb})
    cols = [c for c in cost if c in agg and agg[c].notna().any()]
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.6), squeeze=False)
    for ax, c in zip(axes[0], cols):
        d = agg.dropna(subset=[c, "mAP"]).sort_values(c)
        ax.scatter(d[c], d.mAP, s=18)
        for m, row in d.iterrows():
            ax.annotate(m[:18], (row[c], row.mAP), fontsize=6, xytext=(2, 2), textcoords="offset points")
        front = d[d.mAP >= d.mAP.cummax()]
        ax.step(front[c], front.mAP, where="post", color="C3", lw=1, label="Pareto front")
        ax.set_xscale("log")
        for which in ("major", "minor"):
            getattr(ax.xaxis, f"set_{which}_formatter")(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=(2, 5)))
        ax.tick_params(axis="x", which="minor", labelsize=6)
        ax.set_xlabel(cost[c])
        ax.set_ylabel("mean mAP over splits")
        ax.legend(fontsize=6, frameon=False)
    save(fig, group, "accuracy_vs_cost")


def fig_paraphrase(save, data, results_root, group="paraphrase"):
    """Per-concept AP spread across query wordings, for splits with paraphrased queries."""
    for b, runs in data.items():
        qfile = next(iter((Path(results_root) / f"{b}_benchmark").glob("*_queries.jsonl")), None)
        if not qfile:
            continue
        concept = {}
        for line in qfile.read_text().splitlines():
            d = json.loads(line)
            if (d.get("meta") or {}).get("concept"):
                concept[d["content"] if isinstance(d["content"], str) else str(d["content"][0])] = d["meta"]["concept"]
        if not concept:
            continue
        rows = [{"model": r.model_name, "concept": concept[q.query], "ap": q.average_precision or 0.0} for r in _retrieval(runs) for q in r.retrieval if q.query in concept]
        df = pd.DataFrame(rows)
        if df.empty or df.groupby(["model", "concept"]).size().max() < 2:
            continue
        spread = df.groupby(["model", "concept"]).ap.agg(lambda s: s.max() - s.min()).unstack()
        spread = spread.loc[spread.mean(axis=1).sort_values().index, spread.mean().sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=_size(*spread.shape))
        _heatmap(ax, spread, cmap="Reds", vmin=0, label="max - min AP across wordings")
        ax.set_title(f"{b}: prompt sensitivity (most sensitive models at the bottom)", fontsize=8)
        save(fig, group, f"spread_{b}")


def fig_classification(save, data, top=3, group="classification"):
    """Zero-shot balanced accuracy per model and attribute, and confusion matrices of the best models."""
    for b, runs in data.items():
        runs = [r for r in runs if r.classification]
        if not runs:
            continue
        res = {r.model_name: (r.classification.values() if isinstance(r.classification, dict) else r.classification) for r in runs}
        bacc = pd.DataFrame({m: {c.category: c.balanced_accuracy if c.balanced_accuracy is not None else c.accuracy for c in cs} for m, cs in res.items()}).T
        bacc = bacc.loc[bacc.mean(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=_size(*bacc.shape))
        _heatmap(ax, bacc, vmin=0, vmax=1, label="balanced accuracy")
        ax.set_title(f"{b}: zero-shot classification")
        save(fig, group, f"balanced_accuracy_{b}")
        for m in bacc.index[:top]:
            cs = [c for c in res[m] if getattr(c, "confusion_matrix", None) is not None and len(c.labels) > 1]
            if not cs:
                continue
            fig, axes = plt.subplots(1, len(cs), figsize=(3.2 * len(cs), 3.2), squeeze=False)
            for ax, c in zip(axes[0], cs):
                cm = np.asarray(c.confusion_matrix, dtype=float)
                cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
                ax.set_xticks(range(len(c.labels)), [str(l)[:12] for l in c.labels], rotation=60, ha="right", fontsize=6)
                ax.set_yticks(range(len(c.labels)), [str(l)[:12] for l in c.labels], fontsize=6)
                ax.set_title(f"{c.category} (bacc {bacc.loc[m, c.category]:.2f})", fontsize=7)
                ax.set_xlabel("predicted", fontsize=6)
            fig.suptitle(f"{b}: {m} (row-normalised confusion)", fontsize=8)
            save(fig, group, f"confusion_{b}_{m}")


def fig_video(save, data, lb, group="video"):
    """Native video embeddings vs best-frame baselines (``<split>`` vs ``<split>_bestframe``) and moment
    retrieval metrics.
    """
    if lb is None:
        return
    pairs = [(b, f"{b}_bestframe") for b in lb.benchmark.unique() if f"{b}_bestframe" in set(lb.benchmark)]
    for b, bf in pairs:
        d = lb[lb.benchmark.isin([b, bf])].pivot_table(index="model", columns="benchmark", values="mAP").dropna().sort_values(b)
        if d.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 0.3 * len(d) + 1.2))
        ax.hlines(range(len(d)), d[bf], d[b], color="0.7")
        ax.scatter(d[b], range(len(d)), label=f"{b} (clip embedding)", zorder=3)
        ax.scatter(d[bf], range(len(d)), label=f"{bf} (best single frame)", zorder=3)
        ax.set_yticks(range(len(d)), d.index)
        ax.set_xlabel("mAP")
        ax.legend(fontsize=6, frameon=False)
        ax.set_title("Does the clip embedding beat its best frame?")
        save(fig, group, f"clip_vs_bestframe_{b}")
    mcols = [c for c in lb.columns if c.startswith("moment_")]
    if mcols:
        d = lb.dropna(subset=mcols, how="all")
        for b, g in d.groupby("benchmark"):
            g = g.set_index("model")[mcols].astype(float).sort_values(mcols[0])
            fig, ax = plt.subplots(figsize=(7, 0.3 * len(g) + 1.5))
            g.plot.barh(ax=ax, width=0.8)
            ax.legend(fontsize=6, frameon=False)
            ax.set_title(f"{b}: moment retrieval")
            save(fig, group, f"moments_{b}")


def fig_retrieval(save, data, group="retrieval"):
    """The per-split retrieval plots (P@k curves, AP and distance distributions) formerly written by
    ``analyze.py``.
    """
    for b, runs in data.items():
        runs = _retrieval(runs)
        if not runs:
            continue
        for r in runs:
            r.retrieval = [q for q in r.retrieval if not _x(q).get("null")]
        out = save.root / group / b
        out.mkdir(parents=True, exist_ok=True)
        generate_plots(runs, out)
        plt.close("all")
        save.written += sorted(out.glob("*.png"))


def fig_cross_dataset(save, roots, models=None, group="cross_dataset"):
    """Per-model mean mAP over the splits shared by several results folders, as pairwise scatter plots
    (Spearman rho) and a rank chart.
    """
    tables = {Path(r).name: _lb(r, models) for r in roots}
    tables = {k: v for k, v in tables.items() if v is not None and not v.empty}
    if len(tables) < 2:
        return
    shared = set.intersection(*(set(v.benchmark) for v in tables.values()))
    mean = pd.DataFrame({k: (v[v.benchmark.isin(shared)] if shared else v).groupby("model").mAP.mean() for k, v in tables.items()}).dropna()
    if len(mean) < 3:
        return
    names = list(mean.columns)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 3.8), squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        ax.scatter(mean[a], mean[b], s=18)
        for m, row in mean.iterrows():
            ax.annotate(m[:16], (row[a], row[b]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel(f"{a} mean mAP")
        ax.set_ylabel(f"{b} mean mAP")
        ax.set_title(f"Spearman rho {mean[a].corr(mean[b], method='spearman'):.2f}", fontsize=8)
    fig.suptitle(f"Transfer across datasets ({'shared splits: ' + ', '.join(sorted(shared)) if shared else 'all splits'})", fontsize=8)
    save(fig, group, "map_scatter")
    ranks = mean.rank(ascending=False).sort_values(names[0])
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 3, 0.3 * len(ranks) + 2))
    for i, (m, row) in enumerate(ranks.iterrows()):
        ax.plot(range(len(names)), row.values, marker="o", color=plt.cm.tab20(i % 20))
        ax.text(len(names) - 0.9, row.values[-1], m[:24], va="center", fontsize=7)
    ax.set_xticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(-0.3, len(names) + 1)
    ax.set_ylabel("rank by mean mAP")
    save(fig, group, "rank_chart")


def benchmark_figures(save, results_root, groups, cfg, composite_cfg=None, models=None, benchmarks=None, top=6):
    """Every requested benchmark figure group for one results folder."""
    data = load(results_root, models, benchmarks)
    if not data:
        log.warning(f"[SKIP] no *_benchmark results under {results_root}")
        return data
    lb = _lb(results_root, models)
    pool = [b for b in ((composite_cfg or {}).get("pool") or data) if b in data]
    steps = {
        "leaderboard": lambda: fig_leaderboard(save, lb),
        "significance": lambda: fig_significance(save, data, pool, cfg.get("alpha", 0.05)),
        "buckets": lambda: fig_buckets(save, results_root, models),
        "fields": lambda: fig_fields(save, data, pool),
        "queries": lambda: fig_queries(save, data, pool, top),
        "abstention": lambda: fig_abstention(save, data, lb, top),
        "agreement": lambda: fig_agreement(save, data),
        "composite": lambda: fig_composite(save, results_root, composite_cfg, models),
        "efficiency": lambda: fig_efficiency(save, lb),
        "paraphrase": lambda: fig_paraphrase(save, data, results_root),
        "classification": lambda: fig_classification(save, data, max(1, top // 2)),
        "video": lambda: fig_video(save, data, lb),
        "retrieval": lambda: fig_retrieval(save, data),
    }
    for name, step in steps.items():
        if name in groups:
            try:
                step()
            except Exception as e:
                log.error(f"[FAIL] {name} on {results_root}: {e!r}")
    return data
