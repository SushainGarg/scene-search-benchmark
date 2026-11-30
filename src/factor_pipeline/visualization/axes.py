"""Figures from the semantic-axes outputs (``experiments/axes.py`` and ``motion_axes.py``): decomposition
quality per method, attribute recoverability, failure classes of text queries, interventions, 2-D maps,
representation similarity between models, dataset identity and motion probes. Tables in an axes folder and
in its per-model subfolders are merged.
"""

import json
from pathlib import Path
import matplotlib
import logging

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from factor_pipeline.visualization.results import _heatmap, _order, _size

log = logging.getLogger(__name__)

QUALITY = ["coverage", "coverage_static", "coverage_count", "purity", "r2", "retrieval_preservation", "stability", "active_fraction"]


def table(axes_dir, name):
    """``<name>.csv`` from an axes folder and its subfolders, concatenated (None if absent)."""
    d = Path(axes_dir)
    parts = [pd.read_csv(p, low_memory=False) for p in [d / f"{name}.csv", *sorted(d.glob(f"*/{name}.csv"))] if p.exists()]
    return pd.concat(parts, ignore_index=True) if parts else None


def _thresholds(axes_dir):
    """Failure-class thresholds from the first ``run.json`` found (defaults otherwise)."""
    run = next(iter([Path(axes_dir) / "run.json", *sorted(Path(axes_dir).glob("*/run.json"))]), None)
    cfg = json.loads(run.read_text()).get("config", {}).get("failure", {}) if run and run.exists() else {}
    return cfg.get("recoverable", 0.75), cfg.get("aligned_gap", 0.1)


def fig_methods(save, methods, group):
    """Decomposition quality (coverage, purity, reconstruction, preservation, stability) per method and model."""
    cols = [c for c in QUALITY if c in methods and methods[c].notna().any()]
    if not cols:
        return
    n = len(cols)
    fig, axes = plt.subplots((n + 2) // 3, min(n, 3), figsize=(5.2 * min(n, 3), 3.4 * ((n + 2) // 3)), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        pivot = methods.pivot_table(index="method", columns="model", values=c)
        _heatmap(ax, pivot, label=c)
        ax.set_title(c)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    save(fig, group, "method_quality")
    mean = methods.groupby("method")[cols].mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    mean.plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("mean over models")
    ax.legend(fontsize=6, frameon=False, ncol=3)
    ax.tick_params(axis="x", labelrotation=0)
    save(fig, group, "method_summary")


def fig_attributes(save, attrs, methods, group):
    """Probe AUROC per attribute and model, the best single axis per method, and how many axes are needed."""
    probe = attrs.drop_duplicates(["model", "attribute"]).pivot_table(index="attribute", columns="model", values="probe_auroc")
    fig, ax = plt.subplots(figsize=_size(*probe.shape))
    _heatmap(ax, probe, vmin=0.5, vmax=1, label="linear probe AUROC")
    ax.set_title("Is the attribute linearly recoverable at all?")
    save(fig, group, "probe_auroc")
    for method, a in attrs.groupby("method"):
        best = a.pivot_table(index="attribute", columns="model", values="best_axis_auroc")
        gap = best - probe.reindex_like(best)
        fig, axes = plt.subplots(1, 2, figsize=(2 * _size(*best.shape)[0], _size(*best.shape)[1]))
        _heatmap(axes[0], best, vmin=0.5, vmax=1, label="best single-axis AUROC")
        axes[0].set_title(f"{method}: best single axis")
        _heatmap(axes[1], gap, cmap="RdBu", vmin=-0.3, vmax=0.3, label="axis - probe AUROC")
        axes[1].set_title(f"{method}: what one axis loses against the probe")
        save(fig, group, f"best_axis_{method}")
    cols = sorted([c for c in attrs.columns if c.startswith("auroc@")], key=lambda c: int(c.split("@")[1]))
    if cols:
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        for method, a in attrs.groupby("method"):
            gain = (a[cols].to_numpy(float) - 0.5) / np.maximum(a.probe_auroc.to_numpy(float)[:, None] - 0.5, 1e-3)
            ax.plot([int(c.split("@")[1]) for c in cols], np.nanmean(gain, axis=0), marker="o", ms=3, label=method)
        ax.set_xscale("log", base=2)
        ax.axhline(0.9, color="k", lw=0.5, ls=":")
        ax.set_xlabel("number of axes used")
        ax.set_ylabel("share of probe AUROC gain")
        ax.legend(fontsize=6, frameon=False)
        ax.set_title("Compactness: how many axes recover an attribute")
        save(fig, group, "compactness")


def fig_failure(save, q, ab, thresholds, group):
    """Recoverability vs text-query AUROC per query, failure classes per model and intervention gains."""
    recoverable, gap = thresholds
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, (kind, g) in enumerate(q.groupby("failure")):
        ax.scatter(g.auroc_probe, g.auroc_text, s=6, alpha=0.6, label=f"{kind} ({len(g)})", color=plt.cm.Set1(i))
    ax.plot([0.5, 1], [0.5, 1], "k:", lw=0.6)
    ax.plot([0.5, 1], [0.5 - gap, 1 - gap], "k--", lw=0.6)
    ax.axvline(recoverable, color="k", lw=0.6)
    ax.set_xlabel("probe AUROC (is it in the embedding?)")
    ax.set_ylabel("text query AUROC (does the query find it?)")
    ax.legend(fontsize=6, frameon=False)
    ax.set_title("Encoding vs alignment failures")
    save(fig, group, "failure_quadrant")
    share = q.groupby(["model", "failure"]).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0).sort_values(share.columns[0])
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(share) + 1.4))
    share.plot.barh(stacked=True, ax=ax, width=0.8, colormap="Set1")
    ax.set_xlabel("share of queries")
    ax.legend(fontsize=6, frameon=False, ncol=3)
    save(fig, group, "failure_share")
    if "ap_steered" in q:
        gain = q.assign(gain=q.ap_steered - q.ap_text).pivot_table(index="model", columns="failure", values="gain")
        fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(gain) + 1.4))
        gain.plot.barh(ax=ax, width=0.8, colormap="Set1")
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("AP gain from steering the query towards the probe direction")
        ax.legend(fontsize=6, frameon=False)
        save(fig, group, "steering_gain")
    if ab is not None and not ab.empty and {"ap_before", "ap_after"} <= set(ab):
        ab = ab.assign(delta=ab.ap_after - ab.ap_before, target=np.where(ab.get("same_concept", False), "same concept", np.where(ab.get("same_field", False), "same field", "other")))
        d = ab.pivot_table(index="model", columns="target", values="delta")
        fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(d) + 1.4))
        d.plot.barh(ax=ax, width=0.8)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("AP change after removing a concept direction")
        ax.legend(fontsize=6, frameon=False)
        ax.set_title("Ablation: is the damage specific to the concept?")
        save(fig, group, "ablation")


def fig_structure(save, s, group):
    """Neighbourhood preservation of the 2-D maps and silhouettes of each attribute in the full space."""
    cols = [c for c in s.columns if c == "trustworthiness" or c.startswith("knn_recall")]
    if cols:
        d = s.pivot_table(index="model", columns="method", values=cols)
        d.columns = [f"{a} ({b})" for a, b in d.columns]
        fig, ax = plt.subplots(figsize=_size(*d.shape))
        _heatmap(ax, d, label="score")
        ax.set_title("How faithful the 2-D maps are")
        save(fig, group, "map_faithfulness")
    sil = [c for c in s.columns if c.startswith("silhouette_full:")]
    if sil:
        d = s.groupby("model")[sil].mean().rename(columns=lambda c: c.split(":", 1)[1])
        fig, ax = plt.subplots(figsize=_size(*d.shape))
        _heatmap(ax, d, cmap="RdBu_r", vmin=-0.2, vmax=0.2, label="silhouette (cosine)")
        ax.set_title("Do attributes form clusters in the embedding?")
        save(fig, group, "silhouettes")


def fig_maps(save, axes_dir, models, group, max_labels=4, max_points=6000):
    """2-D maps of the test sample coloured by each attribute, one figure per model and method."""
    for path in sorted([*Path(axes_dir).glob("embed2d_*.csv.gz"), *Path(axes_dir).glob("*/embed2d_*.csv.gz")]):
        name = path.name.removeprefix("embed2d_").removesuffix(".csv.gz")
        if models and not any(name.startswith(f"{m}_") for m in models):
            continue
        e = pd.read_csv(path, low_memory=False)
        e = e.sample(min(len(e), max_points), random_state=0)
        labels = [c for c in e.columns if c not in ("item_id", "x", "y") and 1 < e[c].nunique() <= 20][:max_labels]
        if not labels:
            continue
        fig, axes = plt.subplots(1, len(labels), figsize=(3.4 * len(labels), 3.4), squeeze=False)
        for ax, lab in zip(axes[0], labels):
            for i, (v, g) in enumerate(e.groupby(e[lab].fillna("unknown").astype(str))):
                ax.scatter(g.x, g.y, s=1, alpha=0.5, label=v[:14], color="0.85" if v == "unknown" else plt.cm.tab20(i % 20))
            ax.set_title(lab, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(fontsize=5, markerscale=5, frameon=False, loc="best")
        fig.suptitle(name, fontsize=8)
        save(fig, group, f"map_{name}")


def fig_shared(save, cka, pooled, group):
    """Linear CKA between models (clustered) and dataset identity vs attribute content in pooled embeddings."""
    if cka is not None and not cka.empty:
        names = sorted(set(cka.a) | set(cka.b))
        m = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        for a, b, v in cka[["a", "b", "cka"]].itertuples(index=False):
            m.loc[a, b] = m.loc[b, a] = v
        idx = _order(m.to_numpy())
        m = m.iloc[idx, idx]
        fig, ax = plt.subplots(figsize=_size(len(m), len(m)))
        _heatmap(ax, m, vmin=0, vmax=1, label="linear CKA")
        ax.set_title("Representation similarity between models (same test frames)")
        save(fig, group, "cka")
    if pooled is not None and not pooled.empty:
        cols = [c for c in pooled.columns if c.startswith(("silhouette_full:", "probe_bacc:"))]
        d = pooled.set_index("model")[cols].astype(float)
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(d) + 1.6))
        d.sort_values(cols[0]).plot.barh(ax=ax, width=0.8)
        ax.legend(fontsize=6, frameon=False)
        ax.set_title(f"Dataset identity vs attribute content ({pooled.datasets.iloc[0]})", fontsize=8)
        save(fig, group, "dataset_identity")


def fig_motion(save, motion, kin, group):
    """Motion probes per model and feature type (clip embedding, mean of frames, middle frame) and the
    distribution of the kinematic targets.
    """
    if motion is not None and not motion.empty:
        motion = motion.assign(label=motion.model.astype(str) + " / " + motion.features.astype(str))
        for metric, title, lim in (("r2", "ridge R² (scene-grouped CV)", (None, None)), ("auroc", "probe AUROC", (0.5, 1)), ("text_auroc", "text-pair AUROC (zero-shot)", (0.5, 1))):
            d = motion[motion.metric == metric].pivot_table(index="label", columns="target", values="value")
            if d.empty:
                continue
            d = d.loc[d.mean(axis=1).sort_values(ascending=False).index]
            fig, ax = plt.subplots(figsize=_size(*d.shape))
            _heatmap(ax, d, vmin=lim[0], vmax=lim[1], label=title)
            ax.set_title(f"Motion: {title}")
            save(fig, group, f"motion_{metric}")
    if kin is not None and not kin.empty:
        cols = [c for c in ("speed", "speed_max", "yaw_deg", "dspeed") if c in kin]
        if cols:
            fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 2.6), squeeze=False)
            for ax, c in zip(axes[0], cols):
                ax.hist(kin[c].dropna(), 40)
                ax.set_title(c, fontsize=8)
            save(fig, group, "kinematics")


def axes_figures(save, axes_dir, models=None):
    """Every axes and motion figure available in one axes folder (output under ``axes/<folder name>``)."""
    group = f"axes/{Path(axes_dir).name}"
    if not Path(axes_dir).is_dir():
        log.warning(f"[SKIP] no axes folder {axes_dir}")
        return
    pick = lambda df: df[df.model.isin(models)] if df is not None and models and "model" in df else df
    methods, attrs, q, ab, s = (pick(table(axes_dir, n)) for n in ("methods", "attributes", "queries", "ablation", "structure"))
    steps = [
        ("methods", methods is not None, lambda: fig_methods(save, methods, group)),
        ("attributes", attrs is not None, lambda: fig_attributes(save, attrs, methods, group)),
        ("failure", q is not None and not q.empty, lambda: fig_failure(save, q, ab, _thresholds(axes_dir), group)),
        ("structure", s is not None, lambda: fig_structure(save, s, group)),
        ("maps", True, lambda: fig_maps(save, axes_dir, models, group)),
        ("shared", True, lambda: fig_shared(save, table(axes_dir, "cka"), table(axes_dir, "pooled"), group)),
        ("motion", True, lambda: fig_motion(save, pick(table(axes_dir, "motion")), table(axes_dir, "clip_kinematics"), group)),
    ]
    for name, ok, step in steps:
        if ok:
            try:
                step()
            except Exception as e:
                log.error(f"[FAIL] axes/{name} on {axes_dir}: {e!r}")
