"""Draw the headline figures of the results page from the tables in ``results/tables``.

Usage: ``python results/make_figures.py`` (writes ``results/figures/*.png``).
"""

from pathlib import Path
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage

HERE = Path(__file__).resolve().parent
RNG_JITTER = np.random.default_rng(0)
TABLES, FIGURES = HERE / "tables", HERE / "figures"
NAMES = {
    "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd": "DINOv3 dino.txt (L/16)",
    "qwen3-vl-embedding-8b": "Qwen3-VL-Embedding 8B",
    "qwen3-vl-embedding-2b": "Qwen3-VL-Embedding 2B",
    "ovis-vl-embedding-2b": "Ovis-VL-Embedding 2B",
    "embeddinggemma-2": "EmbeddingGemma 2",
    "pe-core-g14-448": "PE-Core G/14",
    "pe-core-l14-336": "PE-Core L/14",
    "siglip2-giant-opt-patch16-384": "SigLIP2 giant",
    "siglip2-so400m-patch16-512": "SigLIP2 so400m",
    "siglip2-large": "SigLIP2 large",
    "siglip2-base": "SigLIP2 base",
    "metaclip-2-worldwide-giant": "MetaCLIP 2 giant",
    "metaclip2": "MetaCLIP 2 L/14",
    "CLIP_ViT-B-32": "CLIP B/32",
    "gve-3b": "GVE 3B",
    "gve-7b": "GVE 7B",
    "cosmos-embed1-448p": "Cosmos-Embed1",
    "xclip-large-patch14": "X-CLIP large",
    "jina-embeddings-v5-omni-small": "jina-v5-omni small",
    "random": "random",
}
SPLITS = {"easy_v2": "single attribute", "easy_v2_paraphrase": "paraphrased", "medium_v2": "two attributes", "compose3_v2": "three attributes", "hard_v2": "object counts", "special": "special concepts", "zero_shot_v2": "zero-shot"}
TIER_COLOURS = ["#2a9d8f", "#e9c46a", "#f4a261", "#bbbbbb"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def name(m):
    """Readable model name."""
    return NAMES.get(m, m)


def save(fig, stem):
    """Write one figure."""
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def tiers(dataset="bdd100k"):
    """Pooled mAP with significance tiers."""
    t = pd.read_csv(TABLES / f"{dataset}_tiers.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.27 * len(t) + 1.2))
    ax.barh([name(m) for m in t.model], t.pooled_mAP, color=[TIER_COLOURS[min(k - 1, 3)] for k in t.tier])
    for y, (v, k) in enumerate(zip(t.pooled_mAP, t.tier)):
        ax.text(v + 0.005, y, f"{v:.3f}  T{k}", va="center", fontsize=7)
    ax.set_xlim(0, t.pooled_mAP.max() * 1.18)
    ax.set_xlabel("pooled mAP over 5 query splits (answerable queries)")
    ax.set_title(f"{dataset.upper()}: models in the same colour are not significantly different\n(paired Wilcoxon, Holm-corrected, p < 0.05)", loc="left")
    save(fig, f"{dataset}_tiers")


def splits(dataset="bdd100k"):
    """mAP per query split."""
    p = pd.read_csv(TABLES / f"{dataset}_map_by_split.csv", index_col=0)
    cols = [c for c in SPLITS if c in p]
    d = p[cols].rename(index=name, columns=SPLITS)
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3.2, 0.27 * len(d) + 1.3))
    im = ax.imshow(d.to_numpy(), cmap="viridis", vmin=0, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(cols)), d.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(d)), d.index)
    for (i, j), v in np.ndenumerate(d.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="w" if v < 0.45 else "k")
    fig.colorbar(im, ax=ax, label="mAP", fraction=0.04)
    ax.set_title(f"{dataset.upper()}: mAP by query split (rows sorted by pooled mAP)", loc="left")
    save(fig, f"{dataset}_splits")


def cost():
    """Accuracy against query latency and GPU memory, with the Pareto front."""
    c = pd.read_csv(TABLES / "bdd100k_cost.csv", index_col=0).drop(index="random", errors="ignore")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, label in zip(axes, ["query_p50_ms", "peak_gpu_mb"], ["query latency, median (ms)", "peak GPU memory (MB)"]):
        d = c.dropna(subset=[col]).sort_values(col)
        front = d[d.mean_mAP >= d.mean_mAP.cummax()]
        ax.scatter(d[col], d.mean_mAP, s=22, color=["#e76f51" if m in front.index else "#577590" for m in d.index], zorder=3)
        ax.step(front[col], front.mean_mAP, where="post", color="#e76f51", lw=1, label="Pareto front")
        for m, row in d.iterrows():
            if m in front.index or row.mean_mAP > 0.58:
                ax.annotate(name(m), (row[col], row.mean_mAP), fontsize=6.5, xytext=(-4, 4) if m.startswith("qwen3-vl-embedding-8b") else (3, -9) if m.startswith("dinov3") else (3, 3), textcoords="offset points", ha="right" if m.startswith("qwen3-vl-embedding-8b") else "left")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=(2, 5)))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(label)
        ax.set_ylabel("mean mAP over splits")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("BDD100K: accuracy vs cost", x=0.01, ha="left")
    save(fig, "bdd100k_cost")


def failures():
    """Why queries fail: encoding vs alignment, and what steering and ablation do."""
    f = pd.read_csv(TABLES / "axes_failures.csv", index_col=0)
    t = pd.read_csv(TABLES / "bdd100k_tiers.csv", index_col=0).pooled_mAP
    real = f.drop(index="random", errors="ignore").join(t).sort_values("pooled_mAP")
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.27 * len(real) + 1.6), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    left = np.zeros(len(real))
    for col, colour, label in [("share_ok", "#2a9d8f", "retrieved (ok)"), ("share_alignment", "#e76f51", "alignment failure"), ("share_encoding", "#264653", "encoding failure")]:
        if col in real:
            axes[0].barh([name(m) for m in real.index], real[col], left=left, color=colour, label=label)
            left += real[col].to_numpy()
    axes[0].set_xlabel("share of text queries (models sorted by pooled mAP, best at top)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3)
    axes[0].set_title("Failures are alignment, not encoding", loc="left")
    gain = [f[c].drop(index="random", errors="ignore").mean() for c in ["steer_gain_alignment", "steer_gain_ok"]] + [f.loc["random", "steer_gain_encoding"] if "random" in f.index else np.nan]
    axes[1].bar(["alignment\nfailures", "ok\nqueries", "encoding\nfailures\n(random only)"], gain, color=["#e76f51", "#2a9d8f", "#264653"])
    axes[1].set_ylabel("AP gain")
    axes[1].set_title("Steering the query towards\nthe image concept direction", loc="left")
    abl = [real.ablation_dAP_same.mean(), real.ablation_dAP_other.mean()]
    axes[2].bar(["same\nconcept", "other\nconcepts"], abl, color=["#e76f51", "#8d99ae"])
    axes[2].axhline(0, color="k", lw=0.6)
    axes[2].set_ylabel("AP change")
    axes[2].set_title("Removing a concept direction\nfrom the image embeddings", loc="left")
    save(fig, "axes_failures")


def decompositions():
    """Share of attributes that one axis of each decomposition separates (AUROC >= 0.8)."""
    by_model = pd.read_csv(TABLES / "axes_methods_by_model.csv")
    by_model = by_model[by_model.model != "random"]
    m = by_model.groupby("method")[["coverage_static", "coverage_count"]].mean()
    m = m.loc[[i for i in ["probe", "pca", "ica", "fa_varimax", "nmf", "splice", "sae", "dictionary"] if i in m.index]]
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(x - 0.2, m.coverage_static, 0.4, label="static attributes (weather, scene, lighting)", color="#2a9d8f")
    ax.bar(x + 0.2, m.coverage_count, 0.4, label="count attributes (cars, pedestrians, ...)", color="#e76f51")
    ax.set_xticks(x, ["probe\n(supervised)"] + list(m.index[1:]))
    ax.set_ylabel("attributes covered by one axis")
    ax.set_title(f"Static appearance lives on single axes; counts do not (mean over {by_model.model.nunique()} models)", loc="left")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "axes_coverage")


def video():
    """Motion vs static retrieval on nuScenes clips, and clip embedding vs its best frame."""
    v = pd.read_csv(TABLES / "nuscenes_video_map_by_split.csv", index_col=0)
    v = v.dropna(subset=["video_static", "video_motion"])
    order = v.drop(index="random").sort_values("video_static").index.tolist() + ["random"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.3 * len(order) + 1.4))
    y = np.arange(len(order))
    axes[0].barh(y - 0.2, v.loc[order, "video_static"], 0.4, color="#2a9d8f", label="static scene queries")
    axes[0].barh(y + 0.2, v.loc[order, "video_motion"], 0.4, color="#e76f51", label="ego-motion queries")
    axes[0].set_yticks(y, [name(m) for m in order])
    axes[0].set_xlabel("mAP")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[0].set_title("nuScenes clips: motion is barely above random", loc="left")
    d = v.dropna(subset=["video_motion_bestframe"]).drop(index="random")
    axes[1].scatter(d.video_motion_bestframe, d.video_motion, s=22, color="#577590")
    for m, row in d.iterrows():
        axes[1].annotate(name(m), (row.video_motion_bestframe, row.video_motion), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
    lim = max(d.video_motion.max(), d.video_motion_bestframe.max()) * 1.15
    axes[1].plot([0, lim], [0, lim], "k:", lw=0.8)
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].set_xlabel("mAP of the best single frame")
    axes[1].set_ylabel("mAP of the clip embedding")
    axes[1].set_title("Motion queries: clip embedding vs its best frame\n(below the diagonal = the frame wins)", loc="left")
    save(fig, "nuscenes_video")


def cka():
    """Linear CKA between models on the same BDD100K test frames, clustered."""
    c = pd.read_csv(TABLES / "axes_cka.csv")
    c = c[(c.a != "random") & (c.b != "random")]
    models = sorted(set(c.a) | set(c.b))
    m = pd.DataFrame(np.eye(len(models)), index=models, columns=models)
    for a, b, v in c[["a", "b", "cka"]].itertuples(index=False):
        m.loc[a, b] = m.loc[b, a] = v
    d = 1 - m.to_numpy()
    order = leaves_list(linkage(d[np.triu_indices(len(d), 1)], "average"))
    m = m.iloc[order, order].rename(index=name, columns=name)
    fig, ax = plt.subplots(figsize=(8.2, 7))
    im = ax.imshow(m.to_numpy(), cmap="viridis", vmin=0.45, vmax=1)
    ax.set_xticks(range(len(m)), m.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(m)), m.index)
    for (i, j), v in np.ndenumerate(m.to_numpy()):
        if i != j:
            ax.text(j, i, f"{v:.2f}"[1:], ha="center", va="center", fontsize=5.5, color="w" if v < 0.75 else "k")
    fig.colorbar(im, ax=ax, label="linear CKA", fraction=0.04)
    ax.set_title("Representation similarity on identical BDD100K frames (clustered)", loc="left")
    save(fig, "axes_cka")


def dataset_identity():
    """How strongly the embedding separates datasets compared with lighting conditions."""
    p = pd.read_csv(TABLES / "axes_pooled.csv")
    p = p[p.model != "random"].set_index("model").sort_values("silhouette_full:dataset")
    y = np.arange(len(p))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.28 * len(p) + 1.6), sharey=True)
    for ax, (a, b, label) in zip(axes, [("silhouette_full:dataset", "silhouette_full:lighting", "silhouette (cosine)"), ("probe_bacc:dataset", "probe_bacc:lighting", "linear probe balanced accuracy")]):
        ax.barh(y + 0.2, p[a], 0.4, color="#264653", label="which dataset (BDD100K / ACDC / nuScenes)")
        ax.barh(y - 0.2, p[b], 0.4, color="#e9c46a", label="lighting (day / night / twilight)")
        ax.set_xlabel(label)
    axes[0].set_yticks(y, [name(m) for m in p.index])
    axes[0].axvline(0, color="k", lw=0.6)
    axes[1].set_xlim(0.8, 1.005)
    axes[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(1.05, -0.07), ncol=2)
    axes[0].set_title("Clusters form around the dataset, not the condition", loc="left")
    axes[1].set_title("Both are linearly decodable; dataset almost perfectly", loc="left")
    save(fig, "axes_dataset_identity")


def motion():
    """Ego-motion recoverable by linear probes from native clip embeddings, mean-of-frames and one frame."""
    mo = pd.read_csv(TABLES / "motion_probes.csv")
    mo = mo[mo.model != "random"]
    groups = {
        "native video embedding": mo[(mo.features == "clip") & mo.native_video.astype(bool)],
        "mean of frame embeddings": mo[mo.features == "frames_mean"],
        "single middle frame": mo[mo.features == "frame_mid"],
    }
    colours = ["#e76f51", "#2a9d8f", "#8d99ae"]
    panels = [
        ("auroc", ["stopped_vs_moving", "turning_vs_straight", "accel_vs_brake", "left_vs_right"], ["stopped vs\nmoving", "turning vs\nstraight", "accelerating\nvs braking", "turning left\nvs right"], "probe AUROC", (0.5, 1.0), 0.5),
        ("r2", ["speed", "abs_yaw_deg", "dspeed", "yaw_deg"], ["speed", "|yaw change|", "speed change", "signed yaw\nchange"], "ridge R² (scene-grouped CV)", (-0.45, 0.85), 0.0),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for ax, (metric, targets, labels, ylabel, lim, chance) in zip(axes, panels):
        x = np.arange(len(targets))
        for k, ((label, g), colour) in enumerate(zip(groups.items(), colours)):
            v = g[g.metric == metric].groupby("target").value
            mean, lo, hi = v.mean().reindex(targets), v.min().reindex(targets), v.max().reindex(targets)
            ax.bar(x + (k - 1) * 0.26, mean, 0.26, color=colour, label=label, yerr=np.vstack([mean - lo, hi - mean]), capsize=2, error_kw={"lw": 0.7})
        ax.axhline(chance, color="k", lw=0.6, ls=":")
        ax.set_xticks(x, labels)
        ax.set_ylim(*lim)
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    axes[0].set_title("Motion is in the embeddings (bars: mean, whiskers: min-max over models)", loc="left")
    axes[1].set_title("Magnitude yes, direction no", loc="left")
    save(fig, "motion_probes")


def headroom():
    """Per model: text-query AP, AP of a perfectly aligned query direction, and AP after steering."""
    q = pd.read_csv(TABLES / "axes_queries.csv")
    q = q[q.model != "random"]
    t = pd.read_csv(TABLES / "bdd100k_tiers.csv", index_col=0).pooled_mAP
    h = q.groupby("model")[["ap_text", "ap_direction", "ap_steered"]].mean().join(t).sort_values("pooled_mAP")
    y = np.arange(len(h))
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(h) + 1.4))
    ax.hlines(y, h.ap_text, h.ap_steered, color="#cccccc", lw=2, zorder=1)
    ax.scatter(h.ap_text, y, color="#264653", label="text query", zorder=3)
    ax.scatter(h.ap_direction, y, color="#e9c46a", marker="D", label="concept direction only (oracle)", zorder=3)
    ax.scatter(h.ap_steered, y, color="#e76f51", label="text query steered towards the direction", zorder=3)
    ax.set_yticks(y, [name(m) for m in h.index])
    ax.set_xlabel("mean AP over 108 attribute queries (held-out frames)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("Alignment headroom: what the text query leaves on the table", loc="left")
    save(fig, "alignment_headroom")


def composition():
    """Why compositional queries score low: AUROC and AP by query type, and text-probe cosine vs AUROC."""
    q = pd.read_csv(TABLES / "axes_queries.csv")
    q = q[q.model != "random"]
    kind = np.select([q.kind == "absence", q.task == "hard_v2", q.n_fields == 1, q.n_fields == 2], ["counts: absence\n('no cars')", "counts: presence\n/ at least 3", "1 attribute", "2 attributes"], "3 attributes")
    q = q.assign(qtype=kind)
    order = ["1 attribute", "2 attributes", "3 attributes", "counts: presence\n/ at least 3", "counts: absence\n('no cars')"]
    g = q.groupby("qtype")[["auroc_probe", "auroc_text", "ap_direction", "ap_text", "base_rate"]].mean().reindex(order)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    x = np.arange(len(order))
    for ax, (a, b, ylabel) in zip(axes[:2], [("auroc_probe", "auroc_text", "AUROC"), ("ap_direction", "ap_text", "AP")]):
        ax.bar(x - 0.2, g[a], 0.4, color="#e9c46a", label="probe / concept direction")
        ax.bar(x + 0.2, g[b], 0.4, color="#264653", label="text query")
        ax.set_xticks(x, order, fontsize=7)
        ax.set_ylabel(ylabel)
    axes[0].set_ylim(0.3, 1)
    axes[0].axhline(0.5, color="k", lw=0.6, ls=":")
    axes[0].text(len(order) - 0.5, 0.505, "chance", fontsize=6, ha="right", va="bottom")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    axes[0].set_title("Ranking quality: conjunctions are not the problem", loc="left")
    for i, br in enumerate(g.base_rate):
        axes[1].text(i, 0.01, f"base rate\n{br:.1%}", ha="center", fontsize=6, color="w")
    axes[1].set_title("Precision falls for rare conjunctions, oracle too", loc="left")
    colours = {"ok": "#2a9d8f", "alignment": "#e76f51", "encoding": "#264653"}
    for f, d in q.groupby("failure"):
        axes[2].scatter(d.cos_probe, d.auroc_text, s=4, alpha=0.5, color=colours.get(f, "grey"), label=f)
    axes[2].set_xlabel("cosine(text query, probe direction)")
    axes[2].set_ylabel("text-query AUROC")
    axes[2].legend(frameon=False, fontsize=7, markerscale=3)
    axes[2].set_title("Misalignment is visible geometrically", loc="left")
    save(fig, "alignment_composition")


def concept_gap():
    """Probe AUROC minus text AUROC per single-attribute concept and model."""
    q = pd.read_csv(TABLES / "axes_queries.csv")
    q = q[(q.model != "random") & (q.n_fields == 1)]
    t = pd.read_csv(TABLES / "bdd100k_tiers.csv", index_col=0).pooled_mAP
    g = q.assign(gap=q.auroc_probe - q.auroc_text).pivot_table(index="query_id", columns="model", values="gap")
    g = g.loc[g.mean(axis=1).sort_values().index, [m for m in t.index if m in g.columns]]
    label = lambda c: c.replace(":at_least", " ≥ 3").replace(":presence", " present").replace(":absence", " absent (negation)").replace("n_", "")
    fig, ax = plt.subplots(figsize=(10.5, 0.24 * len(g) + 2.4))
    im = ax.imshow(g.to_numpy(), cmap="magma_r", vmin=0, vmax=0.6, aspect="auto")
    ax.set_yticks(range(len(g)), [label(c) for c in g.index], fontsize=7)
    ax.set_xticks(range(g.shape[1]), [name(m) for m in g.columns], rotation=60, ha="right", fontsize=7)
    fig.colorbar(im, ax=ax, label="probe AUROC - text AUROC", fraction=0.03)
    ax.set_title("Alignment gap per concept (rows: best aligned at top; columns: models by pooled mAP)", loc="left")
    save(fig, "concept_alignment_gap")


def base_rate():
    """mAP and Lift@8 for rare, medium and common concepts on the pooled BDD100K splits."""
    b = pd.read_csv(TABLES / "bdd100k_buckets.csv")
    b = b[b.benchmark.isin(["easy_v2", "medium_v2", "compose3_v2", "hard_v2", "special"]) & (b.model != "random")]
    w = b.assign(wm=b.mAP * b.n_queries, wl=np.log10(b["Lift@8"].clip(lower=0.1)) * b.n_queries).groupby(["model", "bucket"])[["wm", "wl", "n_queries"]].sum()
    w = w.assign(mAP=w.wm / w.n_queries, lift=10 ** (w.wl / w.n_queries)).reset_index()
    order = ["rare", "medium", "common"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col, ylabel in zip(axes, ["mAP", "lift"], ["mAP", "Lift@8 over random (geometric mean)"]):
        data = [w[w.bucket == k][col].to_numpy() for k in order]
        ax.boxplot(data, widths=0.5, medianprops={"color": "#e76f51"})
        for i, d in enumerate(data, 1):
            ax.scatter(np.full(len(d), i) + RNG_JITTER.uniform(-0.12, 0.12, len(d)), d, s=8, color="#264653", alpha=0.6, zorder=3)
        ax.set_xticks([1, 2, 3], ["rare (< 1%)", "medium (1-10%)", "common (> 10%)"])
        ax.set_ylabel(ylabel)
    axes[1].set_yscale("log")
    axes[0].set_title("Rare concepts are hardest in absolute terms...", loc="left")
    axes[1].set_title("...but beat random by the widest margin", loc="left")
    save(fig, "base_rate")


def consistency():
    """Rankings across datasets, and native video vs mean of frames per model."""
    bdd = pd.read_csv(TABLES / "bdd100k_tiers.csv", index_col=0).pooled_mAP
    acdc = pd.read_csv(TABLES / "acdc_tiers.csv", index_col=0).pooled_mAP.reindex(bdd.index)
    mo = pd.read_csv(TABLES / "motion_probes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    real = bdd.index != "random"
    axes[0].scatter(bdd[real], acdc[real], s=20, color="#264653")
    for m in bdd.index[real]:
        axes[0].annotate(name(m), (bdd[m], acdc[m]), fontsize=6, xytext=(3, 2), textcoords="offset points")
    rho = pd.Series(bdd[real]).corr(acdc[real], method="spearman")
    axes[0].set_xlabel("BDD100K pooled mAP")
    axes[0].set_ylabel("ACDC pooled mAP")
    axes[0].set_title(f"Rankings transfer across datasets (Spearman rho = {rho:.2f}, 19 models)", loc="left")
    turn = mo[(mo.target == "turning_vs_straight") & (mo.model != "random")]
    native = turn[(turn.features == "clip") & turn.native_video.astype(bool)].set_index("model").value
    frames = turn[turn.features == "frames_mean"].set_index("model").value
    k = native.index.intersection(frames.index)
    for m in k:
        axes[1].plot([0, 1], [frames[m], native[m]], marker="o", color="#e76f51" if native[m] > frames[m] else "#264653")
        axes[1].text(1.03, native[m], name(m), fontsize=7, va="center")
    axes[1].set_xticks([0, 1], ["mean of frame\nembeddings", "native video\nembedding"])
    axes[1].set_xlim(-0.2, 1.6)
    axes[1].set_ylabel("turning vs straight: probe AUROC")
    axes[1].set_title(f"Native video helps in {(native[k] > frames[k]).sum()} of {len(k)} models", loc="left")
    save(fig, "consistency")


def rank_uncertainty(n_boot=2000):
    """Bootstrap the 187 pooled queries and record every model's rank in each resample."""
    ap = pd.read_csv(TABLES / "bdd100k_per_query_ap.csv")
    m = ap[ap.split != "easy_v2_paraphrase"].pivot_table(index=["split", "query_id"], columns="model", values="ap").dropna(axis=1)
    rng = np.random.default_rng(0)
    x = m.to_numpy()
    ranks = np.array([(-x[rng.integers(0, len(x), len(x))].mean(axis=0)).argsort().argsort() + 1 for _ in range(n_boot)])
    r = pd.DataFrame(ranks, columns=m.columns)
    summary = pd.DataFrame({"median": r.median(), "lo": r.quantile(0.025), "hi": r.quantile(0.975), "p_first": (r == 1).mean(), "p_top3": (r <= 3).mean()}).sort_values("median")
    summary.round(4).to_csv(TABLES / "bdd100k_rank_bootstrap.csv")
    y = np.arange(len(summary))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(summary) + 1.3))
    ax.hlines(y, summary.lo, summary.hi, color="#577590", lw=2)
    ax.scatter(summary["median"], y, color="#e76f51", zorder=3)
    for yy, (mdl, row) in zip(y, summary.iterrows()):
        if row.p_first >= 0.01:
            ax.text(summary.hi.max() + 0.6, yy, f"P(first) = {row.p_first:.0%}", fontsize=6.5, va="center")
    ax.set_yticks(y, [name(mm) for mm in summary.index])
    ax.set_xlabel(f"rank by pooled mAP (median and 95% interval over {n_boot} bootstrap resamples of {len(x)} queries)")
    ax.set_xlim(0.5, summary.hi.max() + 4.5)
    ax.invert_xaxis()
    ax.set_title("How certain is each model's rank?", loc="left")
    save(fig, "rank_uncertainty")


def agreement_vs_cka():
    """Representation similarity (CKA) against retrieval agreement (top-8 Jaccard) for every model pair."""
    c = pd.read_csv(TABLES / "axes_cka.csv")
    a = pd.read_csv(TABLES / "bdd100k_agreement.csv")
    key = lambda df: [tuple(sorted(p)) for p in zip(df.a, df.b)]
    j = c.assign(k=key(c)).merge(a.assign(k=key(a))[["k", "jaccard_top8"]], on="k")
    j = j[(j.a != "random") & (j.b != "random")]
    family = lambda m: next((f for f in ("siglip2", "qwen3-vl", "gve", "pe-core", "metaclip") if m.lower().startswith(f)), m)
    same = j.apply(lambda r: family(r.a) == family(r.b), axis=1)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(j.cka[~same], j.jaccard_top8[~same], s=14, color="#8d99ae", label="different family")
    ax.scatter(j.cka[same], j.jaccard_top8[same], s=22, color="#e76f51", label="same family")
    for _, r in j[same & (j.jaccard_top8 >= 0.13)].iterrows():
        ax.annotate(f"{name(r.a)} / {name(r.b)}", (r.cka, r.jaccard_top8), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
    rho = j.cka.corr(j.jaccard_top8, method="spearman")
    ax.set_xlabel("linear CKA (representation similarity)")
    ax.set_ylabel("top-8 overlap of retrieved frames (Jaccard)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title(f"Similar representations retrieve similar frames (rho = {rho:.2f}, {len(j)} pairs)", loc="left")
    save(fig, "agreement_vs_cka")


def paraphrase():
    """Per concept: AP of each wording, of the best and worst wording, and of the three-wording average."""
    ap = pd.read_csv(TABLES / "bdd100k_per_query_ap.csv")
    ap = ap[ap.model != "random"]
    para = ap[ap.split == "easy_v2_paraphrase"]
    ens = ap[ap.split == "easy_v2"].drop(columns="concept").rename(columns={"query_id": "concept"})
    per = para.groupby(["concept", "model"]).ap.agg(["min", "mean", "max"]).join(ens.set_index(["concept", "model"]).ap.rename("ensemble"))
    c = per.groupby("concept").mean().sort_values("mean")
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(c) + 1.3))
    ax.hlines(y, c["min"], c["max"], color="#cccccc", lw=6, label="worst to best single wording")
    ax.scatter(c["mean"], y, color="#264653", zorder=3, label="mean single wording")
    ax.scatter(c.ensemble, y, color="#e76f51", marker="D", zorder=3, label="average of the three wordings (ensemble)")
    ax.set_yticks(y, c.index)
    ax.set_xlabel(f"AP (mean over {per.index.get_level_values('model').nunique()} models)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("Prompt wording: how much the phrasing of one concept changes AP", loc="left")
    save(fig, "paraphrase")


def negation():
    """'No X' queries per model: the negated text query, the negated score of the positive query, and the probe."""
    q = pd.read_csv(TABLES / "axes_queries.csv")
    q = q[(q.model != "random") & q.kind.isin(["absence", "presence"])].assign(obj=lambda d: d.query_id.str.split(":").str[0])
    text = q.pivot_table(index=["model", "obj"], columns="kind", values="auroc_text").groupby("model").mean()
    probe = q[q.kind == "absence"].groupby("model").auroc_probe.mean()
    t = pd.read_csv(TABLES / "bdd100k_tiers.csv", index_col=0).pooled_mAP
    d = text.join(probe.rename("probe")).join(t).sort_values("pooled_mAP")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.8, 0.3 * len(d) + 1.5))
    ax.hlines(y, d.absence, d.probe, color="#dddddd", lw=2, zorder=1)
    ax.scatter(d.absence, y, color="#264653", zorder=3, label='text query "a road with no cars"')
    ax.scatter(d.presence, y, color="#e76f51", zorder=3, label='negated score of "a road with cars"')
    ax.scatter(d.probe, y, color="#e9c46a", marker="D", zorder=3, label="linear probe (oracle, uses labels)")
    ax.axvline(0.5, color="k", lw=0.6, ls=":")
    ax.set_yticks(y, [name(m) for m in d.index])
    ax.set_xlabel("AUROC on 'no X' queries (mean over 6 object types, held-out frames)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2)
    ax.set_title("Negation: splitting 'NOT' from the concept closes almost half the gap to the probe", loc="left")
    save(fig, "negation")


if __name__ == "__main__":
    for draw in (tiers, splits, cost, failures, decompositions, video, cka, dataset_identity, motion, headroom, composition, concept_gap, base_rate, consistency, rank_uncertainty, agreement_vs_cka, paraphrase, negation):
        draw()
    tiers("acdc")
    print(f"figures written to {FIGURES}")
