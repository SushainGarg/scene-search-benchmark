"""Statistical tests behind the quantitative claims on the results page, computed from ``results/tables``.

Every test reports its unit of analysis (``n``), an effect size with a 95% bootstrap confidence interval,
the test statistic, the raw p-value and a Holm-corrected p-value over all tests in the table.

Usage: ``python results/stats.py`` (writes ``results/tables/statistical_tests.csv``).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

TABLES = Path(__file__).resolve().parent / "tables"
RNG = np.random.default_rng(0)
B = 10000


def holm(p):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def ci(stat, *arrays):
    """95% percentile bootstrap CI of ``stat`` over units resampled jointly across ``arrays``."""
    n = len(arrays[0])
    reps = [stat(*(a[idx] for a in arrays)) for idx in (RNG.integers(0, n, n) for _ in range(B))]
    return np.nanpercentile(reps, [2.5, 97.5])


def correlation(claim, x, y):
    """Spearman correlation across units."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho, p = spearmanr(x, y)
    lo, hi = ci(lambda a, b: spearmanr(a, b)[0], x, y)
    return {"claim": claim, "test": "Spearman correlation", "n": len(x), "effect": "rho", "value": rho, "ci_low": lo, "ci_high": hi, "statistic": rho, "p": p}


def paired(claim, a, b, effect="mean difference (a - b)"):
    """Wilcoxon signed-rank test of a - b across paired units, with the mean difference as effect."""
    d = np.asarray(a, float) - np.asarray(b, float)
    stat, p = wilcoxon(d)
    lo, hi = ci(np.mean, d)
    return {"claim": claim, "test": "Wilcoxon signed-rank (paired)", "n": len(d), "effect": effect, "value": d.mean(), "ci_low": lo, "ci_high": hi, "statistic": stat, "p": p}


def groups(claim, a, b, effect="difference of means (a - b)"):
    """Mann-Whitney U test between two independent groups of units."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    stat, p = mannwhitneyu(a, b)
    reps = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(B)]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"claim": claim, "test": "Mann-Whitney U", "n": f"{len(a)} vs {len(b)}", "effect": effect, "value": a.mean() - b.mean(), "ci_low": lo, "ci_high": hi, "statistic": stat, "p": p}


def mantel(claim, a, b, perms=10000):
    """Mantel test between two model-by-model similarity matrices (Spearman over the upper triangle, p from
    permuting model labels), because pairs that share a model are not independent.
    """
    iu = np.triu_indices(len(a), 1)
    rho = spearmanr(a[iu], b[iu])[0]
    null = []
    for _ in range(perms):
        k = RNG.permutation(len(a))
        null.append(spearmanr(a[iu], b[np.ix_(k, k)][iu])[0])
    p = (1 + np.sum(np.abs(null) >= abs(rho))) / (perms + 1)
    return {"claim": claim, "test": "Mantel (permutation of models)", "n": f"{len(a)} models, {len(iu[0])} pairs", "effect": "rho", "value": rho, "ci_low": np.nan, "ci_high": np.nan, "statistic": rho, "p": p}


def square(pairs, value, models):
    """Symmetric model-by-model matrix from a long table of pairs."""
    m = pd.DataFrame(np.nan, index=models, columns=models)
    for a, b, v in pairs[["a", "b", value]].itertuples(index=False):
        if a in m.index and b in m.index:
            m.loc[a, b] = m.loc[b, a] = v
    return m.to_numpy()


def main():
    """Run every test and write the table."""
    t = lambda name: pd.read_csv(TABLES / name)
    real = lambda df, col="model": df[df[col] != "random"]
    bdd = t("bdd100k_tiers.csv").set_index("model").pooled_mAP.drop("random")
    acdc = t("acdc_tiers.csv").set_index("model").pooled_mAP.reindex(bdd.index)
    rows = [correlation("Model rankings transfer from BDD100K to ACDC (models)", bdd, acdc)]

    cka = real(real(t("axes_cka.csv"), "a"), "b")
    mean_cka = pd.Series({m: cka[(cka.a == m) | (cka.b == m)].cka.mean() for m in set(cka.a) | set(cka.b)})
    j = pd.concat([mean_cka, bdd], axis=1, keys=["cka", "pooled_map"]).dropna()
    rows.append(correlation("Models more similar to the others retrieve better (mean CKA vs pooled mAP)", j.cka, j.pooled_map))

    fail = real(t("axes_failures.csv").rename(columns={"Unnamed: 0": "model"})).set_index("model")
    j = fail.join(bdd.rename("pooled_map")).dropna(subset=["pooled_map"])
    rows.append(correlation("A larger share of alignment failures goes with lower pooled mAP (models)", j.share_alignment, j.pooled_map))
    rows.append(paired("Ablating a concept direction hurts that concept more than others (AP change, models)", j.ablation_dAP_same, j.ablation_dAP_other))
    both = j.dropna(subset=["steer_gain_alignment", "steer_gain_ok"])
    rows.append(paired("Steering helps alignment failures more than queries that already work (AP gain, models)", both.steer_gain_alignment, both.steer_gain_ok))

    q = real(t("axes_queries.csv"))
    per_model = q.groupby("model")[["ap_direction", "ap_text"]].mean()
    rows.append(paired("A perfectly aligned query direction beats the text query (mean AP, models)", per_model.ap_direction, per_model.ap_text))
    per_query = q.assign(gap=q.auroc_probe - q.auroc_text).groupby("query_id").agg(cos=("cos_probe", "mean"), auroc=("auroc_text", "mean"), gap=("gap", "mean"), n_fields=("n_fields", "first"), kind=("kind", "first"))
    rows.append(correlation("Text-probe cosine predicts text-query AUROC (queries, averaged over models)", per_query.cos, per_query.auroc))
    rows.append(correlation("The probe-text AUROC gap shrinks as queries combine more attributes (queries)", per_query.n_fields, per_query.gap))
    counts = per_query[per_query.kind.notna()]
    rows.append(groups("Negated count queries ('no cars') are worse aligned than positive ones (AUROC gap, queries)", counts[counts.kind == "absence"].gap, counts[counts.kind != "absence"].gap))

    m = real(t("axes_methods_by_model.csv"))
    pca = m[m.method == "pca"].set_index("model")
    rows.append(paired("One PCA axis covers more static than count attributes (share covered, models)", pca.coverage_static, pca.coverage_count))

    mo = real(t("motion_probes.csv"))
    native = mo[(mo.features == "clip") & mo.native_video.astype(bool)]
    frames = mo[mo.features == "frames_mean"]
    for target, metric in (("turning_vs_straight", "auroc"), ("abs_yaw_deg", "r2")):
        a = native[native.target == target].set_index("model").value
        b = frames[frames.target == target].set_index("model").value
        k = a.index.intersection(b.index)
        rows.append(paired(f"Native video embedding beats the mean of frames on {target} ({metric}, models)", a[k], b[k]))
    lr = frames[frames.target == "left_vs_right"].set_index("model").value
    turn = frames[frames.target == "turning_vs_straight"].set_index("model").value.reindex(lr.index)
    rows.append(paired("Whether the car turns is far better encoded than which way (AUROC, models)", turn, lr))
    rows.append(paired("Turn direction is only weakly above chance (left-vs-right AUROC minus 0.5, models)", lr, np.full(len(lr), 0.5)))

    agree = real(real(t("bdd100k_agreement.csv"), "a"), "b")
    models = sorted(set(cka.a) | set(cka.b))
    rows.append(mantel("Models with similar representations retrieve the same frames (CKA vs top-8 Jaccard)", square(cka, "cka", models), square(agree, "jaccard_top8", models)))

    ap = t("bdd100k_per_query_ap.csv")
    pooled = ap[ap.split != "easy_v2_paraphrase"].pivot_table(index=["split", "query_id"], columns="model", values="ap")
    for a, b in (("siglip2-giant-opt-patch16-384", "siglip2-base"), ("qwen3-vl-embedding-8b", "qwen3-vl-embedding-2b"), ("gve-7b", "gve-3b")):
        rows.append(paired(f"Scale: {a} vs {b} (AP, pooled queries)", pooled[a], pooled[b]))
    para = ap[ap.split == "easy_v2_paraphrase"].groupby(["model", "concept"]).ap.agg(["mean", "max", "min"])
    ens = ap[ap.split == "easy_v2"].set_index(["model", "query_id"]).ap.rename_axis(["model", "concept"])
    j = para.join(ens.rename("ensemble"), how="inner").groupby("model").mean()
    j = j.drop(index="random", errors="ignore")
    rows.append(paired("Averaging three wordings beats a single wording on average (AP, models)", j.ensemble, j["mean"]))
    rows.append(paired("Spread between the best and worst wording of a concept (AP, models)", j["max"], j["min"], effect="mean (best - worst wording)"))

    neg = q[q.kind.isin(["absence", "presence"])].assign(obj=lambda d: d.query_id.str.split(":").str[0])
    neg = neg.pivot_table(index=["model", "obj"], columns="kind", values="auroc_text").groupby("model").mean()
    rows.append(paired("Negating the score of the positive query beats a negated text query (AUROC on 'no X', models)", neg.presence, neg.absence))

    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    out.round(4).to_csv(TABLES / "statistical_tests.csv", index=False)
    print(out[["claim", "n", "value", "ci_low", "ci_high", "p_holm"]].round(3).to_string(index=False))

    pooled_map = bdd.drop("random", errors="ignore")
    expl = []
    for method in ["pca", "ica", "fa_varimax", "nmf", "sae", "splice"]:
        d = m[m.method == method].set_index("model").join(pooled_map.rename("pooled_map"), how="inner")
        for col in ["coverage_static", "coverage_count", "purity", "r2", "retrieval_preservation", "stability"]:
            if d[col].notna().sum() >= 8:
                rho, pv = spearmanr(d[col], d.pooled_map, nan_policy="omit")
                expl.append({"method": method, "property": col, "n": int(d[col].notna().sum()), "rho": rho, "p": pv})
    expl = pd.DataFrame(expl)
    expl["p_holm"] = holm(expl.p)
    expl.round(4).to_csv(TABLES / "decomposition_vs_retrieval.csv", index=False)
    print(f"decomposition vs retrieval: {len(expl)} correlations, {int((expl.p < 0.05).sum())} with raw p < 0.05, {int((expl.p_holm < 0.05).sum())} after Holm")


if __name__ == "__main__":
    main()
