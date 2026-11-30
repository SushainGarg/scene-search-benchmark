"""Leaderboard across all benchmarks of a results folder.

Per benchmark and model: mAP, P@8 and median Lift@8 with bootstrap CIs, MRR, nDCG, deep metrics, set and
abstention metrics, latency, a Holm-corrected significance test against the best model, a metadata-prior
shortcut flag, random and oracle reference rows, base-rate buckets and model agreement. Optionally adds a
pooled significance test across splits and the composite score. Only answerable queries (plus genuine null
queries for abstention) are counted.
"""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from factor_pipeline.analytics import composite
from factor_pipeline.analytics.retrieval import load_runs
from factor_pipeline.metrics.aggregation import BootstrapConfidenceInterval, CrossRunComparison, StatisticalSignificance

K = 8
MIN_CALIB = 20
BUCKETS = [("rare", 0.0, 0.01), ("medium", 0.01, 0.1), ("common", 0.1, 1.01)]


def _ci(values):
    """Formatted mean with bootstrap CI, the mean and the lower bound."""
    if not values:
        return None, None, None
    ci = BootstrapConfidenceInterval().compute({"values": values})
    return f"{ci['mean']:.3f} [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]", ci["mean"], ci["ci_lower"]


def _median_ci(values, n=1000, seed=0):
    """Formatted median with bootstrap CI."""
    if not values:
        return None
    v, rng = np.asarray(values, dtype=float), np.random.default_rng(seed)
    boots = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return f"{np.median(v):.3f} [{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"


def _x(q):
    """Extra per-query fields (empty dict if none)."""
    return getattr(q, "extra", None) or {}


def _answerable(qs):
    """Queries that are not null queries and have at least one relevant item."""
    return [q for q in qs if not _x(q).get("null") and (getattr(q, "total_relevant", None) or 0) > 0]


def _auroc(pos, neg):
    """AUROC separating answerable (``pos``) from null (``neg``) queries by top-1 score."""
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), np.nan_to_num(np.array(pos + neg, dtype=float), neginf=-1e9))) if pos and neg else None


def _abstention(qs):
    """Set-retrieval and abstention columns from the report half, or a note when too few queries were
    available to fit the thresholds.
    """
    test = [q for q in qs if _x(q).get("half") == 1]
    pos, neg = [q for q in test if not _x(q).get("null") and q.total_relevant], [q for q in test if _x(q).get("null")]
    out, sets = {}, [q for q in pos if "set_f1" in q.extra]
    if sets:
        n_set = int(sets[0].extra.get("n_set_calib", MIN_CALIB))
        out = {f"set_{k}": float(np.mean([q.extra[f"set_{v}"] for q in sets if f"set_{v}" in q.extra])) for k, v in (("P", "precision"), ("R", "recall"), ("F1", "f1"), ("gain", "gain"), ("gain*", "gain_oracle"))} if n_set >= MIN_CALIB else {"sets": f"too few queries ({n_set} to fit set tau)"}
    acc = [q for q in pos if "accept" in q.extra]
    if not acc:
        return out
    n_calib = int(acc[0].extra.get("n_calib", MIN_CALIB))
    if not neg or n_calib < MIN_CALIB or len(neg) < composite.MIN_NULL:
        return out | {"abstention": "no null queries" if not neg else f"too few queries ({n_calib} to fit tau)" if n_calib < MIN_CALIB else f"too few null queries ({len(neg)} in report half)"}
    return out | {
        "AUROC": _auroc([q.extra["top1_score"] for q in acc], [q.extra["top1_score"] for q in neg]),
        "FPR@95": float(np.mean([q.extra["accept"] for q in neg])),
        "recall@tau": float(np.mean([q.extra["accept"] for q in acc])),
    }


def _rbo(a, b, p=0.9):
    """Rank-biased overlap of two rankings."""
    depth = max(len(a), len(b))
    return (1 - p) * sum(p ** (d - 1) * len(set(a[:d]) & set(b[:d])) / d for d in range(1, depth + 1)) / (1 - p ** depth) if depth else None


def _agreement(runs):
    """Pairwise top-k Jaccard / RBO between models, and how well low agreement predicts null queries (AUROC)."""
    tops = {r.model_name: {q.query: q.retrieved_ids.get(K, []) for q in r.retrieval} for r in runs}
    null = {q.query for q in runs[0].retrieval if _x(q).get("null")}
    matrix, per_query = [], defaultdict(list)
    for a in tops:
        row = {"model": a}
        for b in tops:
            common = [q for q in tops[a] if q in tops[b]]
            jac = [len(set(tops[a][q]) & set(tops[b][q])) / max(len(set(tops[a][q]) | set(tops[b][q])), 1) for q in common]
            row[b] = f"{np.mean(jac):.2f} / {np.mean([_rbo(tops[a][q], tops[b][q]) or 0.0 for q in common]):.2f}" if common else None
            if a < b:
                for q, j in zip(common, jac):
                    per_query[q].append(j)
        matrix.append(row)
    agree = {q: float(np.mean(v)) for q, v in per_query.items()}
    return pd.DataFrame(matrix), _auroc([v for q, v in agree.items() if q not in null], [v for q, v in agree.items() if q in null])


def _extras(qs):
    """Extra fields of the first query (to see which deep metrics exist)."""
    return _x(qs[0]) if qs else {}


def _extra(qs, key, keep=lambda q: True):
    """Mean of an extra field over the queries that have it and pass ``keep``."""
    vals = [q.extra[key] for q in qs if key in (getattr(q, "extra", None) or {}) and keep(q)]
    return float(np.mean(vals)) if vals else None


def _holm(pvalues):
    """Holm-adjusted p-values."""
    out, running = {}, 0.0
    for i, (m, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(pvalues) - i) * p))
        out[m] = running
    return out


def _significance(runs, model_rows):
    """Paired test of every model against the best one (by mAP) over shared answerable queries, Holm-adjusted."""
    best = max(model_rows, key=lambda r: r["_map"] or 0.0)["model"]
    ap = {r.model_name: {q.query: q.average_precision or 0.0 for q in _answerable(r.retrieval)} for r in runs}
    pvalues = {}
    for model, scores in ap.items():
        common = [q for q in ap[best] if q in scores]
        if model != best:
            pvalues[model] = StatisticalSignificance().compute({"run_a_values": [ap[best][q] for q in common], "run_b_values": [scores[q] for q in common]}).get("p_value", 1.0)
    holm = _holm(pvalues)
    for r in model_rows:
        r["p_vs_best"] = holm.get(r["model"])


def _pooled(pool_ap):
    """Pooled significance over the splits in ``pool``: per-query AP of every answerable query, paired across
    models (Wilcoxon, Holm over all pairs). Returns the summary table (with ``p_vs_next``) and the
    pairwise p-value matrix as Markdown.
    """
    models = sorted(set.intersection(*(set(v) for v in pool_ap.values()))) if pool_ap else []
    if len(models) < 2:
        return []
    keys = [(b, q) for b, v in pool_ap.items() for q in sorted(set.intersection(*(set(v[m]) for m in models)))]
    ap = {m: np.array([pool_ap[b][m][q] for b, q in keys]) for m in models}
    order = sorted(models, key=lambda m: -ap[m].mean())
    split = {b: np.array([kb == b for kb, _ in keys]) for b in pool_ap}
    adj = _holm({(a, b): StatisticalSignificance().compute({"run_a_values": ap[a], "run_b_values": ap[b]}).get("p_value", 1.0) for i, a in enumerate(order) for b in order[i + 1:]})
    summary = pd.DataFrame([{"model": m, "n_queries": len(keys), "pooled_mAP": _ci(list(ap[m]))[0], **{b: float(ap[m][s].mean()) for b, s in split.items() if s.any()}, "p_vs_next": adj.get((m, order[i + 1])) if i + 1 < len(order) else None} for i, m in enumerate(order)])
    matrix = pd.DataFrame([{"model": a, **{b: None if a == b else adj.get((a, b), adj.get((b, a))) for b in order}} for a in order])
    return [f"## Pooled significance over {', '.join(pool_ap)}\n\nPer-query AP of every answerable query in these splits, paired across models (Wilcoxon signed-rank, Holm-adjusted over all model pairs). `p_vs_next` compares each model with the one ranked just below it.\n\n" + summary.to_markdown(index=False, floatfmt=".3f"), "### Pooled pairwise p-values (Holm-adjusted)\n\n" + matrix.to_markdown(index=False, floatfmt=".3g")]


def _buckets(benchmark, runs):
    """mAP, P@8 and Lift@8 per model for rare (< 1%), medium (1-10%) and common (> 10%) queries by base rate."""
    rows = []
    for run in runs:
        for name, lo, hi in BUCKETS:
            qs = [q for q in run.retrieval if (getattr(q, "base_rate", None) or 0) > 0 and lo <= q.base_rate < hi]
            if qs:
                rows.append({"benchmark": benchmark, "model": run.model_name, "bucket": name, "n_queries": len(qs), "mAP": np.mean([q.average_precision or 0.0 for q in qs]), "P@8": np.mean([q.precision_at_k[K] for q in qs]), "Lift@8": np.median([q.precision_at_k[K] / q.base_rate for q in qs])})
    return rows


def _model_row(benchmark, run):
    """One leaderboard row for a model on a benchmark."""
    qs = _answerable(run.retrieval)
    lat = getattr(run, "latency", None) or {}
    (map_s, map_m, map_lo), (p8_s, p8_m, _) = _ci([q.average_precision or 0.0 for q in qs]), _ci([q.precision_at_k[K] for q in qs])
    return {
        "benchmark": benchmark,
        "model": run.model_name,
        "n_queries": len(qs),
        "mAP": map_s,
        "P@8": p8_s,
        "Lift@8 (median)": _median_ci([q.precision_at_k[K] / q.base_rate for q in qs if getattr(q, "base_rate", None)]),
        "MRR": float(np.mean([q.reciprocal_rank for q in qs])),
        "nDCG@8": float(np.mean([q.ndcg_at_k.get(K, 0.0) for q in qs])),
        "query_p50_ms": lat.get("timings", {}).get("query_end_to_end", {}).get("p50_latency_ms"),
        "peak_gpu_mb": lat.get("peak_gpu_mem_mb"),
        "index_mb": lat["index_bytes"] / 2**20 if "index_bytes" in lat else None,
        "deep_mAP": _extra(qs, next((m for m in _extras(qs) if m.startswith("map@")), None)),
        "deep_recall": _extra(qs, next((m for m in _extras(qs) if m.startswith("recall@")), None)),
        "R-prec": _extra(qs, "r-precision"),
        "R-prec(rare)": _extra(qs, "r-precision", lambda q: (q.base_rate or 0) < 0.01),
        "prompt_std": ((getattr(run, "analysis", None) or {}).get("prompt_sensitivity") or {}).get("std"),
        **{k: _extra(qs, k) for k in _extras(qs) if k.startswith("moment_")},
        **_abstention(run.retrieval),
        "_map": map_m,
        "_p8": p8_m,
        "_map_lo": map_lo,
    }


def _sanity_rows(benchmark, qs):
    """Random-ranking and oracle reference rows (expected P@8 and Lift@8)."""
    rated = [q for q in qs if getattr(q, "total_relevant", None) is not None and getattr(q, "base_rate", None)]
    if not rated:
        return []
    oracle = [min(q.total_relevant, K) / K for q in rated]
    return [
        {"benchmark": benchmark, "model": "Random (expected)", "n_queries": len(rated), "P@8": f"{np.mean([q.base_rate for q in rated]):.3f}", "Lift@8 (median)": "1.000"},
        {"benchmark": benchmark, "model": "Oracle (ceiling)", "n_queries": len(rated), "mAP": "1.000", "P@8": f"{np.mean(oracle):.3f}", "Lift@8 (median)": f"{np.median([p / q.base_rate for p, q in zip(oracle, rated)]):.3f}", "MRR": 1.0, "nDCG@8": 1.0},
    ]


def build(results_root, composite_cfg=None):
    """Build ``leaderboard.md``, ``leaderboard.csv`` and ``leaderboard_buckets.csv`` for every benchmark
    folder under ``results_root``.
    """
    rows, buckets, flagged, agreement, cls_rows, pool_ap = [], [], set(), {}, [], {}
    pool = list((composite_cfg or {}).get("pool") or [])
    for path in sorted(Path(results_root).glob("*_benchmark")):
        benchmark = path.name.removesuffix("_benchmark")
        loaded = load_runs(path)
        cls_rows += [{"benchmark": benchmark, "model": r.model_name, "category": c.category, "support": c.support, "accuracy": c.accuracy, "balanced_accuracy": getattr(c, "balanced_accuracy", None)} for r in loaded if r.classification for c in (r.classification.values() if isinstance(r.classification, dict) else r.classification)]
        runs = [r for r in loaded if r.retrieval and hasattr(r.retrieval[0], "precision_at_k")]
        if not runs:
            continue
        model_rows = [_model_row(benchmark, r) for r in runs]
        _significance(runs, model_rows)
        if benchmark in pool:
            pool_ap[benchmark] = {r.model_name: {q.query: q.average_precision or 0.0 for q in _answerable(r.retrieval)} for r in runs}
        buckets += _buckets(benchmark, runs)
        if len(runs) > 1:
            agreement[benchmark] = _agreement(runs)
        best = max(model_rows, key=lambda r: r["_map"] or 0.0)
        prior = next((r.analysis["prior"] for r in runs if (getattr(r, "analysis", None) or {}).get("prior")), None)
        prior_rows = [_model_row(benchmark, SimpleNamespace(model_name="Metadata prior (shortcut)", retrieval=prior, latency=None, analysis=None))] if prior else []
        if prior_rows and best["_map_lo"] is not None and (prior_rows[0]["_map"] or 0.0) >= best["_map_lo"]:
            flagged.add(benchmark)
        ranks = CrossRunComparison().compute({"runs": {r["model"]: {"mAP": r.pop("_map"), "P@8": r.pop("_p8"), "MRR": r["MRR"]} for r in model_rows}})["average_rankings"]
        for r in model_rows:
            r["avg_rank"] = ranks.get(r["model"])
            r.pop("_map_lo")
        prior_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in prior_rows]
        rows += sorted(model_rows, key=lambda r: r["avg_rank"]) + prior_rows + _sanity_rows(benchmark, runs[0].retrieval)
    composite_sections = _pooled(pool_ap) + (composite.build(results_root, composite_cfg) if composite_cfg else [])
    if cls_rows:
        composite_sections = ["## Classification (balanced accuracy; 0.5 is chance on two-class pairs)\n\n" + pd.DataFrame(cls_rows).sort_values(["benchmark", "category", "balanced_accuracy"], ascending=[True, True, False]).to_markdown(index=False, floatfmt=".3f"), *composite_sections]
    if not rows:
        if composite_sections:
            (Path(results_root) / "leaderboard.md").write_text("\n\n".join(["# Leaderboard", *composite_sections]))
        return
    df = pd.DataFrame(rows)
    df.to_csv(Path(results_root) / "leaderboard.csv", index=False)
    bdf = pd.DataFrame(buckets, columns=["benchmark", "model", "bucket", "n_queries", "mAP", "P@8", "Lift@8"])
    bdf.to_csv(Path(results_root) / "leaderboard_buckets.csv", index=False)
    sections = ["# Leaderboard"]
    for b, g in df.groupby("benchmark", sort=False):
        flag = "\n\nFlag: the metadata prior is within the best model's mAP CI, so this split may be solvable by label frequencies alone." if b in flagged else ""
        sections.append(f"## {b}{flag}\n\n{g.drop(columns='benchmark').dropna(axis=1, how='all').to_markdown(index=False, floatfmt='.3f')}")
        if b in agreement:
            matrix, auroc = agreement[b]
            note = f"\n\nAgreement AUROC (answerable vs null queries): {auroc:.3f}" if auroc is not None else ""
            sections.append(f"### {b} model agreement (top-{K} Jaccard / RBO){note}\n\n{matrix.to_markdown(index=False)}")
        if (bdf.benchmark == b).any():
            sections.append(f"### {b} by base rate (rare < 1%, medium 1-10%, common > 10%)\n\n{bdf[bdf.benchmark == b].drop(columns='benchmark').to_markdown(index=False, floatfmt='.3f')}")
    (Path(results_root) / "leaderboard.md").write_text("\n\n".join(sections + composite_sections))
