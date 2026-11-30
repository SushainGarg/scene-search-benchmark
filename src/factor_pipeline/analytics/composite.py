"""Composite score across benchmarks (option B: discriminative power x uniqueness).

Each configured metric is computed per model on the calibration half of the queries. A metric's weight
within its group is how often it separates pairs of models (bootstrap CIs that exclude zero) times how
little it correlates with the other metrics of the group; groups share the budget equally unless
``group_weights`` says otherwise. The composite is the weighted mean of per-metric z-scores on the report
half, with bootstrap CIs and a rank-stability check under perturbed weights.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.metrics import roc_auc_score
from factor_pipeline.analytics.retrieval import load_runs


def _x(q):
    """Extra per-query fields (empty dict if none)."""
    return getattr(q, "extra", None) or {}


def _queries(run, half):
    """Queries of one run, optionally limited to calibration half 0 or report half 1."""
    return [q for q in (run.retrieval or []) if half is None or _x(q).get("half", half) == half]


def _answerable(qs):
    """Queries that are not null queries and have at least one relevant item."""
    return [q for q in qs if not _x(q).get("null") and (getattr(q, "total_relevant", None) or 0) > 0]


def _auroc(a):
    """AUROC of (score, label) pairs, NaN unless both classes are present."""
    return float(roc_auc_score(a[:, 1], np.nan_to_num(a[:, 0], neginf=-1e9))) if len(np.unique(a[:, 1])) == 2 else np.nan


MIN_CALIB = 20
MIN_NULL = 10


def _calibrated(qs, key):
    """``qs`` if at least ``MIN_CALIB`` queries were used to fit the threshold named by ``key``, else nothing."""
    return qs if max((_x(q).get(key, 0) for q in qs), default=0) >= MIN_CALIB else []


def _nulls(run, h):
    """Calibrated queries of a half if it has at least ``MIN_NULL`` null queries, else nothing."""
    qs = _calibrated(_queries(run, h), "n_calib")
    return qs if sum(bool(_x(q).get("null")) for q in qs) >= MIN_NULL else []


def _structure(run, key):
    """An embedding-structure series (hubness, anisotropy, rank symmetry) stored with a run."""
    plots = (((getattr(run, "analysis", None) or {}).get("structure") or {}).get("plots") or {})
    return np.asarray(plots.get(key) if plots.get(key) is not None else [], dtype=float)


KINDS = {
    "map": lambda run, h: (np.array([q.average_precision or 0.0 for q in _answerable(_queries(run, h))]), np.mean),
    "ndcg@8": lambda run, h: (np.array([q.ndcg_at_k.get(8, 0.0) for q in _answerable(_queries(run, h))]), np.mean),
    "lift@8": lambda run, h: (np.array([q.precision_at_k.get(8, 0.0) / q.base_rate for q in _answerable(_queries(run, h)) if q.base_rate]), np.median),
    "r-precision": lambda run, h: (np.array([_x(q)["r-precision"] for q in _answerable(_queries(run, h)) if "r-precision" in _x(q)]), np.mean),
    "map@1000": lambda run, h: (np.array([_x(q)["map@1000"] for q in _answerable(_queries(run, h)) if "map@1000" in _x(q)]), np.mean),
    "auroc": lambda run, h: (np.array([(_x(q)["top1_score"], 0.0 if _x(q)["null"] else 1.0) for q in _nulls(run, h) if "accept" in _x(q) and (_x(q)["null"] or q.total_relevant)]).reshape(-1, 2), _auroc),
    "fpr@95": lambda run, h: (np.array([_x(q)["accept"] for q in _nulls(run, h) if _x(q).get("null") and "accept" in _x(q)]), np.mean),
    "set_f1": lambda run, h: (np.array([_x(q)["set_f1"] for q in _answerable(_calibrated(_queries(run, h), "n_set_calib")) if "set_f1" in _x(q)]), np.mean),
    "set_gain": lambda run, h: (np.array([_x(q)["set_gain"] for q in _answerable(_calibrated(_queries(run, h), "n_set_calib")) if "set_gain" in _x(q)]), np.mean),
    "moment_r@1_iou0.5": lambda run, h: (np.array([_x(q)["moment_r@1_iou0.5"] for q in _answerable(_queries(run, h)) if "moment_r@1_iou0.5" in _x(q)]), np.mean),
    "balanced_accuracy": lambda run, h: (np.array([a for b in (run.bias or {}).values() for c, a in b.class_accuracy.items() if b.class_support.get(c)]), np.mean),
    "hubness_skewness": lambda run, h: (_structure(run, "k_occurrence"), skew),
    "anisotropy": lambda run, h: (_structure(run, "random_pair_cosine"), np.mean),
    "rank_symmetry": lambda run, h: (_structure(run, "item_rank_symmetry"), np.mean),
}


def _boot(samples, stat, rng, n):
    """Bootstrap distribution of ``stat`` over ``samples``."""
    if len(samples) == 0:
        return np.full(n, np.nan)
    return np.array([stat(samples[rng.integers(0, len(samples), len(samples))]) for _ in range(n)], dtype=float)


def _collect(results_root, cfg, half, rng):
    """Value and bootstrap distribution of every configured metric for every model, on one half of the queries."""
    runs = {}
    values, boots = {}, {}
    for spec in cfg["metrics"]:
        label = f"{spec['benchmark']}/{spec['kind']}"
        if spec["benchmark"] not in runs:
            runs[spec["benchmark"]] = load_runs(Path(results_root) / f"{spec['benchmark']}_benchmark")
        for run in runs[spec["benchmark"]]:
            samples, stat = KINDS[spec["kind"]](run, half)
            if len(samples) and np.isfinite(stat(samples)):
                values.setdefault(label, {})[run.model_name] = float(stat(samples)) * spec["direction"]
                boots.setdefault(label, {})[run.model_name] = _boot(samples, stat, rng, cfg["bootstrap"]) * spec["direction"]
    return values, boots


def _discriminative_power(boots, alpha):
    """Share of model pairs whose bootstrap difference CI excludes zero at level ``alpha``."""
    models = list(boots)
    pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
    if not pairs:
        return 1.0
    hits = []
    for a, b in pairs:
        lo, hi = np.nanpercentile(boots[a] - boots[b], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        hits.append(lo > 0 or hi < 0)
    return float(np.mean(hits))


def _uniqueness(label, group_labels, values):
    """1 minus the mean absolute Spearman correlation of a metric with the other metrics of its group, across models."""
    rhos = []
    for other in group_labels:
        common = [m for m in values[label] if other != label and m in values.get(other, {})]
        if len(common) >= 3:
            rho = pd.Series([values[label][m] for m in common]).corr(pd.Series([values[other][m] for m in common]), method="spearman")
            if not np.isnan(rho):
                rhos.append(abs(rho))
    return 1.0 - float(np.mean(rhos)) if rhos else 1.0


def fit_weights(values, boots, cfg):
    """Weight of every metric: group budget x its share of power x uniqueness within the group. A group with
    no discriminative power gets zero weight.
    """
    groups = {}
    for spec in cfg["metrics"]:
        label = f"{spec['benchmark']}/{spec['kind']}"
        if label in values:
            groups.setdefault(spec["group"], []).append(label)
    budget = {g: cfg.get("group_weights", {}).get(g, 1.0) for g in groups}
    total = sum(budget.values()) or 1.0
    table = []
    for group, labels in groups.items():
        raw = {l: _discriminative_power(boots[l], cfg["alpha"]) * _uniqueness(l, labels, values) for l in labels}
        norm = sum(raw.values())
        for l in labels:
            # a group whose metrics separate no models gets no weight
            share = raw[l] / norm if norm else 0.0
            table.append({"metric": l, "group": group, "discriminative_power": _discriminative_power(boots[l], cfg["alpha"]), "uniqueness": _uniqueness(l, labels, values), "weight": budget[group] / total * share})
    return pd.DataFrame(table)


def _scores(values, weights, z_ref=None):
    """Weighted mean z-score per model (``z_ref`` fixes the mean and spread used for z-scoring)."""
    rows = {}
    for label, w in weights.items():
        vals = values.get(label, {})
        if not vals:
            continue
        mean, std = z_ref[label] if z_ref else (np.mean(list(vals.values())), np.std(list(vals.values())))
        for model, v in vals.items():
            z = (v - mean) / std if std > 0 else 0.0
            acc = rows.setdefault(model, [0.0, 0.0])
            acc[0] += w * z
            acc[1] += w
    return {m: s / c if c else np.nan for m, (s, c) in rows.items()}


def build(results_root, cfg):
    """Fit or load weights, compute the composite with CIs and rank stability, write ``composite.csv`` and
    ``composite_weights.json``, and return the Markdown sections.
    """
    rng = np.random.default_rng(cfg.get("seed", 0))
    weights_file = Path(cfg["weights_file"]) if cfg.get("weights_file") else None
    if weights_file and weights_file.exists():
        table = pd.DataFrame(json.loads(weights_file.read_text()))
    else:
        cal_values, cal_boots = _collect(results_root, cfg, cfg.get("calibration_half"), rng)
        if not cal_values:
            return []
        table = fit_weights(cal_values, cal_boots, cfg)
        (Path(results_root) / "composite_weights.json").write_text(table.to_json(orient="records", indent=2))
    values, boots = _collect(results_root, cfg, cfg.get("report_half"), rng)
    weights = dict(zip(table.metric, table.weight))
    if not any(w > 0 for w in weights.values()):
        return ["## Composite score\n\nNo metric separates the models at this sample size (discriminative power 0 for every metric), so no composite is computed.\n\n### Composite weights\n\n" + table.to_markdown(index=False, floatfmt=".3f")]
    point = _scores(values, weights)
    if not point:
        return []
    z_ref = {l: (np.mean(list(v.values())), np.std(list(v.values()))) for l, v in values.items()}
    reps = [_scores({l: {m: b[i] for m, b in bs.items()} for l, bs in boots.items()}, weights, z_ref) for i in range(cfg["bootstrap"])]
    order = sorted(point, key=lambda m: -point[m])
    labels = [l for l in weights if l in values]
    samples = rng.dirichlet(np.array([weights[l] for l in labels]) * cfg.get("dirichlet_concentration", 50) + 1e-3, cfg.get("rank_samples", 1000))
    kept = {m: 0 for m in order}
    for s in samples:
        perturbed = _scores(values, dict(zip(labels, s)))
        for rank, m in enumerate(sorted(perturbed, key=lambda m: -perturbed[m])):
            kept[m] += order.index(m) == rank
    rows = [{"model": m, "composite": f"{point[m]:.3f} [{np.nanpercentile([r.get(m, np.nan) for r in reps], 2.5):.3f}, {np.nanpercentile([r.get(m, np.nan) for r in reps], 97.5):.3f}]", "metrics_covered": sum(m in values[l] for l in labels), "rank_stability": kept[m] / len(samples)} for m in order]
    pd.DataFrame(rows).to_csv(Path(results_root) / "composite.csv", index=False)
    return [
        "## Composite score (option B: discriminative power × uniqueness)\n\nWeighted mean of per-metric z-scores across models (higher is better; lower-is-better metrics are sign-flipped). Weights are fitted on the calibration half of the queries and applied to the report half. `rank_stability` is the share of Dirichlet-perturbed weight vectors under which the model keeps its rank.\n\n" + pd.DataFrame(rows).to_markdown(index=False),
        "### Composite weights\n\n" + table.to_markdown(index=False, floatfmt=".3f"),
    ]
