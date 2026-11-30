"""Per-query evaluation: ranking metrics (via ranx), set retrieval, abstention, moment retrieval and
classification.
"""

import zlib
import numpy as np
from ranx import Qrels as RanxQrels, Run as RanxRun, evaluate
from factor_pipeline.metrics import Accuracy, ConfusionMatrix, F1Score, PerClassAccuracy, Precision, PredictionDistribution, TopConfusions
from factor_pipeline.similarity.models import QueryBenchmarkResult, SemanticBiasResult, SemanticClassificationResult


def average_precision(rel, hits, k):
    """AP@k normalised by min(R, k), where R is the number of relevant items.

    ranx normalises by R, which drives AP towards zero whenever R is much larger than k even for a
    perfect top k; dividing by min(R, k) makes 1.0 reachable for every query.
    """
    n = sum(g > 0 for g in rel.values())
    found, total = 0, 0.0
    for i, (d, _) in enumerate(hits[:k], 1):
        if rel.get(d, 0) > 0:
            found += 1
            total += found / i
    return total / min(n, k) if n else 0.0


class RetrievalEvaluator:
    """Scores each query's ranking and adds set-retrieval and abstention fields.

    ``k`` is the cut-off for the headline metrics, ``deep_k`` an optional deeper cut-off (map@deep_k,
    recall@deep_k, R-precision), ``recall_target`` the share of answerable queries the abstention
    threshold must keep.
    """

    def __init__(self, k=8, deep_k=None, recall_target=0.95):
        self.k, self.deep_k = k, deep_k
        self.recall_target = recall_target
        self.deep = [f"map@{deep_k}", f"recall@{deep_k}", "r-precision"] if deep_k else []
        self.metrics = [f"{m}@{i}" for i in range(1, k + 1) for m in ("precision", "recall", "ndcg")] + [f"mrr@{k}", f"map@{k}"] + self.deep

    def _scores(self, qid, rel, hits):
        """ranx metrics for one query, with AP replaced by ``average_precision``. All zeros if nothing is
        relevant or nothing was returned.
        """
        if not any(g > 0 for g in rel.values()) or not hits:
            return dict.fromkeys(self.metrics, 0.0)
        scores = evaluate(RanxQrels({qid: rel}), RanxRun({qid: dict(hits)}), self.metrics)
        return scores | {f"map@{k}": average_precision(rel, hits, k) for k in (self.k, self.deep_k) if k}

    def _abstention(self, scored):
        """Fit the abstention threshold tau on the calibration half (the (1 - recall_target) quantile of
        answerable queries' top-1 scores) and mark for every query whether its top-1 score passes it.
        """
        calib = [r.extra["top1_score"] for r, _, _, _ in scored if r.extra["half"] == 0 and not r.extra["null"] and r.total_relevant]
        if not calib:
            return
        tau = float(np.quantile(calib, 1 - self.recall_target))
        has_null = float(any(r.extra["null"] for r, _, _, _ in scored))
        for r, _, _, _ in scored:
            r.extra |= {"tau": tau, "accept": float(r.extra["top1_score"] >= tau), "n_calib": float(len(calib)), "has_null": has_null}

    @staticmethod
    def _set_f1(scores, hits, n, taus):
        """Set F1, precision and recall of keeping every result with a score of at least each threshold in
        ``taus``. ``hits`` is the cumulative number of relevant items down the ranking, ``n`` the number
        relevant.
        """
        kept = np.searchsorted(-scores, -taus, side="right")
        tp = np.where(kept > 0, hits[np.maximum(kept - 1, 0)], 0)
        p, rc = np.where(kept > 0, tp / np.maximum(kept, 1), 0.0), tp / n
        return np.where(p + rc > 0, 2 * p * rc / np.maximum(p + rc, 1e-12), 0.0), p, rc

    def _sets(self, scored, expand=None):
        """Set retrieval with one global score threshold.

        Rankings are extended to the whole corpus (``expand``), the threshold that maximises mean set F1
        on the calibration half is applied to every query, and ``set_gain`` rescales F1 against
        returning everything (F1_all = 2b / (1 + b) for base rate b): 0 means no better than returning
        everything, 1 a perfect set. ``set_gain_oracle`` uses each query's best cut-off instead, so the
        gap between the two is the cost of a single threshold.
        """
        answer = [(r, qid, hits, rel) for r, qid, hits, rel in scored if not r.extra["null"] and r.total_relevant and hits]
        full, ids = {}, [qid for _, qid, _, _ in answer]
        for i in range(0, len(ids), 16) if expand else []:
            full.update(expand(ids[i:i + 16]))
        curves = []
        for r, qid, hits, rel in answer:
            hits = full.get(qid, hits)
            curves.append((r, np.array([s for _, s in hits], dtype=np.float32), np.cumsum([rel.get(d, 0) > 0 for d, _ in hits])))
        calib = [c for c in curves if c[0].extra["half"] == 0]
        if not calib:
            return
        # candidate thresholds: 401 quantiles of every calibration score
        grid = np.unique(np.quantile(np.concatenate([s for _, s, _ in calib]), np.linspace(0, 1, 401)))
        set_tau = float(grid[int(np.argmax(np.mean([self._set_f1(s, h, r.total_relevant, grid)[0] for r, s, h in calib], axis=0)))])
        for r, s, h in curves:
            f, p, rc = (float(v[0]) for v in self._set_f1(s, h, r.total_relevant, np.array([set_tau])))
            b = min(r.base_rate or 0.0, 1.0)
            f_all = 2 * b / (1 + b)
            best = float(np.max(2 * h / (np.arange(1, len(h) + 1) + r.total_relevant)))
            gain = lambda v: (v - f_all) / (1 - f_all) if f_all < 1 else 0.0
            r.extra |= {"set_tau": set_tau, "set_precision": p, "set_recall": rc, "set_f1": f, "set_gain": gain(f), "set_f1_oracle": best, "set_gain_oracle": gain(best), "set_exact": float(expand is not None), "n_set_calib": float(len(calib))}

    def evaluate(self, queries, run, qrels, n_items, expand=None):
        """Evaluate every query that has judgements and return one ``QueryBenchmarkResult`` per query.
        ``n_items`` is the corpus size, or a dict of per-query sizes when queries are judged on
        different subsets.
        """
        results, scored = [], []
        for q in queries:
            if q.query_id not in qrels:
                continue
            rel, hits = qrels[q.query_id], run.get(q.query_id, [])
            n_q, relevant = n_items.get(q.query_id, 0) if isinstance(n_items, dict) else n_items, qrels.total_relevant(q.query_id)
            top = [d for d, _ in hits[: self.k]]
            matches = [rel.get(d, 0) > 0 for d in top]
            scores = self._scores(q.query_id, rel, hits)
            result = QueryBenchmarkResult(
                query=str(q.content[0] if isinstance(q.content, (list, tuple)) else q.content),
                query_fields=list(q.meta.get("filter", {}).keys()),
                meta_constraints=q.meta.get("filter", {}),
                reciprocal_rank=float(scores[f"mrr@{self.k}"]),
                average_precision=float(scores[f"map@{self.k}"]),
                matches=matches,
                full_distances=[s for _, s in hits],
                base_rate=qrels.base_rate(q.query_id, n_q),
                total_relevant=relevant,
                extra={m: float(scores[m]) for m in self.deep if m.startswith("map@") or relevant <= self.deep_k} | {"top1_score": float(hits[0][1]) if hits else float("-inf"), "null": float(q.meta.get("split") == "null"), "half": float(zlib.crc32(q.query_id.encode()) % 2)},
            )
            for i in range(1, self.k + 1):
                result.precision_at_k[i] = float(scores[f"precision@{i}"])
                result.recall_at_k[i] = float(scores[f"recall@{i}"])
                result.ndcg_at_k[i] = float(scores[f"ndcg@{i}"])
                result.true_counts[i] = int(sum(matches[:i]))
                result.false_counts[i] = i - result.true_counts[i]
                result.retrieved_ids[i] = top[:i]
            results.append(result)
            scored.append((result, q.query_id, hits, rel))
        self._abstention(scored)
        self._sets(scored, expand)
        return results


def _merge(spans):
    """Merge overlapping (video, start, end) spans into contiguous runs per video."""
    out = {}
    for video, start, end in sorted(spans):
        runs = out.setdefault(video, [])
        if runs and start <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start, end])
    return out


def _iou(a, b):
    """Temporal intersection over union of two (start, end) spans."""
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / max(max(a[1], b[1]) - min(a[0], b[0]), 1e-9)


def moment_metrics(run, qrels, corpus, ks=(1, 5, 10), thresholds=(0.3, 0.5, 0.7), pool=50):
    """Moment retrieval: for each query, merge the top retrieved clips into spans and report recall@k at
    several IoU thresholds and the mean IoU of the top span against the ground-truth spans.
    """
    span = {i.item_id: (i.parent_id, i.t_start, i.t_end) for i in corpus}
    out = {}
    for qid, hits in run.items():
        gt = _merge([span[d] for d, g in qrels.get(qid, {}).items() if g > 0 and d in span])
        if not gt:
            continue
        groups = _merge([span[d] for d, _ in hits[:pool] if d in span])
        best = []
        for d in [d for d, _ in hits if d in span][:max(ks)]:
            video, start, end = span[d]
            pred = next(r for r in groups[video] if r[0] <= start and end <= r[1])
            best.append(max((_iou(pred, g) for g in gt.get(video, [])), default=0.0))
        out[qid] = {f"moment_r@{k}_iou{t}": float(any(b >= t for b in best[:k])) for k in ks for t in thresholds} | {"moment_miou@1": best[0] if best else 0.0}
    return out


class ClassificationEvaluator:
    """Accuracy, balanced accuracy, macro precision / F1, confusion matrix and per-class bias statistics
    for zero-shot predictions.
    """

    def evaluate(self, predictions, truth):
        """Classification and bias results per field from (item, predicted label) pairs and the true
        labels.
        """
        classification, bias = {}, {}
        for field, preds in predictions.items():
            pairs = [(truth[field][item], label) for item, label in preds if item in truth[field]]
            y_true, y_pred = [t for t, _ in pairs], [p for _, p in pairs]
            data = {"y_true": y_true, "y_pred": y_pred, "labels": sorted(set(y_true + y_pred))}
            per_class = PerClassAccuracy().compute(data)
            classification[field] = SemanticClassificationResult(
                category=field,
                accuracy=Accuracy().compute(data)["accuracy"],
                precision=Precision(average="macro", zero_division=0).compute(data)["precision"],
                f1=F1Score(average="macro", zero_division=0).compute(data)["f1"],
                support=len(y_true),
                confusion_matrix=ConfusionMatrix().compute(data)["confusion_matrix"],
                labels=data["labels"],
                balanced_accuracy=float(np.mean([a for c, a in per_class["class_accuracy"].items() if per_class["class_support"].get(c)])),
            )
            bias[field] = SemanticBiasResult(
                category=field,
                class_accuracy=per_class["class_accuracy"],
                class_support=per_class["class_support"],
                prediction_distribution=PredictionDistribution().compute(data),
                confusion_pairs=TopConfusions(top_n=10).compute(data),
            )
        return classification, bias
