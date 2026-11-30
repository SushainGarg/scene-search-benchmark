"""Helpers that log benchmark results to the experiment tracker (ClearML when enabled)."""

from .experiment import ExperimentTracker
from factor_pipeline.metrics import BootstrapConfidenceInterval
import numpy as np
import pandas as pd

def log_bias(tracker:ExperimentTracker, bias):
    """Log per-class accuracy, prediction distribution and top confusions of every field as tables."""
    for category, result in bias.items():
        df = pd.DataFrame({
            "Class":list(result.class_accuracy.keys()),
            "Accuracy":list(result.class_accuracy.values()),
            "Support":[result.class_support.get(k,0) for k in result.class_accuracy]
            })
        tracker.log_table(name="Class Accuracy",series=category,data=df)
        dist_df = pd.DataFrame({
                "Class":list(result.prediction_distribution.keys()),
                "Distribution":list(result.prediction_distribution.values())
            })
        tracker.log_table(name="Prediction Distribution", series=category, data=dist_df)
        confusion_df = pd.DataFrame({
                "Confusion":list(result.confusion_pairs.keys()),
                "Count":list(result.confusion_pairs.values())
            })
        tracker.log_table(name="Top Confusions",series=category,data=confusion_df)

def log_classification(tracker: ExperimentTracker, classification):
    """Log classification metrics of every field."""
    for category, result in classification.items():
        tracker.log_metric(
            name="Semantic Classification",
            series=f"{category}/accuracy",
            value=result.accuracy,
        )
        tracker.log_metric(
            name="Semantic Classification",
            series=f"{category}/precision",
            value=result.precision,
        )
        tracker.log_metric(
            name="Semantic Classification",
            series=f"{category}/f1",
            value=result.f1,
        )
        if getattr(result, "balanced_accuracy", None) is not None:
            tracker.log_metric(name="Semantic Classification", series=f"{category}/balanced_accuracy", value=result.balanced_accuracy)
        confusion_df = pd.DataFrame(
            result.confusion_matrix,
            index=result.labels,
            columns=result.labels,
        )
        tracker.log_table(
            name="Confusion Matrix",
            series=category,
            data=confusion_df,
        )
        
    tracker.log_metric(
        name="Semantic Classification",
        series="mean_accuracy",
        value=np.mean([v.accuracy for v in classification.values()]),
    )
    tracker.log_metric(
        name="Semantic Classification",
        series="mean_f1",
        value=np.mean([v.f1 for v in classification.values()])
    )
            
def log_retrieval(tracker: ExperimentTracker, precision_metrics):
    """Log per-query AP and P@k, summary metrics (mAP, MRR, P@8, Lift@8) with bootstrap CIs, and a per-query table."""
    rows = []
    for queryBenchmark in precision_metrics:
        tracker.log_metric(
            name=f"{queryBenchmark.query}/AP",
            value=queryBenchmark.average_precision,
            series="Retrieval/AP"
        )
        tracker.log_metric(
            name=f"{queryBenchmark.query}/MRR",
            value=queryBenchmark.reciprocal_rank,
            series="Retrieval/MRR"
        )
        rows.append({
            "query": queryBenchmark.query,
            "fields": ",".join(queryBenchmark.query_fields),
            "AP": queryBenchmark.average_precision,
            "MRR": queryBenchmark.reciprocal_rank,
            "P@8": queryBenchmark.precision_at_k.get(8),
            "R@8": queryBenchmark.recall_at_k.get(8),
            "Lift@8": queryBenchmark.precision_at_k.get(8) / queryBenchmark.base_rate if queryBenchmark.base_rate else None,
            "Hits": sum(queryBenchmark.matches),
        })
        for k, p in queryBenchmark.precision_at_k.items():
            tracker.log_metric(name=f"P@{k}",value=p,step=k,series=f"Query/{queryBenchmark.query}")
    
    agg_mets = {}
    mets = np.mean(np.array([(q.average_precision, q.reciprocal_rank) for q in precision_metrics]), axis=0)
    agg_mets["mAP"] , agg_mets['MRR'] = mets
    lifts = [q.precision_at_k.get(8) / q.base_rate for q in precision_metrics if q.base_rate]
    for name, vals in {"mAP": [q.average_precision for q in precision_metrics], "P@8": [q.precision_at_k.get(8) for q in precision_metrics], "Lift@8": lifts}.items():
        ci = BootstrapConfidenceInterval().compute({"values": vals})
        agg_mets[name], agg_mets[f"{name}_ci_lower"], agg_mets[f"{name}_ci_upper"] = ci["mean"], ci["ci_lower"], ci["ci_upper"]
    tracker.log_metrics(agg_mets, series="Retrieval Summary")
    tracker.log_table(name="Query Summary", data=pd.DataFrame(rows), series="Retrieval")