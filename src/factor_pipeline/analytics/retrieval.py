"""Retrieval reports: model summaries, per-field and per-query breakdowns, plots, and logging to the
experiment tracker.
"""

from pathlib import Path
from collections import defaultdict
import numpy as np
import pickle as pkl
import pandas as pd
from factor_pipeline.analytics.plots import (
    plot_ap_distribution,
    plot_ap_distribution_by_field,
    plot_ap_heatmap,
    plot_ap_per_field,
    plot_distance_calibration,
    plot_distance_decay_by_field,
    plot_distance_distribution_by_field,
    plot_distance_gap_by_field,
    plot_distance_spread,
    plot_distance_spread_by_field,
    plot_field_metric,
    plot_map,
    plot_mean_distance_curve,
    plot_mrr,
    plot_overall_metric,
    plot_relevant_vs_nonrelevant,
    plot_rr_cdf,
    plot_rr_histogram,
    query_disagreement_heatmap,
)
import os
from factor_pipeline.tracking.experiment import track_experiment
import logging

log = logging.getLogger(__name__)

REPORT_KS = [1, 2, 3 , 4, 5,6 , 7 ,8]


def _deep(q, prefix):
    """First extra metric whose name starts with ``prefix`` (NaN if none)."""
    return next((v for k, v in (getattr(q, "extra", None) or {}).items() if k.startswith(prefix)), np.nan)

def load_runs(results_dir: str):
    """All saved results (``*.pkl``) in a benchmark folder."""
    runs = []
    for pth in Path(results_dir).glob("*.pkl"):
        with open(pth, "rb") as f:
            runs.append(pkl.load(f))
    return runs

def aggregate_global(run):
    """Mean P@k, recall@k and nDCG@k over queries for each k."""

    ks = sorted(
        run.retrieval[0].precision_at_k.keys()
    )
    mean_ap = np.mean([
        q.average_precision
        for q in run.retrieval])

    rows = []

    for k in ks:

        precisions = [
            q.precision_at_k[k]
            for q in run.retrieval
        ]

        rows.append({
            "k": k,

            "mean_precision": np.mean(precisions),
            "std_precision": np.std(precisions),

            "mean_mrr": np.mean(
                [
                    q.reciprocal_rank
                    for q in run.retrieval
                ]
            ),
            "mAP": mean_ap
        })

    return pd.DataFrame(rows)

def aggregate_fields(run):
    """Mean metrics per queried field."""

    field_map = defaultdict(list)

    for q in run.retrieval:
        for field in q.query_fields:
            field_map[field].append(q)

    rows = []

    for field, entries in field_map.items():

        row = {
            "field": field,
            "n_queries": len(entries)
        }

        for k in REPORT_KS:

            p_vals = [
                q.precision_at_k[k]
                for q in entries
                if k in q.precision_at_k
            ]

            row[f"P@{k}"] = np.mean(p_vals)

        row["R-prec"] = np.nanmean([_deep(q, "r-precision") for q in entries])
        row["recall@deep"] = np.nanmean([_deep(q, "recall@") for q in entries])

        row["MRR"] = np.mean(
            [q.reciprocal_rank for q in entries]
        )
        row['mAP'] = np.mean([q.average_precision for q in entries])

        rows.append(row)

    return pd.DataFrame(rows)

def df_to_md(df):
    """DataFrame as a Markdown table."""
    return df.to_markdown(index=False, floatfmt=".3f")

def build_model_summary(runs):
    """One row per model with the headline metrics."""

    rows = []

    for run in runs:

        row = {
            "Model": run.model_name,
            "mAP": np.mean([q.average_precision for q in run.retrieval]),
            "MRR": np.mean([q.reciprocal_rank for q in run.retrieval])
        }
        
        for k in REPORT_KS:

            row[f"P@{k}"] = np.mean([
                q.precision_at_k.get(k, np.nan)
                for q in run.retrieval
            ])

        row["R-prec"] = np.nanmean([_deep(q, "r-precision") for q in run.retrieval])
        row["recall@deep"] = np.nanmean([_deep(q, "recall@") for q in run.retrieval])
        rows.append(row)

    return pd.DataFrame(rows)

def aggregate_queries(run):
    """One row per query with its metrics."""

    rows = []
    for q in run.retrieval:
        row = {
            "query": q.query,
            "field": ", ".join(q.query_fields),
            "AP": q.average_precision,
            "MRR": q.reciprocal_rank,
        }
        for k in REPORT_KS:

            row[f"P@{k}"] = q.precision_at_k.get(
                k,
                np.nan
            )

        row["relevant"] = q.total_relevant
        row["base_rate"] = q.base_rate
        row["R-prec"] = _deep(q, "r-precision")
        row["recall@deep"] = _deep(q, "recall@")
        rows.append(row)

    return pd.DataFrame(rows)

def retrieval_summary(run):
    """Headline metrics of one run."""

    return {
        "mAP": np.mean([
           q.average_precision for q in run.retrieval 
        ]),
        "mean_mrr": np.mean(
            [
                q.reciprocal_rank
                for q in run.retrieval
            ]
        ),

        "mean_precision@8": np.mean(
            [
                q.precision_at_k[8]
                for q in run.retrieval
            ]
        ),

        "mean_R-prec": np.nanmean([_deep(q, "r-precision") for q in run.retrieval]),
        "mean_recall@deep": np.nanmean([_deep(q, "recall@") for q in run.retrieval]),
    }

def save_metric_summary(runs, output_file):
    """Write the headline-metric table for every model."""

    rows = []

    for run in runs:

        row = retrieval_summary(run)
        row["Model"] = run.model_name

        rows.append(row)

    df = pd.DataFrame(rows)

    md = [
        "# Retrieval Metric Summary",
        df.to_markdown(
            index=False,
            floatfmt=".3f"
        )
    ]

    with open(output_file, "w") as f:
        f.write("\n\n".join(md))


def save_overall_report(runs,output_file):
    """Write the overall model comparison."""
    summary_df = build_model_summary(runs)
    md = [
        "# Semantic Retrieval Benchmark\n",
        "## Field-Macro Precision@K\n",
        df_to_md(summary_df)
    ]
    with open(output_file, "w") as f:
        f.write("\n\n".join(md))

def save_field_report(runs, output_file):
    """Write the per-field breakdown for every model."""
    sections = ["# Field Breakdown"]
    for run in runs:
        sections.append(f"## {run.model_name}")
        field_df = aggregate_fields(run)
        sections.append(field_df.to_markdown(index=False,floatfmt=".3f"))
    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))
        
def save_query_report(runs,output_file):
    """Write the per-query breakdown for every model."""
    sections = ["# Query Breakdown"]
    for run in runs:
        sections.append(f"## {run.model_name}")
        query_df = aggregate_queries(run)
        sections.append(query_df.to_markdown(index=False,floatfmt=".3f"))
    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))

def log_retrieval_metrics(tracker, runs):
    """Log headline retrieval metrics to the tracker."""
    for run in runs:
        tracker.log_metric("mAP", np.mean([q.average_precision for q in run.retrieval]), series=f"{run.model_name}/Retrieval")
        tracker.log_metric( "MRR",np.mean([q.reciprocal_rank for q in run.retrieval]), series=f"{run.model_name}/Retrieval")
        for k in REPORT_KS:
            tracker.log_metric(f"P@{k}",np.mean([q.precision_at_k[k] for q in run.retrieval]), series=f"{run.model_name}/Retrieval")
            tracker.log_metric(f"R@{k}", np.mean([q.recall_at_k[k] for q in run.retrieval]), series=f"{run.model_name}/Retrieval")

def log_semantic_classification(tracker, classification, model):
    """Log classification metrics to the tracker."""
    
    for category, result in classification.items():
        tracker.log_metrics(
            {
                "accuracy": result.accuracy,
                "precision": result.precision,
                "balanced_accuracy": getattr(result, "balanced_accuracy", None),
                "f1": result.f1,
            }, series=f"Classification/{model}/{category}",)

        tracker.log_confusion_matrix(
            name=category,
            matrix=result.confusion_matrix,
            labels=result.labels,
            series=f"Classification/{model}",
        )

def log_semantic_bias(tracker, bias, model):
    """Log per-class accuracy to the tracker."""
    for category, result in bias.items():
        acc_df = pd.DataFrame(
            {
                "class": list(result.class_accuracy.keys()),
                "accuracy":list(result.class_accuracy.values()),
                "support": [result.class_support.get(cls, 0) for cls in result.class_accuracy],
            }
        )

        tracker.log_table(name=category, data=acc_df, series=f"Bias/{model}/ClassAccuracy")
        confusion_df = pd.DataFrame({"confusion":list(result.confusion_pairs['top_confusions'].keys()), "count": list(result.confusion_pairs['top_confusions'].values())})

        tracker.log_table(
            name=category,
            data=confusion_df,
            series=f"Bias/{model}/Confusions",
        )

def log_report_directory(tracker, report_dir):
    """Upload every Markdown report in a folder to the tracker."""
    report_dir = Path(report_dir)
    for md_file in report_dir.glob("*.md"):
        tracker.log_artifact(md_file.stem, md_file)
        
def log_plot_directory(tracker,plot_dir,series="Retrieval"):
    """Upload every plot in a folder to the tracker."""
    plot_dir = Path(plot_dir)
    for plot_file in plot_dir.glob("*.png"):
        tracker.log_image(name=plot_file.stem, image=plot_file, series=series)

def check_dir(path):
    """Create a folder if it does not exist."""
    os.makedirs(path, exist_ok=True)
    
def generate_plots(runs, output_dir):
    """Write all retrieval plots for a set of runs."""
    plot_overall_metric(runs,"precision_at_k",output_dir)
    plot_overall_metric(runs,"ndcg_at_k",output_dir,)
    for metric in ["precision_at_k","ndcg_at_k",]:
        plot_field_metric(runs,metric,output_dir,)
    plot_map(runs,output_dir)
    plot_mrr(runs,output_dir)
    plot_ap_distribution(runs,output_dir)
    plot_ap_per_field(runs,output_dir)
    plot_ap_heatmap(runs,output_dir)
    plot_rr_histogram(runs,output_dir)
    plot_rr_cdf(runs,output_dir)
    plot_mean_distance_curve(runs,output_dir)
    plot_distance_decay_by_field(runs,output_dir)
    plot_distance_spread(runs,output_dir)
    plot_relevant_vs_nonrelevant(runs,output_dir)
    plot_distance_distribution_by_field(runs,output_dir)
    plot_distance_calibration(runs, output_dir)
    query_disagreement_heatmap(runs, output_dir)
    plot_ap_distribution_by_field(runs,output_dir)
    plot_distance_gap_by_field(runs, output_dir)
    plot_distance_spread_by_field(runs, output_dir)

def main(result_dir, analytics_dir, plots=True):
    """Write retrieval reports (and, with ``plots``, the plots) for one benchmark folder."""
    output_dir = analytics_dir / "plots"
    runs = load_runs(result_dir)
    for run in runs:
        run.retrieval = [q for q in run.retrieval if not (getattr(q, "extra", None) or {}).get("null")]
    if plots:
        check_dir(output_dir)
        generate_plots(runs, output_dir)
    save_metric_summary(runs, analytics_dir / "metric_summary.md",)
    save_overall_report(runs, analytics_dir / "overall_model_comparison.md")
    save_field_report(runs, analytics_dir / "field_breakdown.md")
    save_query_report(runs,analytics_dir / "query_report.md")
    with track_experiment(project_name="EmbeddingAnalysis", task_name="RetrievalAnalytics", tags=["retrieval", "analytics", "semantic",]) as tracker:
        if plots:
            log_plot_directory(tracker, output_dir, series="Retrieval")
        log_report_directory(tracker, analytics_dir)
        for run in runs:
            log_retrieval_metrics(tracker, [run])
            if run.classification:
                log_semantic_classification(tracker,run.classification, run.model_name)
            if run.bias:
                log_semantic_bias(tracker, run.bias, run.model_name)
        tracker.log_text("summary", f"Generated reports for {len(runs)} runs")
    log.info(f"Generated reports for {len(runs)} retrieval runs.")