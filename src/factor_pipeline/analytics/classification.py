"""Markdown reports on zero-shot classification: accuracy per field and model, macro averages and confusion matrices."""

from pathlib import Path
import pickle as pkl
import pandas as pd
import numpy as np
import logging

log = logging.getLogger(__name__)


def load_runs(results_dir):
    """All saved results (``*.pkl``) in a benchmark folder."""

    runs = []

    for path in Path(results_dir).glob("*.pkl"):
        with open(path, "rb") as f:
            runs.append(pkl.load(f))

    return runs

def classification_summary(runs):
    """One row per model and field with accuracy, precision, F1 and support."""
    rows = []
    for run in runs:
        for category, result in run.classification.items():
            rows.append(
                {
                    "Model": run.model_name,
                    "Category": category,
                    "Accuracy": result.accuracy,
                    "Precision": result.precision,
                    "Balanced Accuracy": getattr(result, "balanced_accuracy", None),
                    "F1": result.f1,
                    "Support": result.support,
                }
            )
    return pd.DataFrame(rows)

def model_macro_summary(runs):
    """Macro averages over fields per model."""
    rows = []
    for run in runs:
        metrics = list(run.classification.values())
        rows.append(
            {
                "Model": run.model_name,
                "Macro Accuracy":np.mean([m.accuracy for m in metrics]),
                "Macro Precision":np.mean([m.precision for m in metrics]),
                "Macro Balanced Accuracy":np.mean([getattr(m, "balanced_accuracy", None) or 0.0 for m in metrics]),
                "Macro F1":np.mean([m.f1 for m in metrics]),
            }
        )
    return pd.DataFrame(rows)

def category_ranking(run):
    """Fields of one run ordered by accuracy."""
    rows = []
    for category, result in run.classification.items():
        rows.append(
            {
                "Category": category,
                "Accuracy": result.accuracy,
                "Precision": result.precision,
                "Balanced Accuracy": getattr(result, "balanced_accuracy", None),
                "F1": result.f1,
            }
        )
    return pd.DataFrame(rows).sort_values("F1",ascending=False)


def confusion_matrix_report(run):
    """Confusion matrix of every field of one run, as Markdown."""
    sections = []
    for category, result in run.classification.items():
        cm_df = pd.DataFrame(
            result.confusion_matrix,
            index=result.labels,
            columns=result.labels,
        )
        sections.append(f"## {category}")
        sections.append(cm_df.to_markdown())
    return sections

def df_to_md(df):
    """DataFrame as a Markdown table."""
    return df.to_markdown(index=False,floatfmt=".3f",)


def save_model_summary(runs,output_file,):
    """Write the per-model summary."""
    macro_df = model_macro_summary(runs)
    cat_df = classification_summary(runs)
    md = [
        "# Semantic Classification Benchmark",
        "## Macro Model Comparison",
        df_to_md(macro_df),
        "## Per Category Results",
        df_to_md(cat_df),]
    with open(output_file, "w") as f:
        f.write("\n\n".join(md))
        
def save_category_report(runs,output_file,):
    """Write per-field results for every model."""
    sections = ["# Semantic Category Breakdown"]
    for run in runs:
        sections.append(f"## {run.model_name}")
        sections.append(df_to_md(category_ranking(run)))
    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))
        
def save_confusion_report(runs,output_file,):
    """Write confusion matrices for every model."""
    sections = ["# Confusion Matrices"]
    for run in runs:
        sections.append(f"# {run.model_name}")
        sections.extend(confusion_matrix_report(run))
    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))
        
def main(result_dir, analytics_dir):
    """Write all classification reports for one benchmark folder."""
    runs = load_runs(result_dir)
    save_model_summary(runs,analytics_dir / "semantic_summary.md")
    save_category_report(runs,analytics_dir / "semantic_categories.md")
    save_confusion_report(runs,analytics_dir / "semantic_confusions.md")
    log.info(f"Generated reports for {len(runs)} runs.")
