"""Markdown reports on zero-shot classification bias: per-class accuracy, prediction distributions and the
most common confusions, per model and field.
"""

# semantic_bias_analytics.py

from pathlib import Path
import pickle as pkl
import numpy as np
import pandas as pd
import logging

log = logging.getLogger(__name__)


def load_runs(results_dir):
    """All saved results (``*.pkl``) in a benchmark folder."""
    runs = []
    for path in Path(results_dir).glob("*.pkl"):
        with open(path, "rb") as f:
            runs.append(pkl.load(f))

    return runs


def df_to_md(df):
    """DataFrame as a Markdown table."""
    return df.to_markdown(index=False,floatfmt=".3f")
# ------------------------------------------------------------------
# MODEL LEVEL
# ------------------------------------------------------------------
def model_bias_summary(runs):
    """Per model: mean and spread of per-field mean class accuracy, and the best and worst field."""
    rows = []
    for run in runs:
        cat_macro_accs = []
        for result in run.bias.values():
            cat_macro_accs.append(np.mean(list(result.class_accuracy.values())))
        best_cat = max(run.bias,key=lambda c: np.mean(list(run.bias[c].class_accuracy.values())))
        worst_cat = min(run.bias,key=lambda c: np.mean(list(run.bias[c].class_accuracy.values())))
        rows.append(
            {
                "Model": run.model_name,
                "Mean Category Accuracy":np.mean(cat_macro_accs),
                "Std Category Accuracy":np.std(cat_macro_accs),
                "Best Category":best_cat,
                "Worst Category":worst_cat,
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# CATEGORY LEVEL
# ------------------------------------------------------------------

def build_category_summary(run):
    """Per field of one run: class-accuracy statistics."""
    rows = []
    for category, result in run.bias.items():
        accs = list(result.class_accuracy.values())
        supports = [result.class_support.get(cls,0) for cls in result.class_accuracy]
        rows.append(
            {
                "Category": category,
                "Macro Accuracy":np.mean(accs),
                "Weighted Accuracy":np.average(accs,weights=supports),
                "Best Class":max(result.class_accuracy,key=result.class_accuracy.get),
                "Worst Class":min(result.class_accuracy,key=result.class_accuracy.get),
                "Num Classes":len(result.class_accuracy),
            }
        )
    return (pd.DataFrame(rows).sort_values("Macro Accuracy",ascending=False))
# ------------------------------------------------------------------
# PER CLASS ACCURACY
# ------------------------------------------------------------------
def build_class_accuracy_table(run):
    """Per class of one run: accuracy and support."""
    rows = []
    for category, result in run.bias.items():
        for cls, acc in (result.class_accuracy.items()):
            rows.append(
                {
                    "Category": category,
                    "Class": cls,
                    "Accuracy": acc,
                    "Support":result.class_support.get(cls,0)
                }
            )
    return (pd.DataFrame(rows).sort_values("Accuracy",ascending=False))
# ------------------------------------------------------------------
# PREDICTION DISTRIBUTION
# ------------------------------------------------------------------
def build_prediction_distribution_report(run):
    """Per field of one run: how often each class is predicted compared with how often it occurs."""

    sections = []
    for category, result in run.bias.items():
        sections.append(f"## {category}")
        rows = []
        for dist_type, dist in result.prediction_distribution.items():
            sections.append(f"### {dist_type}")
            rows.clear()
            if hasattr(dist, "items"):
                for label, frac in dist.items():
                    rows.append({"Label": label, "Distribution": frac})
            else:
                rows.append({"Label": dist_type, "Distribution": frac})
            df = pd.DataFrame(rows).sort_values(by="Distribution", ascending=False)
            sections.append(df.to_markdown(index=False,floatfmt=".3f"))
    return sections


# ------------------------------------------------------------------
# TOP CONFUSIONS
# ------------------------------------------------------------------

def build_confusion_report(run):
    """Per field of one run: the most frequent (true, predicted) confusions."""
    sections = []
    for category, result in run.bias.items():
        sections.append(f"## {category}")
        rows = []
        conf_pairs = result.confusion_pairs['top_confusions']
        for pair, count in (conf_pairs.items()):
            rows.append({"Confusion": pair,"Count": count,})
        if rows:
            rows = sorted(rows,key=lambda x: x["Count"],reverse=True)
            sections.append(pd.DataFrame(rows).to_markdown(index=False))
    return sections

# ------------------------------------------------------------------
# SAVE REPORTS
# ------------------------------------------------------------------

def save_bias_summary(runs,output_file):
    """Write the per-model bias summary."""
    summary_df = model_bias_summary(runs)
    sections = ["# Semantic Bias Summary",df_to_md(summary_df),]

    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))

def save_category_report(runs,output_file):
    """Write the per-field breakdown for every model."""
    sections = ["# Category Bias Breakdown"]
    for run in runs:
        sections.append(f"## {run.model_name}")
        sections.append(df_to_md(build_category_summary(run)))
    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))


def save_class_accuracy_report(runs,output_file):
    """Write per-class accuracy for every model."""
    sections = ["# Per-Class Accuracy"]
    for run in runs:
        sections.append(f"## {run.model_name}")
        sections.append(df_to_md(build_class_accuracy_table(run)))
    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))


def save_prediction_distribution_report(runs,output_file):
    """Write predicted vs actual class frequencies for every model."""
    sections = ["# Prediction Distribution"]

    for run in runs:
        sections.append(f"# {run.model_name}")
        sections.extend(build_prediction_distribution_report(run))

    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))


def save_confusion_report(runs,output_file):
    """Write the top confusions for every model."""
    sections = ["# Semantic Confusions"]
    for run in runs:
        sections.append(f"# {run.model_name}")
        sections.extend(build_confusion_report(run))

    with open(output_file, "w") as f:
        f.write("\n\n".join(sections))


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main(result_dir, analytics_dir):
    """Write all bias reports for one benchmark folder."""
    runs = load_runs(result_dir)
    save_bias_summary(runs,analytics_dir / "semantic_bias_summary.md")
    save_category_report(runs,analytics_dir / "semantic_category_bias.md")
    save_class_accuracy_report(runs, analytics_dir / "semantic_class_accuracy.md")
    save_prediction_distribution_report(runs,analytics_dir / "semantic_prediction_distribution.md")
    save_confusion_report(runs,analytics_dir / "semantic_confusions.md")
    log.info(f"Generated reports for {len(runs)} runs.")