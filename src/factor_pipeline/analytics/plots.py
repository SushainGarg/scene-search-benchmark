"""Plots and tables for retrieval results: metric curves over k, AP / RR distributions, per-field breakdowns,
similarity-score curves and calibration, and best / worst queries.
"""

from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def group_queries_by_field(run):
    """Queries of a run grouped by the fields they filter on."""
    field_map = defaultdict(list)
    for q in run.retrieval:
        for field in q.query_fields:
            field_map[field].append(q)
    return field_map

def build_field_map(retrieval):
    """Queries grouped by the fields they filter on."""
    field_map = defaultdict(list)
    for q in retrieval:
        for field in q.query_fields:
            field_map[field].append(q)
    return field_map

def aggregate_metric_curve(queries,metric_name,):
    """
    metric_name:
        precision_at_k
        recall_at_k
        ndcg_at_k
    """
    ks = sorted(getattr(queries[0],metric_name).keys())
    vals = []
    for k in ks:
        metric_vals = []
        for q in queries:
            metric_dict = getattr(q,metric_name)
            if k in metric_dict:
                metric_vals.append(metric_dict[k])
        vals.append(np.mean(metric_vals))
    return ks, vals


def plot_field_metric(runs,metric_name,save_dir,):

    # discover fields
    """Metric curve over k for every field, one line per model."""
    field_set = set()
    for run in runs:
        for q in run.retrieval:
            field_set.update(q.query_fields)
    for field in sorted(field_set):
        plt.figure(figsize=(8, 5))
        for run in runs:
            field_queries = [q for q in run.retrieval if field in q.query_fields]
            if not field_queries:
                continue
            ks, vals = aggregate_metric_curve(field_queries,metric_name)

            plt.plot(ks,vals,marker="o",label=run.model_name,)
        plt.xlabel("K")
        plt.ylabel(metric_name)
        plt.title(f"{metric_name} - {field}")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{metric_name}_{field}.png")
        plt.close()
        
def plot_overall_metric(runs,metric_name,save_dir):
    """Mean metric over k (P@k, nDCG@k), one line per model."""
    plt.figure(figsize=(8, 5))
    for run in runs:
        ks, vals = aggregate_metric_curve(run.retrieval,metric_name,)
        plt.plot(ks,vals,marker="o",label=run.model_name,)

    plt.xlabel("K")
    plt.ylabel(metric_name)
    plt.title(f"Overall {metric_name}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/overall_{metric_name}.png")
    plt.close()
    
    
def plot_map(runs,save_dir,):
    """Bar chart of mAP per model."""
    labels = []
    vals = []
    for run in runs:
        labels.append(run.model_name)
        vals.append(np.mean([q.average_precision for q in run.retrieval]))
    plt.figure(figsize=(8, 5))
    plt.bar(labels,vals,)
    plt.ylabel("mAP")
    plt.title("Mean Average Precision")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/map_comparison.png")
    plt.close()
    
def plot_mrr(runs,save_dir,):
    """Bar chart of MRR per model."""
    labels = []
    vals = []
    for run in runs:
        labels.append(run.model_name)

        vals.append(np.mean([q.reciprocal_rank for q in run.retrieval]))
    plt.figure(figsize=(8, 5))
    plt.bar(labels,vals)
    plt.ylabel("MRR")
    plt.title("Mean Reciprocal Rank")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/mrr_comparison.png")
    plt.close()
    

def plot_ap_distribution(runs,save_dir):
    """Distribution of per-query AP per model."""
    rows = []
    for run in runs:
        for q in run.retrieval:
            rows.append({"Model": run.model_name,"AP": q.average_precision,})
    df = pd.DataFrame(rows)
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df,x="Model",y="AP")
    plt.title("Average Precision Distribution")
    plt.ylabel("Average Precision")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/ap_distribution.png")
    plt.close()
    
def plot_ap_per_field(runs,save_dir):
    """Mean AP per field and model."""
    rows = []
    for run in runs:
        field_map = build_field_map(run.retrieval)
        for field, queries in field_map.items():
            rows.append({"Model": run.model_name,"Field": field,"AP": np.mean([q.average_precision for q in queries])})
    df = pd.DataFrame(rows)
    plt.figure(figsize=(14, 6))
    sns.barplot(data=df,x="Field",y="AP",hue="Model")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/ap_per_field.png")
    plt.close()
    
def plot_ap_heatmap(runs,save_dir):
    """Heatmap of mean AP, fields x models."""
    rows = []
    for run in runs:
        field_map = build_field_map(run.retrieval)
        for field, queries in field_map.items():
            rows.append({"Model": run.model_name, "Field": field, "AP": np.mean([q.average_precision for q in queries])})
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="Field",columns="Model",values="AP",)
    plt.figure(figsize=(10, 8))
    sns.heatmap(pivot,annot=True,fmt=".3f",cmap="viridis",)
    plt.title("Average Precision Heatmap")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/ap_heatmap.png")
    plt.close()
    
def plot_rr_histogram(runs,save_dir):
    """Histogram of reciprocal ranks per model."""
    plt.figure(figsize=(10, 6))
    for run in runs:
        sns.histplot( [q.reciprocal_rank for q in run.retrieval], stat="density", alpha=0.4, label=run.model_name)
    plt.legend()
    plt.xlabel("Reciprocal Rank")
    plt.ylabel("Density")
    plt.title("Reciprocal Rank Distribution")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/rr_distribution.png")
    plt.close()
    
def plot_rr_cdf(runs,save_dir):
    """Cumulative distribution of reciprocal ranks per model."""
    plt.figure(figsize=(10, 6))
    for run in runs:
        vals = np.sort([q.reciprocal_rank for q in run.retrieval])
        cdf = (np.arange(len(vals)) + 1) / len(vals)
        plt.plot(vals,cdf,label=run.model_name,)
    plt.legend()
    plt.xlabel("Reciprocal Rank")
    plt.ylabel("CDF")
    plt.title("Reciprocal Rank CDF")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/rr_cdf.png")
    plt.close()
    
def _mean_by_rank(rows):
    """Mean over queries at each rank of variable-length score lists (shorter lists padded with NaN)."""
    rows = [r for r in rows if r]
    if not rows:
        return np.array([])
    out = np.full((len(rows), max(map(len, rows))), np.nan)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return np.nanmean(out, axis=0)

def plot_mean_distance_curve(runs,save_dir):
    """Mean similarity score by rank, one line per model."""
    plt.figure(figsize=(10, 6))
    for run in runs:
        mean_dist = _mean_by_rank([q.full_distances for q in run.retrieval])
        ks = np.arange(1,len(mean_dist) + 1,)
        plt.plot(ks,mean_dist,marker="o",label=run.model_name,)
    plt.legend()
    plt.xlabel("Rank")
    plt.ylabel("Distance")
    plt.title("Mean Top-K Distance Curve")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/distance_curve.png")
    plt.close()
    
def plot_distance_decay_by_field(runs,save_dir):
    """Mean score by rank for each field."""
    all_fields = set()
    for run in runs:
        for q in run.retrieval:
            all_fields.update(q.query_fields)
    for field in sorted(all_fields):
        plt.figure(figsize=(10, 6))
        for run in runs:
            queries = [q for q in run.retrieval if field in q.query_fields]
            if not queries:
                continue
            mean_dist = _mean_by_rank([q.full_distances for q in queries])

            ks = np.arange(1, len(mean_dist) + 1,)
            plt.plot(ks, mean_dist, marker="o", label=run.model_name)
        plt.legend()
        plt.title(f"Distance Decay - {field}")
        plt.xlabel("Rank")
        plt.ylabel("Distance")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/distance_decay_{field}.png")
        plt.close()
        
def plot_distance_spread(runs,save_dir):
    """Spread between the first and last retrieved score per query."""
    rows = []
    for run in runs:
        for q in run.retrieval:
            rows.append({"Model": run.model_name, "Spread": np.std(q.full_distances)})
    df = pd.DataFrame(rows)
    plt.figure(figsize=(10, 6))
    sns.violinplot(data=df,x="Model",y="Spread",inner="quartile")
    plt.title("Top-K Distance Spread")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/distance_spread.png")
    plt.close()
    
def plot_relevant_vs_nonrelevant(runs,save_dir):
    """Score distributions of relevant and non-relevant retrieved items."""
    rows = []
    for run in runs:
        for q in run.retrieval:
            for match, dist in zip(q.matches, q.full_distances):
                rows.append({"Model": run.model_name, "Type": "Relevant" if match else "NonRelevant", "Distance": dist})

    df = pd.DataFrame(rows)
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="Model", y="Distance",hue="Type",)
    plt.title("Relevant vs Non-Relevant Distances")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/relevant_nonrelevant_distance.png")
    plt.close()
    
def plot_distance_distribution_by_field(runs, save_dir):
    """Score distributions per field."""
    rows = []
    for run in runs:
        for q in run.retrieval:
            for field in q.query_fields:
                rows.extend(
                    [{"Model": run.model_name, "Field": field, "Distance": d} for d in q.full_distances])

    df = pd.DataFrame(rows)
    for field in sorted(df["Field"].unique()):
        sub = df[df["Field"] == field]
        plt.figure(figsize=(10, 6))
        sns.kdeplot(data=sub,x="Distance",hue="Model", fill=True)
        plt.title(f"Distance Distribution - {field}")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/distance_distribution_{field}.png")
        plt.close()
        
def plot_distance_calibration(runs, save_dir, n_bins=20):
    """Share of relevant results per score bin: is a higher score more often correct?"""
    plt.figure(figsize=(10, 6))
    for run in runs:
        distances = []
        relevances = []
        for q in run.retrieval:
            for dist, match in zip(q.full_distances, q.matches):
                distances.append(dist)
                relevances.append(int(match))
        distances = np.asarray(distances)
        relevances = np.asarray(relevances)
        bins = np.linspace(distances.min(), distances.max(), n_bins + 1)
        bin_centres = []
        relevance_rates = []
        for i in range(len(bins) - 1):
            mask = ((distances >= bins[i]) & (distances < bins[i + 1]))
            if mask.sum() == 0:
                continue
            bin_centres.append((bins[i] + bins[i + 1]) / 2)
            relevance_rates.append(relevances[mask].mean())

        plt.plot(bin_centres,relevance_rates,marker="o",label=run.model_name,)

    plt.xlabel("Distance")
    plt.ylabel("P(Relevant)")
    plt.title("Distance Calibration Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/distance_calibration.png")
    plt.close()
    
def worst_queries_table(run, n=20):
    """The ``n`` queries with the lowest AP."""
    rows = []
    for q in run.retrieval:
        rows.append(
            {
                "query": q.query,
                "field": ",".join(q.query_fields),
                "ap": q.average_precision,
                "mrr": q.reciprocal_rank,
            }
        )
    return (pd.DataFrame(rows).sort_values("ap", ascending=True).head(n))

def best_queries_table(run, n=20):
    """The ``n`` queries with the highest AP."""
    rows = []
    for q in run.retrieval:
        rows.append(
            {
                "query": q.query,
                "field": ",".join(q.query_fields),
                "ap": q.average_precision,
                "mrr": q.reciprocal_rank,
            }
        )

    return (pd.DataFrame(rows).sort_values( "ap", ascending=False).head(n))

def query_disagreement_heatmap(runs, save_dir):
    """AP of every query for every model, to see where models disagree."""
    rows = []
    query_set = sorted(
        {
            q.query
            for run in runs
            for q in run.retrieval
        }
    )
    for query in query_set:
        row = {"Query": query}
        for run in runs:
            q = next(x for x in run.retrieval if x.query == query)
            row[run.model_name] = (q.average_precision)
        rows.append(row)
    df = pd.DataFrame(rows)
    pivot = (df.set_index("Query"))
    plt.figure(figsize=(12, 12))
    sns.heatmap(pivot,cmap="viridis", annot=False)
    plt.title("Query-Level AP Heatmap")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/query_ap_heatmap.png")
    plt.close()
    return df

def plot_ap_distribution_by_field(runs, save_dir):
    """AP distributions per field and model."""
    rows = []
    for run in runs:
        for q in run.retrieval:
            for field in q.query_fields:
                rows.append(
                    {
                        "Model": run.model_name,
                        "Field": field,
                        "AP": q.average_precision,
                    }
                )
    df = pd.DataFrame(rows)
    for field in sorted(df.Field.unique()):
        plt.figure(figsize=(10, 6))
        sns.violinplot(data=df[df.Field == field], x="Model", y="AP", inner="quartile")
        plt.title(f"AP Distribution - {field}")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/ap_distribution_{field}.png")
        plt.close()
        
def plot_distance_gap_by_field(runs, save_dir):
    """Score gap between relevant and non-relevant results per field."""
    rows = []
    for run in runs:
        for field in sorted({f for q in run.retrieval for f in q.query_fields}):
            pos = []
            neg = []
            queries = [q for q in run.retrieval if field in q.query_fields]
            for q in queries:
                for d, m in zip(q.full_distances, q.matches):
                    if m: pos.append(d)
                    else: neg.append(d)
            if len(pos) == 0 or len(neg) == 0:
                continue
            gap = (np.mean(neg) - np.mean(pos))
            rows.append(
                {
                    "Model": run.model_name,
                    "Field": field,
                    "Gap": gap,
                }
            )
    df = pd.DataFrame(rows)
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=df, x="Field", y="Gap", hue="Model")
    plt.xticks(rotation=45)
    plt.ylabel("Mean Negative Distance - Mean Positive Distance")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/distance_gap_by_field.png")
    plt.close()
    
def plot_distance_spread_by_field(runs,save_dir):
    """Score spread per field."""
    rows = []
    for run in runs:
        for q in run.retrieval:
            spread = np.std(q.full_distances)
            for field in q.query_fields:
                rows.append(
                    {
                        "Model": run.model_name,
                        "Field": field,
                        "Spread": spread,
                    }
                )
    df = pd.DataFrame(rows)
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=df, x="Field", y="Spread", hue="Model" )
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/distance_spread_by_field.png")
    plt.close()
    
# def plot_relevant_nonrelevant_by_field(runs, save_dir):
#     for field in sorted({f for run in runs for q in run.retrieval for f in q.query_fields}):
#         rows = []
#         for run in runs:
#             for q in run.retrieval:
#                 if field not in q.query_fields:
#                     continue
#                 for d, m in zip(q.full_distances, q.matches):
#                     rows.append({ "Model": run.model_name, "Type": "Relevant" if m else "NonRelevant", "Distance": d})

#         df = pd.DataFrame(rows)
#         plt.figure(figsize=(12,6))
#         sns.boxplot(data=df, x="Model", y="Distance" , hue = "Type")
#         plt.title(field)
#         plt.tight_layout()
#         plt.savefig(f"{save_dir}/{field}_rel_nonRel_dist.png")
#         plt.close()

def build_query_difficulty_ranking(runs):
    """Queries ranked by mean AP over models (hardest first)."""
    rows = []
    for run in runs:
        for q in run.retrieval:
            rows.append(
                {
                    "Query": q.query,
                    "Field": ",".join(q.query_fields),
                    "AP": q.average_precision,
                    "MRR": q.reciprocal_rank,
                }
            )
    return (pd.DataFrame(rows).sort_values("AP",ascending=True))

#  rows.append({"Model": run.model_name, "Type": "Relevant" if match else "NonRelevant", "Distance": dist})