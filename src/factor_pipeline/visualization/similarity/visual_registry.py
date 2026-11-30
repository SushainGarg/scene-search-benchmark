"""Registry of similarity plots and the context they draw from.

Each plot declares the data it needs (neighbour graph, query results, metrics); ``VisualContext`` builds
that data once from the saved artefacts, and only plots whose requirements are met are drawn.
"""

from dataclasses import dataclass
from typing import Callable, List
import factor_pipeline.visualization.utils as utils
from pathlib import Path
import numpy as np
from tqdm import tqdm


@dataclass
class PlotTask:
    """A registered plot: name, function and required data types."""
    name: str
    func: Callable
    requirements: List[str]


class VisualRegistry:
    """Holds the registered plots."""
    def __init__(self):
        self.tasks: List[PlotTask] = []
        
    def add_plot(self, name, requirements: List[str]):
        """Decorator that registers a plot function with its data requirements."""
        def decorator(func):
            self.tasks.append(PlotTask(name, func, requirements))
            return func
        return decorator

class VisualContext:
    """Lazily builds the data plots need (neighbour graph, query results) from the saved artefacts."""
    def __init__(self, artefacts, img_root):
        self.raw = artefacts
        self.img_root = img_root
        self._cache = {}
        
        self._providers = {
            "graph": self._build_graph,
            "query_results": self._build_query_results
        }
        
    def get(self, data_type: str):
        """Data of one type, built on first request."""
        if data_type in self._cache:
            return self._cache[data_type]
        if data_type in self.raw:
            return self.raw[data_type]
        if data_type in self._providers:
            self._cache[data_type] = self._providers[data_type]()
            return self._cache[data_type]
        return None
    
    def _build_graph(self):
        """kNN graph from the stored neighbour indexes."""
        return utils.sort_ind_pairs(self.raw)

    def _build_query_results(self):
        """Query results with image paths."""
        query_data = self.raw.get("knn")
        
        if query_data is None:
                return None
        
        # results = []
        

        # for i in range(len(query_data["distances"])):
        #     results.append({
        #         "query_idx": i,
        #         "query_embedding": query_data["query_embeddings"][i],
        #         "query_data": query_data["query_inputs"][i],
        #         "distances": query_data["distances"][i],
        #         "indexes": query_data["indexes"][i],
        #         "images": query_data["images"][i],
        #     })

        return query_data



registry = VisualRegistry()
query_registry = VisualRegistry()

@registry.add_plot(name="KNN Graph", requirements=['graph', 'duplicates', 'k_graph'])
def plot_distance_knn(ctx: VisualContext, save_path: Path):
    """Distance-by-rank curve of the neighbour graph."""

    G, img_paths, node_set = ctx.get("graph")
    
    utils.plot_knn_graph(G, save_path, node_set)
    utils.plot_similar_imgs(ctx, img_paths, save_path)

@registry.add_plot(name="Symmtery Analysis", requirements=['rank_symmetry', "knn"])
def plot_symmetry_rank(
    ctx: VisualContext,
    save_path
):
    """Rank-symmetry distribution and extreme examples."""
    rs = ctx.get("rank_symmetry")
    knn = ctx.get("knn")
    
    if not rs or not knn:
        return
    
    rs_diff = rs['diff']
    rs_mat = rs['data']
    nn_dist = knn['distances'][:, 1]
    neighbors = knn['indexes']
    idx_to_img = knn['images']
    
    row_mean = rs_mat.mean(axis=1)
    N, _ = neighbors.shape
    counts = np.bincount(neighbors.flatten(), minlength=N)
    
    utils.plot_dist_metric(
        counts,
        row_mean,
        "In-degree (hubness)",
        "Mean Symmetery",
        "Hubness vs Symmetery",
        "degree_vs_symmetery.png",
        5,
        0.4,
        save_path
    )
    utils.plot_dist_metric(
        nn_dist,
        row_mean,
        "NN Distance",
        "Mean Symmetery",
        "Dist vs Symmetery",
        "dist_v_sym.png",
        5,
        0.4,
        save_path
    )
    utils.plot_dist_rank_curve(
        rs_mat,
        "Neighbor Rank",
        "Mean Symmetery",
        "Symmetery Rank Decay Curve",
        "symmetery_rank_decay.png",
        1,
        save_path
    )
    utils.plot_dist_hist(
        rs_mat.flatten(),
        "Symetery Score",
        "Count",
        "Mututal Vs One Way Symmetery Distribution(Pair wise)",
        "symmeter_pairwise_hist.png",
        0.8,
        50,
        save_path
    )
    utils.plot_dist_hist(
        row_mean,
        "Symetery Score",
        "Count",
        "Mututal Vs One Way Symmetery Distribution(Row wise)",
        "symmeter_rowise_hist.png",
        0.8,
        50,
        save_path
    )
    utils.plot_metric_heatmap(
        rs_mat[np.argsort(row_mean)[:50]],
        "Neighbor Rank",
        "Low-Symmetery Nodes",
        "Low Symmetery Heatmap",
        "low_symmetery_heatmap.png",
        "Symmetery",
        save_path,
    )
    utils.plot_dist_hist(
        rs_diff,
        "|r_ij - r_ji|",
        "Count",
        "Rank Difference Distribution",
        "rank_diff_hist.png",
        1,
        20,
        save_path
    )
    utils.plot_metric_extremes(
        ctx,
        "symmetry",
        row_mean,
        idx_to_img,
        save_path,
        k=8
    )

@registry.add_plot(name="Composite Plots", requirements=['overlap', 'rank_symmetry'])
def composite_plots(
    ctx: VisualContext,
    save_path: Path
):
    """Combined overview of the neighbour-graph metrics."""
    rs_mat = ctx.get("rank_symmetry")['data']
    ov_mat = ctx.get("overlap")['data']

    sym_rmean, ov_rmean = rs_mat.mean(axis=1), ov_mat.mean(axis=1)
    utils.plot_dist_metric(
        sym_rmean,
        ov_rmean,
        "Mean Symmetery",
        "Mean OVerlap",
        "Symmetery vs Overlap",
        "sym_v_overlap.png",
        5,
        0.4,
        save_path
    )

@registry.add_plot(name="Overlap Analysis", requirements=['overlap', "knn"])
def plot_overlap(
    ctx: VisualContext,
    save_path
):
    """Neighbourhood-overlap distribution and extreme examples."""
    ov_mat = ctx.get("overlap")['data']
    knn = ctx.get("knn")
    nn_dist = knn['distances'][:, 1]
    idx_to_img = knn['images']
    
    row_mean = ov_mat.mean(axis=1)
    
    utils.plot_dist_hist(
        row_mean,
        "Mean Neighborhood Overlap",
        "Count",
        "Global Overlap Distribution",
        "overlap_hist.png",
        0.8,
        50,
        save_path
    )
    utils.plot_dist_rank_curve(
        ov_mat,
        "Neighbor Rank",
        "Mean Overlap",
        "Neighborhood Rank Decay",
        "overlap_rank_decay.png",
        1,
        save_path
    )
    utils.plot_metric_extremes(
        ctx,
        "overlap",
        row_mean,
        idx_to_img,
        save_path,
        k=16
    )
    utils.plot_dist_metric(
        nn_dist,
        row_mean,
        "Nearest Neighbor Distance",
        "Mean Overlap",
        "Distance Vs Structure Consistency",
        "dist_vs_overlap.png",
        5,
        0.4,
        save_path
    )
    utils.plot_metric_heatmap(
        ov_mat,
        "Neighbor_rank",
        "Samples_points",
        "Overlap Heatmap",
        "overlap_heatmap.png",
        "Overlap Value",
        save_path
    )

@query_registry.add_plot(name="Query Retieval", requirements=["knn"])
def plot_query_gallery(
    ctx,
    save_path
):
    """Image galleries of the top results per query."""
    
    queries = ctx.get("query_results")
    for query in tqdm(
        queries,
        desc="Generatin Query Galleries"
    ):
        utils.plot_query_results(
            query.query_idx,
            query.query_data,
            query.distances,
            query.paths,
            save_path,
            ctx,
            max_imgs=25,
        )

@query_registry.add_plot( name="Query Distance Curve", requirements=["knn"])
def plot_query_distances(
    ctx,
    save_path
):
    
    # dists,
    # x_lab,
    # y_lab,
    # title,
    # fname,
    # std_interval,
    # save_path
    """Distance-by-rank curves of the query results."""
    queries = ctx.get("query_results")
    for idx, query in tqdm(
        enumerate(queries),
        total=len(queries),
        desc="Generating Distance Curves"
    ):
        query_save = utils.sanitise_query(query.query_data)
        utils.plot_dist_rank_curve(
            query.distances,
            "query Simialrity Rank",
            "Distance",
            "Query distance curve",
            f"query_distance_curve_{query_save}.png",
            1,
            save_path
        )
