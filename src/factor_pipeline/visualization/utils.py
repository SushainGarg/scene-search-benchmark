"""Plot helpers shared by the similarity visualisers: distance curves and histograms, metric heatmaps, kNN
graphs and image grids of query results.
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
from tqdm import tqdm
import os
from factor_pipeline.core.loaders import load
from factor_pipeline.core.types import SensorRef
import logging

log = logging.getLogger(__name__)

def plot_metric_extremes(
    ctx,
    metric_name,
    scores,
    index_to_sample,
    save_path,
    k: int = 20
):
    """Image grids of the ``k`` items with the highest and lowest score of a metric."""
    sorted_idx = np.argsort(scores)
    bottom_k = sorted_idx[:k]
    top_k = sorted_idx[-k:]
    
    log.info(f"[{metric_name}] Top-K indices: {top_k}")
    log.info(f"[{metric_name}] Bottom-K indices: {bottom_k}")
    
    def save_grid(inds, tag):
        fig, axes = plt.subplots(1, len(inds), figsize=(len(inds)*3, 3))
        if len(inds) == 1:
            axes = [axes]
        
        for i, idx in enumerate(inds):
            path = index_to_sample[idx]
            img = load_img(ctx, path)
            axes[i].imshow(img)
            axes[i].set_title(f"{idx}\n{scores[idx]:.3f}")
            axes[i].axis("off")
        plt.tight_layout()
        fname = save_path / f"{tag}.png"
        plt.savefig(fname, dpi=400)
        plt.close(fig)
    save_grid(top_k, "top_k")
    save_grid(bottom_k, "bottom_k")

def plot_dist_metric(
    
    dists,
    metric_mean,
    xlab, ylab,
    title,
    fname,
    s,
    alpha,
    save_path
):
    """Scatter of a per-item metric against distance, with its mean."""
    plt.figure(figsize=(6, 4))
    plt.scatter(dists, metric_mean, s=s, alpha=alpha)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title)
    plt.tight_layout()
    out = Path(save_path) / fname
    plt.savefig(out)
    plt.close()
    
def plot_metric_heatmap(
    
    metric_mat,
    xlab,
    ylab,
    title,
    fname,
    cbar_lab,
    save_path,
    sample_size=100,
    rand = True
):
    """Heatmap of a metric matrix, on a random or leading sample of items."""
    N = metric_mat.shape[0]
    if rand is True:
        idx = np.random.choice(N, min(sample_size, N), replace=False)
    else:
        idx = np.argsort(metric_mat.mean(axis=1))[:min(sample_size, N)]
    samples = metric_mat[idx]
    plt.figure(figsize=(6, 4))
    plt.imshow(samples, aspect='auto', cmap="viridis")
    plt.colorbar(label=cbar_lab)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title)
    plt.tight_layout()
    out = save_path / fname
    plt.savefig(out)
    plt.close()


def sort_ind_pairs(artefacts):
    """Neighbour pairs sorted by distance."""
    knn = artefacts.get('knn')
    dups = artefacts.get('duplicates')
    k_graph = artefacts.get('k_graph')
    inds = knn['indexes']
    dists = knn['distances']
    dup_nodes = dups.get("duplicate_indices")
    dup_samples = np.asarray(dups.get("duplicate_samples"), dtype=object)
    if len(dup_nodes) == 0:
        log.info("No duplicate-suspect nodes found.")
        return
    node_set = list(dup_nodes)
    G = nx.Graph()        
    match_indxs: set = set()
    path_match: dict = {}
    for i, k in tqdm(enumerate(node_set), desc="processing graph node",
                     total=len(node_set)):
        path_match[dup_samples[i, 0]] = []
        for rank, j in enumerate(inds[k, 0:k_graph + 1], start=0):
            if j == k or (j, k) in match_indxs:
                continue
            w = 1 if dists[k, rank] == 0 else 1 + dists[k, rank]
            pth = dup_samples[i, rank]
            log.debug(f"dists for ({k} , {j}) similarity rank: \
                {rank} = {dists[k, rank]}\
                    edge_weight: {w} img_path: {pth}")
            G.add_edge(k, j, rank=rank, weight=2*w)
            match_indxs.add((k, j))
            path_match[dup_samples[i, 0]].append(pth)
    return G, path_match, node_set

def plot_knn_graph( G, save_path, node_set):
    """Draw a kNN graph for a subset of nodes."""
    edge_ranks = [G[u][v]['rank'] for u, v in G.edges()]
    unique_ranks = sorted(set(edge_ranks))
    rank_to_color = {r: i for i, r in enumerate(unique_ranks)}
    edge_cols = [rank_to_color[G[u][v]['rank']] for u, v in G.edges()]
    edge_labels = {(u, v): d['rank'] for u, v, d in G.edges(data=True)}
    fig, ax = plt.subplots(figsize=(8, 8))
    pos = nx.spring_layout(G, seed=23)
    nx.draw(
        G, pos, ax=ax, node_size=50,
        node_color="lightgray", alpha=0.9, edge_color=edge_cols,
        edge_cmap=plt.cm.tab10, width=1.5)
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels,
        font_size=2, ax=ax, rotate=True)
    nx.draw_networkx_labels(
        G, pos, labels={n: str(n) for n in G.nodes() if n in node_set},
        font_size=2, ax=ax)
    ax.set_title("knn Duplicate Neighborhoods (local kNN)")
    out_file = os.path.join(save_path, "duplicate_knn_graph.png")
    fig.savefig(out_file, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved graph to {out_file}")
    
def plot_similar_imgs(ctx, img_paths: dict, save_path):
    """Grid of images that are close to each other."""
    for idx, (k, v) in enumerate(img_paths.items()):
        num_cols = len(v) + 1
        fig, axes = plt.subplots(1, num_cols, figsize=(num_cols*4, 4))
        if num_cols == 1:
            axes = [axes]
        img_k = load_img(ctx, k)
        axes[0].imshow(img_k)
        axes[0].set_title("Key (Target)")
        axes[0].axis('off')
        for i, val in enumerate(v):
            img_v = load_img(ctx, val)
            axes[i+1].imshow(img_v)
            axes[i+1].set_title(f"Duplicate Rank {i+1}")
            axes[i+1].axis('off')
        save_pth = os.path.join(save_path, f"comparison_{idx}.png")
        plt.savefig(save_pth, bbox_inches='tight')
        plt.close(fig)
        log.info(f"Saved {len(img_paths)} plots to '{save_path}")


        #    query["query_data"],
        #     query["images"],
        #     query["distances"],
        #     save_path
def plot_query_results(
    query_idx,
    query_data,
    distances, 
    img_paths,
    save_path,
    ctx,
    max_imgs=10,       # 1. Cap the max images to save time/memory
    imgs_per_row=5     # 2. Use a grid layout to maintain high visibility
):
    # Slice the arrays to only process the top matches
    """Query text or image with its top retrieved images and their distances."""
    img_paths = img_paths[:max_imgs]
    distances = distances[:max_imgs]
    n_imgs = len(img_paths)
    
    if n_imgs == 0:
        return

    # Calculate grid dimensions dynamically
    n_rows = (n_imgs + imgs_per_row - 1) // imgs_per_row
    n_cols = min(n_imgs, imgs_per_row)
    
    # Initialize a much more efficient grid layout
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 4.5 * n_rows)
    )
    
    # Flatten axes array for uniform looping, regardless of 1D or 2D grid
    if n_imgs == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    fig.suptitle(
        f"Query: {query_data}",
        fontsize=16,
        fontweight="bold"
    )
    
    # Process only the capped images
    for i, (img_path, dist) in enumerate(zip(img_paths, distances)):
        ax = axes[i]
        img = load_img(ctx, img_path)
        ax.imshow(img)
        
        # Cleaned up filename extraction using os.path for speed
        file_name = os.path.splitext(os.path.basename(img_path))[0]
        
        ax.set_title(
            f"idx: {i}\nDist: {dist:.4f}\nfile: {file_name}",
            fontsize=10
        )
        ax.axis("off")
    
    # Turn off any leftover empty subplots in the grid
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    query = sanitise_query(query_data)
    save_pth = os.path.join(save_path, f"query_retrival_{query}.png")
    
    # Higher performance save flags
    plt.savefig(save_pth, bbox_inches="tight", dpi=100)
    plt.close(fig)

def sanitise_query(query):
    """Query text made safe for a file name."""

    return (
        query.lower()
             .replace(" ", "_")
             .replace("/", "_")
    )

def plot_dist_rank_curve(
    
    dists,
    x_lab,
    y_lab,
    title,
    fname,
    std_interval,
    save_path
):
    """Mean distance by neighbour rank with a spread band."""
    mean_d = dists.mean(axis=0) if dists.ndim > 1 else dists
    std = dists.std(axis=0)
    plt.figure(figsize=(6, 4))
    x = np.arange(1, dists.shape[-1] + 1)
    plt.plot(x, mean_d, marker="o", label="mean")
    plt.fill_between(
        x,
        mean_d - std_interval*std,
        mean_d + std_interval*std,
        alpha=0.2,
        label=f"+-{std_interval} std",
    )
    plt.xlabel(x_lab)
    plt.ylabel(y_lab)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(save_path, fname))
    plt.close()
    
    
def plot_dist_hist(
    dists,
    xlab,
    ylab,
    title,
    fname,
    alpha,
    bins,
    save_path
):
    """Histogram of distances."""
    plt.figure(figsize=(6, 4))
    plt.hist(dists, bins=bins, alpha=alpha)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title)
    plt.tight_layout()
    plt.axvline(np.mean(dists), color="red", linestyle="--")
    plt.savefig(Path(save_path, fname))
    plt.close()
    
def plot_cdf(
    data,
    x_lab,
    y_lab,
    title,
    fname,
    save_path
):
    """Cumulative distribution of values."""
    vals = np.sort(data)
    y = np.arange(len(vals)) / len(vals)
    plt.figure(figsize=(6, 4))
    plt.plot(vals, y)
    plt.xlabel(x_lab)
    plt.ylabel(y_lab)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(save_path, fname))
    plt.close()
    
    
def load_img(ctx, path: Path):
    """Load an image relative to the context's image root."""
    path = str(path)
    if ctx.img_root is not None and not path.startswith("s3://"):
        path = os.path.join(ctx.img_root, path)
    return load(SensorRef("camera", path))




# @dataclass
# class SemQuery:
#     data: str
#     meta: Dict[str, List[str]]
    
# @dataclass
# class RetrievalRun:
#     model_name: str
#     query_results: list

# @dataclass
# class BenchmarkRun:
#     model_name: str
#     retrieval: Any | None = None
#     classification: Any | None = None
#     bias: Any | None = None