"""Cluster and duplicate view of a FAISS neighbour graph: coloured kNN graph, top-k distance profile and
projection differences.
"""

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from pathlib import Path

from factor_pipeline.visualization.similarity.base import SimilarityVisualizer

class FaissClusterSimilarityVisualiser(SimilarityVisualizer):
    """
    Plotting FAISS OBJs
    """
        
    def plot_obj(
        self,
        output_dir: str | Path,
        k: int=5,
        max_nodes: int = 800,
        graph_layout: str = "spring",
        fname: str = "faiss_similarity_composite.png"
        ):
        """Draw the cluster graph, distance and projection panels into one figure."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True , exist_ok=True)
        knn = self._get_knn()
        lbls = self._get_cluster_labels()
        dup_stats = self._get_duplicate_stats()
        # proj_diff = self._get_projection_diffs()
        
        fig = plt.figure(figsize=(16,8))
        
        ax_graph = plt.subplot2grid((1,2) , (0,0))
        self._plot_cluster_graph(
            ax_graph,
            knn,
            lbls,
            dup_stats,
            max_nodes,
            graph_layout,
        )
        
        ax_dist = plt.subplot2grid((2,2),(0,1))
        # ax_proj = plt.subplot2grid((2,2),(1,1))
        
        self._plot_topk_distances(ax_dist, knn, k)
        # if proj_diff is not None:
        #     self._plot_projection_diffrences(ax_proj , proj_diff, k)
        
        plt.tight_layout()
        out_path = output_dir / fname
        fig.savefig(out_path , dpi=200, bbox_inches="tight")
        plt.close(fig)
        
        return {
            "path": str(out_path),
            "k": k,
            "max_nodes": max_nodes
        }
    
    def _get_knn(self):
        """Neighbour indexes and distances from the artefacts."""
        for obj in self.objs.values():
            if obj.get("type") == "knn":
                return obj
    
    def _get_cluster_labels(self):
        """Cluster label per item."""
        for obj in self.objs.values():
            if "labels" in obj:
                return obj["labels"]
        return None
    
    def _get_duplicate_stats(self):
        """Duplicate counts per item."""
        for obj in self.objs.values():
            if "per_cluster_stats" in obj:
                return obj["per_cluster_stat"]
        return {}
    
    def _plot_cluster_graph(
        self,
        ax,
        knn,
        labels,
        dup_stats,
        max_nodes,
        layout,
    ):
        """kNN graph coloured by cluster, with duplicates marked."""
        idx = knn["indexes"]
        N = idx.shape[0]
        
        step = max(1, N // max_nodes)
        nodes = np.arange(0, N , step)[:max_nodes]
        node_set = set(nodes.tolist())
        
        G = nx.Graph()
        k_graph = min(5, idx.shape[1] - 1)
        for i in nodes:
            for j in idx[i, 1:k_graph +1]:
                if j in nodes:
                    G.add_edge(i,j)
        
        if layout == "kamada":
            pos=  nx.kamada_kawai_layout(G)

        else:
            pos = nx.spring_layout(G , seed=23 , k=0.15)
        
        if labels is not None:
            unique_clusters = np.unique(labels[nodes])
            cluster_to_color = {
                c: i+20 for i, c in enumerate(unique_clusters)
            }
            node_colors = [
                cluster_to_color[labels[n]] for n in G.nodes
            ]
            
            cluster_sizes = {
                c: np.sum(labels == c) for c in unique_clusters
            }
    
            node_sizes = [
                30 + 15 * np.sqrt(cluster_sizes[labels[n]])
                for n in G.nodes
            ]

        else:
            node_sizes = 40
            node_colors = "steelblue"
        
        nx.draw(
            G,
            pos,
            ax=ax,
            node_size=node_sizes,
            node_color=node_colors,
            cmap="tab20",
            alpha=0.75,
            with_labels=False,
            edge_color="lightgray",
            width=0.5
        )
        
        
        if dup_stats and labels is not None:
            for c, stats in dup_stats.items():
                cluster_nodes = nodes[labels[nodes] == c]
                if len(cluster_nodes) == 0:
                    continue

                n0 = cluster_nodes[0]
                ax.text(
                    pos[n0][0],
                    pos[n0][1],
                    f"μ={stats['mean']:.3f}\nσ={stats['std']:.3f}",
                    fontsize=7,
                    ha="center",
                    va="center",
                    bbox=dict(
                        facecolor="white",
                        alpha=0.7,
                        edgecolor="none",
                    ),
                )

        ax.set_title("FAISS Similarity Graph (Clustered)")
        ax.axis("off")

        

    def _plot_topk_distances(self, ax, knn, k):
        """Distance to each of the top-k neighbours."""
        d = knn["distances"][:, 1:k+1]

        mean = d.mean(axis=0)
        std = d.std(axis=0)

        x = np.arange(1, k+1)

        ax.plot(x, mean, marker="o", label="mean")
        ax.fill_between(x, mean - std, mean + std, alpha=0.25)
        ax.set_title("Top‑k Neighbor Distances")
        ax.set_xlabel("Neighbor rank")
        ax.set_ylabel("Distance")


    def _plot_projection_differences(self, ax, proj_diff, k):
        """Differences between projections of the neighbour structure."""
        d = proj_diff[:, :k]
        ax.boxplot(d, showfliers=False)
        ax.set_title("Projection Differences (Top‑k)")
        ax.set_xlabel("Neighbor rank")
        ax.set_ylabel("Δ distance / metric")
