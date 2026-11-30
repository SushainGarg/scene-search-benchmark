"""Plots of embedding-space structure series (hubness, anisotropy, rank symmetry)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_structure(structure, save_dir):
    """Histogram of each structure series."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for name, values in structure.get("plots", {}).items():
        if values is None or len(values) == 0:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(np.asarray(values, dtype=float), bins=50, log=name == "k_occurrence")
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel(name)
        ax.set_ylabel("count")
        fig.tight_layout()
        fig.savefig(save_dir / f"{name}.png")
        plt.close(fig)
