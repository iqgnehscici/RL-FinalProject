"""Generate course-report figures from saved validation results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def quality_curve(records, root):
    titles = {
        "fixed": "Fixed subset", "adaptive": "Adaptive stopping", "oracle": "Oracle",
        "fixed_fusion": "Fixed fusion", "adaptive_fusion": "Adaptive fusion",
    }
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for method in dict.fromkeys(row["method"] for row in records):
        series = sorted((row for row in records if row["method"] == method), key=lambda row: row["cost"])
        cost = [row["cost"] for row in series]
        mse = [1e4 * row["candidate_mse"] for row in series]
        color = ax.plot(cost, mse, label=titles.get(method, method), alpha=0.75)[0].get_color()
        for x, y, row in zip(cost, mse, series):
            ax.scatter(x, y, facecolors=color if row["feasible"] else "none", edgecolors=color, zorder=3)
    ax.set(xlabel="Average cost per active patch", ylabel="Validation MSE × 10⁴")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(root / "quality_cost.png", dpi=165)
    plt.close(fig)


def selection_distribution(records, root):
    adaptive = [row for row in records if row["method"].startswith("adaptive")]
    best = min(adaptive, key=lambda row: (not row["feasible"], row["candidate_mse"]))
    counts = np.asarray(best["selection"])
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    if counts.ndim == 2:
        names = ["A", "B", "C", "D", "AB", "AC", "AD", "BC", "BD", "CD"]
        chart = ax.imshow(counts / counts.sum(axis=1, keepdims=True), cmap="YlGnBu", aspect="auto")
        ax.set(xticks=range(len(names)), xticklabels=names, xlabel="Action",
               yticks=range(4), yticklabels=(4, 3, 2, 1), ylabel="Denoising step")
        fig.colorbar(chart, ax=ax, label="Fraction")
    else:
        masks = np.flatnonzero(counts)
        labels = ["".join(letter for index, letter in enumerate("ABCD") if (1 << index) & mask)
                  for mask in masks]
        ax.bar(labels, counts[masks] / counts.sum(), color="#087C77")
        ax.set(xlabel="Selected subset", ylabel="Fraction of foreground patches")
    fig.savefig(root / "selection_distribution.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    validation = args.results / "policy_validation.json"
    if validation.exists():
        rows = json.loads(validation.read_text(encoding="utf-8"))
        quality_curve(rows, args.results)
        selection_distribution(rows, args.results)


if __name__ == "__main__":
    main()
