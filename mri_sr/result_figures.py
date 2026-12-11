"""Generate course-report figures from saved validation results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def quality_curve(records, root, comparators, offline):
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
    labels = {"large": "Large denoiser", "regression": "Direct U-Net"}
    for method, row in comparators.items():
        ax.scatter(row["macs_per_patch"] / 869569280, 1e4 * row["candidate_mse"],
                   marker="D", s=55, label=labels[method], zorder=4)
    for method, label in (("fixed", "Fixed single actions"), ("dqn", "Single-action DQN")):
        selected = [row for row in offline if row["method"] == method and float(row["price"]) == 0.25]
        if selected:
            x = np.mean([float(row["cost"]) for row in selected])
            y = 1e4 * np.mean([float(row["mse"]) for row in selected])
            ax.scatter(x, y, marker="x", s=55, label=label, zorder=4)
    ax.set(xlabel="Average cost per active patch", ylabel="Validation MSE × 10⁴")
    ax.legend(fontsize=8)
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


def pipeline(root):
    fig, ax = plt.subplots(figsize=(9, 2.2), layout="constrained")
    labels = ("Input LQ\n240 × 240", "Foreground patches\n64 × 64", "4 denoising calls\n1 or 2 networks / step",
              "Weighted stitch\nbackground bypass", "Paired assessment\nHQ intensity scale")
    for i, label in enumerate(labels):
        x = 0.02 + i * 0.20
        box = FancyBboxPatch((x, 0.39), 0.16, 0.38, boxstyle="round,pad=0.012",
                             transform=ax.transAxes, facecolor="#E9F3F1", edgecolor="#076F69")
        ax.add_patch(box)
        ax.text(x + 0.08, 0.58, label, transform=ax.transAxes, va="center", ha="center",
                color="#173747", fontsize=10)
        if i < len(labels) - 1:
            ax.annotate("", (x + 0.191, 0.58), (x + 0.17, 0.58), xycoords=ax.transAxes,
                        arrowprops={"arrowstyle": "->", "color": "#076F69"})
    ax.text(0.50, 0.17, "Routing observes LQ, denoising progress and cost. The scale factor is used for scoring.",
            ha="center", transform=ax.transAxes, color="#45606B", fontsize=9)
    ax.set_axis_off()
    fig.savefig(root / "pipeline.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    pipeline(args.results)
    validation = args.results / "policy_validation.json"
    if validation.exists():
        rows = json.loads(validation.read_text(encoding="utf-8"))
        baseline_json = args.results / "patch_comparators.json"
        baseline = json.loads(baseline_json.read_text(encoding="utf-8")) if baseline_json.exists() else {}
        offline_csv = args.results / "offline_validation.csv"
        offline = []
        if offline_csv.exists():
            with offline_csv.open(encoding="utf-8", newline="") as stream:
                offline = list(csv.DictReader(stream))
        quality_curve(rows, args.results, baseline, offline)
        selection_distribution(rows, args.results)


if __name__ == "__main__":
    main()
