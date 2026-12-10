"""Summarize model error overlap and the single-step theoretical predictions."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np


def summarize(cache):
    rows = []
    for depth, errors in enumerate(cache["conditional_mse"].transpose(1, 0, 2)):
        tick = 4 - depth
        means = errors.mean(axis=0, dtype=np.float64)
        deviations = errors.std(axis=0, dtype=np.float64)
        worst = errors >= np.quantile(errors, 0.9, axis=0)
        all_worst = (worst.sum(axis=1) == 4).mean()
        for i, j in combinations(range(4), 2):
            r = cache["difficulty"][depth, i, j]
            rho = cache["direction"][depth, i, j]
            pair = errors[:, [i, j]]
            normal_min = means[[i, j]].mean() - deviations[[i, j]].mean() * np.sqrt((1 - r) / np.pi)
            fused = (means[i] + means[j] + 2 * rho * np.sqrt(means[i] * means[j])) / 4
            rows.append({
                "step": tick, "pair": "ABCD"[i] + "ABCD"[j],
                "difficulty_r": r, "direction_rho": rho,
                "left_mse": means[i], "right_mse": means[j],
                "oracle_mse": pair.min(axis=1).mean(),
                "equal_marginal_gaussian_min_mse": normal_min,
                "predicted_fusion_mse": fused,
                "all_four_top_decile": all_worst,
            })
    return rows


def heatmap(cache, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), layout="constrained")
    for row, key, label in zip(axes, ("difficulty", "direction"), ("Difficulty r", "Direction ρ")):
        for depth, ax in enumerate(row):
            values = cache[key][depth]
            chart = ax.imshow(values, cmap="coolwarm", vmin=-1, vmax=1)
            ax.set(xticks=range(4), yticks=range(4), xticklabels="ABCD", yticklabels="ABCD")
            ax.set_title(f"{label}, t={4 - depth}", fontsize=10)
            for i in range(4):
                for j in range(4):
                    value = values[i, j]
                    color = "white" if abs(value) > 0.63 else "black"
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(chart, ax=axes, shrink=0.8)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.cache) as cache:
        rows = summarize(cache)
        heatmap(cache, args.output / "error_correlations.png")
    table = args.output / "error_correlations.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
