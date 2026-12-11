"""Plot the budget pilot and the five-seed DQN learning curves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def plot_budget(result, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (mode, records) in zip(axes, result["modes"].items()):
        budgets = records["budgets"]
        for method, label, marker in (
            ("oracle", "Hindsight oracle", "d"),
            ("supervised", "Supervised gain", "o"),
            ("matched_threshold", "LQ gradient", "^"),
        ):
            policy = [item[method] for item in budgets]
            ax.plot([row["cost"] for row in policy],
                    [1e6 * row["vs_large"]["candidate_mse"] for row in policy],
                    marker=marker, label=label)
        ax.axhline(1e6 * result["large_mse"], color="black", lw=1, ls="--", label="All large")
        ax.axhline(1e6 * result["regression_mse"], color="gray", lw=1, ls=":", label="All regression")
        ax.set(title=mode.capitalize(), xlabel="Actual mean cost per patch")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Validation MSE × 10⁶")
    axes[0].legend(fontsize=8)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def plot_learning(rows, output, show_dual=False, matched_cost=False):
    prices = sorted({float(row["price"]) for row in rows})
    gain = "matched_relative_reduction" if matched_cost else "relative_reduction"
    quality_label = "MSE above cost-matched fixed mix (%)" if matched_cost else "Validation MSE above fixed (%)"
    columns = 3 if show_dual else 2
    fig, axes = plt.subplots(len(prices), columns, figsize=(5 * columns, 3.5 * len(prices)),
                             squeeze=False, layout="constrained")
    for panels, price in zip(axes, prices):
        quality, spending = panels[:2]
        group = [row for row in rows if float(row["price"]) == price]
        for seed in sorted({row["seed"] for row in group}):
            history = sorted((row for row in group if row["seed"] == seed),
                             key=lambda row: int(row["update"]))
            step = [int(row["update"]) for row in history]
            line = quality.plot(step, [-100 * float(row[gain]) for row in history],
                                lw=1, label=seed)[0]
            spending.plot(step, [float(row["validation_cost"]) for row in history],
                          color=line.get_color(), lw=1)
            if show_dual:
                panels[2].plot(step, [float(row["dual"]) for row in history],
                               color=line.get_color(), lw=1)
        quality.axhline(0, color="black", ls="--", lw=1)
        if not matched_cost:
            quality.axhline(0.5, color="gray", ls=":", lw=1)
        spending.axhline(5, color="black", ls="--", lw=1)
        quality.set(ylabel=quality_label, title=f"Communication price {price:g}")
        spending.set(ylabel="Mean validation cost", title=f"Communication price {price:g}")
        if show_dual:
            panels[2].set(ylabel="Dual variable λ", title=f"Communication price {price:g}")
        for ax in panels:
            ax.set_xlabel("Updates")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=min(5, len(np.unique([row["seed"] for row in rows]))), fontsize=8)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--learning", type=Path, help="Plot this learning CSV with the dual variable.")
    parser.add_argument("--matched-cost", action="store_true", help="Compare with the matched fixed-route mix.")
    args = parser.parse_args()
    if args.matched_cost and args.learning is None:
        parser.error("--matched-cost requires --learning")
    if args.learning is not None:
        with args.learning.open(encoding="utf-8", newline="") as stream:
            plot_learning(list(csv.DictReader(stream)), args.results / f"{args.learning.stem}.png",
                          show_dual=True, matched_cost=args.matched_cost)
        return
    with (args.results / "upgrade_budget.json").open(encoding="utf-8") as stream:
        plot_budget(json.load(stream), args.results / "upgrade_quality_cost.png")
    learning = args.results / "dqn_c0_learning.csv"
    if learning.exists():
        with learning.open(encoding="utf-8", newline="") as stream:
            plot_learning(list(csv.DictReader(stream)), args.results / "dqn_c0_learning.png")


if __name__ == "__main__":
    main()
