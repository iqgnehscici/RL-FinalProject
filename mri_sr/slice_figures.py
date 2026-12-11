"""Plot held-out slice routing quality against measured normalized cost."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.input.read_text(encoding="utf-8"))
    points = results["budgets"]
    comparison = {
        "Slice oracle": [row["oracle"] for row in points],
        "LQ gradient": [row["lq_gradient"] for row in points],
        "Linear price": [row["linear_price"] for row in points],
        "Supervised price": [row["supervised_price"] for row in points],
    }
    if "dqn_results" in results:
        comparison["Double DQN"] = [row["dqn"] for row in results["dqn_results"]]
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for name, rows in comparison.items():
        ax.plot([row["mean_cost"] for row in rows],
                [1e6 * row["vs_large"]["candidate_mse"] for row in rows], label=name, marker="o")
    matched = [row["matched_gradient"] for row in results.get("dqn_results", [])
               if row["matched_gradient"]["matched"]]
    if matched:
        ax.scatter([row["expected_cost"] for row in matched],
                   [1e6 * row["dqn_vs_gradient"]["baseline_mse"] for row in matched],
                   marker="+", color="0.35", label="LQ gradient at DQN cost")
    large = points[0]["oracle"]["vs_large"]["baseline_mse"] * 1e6
    regression = points[0]["oracle"]["vs_regression"]["baseline_mse"] * 1e6
    ax.scatter([results["cost"][0], results["cost"][1]], [regression, large],
               color="black", marker="x", label="All regression / all large")
    ax.axhline(large, ls="--", color="0.4", lw=1)
    ax.set(xlabel="Realized cost per active patch", ylabel="Mean patch MSE × 10⁶",
           title="Causal routing under hard slice budgets")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
