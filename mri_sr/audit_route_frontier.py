"""Audit the frozen 50,000-update table against all fixed-route mixtures."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from mri_sr.checkpoint_gate import route_label
from mri_sr.offline import OfflineRoutes


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(train, valid, history, positive):
    zero = [row for row in history if int(row["update"]) == 50000]
    prices = (0, 0.1, 0.25, 0.5, 1, 2)
    seeds = range(2026, 2031)
    rows = {(float(row["price"]), int(row["seed"])): row for row in zero + positive}
    if len(zero + positive) != len(rows) or set(rows) != {
        (price, seed) for price in prices for seed in seeds
    }:
        raise ValueError("Expected one fixed checkpoint per price and seed.")
    means = train["mse"].mean(axis=0, dtype=np.float64)
    held_out = valid["mse"].mean(axis=0, dtype=np.float64)
    labels = [route_label(index) for index in range(len(means))]
    if train["mse"].shape[1] != 256 or valid["mse"].shape[1] != 256:
        raise ValueError("Expected a complete route cache.")
    output = []
    for price in prices:
        costs = OfflineRoutes(train, price).route_costs
        for seed in seeds:
            row = rows[price, seed]
            if int(row["update"]) != 50000:
                raise ValueError("Expected the 50,000-update checkpoint.")
            target = float(row["validation_cost"])
            low = labels.index(row.get("matched_fixed_low", row["fixed"]))
            high = labels.index(row.get("matched_fixed_high", row["fixed"]))
            weight = float(row.get("matched_high_weight", 0))
            assert 0 <= weight <= 1
            np.testing.assert_allclose((1 - weight) * costs[low] + weight * costs[high], target, atol=1e-9, rtol=0)
            fit = linprog(means * 1e6, A_eq=[np.ones(len(costs)), costs], b_eq=[1, target],
                          bounds=(0, None), method="highs")
            if not fit.success:
                raise RuntimeError(fit.message)
            training_mse = (1 - weight) * means[low] + weight * means[high]
            np.testing.assert_allclose(training_mse * 1e6, fit.fun, atol=1e-7, rtol=0)
            validation_mse = (1 - weight) * held_out[low] + weight * held_out[high]
            if price:
                np.testing.assert_allclose(validation_mse, float(row["matched_mse"]), atol=1e-10, rtol=0)
            output.append({
                "price": price, "seed": seed, "update": 50000, "validation_cost": target,
                "budget_pass": target <= 5 + 1e-7, "mse": row["mse"],
                "fixed_low": labels[low], "fixed_high": labels[high], "high_weight": weight,
                "matched_mse": validation_mse,
                "relative_reduction": row.get("matched_relative_reduction", row["relative_reduction"]),
                "relative_ci_low": row.get("matched_relative_ci_low", row["relative_ci_low"]),
                "relative_ci_high": row.get("matched_relative_ci_high", row["relative_ci_high"]),
                "train_mse_gap_to_256_route_lp": training_mse - fit.fun / 1e6,
            })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (np.load(args.routes / "rl_train.npz") as train,
          np.load(args.routes / "rl_validation.npz") as valid):
        rows = audit(train, valid, read_rows(args.results / "round2/dqn_c0_learning.csv"),
                     read_rows(args.results / "round4/dqn_budget49_50000.csv"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
