"""Compare slice policies at a common hard budget using paired validation subjects."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from mri_sr.checkpoint_gate import compare
from mri_sr.policies import q_network
from mri_sr.slice_budget import (
    BUDGETS, allocated_outcomes, fit_baselines, metrics, read_episodes, subject_mean,
)
from mri_sr.slice_dqn import evaluate, summarize


BASELINES = ("lq_gradient", "linear_price", "supervised_price", "supervised_slice")


def evaluate_weights(valid, directory, seeds):
    device = torch.device("cpu")
    by_budget = [[] for _ in BUDGETS]
    for seed in seeds:
        checkpoint = torch.load(directory / f"seed-{seed}.pt", map_location=device, weights_only=True)
        np.testing.assert_array_equal(checkpoint["cost"], valid.cost)
        model = q_network(valid.features.shape[-1] + 4, len(valid.cost))
        model.load_state_dict(checkpoint["model"])
        model.eval()
        for budget, results in zip(BUDGETS, by_budget):
            results.append(evaluate(model, valid, checkpoint["center"].numpy(),
                                    checkpoint["spread"].numpy(), budget, device))
    return by_budget


def write_table(path, rows):
    fields = ("budget", "method", "mse", "mean_cost", "mean_unused_budget",
              "max_feasible_mean_cost", "remaining_feasible_spend",
              "over_budget_slices", "reference_dqn", "dqn_mse_reduction",
              "paired_ci95_low", "paired_ci95_high")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for name, result in row["policies"].items():
                paired = row["paired_dqn"].get(name, {})
                ci = paired.get("mse_reduction_ci95", [None, None])
                writer.writerow({
                    "budget": row["budget"], "method": name,
                    "mse": result["vs_large"]["candidate_mse"],
                    "mean_cost": result["mean_cost"],
                    "mean_unused_budget": row["budget"] - result["mean_cost"],
                    "max_feasible_mean_cost": row["max_feasible_mean_cost"],
                    "remaining_feasible_spend": row["max_feasible_mean_cost"] - result["mean_cost"],
                    "over_budget_slices": result["over_budget_slices"],
                    "reference_dqn": row["reference_dqn"],
                    "dqn_mse_reduction": paired.get("mse_reduction"),
                    "paired_ci95_low": ci[0], "paired_ci95_high": ci[1],
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--short-weights", type=Path, required=True)
    parser.add_argument("--long-weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, valid = read_episodes(args.cache)
    baselines, causal, full_slice = fit_baselines(train, valid, BUDGETS)
    oracle = allocated_outcomes(valid, valid.errors, BUDGETS)
    max_cost = allocated_outcomes(valid, np.broadcast_to(-valid.cost, valid.errors.shape), BUDGETS)
    seeds = list(range(2026, 2031))
    runs = {"dqn_4000": evaluate_weights(valid, args.short_weights, seeds)}
    reference = "dqn_4000"
    if args.long_weights is not None:
        reference = "dqn_30000"
        runs[reference] = evaluate_weights(valid, args.long_weights, seeds)

    rows = []
    for index, budget in enumerate(BUDGETS):
        results = dict(causal[index], supervised_slice=full_slice[index], oracle=oracle[index])
        policies = {name: metrics(valid, data, budget) for name, data in results.items()}
        errors = {name: data[0] for name, data in results.items()}
        seeds_at_budget = {}
        for name, outcomes in runs.items():
            policies[name] = summarize(valid, outcomes[index], budget)
            errors[name] = np.mean([data[0] for data in outcomes[index]], axis=0)
            seeds_at_budget[name] = [
                {"seed": seed, **metrics(valid, data, budget)}
                for seed, data in zip(seeds, outcomes[index])
            ]
        paired = {name: compare(error, errors[reference], valid.subject)
                  for name, error in errors.items() if name != reference}
        rows.append({
            "budget": budget, "reference_dqn": reference, "policies": policies,
            "max_feasible_mean_cost": subject_mean(max_cost[index][1], valid.subject),
            "paired_dqn": paired, "dqn_by_seed": seeds_at_budget,
            "reference_beats_all_baselines": all(
                paired[name]["mse_reduction_ci95"][0] > 0 for name in BASELINES
            ),
            "baseline_calibration": {
                name: {key: baselines[index][name][key] for key in ("threshold", "lambda")
                       if key in baselines[index][name]}
                for name in BASELINES if name in baselines[index]
            },
        })
    summary = {
        "training_subjects": int(len(np.unique(train.subject))),
        "validation_subjects": int(len(np.unique(valid.subject))),
        "validation_slices": valid.count,
        "slice_seed": valid.seed,
        "protocol_sha256": valid.protocol_hash,
        "dqn_seeds": seeds,
        "notes": "MSE averages patches, then slices, then subjects. Positive reduction favors the reference DQN."
                 " Bootstrap resamples subjects after averaging DQN errors across the five seeds."
                 " Intervals are pointwise.",
        "budgets": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    write_table(args.output.with_suffix(".csv"), rows)


if __name__ == "__main__":
    main()
