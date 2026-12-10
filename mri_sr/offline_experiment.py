"""Fit and compare cached MRI routing policies over communication prices."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import torch

from mri_sr.checkpoint_gate import compare, route_label
from mri_sr.offline import OfflineRoutes, ROUTES
from mri_sr.policies import BudgetedLinUCB, CascadeQ, DoubleDQN
from mri_sr.train import checkpoint


PRICES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
BUDGET = 5.0


def shortlist(train, budget):
    quality = train.mse.mean(axis=0)
    feasible = np.flatnonzero(train.route_costs <= budget)
    ordered = np.argsort(quality, kind="stable")
    cheap = feasible[np.argsort(quality[feasible], kind="stable")[:4]]
    candidates = list(dict.fromkeys([*cheap, *ordered]))[:12]
    return np.array(candidates), int(cheap[0]), feasible


def supervised(train, valid, candidates, budget):
    model = ExtraTreesRegressor(
        n_estimators=128, max_depth=5, min_samples_leaf=24, random_state=2026, n_jobs=1
    )
    model.fit(train.features, train.mse[:, candidates] / train.error_scale)
    estimates = model.predict(train.features)
    costs = train.route_costs[candidates]
    low, high = 0.0, 1.0
    while costs[(estimates + high * costs).argmin(axis=1)].mean() > budget:
        high *= 2
    for _ in range(32):
        price = (low + high) / 2
        if costs[(estimates + price * costs).argmin(axis=1)].mean() > budget:
            low = price
        else:
            high = price
    prediction = model.predict(valid.features)
    return candidates[(prediction + high * costs).argmin(axis=1)]


def collect(cache, choices, reference, seed, budget):
    subjects = cache.keys[:, 0]
    for name, routes in choices.items():
        error, cost = cache.outcomes(routes)
        metrics = compare(reference, error, subjects)
        yield {
            "price": cache.c, "seed": seed, "method": name,
            "mse": metrics["candidate_mse"], "mse_gain_vs_fixed": metrics["mse_reduction"],
            "gain_ci95_low": metrics["mse_reduction_ci95"][0],
            "gain_ci95_high": metrics["mse_reduction_ci95"][1],
            "cost": float(cost.mean()), "feasible": bool(cost.mean() <= budget + 1e-7),
        }, error


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows, pairings = [], []
    with np.load(args.train) as train_data, np.load(args.validation) as held_out:
        for c in args.prices:
            train = OfflineRoutes(train_data, c)
            valid = OfflineRoutes(held_out, c, train)
            candidates, fixed, feasible = shortlist(train, args.budget)
            fixed_route = np.full(len(valid.mse), fixed)
            fixed_error = valid.mse[:, fixed]
            fixed_choices = {letter: np.full(len(valid.mse), index * 85)
                             for index, letter in enumerate("ABCD")}
            fixed_choices["fixed"] = fixed_route
            fixed_choices["supervised"] = supervised(train, valid, candidates, args.budget)
            fixed_choices["oracle"] = feasible[valid.mse[:, feasible].argmin(axis=1)]
            rows.extend(row for row, _ in collect(valid, fixed_choices, fixed_error, -1, args.budget))
            for seed in args.seeds:
                tabular = CascadeQ(args.budget, seed).fit(train, args.episodes)
                linucb = BudgetedLinUCB(candidates, args.budget, seed).fit(train, args.episodes)
                dqn = DoubleDQN(args.budget, seed, args.device).fit(train, args.updates)
                choices = {
                    "random": np.random.default_rng(seed).choice(feasible, size=len(valid.mse)),
                    "linucb": linucb.predict(valid),
                    "tabular": tabular.predict(valid),
                    "dqn": dqn.predict(valid),
                }
                rows.extend(row for row, _ in collect(valid, choices, fixed_error, seed, args.budget))
                lin_error, _ = valid.outcomes(choices["linucb"])
                dqn_error, dqn_cost = valid.outcomes(choices["dqn"])
                pairings.append({
                    "price": c, "seed": seed, "fixed": route_label(fixed),
                    "dqn_minus_linucb": compare(dqn_error, lin_error, valid.keys[:, 0]),
                })
                checkpoint(args.output / f"dqn-{c:g}-{seed}.pt", {
                    "state": dqn.online.state_dict(), "dual": dqn.dual, "price": c,
                    "fixed": fixed, "budget": args.budget,
                    "feature_center": torch.from_numpy(train.feature_center),
                    "feature_scale": torch.from_numpy(train.feature_scale),
                    "obs_scale": torch.from_numpy(train.obs_scale),
                    "validation_cost": float(dqn_cost.mean()),
                })
            print(f"Completed {len(args.seeds)} seeds for communication price {c:g}", flush=True)
    with (args.output / "validation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "comparison.json").write_text(
        json.dumps(pairings, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=BUDGET)
    parser.add_argument("--prices", type=float, nargs="+", default=PRICES)
    parser.add_argument("--seeds", type=int, nargs="+", default=(2026, 2027, 2028, 2029, 2030))
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.budget < ROUTES.shape[1] or min(args.prices) < 0:
        parser.error("Budget must allow four calls and communication prices must be nonnegative.")
    run(args)


if __name__ == "__main__":
    main()
