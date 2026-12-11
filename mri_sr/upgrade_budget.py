"""Budget oracle and one-decision comparators for heterogeneous reconstruction."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron
from sklearn.ensemble import ExtraTreesRegressor

from mri_sr.checkpoint_gate import compare


BUDGETS = (1.5, 2, 3, 5, 8)


def allocate(loss, cost, budget):
    """Solve the mean-budget relaxation and round any mixed row down in cost."""
    patches, actions = loss.shape
    if budget < min(cost):
        raise ValueError("Budget cannot pay for any action.")
    per_patch = kron(eye(patches, format="csr"), np.ones((1, actions)), format="csr")
    result = linprog(
        (loss * 1e6).ravel(), A_eq=per_patch, b_eq=np.ones(patches),
        A_ub=csr_matrix(np.tile(cost, patches)[None]), b_ub=[budget * patches],
        bounds=(0, 1), method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    weight = result.x.reshape(patches, actions)
    support = weight > 1e-7
    choices = np.where(support, cost, np.inf).argmin(axis=1)
    if cost[choices].mean() > budget + 1e-9:
        raise RuntimeError("Rounded allocation exceeds its budget.")
    return choices, float(result.fun / patches / 1e6)


def threshold(context, cost, budget):
    order = np.argsort(-context[:, 2], kind="stable")
    upgrades = min(len(order), max(0, int(np.floor(
        (budget - cost[0]) * len(order) / (cost[1] - cost[0]) + 1e-9
    ))))
    actions = np.zeros(len(order), dtype=int)
    actions[order[:upgrades]] = 1
    return actions


def evaluate(train, valid, margin, budgets=BUDGETS):
    for key in ("methods", "direct_cost", "price", "protocol_sha256"):
        np.testing.assert_array_equal(train[key], valid[key])
    if np.intersect1d(train["keys"][:, 0], valid["keys"][:, 0]).size:
        raise ValueError("Training and validation participants must be separate.")
    error = valid["mse"].astype(float)
    methods = valid["methods"].tolist()
    people = valid["keys"][:, 0]
    exact_cost = valid["direct_cost"]
    rows = np.arange(len(error))
    response = train["mse"][:, :1] - train["mse"][:, 1:]
    result = {"methods": methods, "relative_noninferiority_margin": margin,
              "validation_patches": len(error), "validation_subjects": len(np.unique(people)),
              "regression_mse": float(error[:, 0].mean()), "large_mse": float(error[:, 1].mean()),
              "modes": {}}
    for mode in ("direct", "cascade"):
        feature = "lq" if mode == "direct" else "after_regression"
        cost = exact_cost.copy()
        if mode == "cascade":
            # An upgrade restarts from LQ at a different network.
            cost[1:] += cost[0] + valid["price"]
        model = ExtraTreesRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=20, n_jobs=1, random_state=2026
        )
        model.fit(train[feature], response)
        predicted = -np.column_stack((np.zeros(len(error)), model.predict(valid[feature])))
        trials = []
        for budget in budgets:
            oracle, bound = allocate(error, cost, budget)
            learned, _ = allocate(predicted, cost, budget)
            base = threshold(valid["lq"], cost, budget)
            learned_cost = float(cost[learned].mean())
            matched = threshold(valid["lq"], cost, learned_cost)

            def metrics(actions):
                selected = error[rows, actions]
                against_large = compare(error[:, 1], selected, people)
                return {
                    "cost": float(cost[actions].mean()),
                    "counts": np.bincount(actions, minlength=len(methods)).tolist(),
                    "vs_regression": compare(error[:, 0], selected, people),
                    "vs_large": against_large,
                    "noninferior_to_large": against_large["relative_reduction_ci95"][0] >= -margin,
                }

            trials.append({
                "budget": budget, "oracle_mse_lower_bound": bound, "oracle": metrics(oracle),
                "supervised": metrics(learned), "lq_threshold": metrics(base),
                "matched_threshold": metrics(matched),
                "supervised_vs_matched_threshold": compare(error[rows, matched], error[rows, learned], people),
            })
        result["modes"][mode] = {"costs": cost.tolist(), "budgets": trials}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=0.01)
    parser.add_argument("--budgets", nargs="+", type=float, default=BUDGETS)
    args = parser.parse_args()
    if not 0 < args.margin < 1:
        parser.error("--margin must lie between zero and one")
    with np.load(args.cache / "rl_train.npz") as train, np.load(args.cache / "rl_validation.npz") as valid:
        result = evaluate(train, valid, args.margin, args.budgets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
