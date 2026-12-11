"""Hard per-slice budget oracle and causal routing baselines."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from mri_sr.checkpoint_gate import compare


BUDGETS = (1.5, 2, 3, 5, 8, 9, 9.5)
MARGIN = 0.01


class SliceEpisodes:
    def __init__(self, cache):
        self.cost = cache["direct_cost"]
        self.methods = cache["methods"].tolist()
        self.price = float(cache["price"])
        self.protocol_hash = str(cache["protocol_sha256"])
        self.slices_per_subject = int(cache["slices_per_subject"])
        self.seed = int(cache["slice_seed"])
        keys = cache["keys"]
        boundaries, ids, lengths = np.unique(keys[:, :2], axis=0, return_index=True, return_counts=True)
        if self.slices_per_subject < 1 or not np.array_equal(keys[:, :2], np.repeat(boundaries, lengths, axis=0)):
            raise ValueError("Expected sorted, complete slice episodes.")
        if (np.diff(keys[:, 2])[np.all(keys[1:, :2] == keys[:-1, :2], axis=1)] <= 0).any():
            raise ValueError("Patch IDs must increase within each slice.")
        if not np.all(np.unique(boundaries[:, 0], return_counts=True)[1] == self.slices_per_subject):
            raise ValueError("Unexpected number of slices per participant.")
        self.subject = boundaries[:, 0]
        self.length = lengths
        width = int(lengths.max())
        self.active = np.arange(width)[None] < lengths[:, None]
        self.features = np.zeros((*self.active.shape, cache["lq"].shape[-1]), dtype=np.float32)
        self.errors = np.zeros((*self.active.shape, len(self.cost)), dtype=np.float64)
        self.features[self.active] = cache["lq"]
        self.errors[self.active] = cache["mse"]
        self.count = len(ids)
        if np.argmin(self.cost) != 0:
            raise ValueError("Action zero must be the cheapest choice.")


def affordable(cost, remaining, blocks_left):
    return cost <= np.asarray(remaining)[..., None] - np.asarray(blocks_left)[..., None] * cost[0] + 1e-8


def replay(data, budget, predict):
    remaining = float(budget) * data.length
    selected = np.zeros(data.active.shape, dtype=int)
    for step in range(data.active.shape[1]):
        rows = np.flatnonzero(data.active[:, step])
        left = data.length[rows] - step - 1
        legal = affordable(data.cost, remaining[rows], left)
        score = predict(rows, step, remaining[rows])
        choice = np.where(legal, score, -np.inf).argmax(axis=1)
        selected[rows, step] = choice
        remaining[rows] -= data.cost[choice]
    if remaining.min() < -1e-7:
        raise RuntimeError("A causal policy exceeded its slice budget.")
    error = np.take_along_axis(data.errors, selected[..., None], axis=2)[..., 0]
    counts = np.bincount(selected[data.active], minlength=len(data.cost))
    return error.sum(axis=1) / data.length, (budget * data.length - remaining) / data.length, counts


def slice_allocations(losses, cost, budgets):
    """Choose one action per patch by exact DP over the expensive action counts."""
    length, actions = losses.shape
    shape = (length + 1,) * (actions - 1)
    values = np.full(shape, np.inf)
    values[(0,) * (actions - 1)] = 0
    history = []
    for error in losses:
        updated = values + error[0]
        choices = np.zeros(shape, dtype=np.int8)
        for axis in range(actions - 1):
            low = [slice(None)] * (actions - 1)
            high = low.copy()
            low[axis], high[axis] = slice(None, -1), slice(1, None)
            low, high = tuple(low), tuple(high)
            candidate = values[low] + error[axis + 1]
            better = candidate < updated[high]
            updated[high][better] = candidate[better]
            choices[high][better] = axis + 1
        values = updated
        history.append(choices)
    counts = np.indices(shape).reshape(actions - 1, -1).T
    spend = length * cost[0] + counts @ (cost[1:] - cost[0])
    result = []
    for budget in budgets:
        feasible = np.where(spend <= budget * length + 1e-8, values.ravel(), np.inf)
        best = int(feasible.argmin())
        if not np.isfinite(feasible[best]):
            raise ValueError("Slice budget cannot pay for the cheapest allocation.")
        state = list(np.unravel_index(best, shape))
        selected = np.zeros(length, dtype=int)
        for step in reversed(range(length)):
            action = history[step][tuple(state)]
            selected[step] = action
            if action:
                state[action - 1] -= 1
        result.append(selected)
    return np.asarray(result)


def oracle_slice(errors, cost, budgets):
    actions = slice_allocations(errors, cost, budgets)
    error = errors[np.arange(len(errors)), actions].mean(axis=1)
    return np.column_stack((error, cost[actions].mean(axis=1)))


def allocated_outcomes(episodes, predicted_errors, budgets):
    """Allocate using the supplied predictions, then score against held-out targets."""
    errors = np.empty((len(budgets), episodes.count))
    costs = np.empty_like(errors)
    counts = np.zeros((len(budgets), len(episodes.cost)), dtype=int)
    for i, length in enumerate(episodes.length):
        chosen = slice_allocations(predicted_errors[i, :length], episodes.cost, budgets)
        errors[:, i] = episodes.errors[i, np.arange(length), chosen].mean(axis=1)
        costs[:, i] = episodes.cost[chosen].mean(axis=1)
        for row, actions in enumerate(chosen):
            counts[row] += np.bincount(actions, minlength=len(episodes.cost))
    return list(zip(errors, costs, counts))


def subject_mean(values, subjects):
    return float(np.mean([np.mean(values[subjects == s]) for s in np.unique(subjects)]))


def metrics(validation, result, budget):
    values, costs, counts = result
    against_large = compare(validation.errors[:, :, 1].sum(axis=1) / validation.length,
                            values, validation.subject)
    return {
        "vs_large": against_large,
        "vs_regression": compare(validation.errors[:, :, 0].sum(axis=1) / validation.length,
                                 values, validation.subject),
        "mean_cost": subject_mean(costs, validation.subject),
        "max_slice_cost_per_patch": float(costs.max()),
        "over_budget_slices": int((costs > budget + 1e-7).sum()),
        "noninferior_to_large": against_large["relative_reduction_ci95"][0] >= -MARGIN,
        "counts": None if counts is None else counts.tolist(),
    }


def gradient_policy(data, threshold):
    def predict(rows, step, remaining):
        score = np.full((len(rows), len(data.cost)), -np.inf)
        score[:, 0] = 0
        score[:, 1] = data.features[rows, step, 2] - threshold
        return score
    return predict


def fit_baselines(train, valid, budgets):
    x = train.features[train.active]
    response = train.errors[train.active, :1] - train.errors[train.active]
    models = {
        "linear_price": Ridge(alpha=0.01),
        "supervised_price": ExtraTreesRegressor(
            n_estimators=160, max_depth=7, min_samples_leaf=24, random_state=2026, n_jobs=1
        ),
    }
    gain_predictions = {}
    for name, model in models.items():
        model.fit(x, response)
        gain_predictions[name] = [model.predict(data.features.reshape(-1, x.shape[-1])).reshape(data.errors.shape)
                                  for data in (train, valid)]

    threshold_grid = np.quantile(x[:, 2], np.linspace(0, 1, 31))
    prices = np.r_[0, np.geomspace(1e-8, 1e-3, 42)]
    results = []
    outcomes = []
    for budget in budgets:
        minimum = lambda result: subject_mean(result[0], train.subject)
        threshold = min(threshold_grid, key=lambda t: minimum(replay(train, budget, gradient_policy(train, t))))
        observed = {"lq_gradient": replay(valid, budget, gradient_policy(valid, threshold))}
        row = {"budget": budget, "lq_gradient": {
            **metrics(valid, observed["lq_gradient"], budget),
            "threshold": float(threshold),
        }}
        for name, (learning, held_out) in gain_predictions.items():
            def penalized(gain, price):
                return lambda rows, step, remaining: gain[rows, step] - price * train.cost
            price = min(prices, key=lambda value: minimum(replay(train, budget, penalized(learning, value))))
            observed[name] = replay(valid, budget, penalized(held_out, price))
            row[name] = {**metrics(valid, observed[name], budget),
                         "lambda": float(price)}
        results.append(row)
        outcomes.append(observed)
    whole_slice = allocated_outcomes(valid, -gain_predictions["supervised_price"][1], budgets)
    return results, outcomes, whole_slice


def read_episodes(path):
    with np.load(path / "rl_train.npz") as train, np.load(path / "rl_validation.npz") as valid:
        learning, held_out = SliceEpisodes(train), SliceEpisodes(valid)
    if np.intersect1d(learning.subject, held_out.subject).size:
        raise ValueError("Training and validation participants overlap.")
    for key in ("cost", "methods", "price", "protocol_hash", "slices_per_subject", "seed"):
        np.testing.assert_array_equal(getattr(learning, key), getattr(held_out, key))
    return learning, held_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train, valid = read_episodes(args.cache)
    oracle = allocated_outcomes(valid, valid.errors, BUDGETS)
    results, _, whole_slice = fit_baselines(train, valid, BUDGETS)
    for row, optimal, supervised in zip(results, oracle, whole_slice):
        row["oracle"] = metrics(valid, optimal, row["budget"])
        row["supervised_slice"] = metrics(valid, supervised, row["budget"])
    summary = {
        "slice_seed": valid.seed,
        "training_slices": train.count, "validation_slices": valid.count,
        "training_patches": int(train.length.sum()), "validation_patches": int(valid.length.sum()),
        "validation_blocks_per_slice": np.quantile(valid.length, [0, 0.5, 1]).tolist(),
        "methods": valid.methods, "cost": valid.cost.tolist(), "noninferiority_margin": MARGIN,
        "budgets": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
