"""Exact cached route values and a controlled finite-horizon FQI ablation."""

import argparse
import json
from pathlib import Path

import numpy as np

from mri_sr.checkpoint_gate import compare, route_label
from mri_sr.routes import DEPTH_OFFSETS, HORIZON, N_MODELS


def exact_values(terminal_reward):
    """Return hindsight Q values indexed by patch, depth, prefix, and action."""
    levels = []
    values = terminal_reward
    for depth in reversed(range(HORIZON)):
        q = values.reshape(len(values), N_MODELS**depth, N_MODELS)
        levels.insert(0, q)
        values = q.max(axis=2)
    return levels


def states(cache, depth, history):
    n = len(cache["mse"])
    prefixes = np.arange(N_MODELS**depth)
    width = len(prefixes)
    columns = [
        np.broadcast_to(cache["features"][:, None], (n, width, cache["features"].shape[1])),
        cache["obs"][:, DEPTH_OFFSETS[depth] + prefixes],
    ]
    for position in range(depth if history else min(depth, 1)):
        actions = prefixes // N_MODELS**position % N_MODELS
        columns.append(np.broadcast_to(np.eye(N_MODELS)[actions], (n, width, N_MODELS)))
    return np.concatenate(columns, axis=2).reshape(n * width, -1)


def fit_fqi(train, validation, rewards, history):
    predictions = []
    target = rewards
    for depth in reversed(range(HORIZON)):
        x = states(train, depth, history)
        center = x.mean(0)
        scale = np.maximum(x.std(0), 1e-6)
        quadratic = np.triu_indices(x.shape[1])

        def basis(values):
            values = np.clip((values - center) / scale, -10, 10)
            return np.column_stack((np.ones(len(values)), values,
                                    values[:, quadratic[0]] * values[:, quadratic[1]]))

        design = basis(x)
        ridge = np.eye(design.shape[1]) * (len(design) * 0.001)
        ridge[0, 0] = 0
        weights = np.linalg.solve(
            design.T @ design + ridge, design.T @ target.reshape(-1, N_MODELS)
        )
        target = (design @ weights).reshape(len(rewards), -1, N_MODELS).max(axis=2)
        prediction = basis(states(validation, depth, history)) @ weights
        predictions.insert(0, prediction.reshape(len(validation["mse"]), -1, N_MODELS))
    return predictions


def pick_routes(levels):
    route = np.zeros(len(levels[0]), dtype=int)
    indices = np.arange(len(route))
    for q in levels:
        route = route * N_MODELS + q[indices, route].argmax(axis=1)
    return route


def run(train, valid, margin):
    fixed = int(train["mse"].mean(axis=0).argmin())
    scale = float(train["lq_mse"].mean())
    targets = [-data["mse"].astype(float) / scale for data in (train, valid)]
    val_mse, subjects = valid["mse"], valid["keys"][:, 0]
    reference = val_mse[:, fixed]
    exact = exact_values(targets[1])
    patch = np.arange(len(reference))
    oracle = pick_routes(exact)
    np.testing.assert_allclose(val_mse[patch, oracle], val_mse.min(axis=1))
    summary = {
        "fixed": route_label(fixed), "communication_price": 0, "relative_noninferiority_margin": margin,
        "uniform_random": compare(reference, val_mse.mean(axis=1), subjects),
        "hindsight_oracle": compare(reference, val_mse[patch, oracle], subjects),
        "validation_reward_std_mse_units": {
            "raw": float(val_mse.std()), "centered": float((val_mse - reference[:, None]).std()),
        },
        "ablation": [],
    }
    for centered in (False, True):
        for history in (False, True):
            rewards = targets[0] - targets[0][:, fixed, None] if centered else targets[0]
            levels = fit_fqi(train, valid, rewards, history)
            route = pick_routes(levels)
            quality = compare(reference, val_mse[patch, route], subjects)
            quality["noninferior"] = quality["relative_reduction_ci95"][0] >= -margin
            prefix = np.zeros(len(reference), dtype=int)
            stages = []
            for predicted, true in zip(levels, exact):
                action = predicted[patch, prefix].argmax(axis=1)
                current = true[patch, prefix]
                regret = float(np.mean(current.max(axis=1) - current[patch, action]) * scale)
                stages.append(regret)
                prefix = prefix * N_MODELS + action
            summary["ablation"].append({
                "centered_reward": centered, "route_history": history,
                "quality": quality, "hindsight_action_regret_mse_by_depth": stages,
                "distinct_routes": len(np.unique(route)),
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=0.005)
    args = parser.parse_args()
    if not 0 < args.margin < 1:
        parser.error("--margin must lie between zero and one")
    with np.load(args.routes / "rl_train.npz") as train, np.load(args.routes / "rl_validation.npz") as valid:
        result = run(train, valid, args.margin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
