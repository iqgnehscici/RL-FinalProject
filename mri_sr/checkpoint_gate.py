"""Evaluate the three checkpoint questions on held-out validation participants."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from mri_sr.routes import ROUTES


SAME_MODEL = np.flatnonzero((ROUTES == ROUTES[:, :1]).all(axis=1))


def compare(a, b, subjects, seed=2026):
    ids = np.unique(subjects)
    baseline, candidate = (
        np.array([values[subjects == subject].mean() for subject in ids])
        for values in (a, b)
    )
    difference = baseline - candidate
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(ids), size=(10000, len(ids)))
    ci = np.quantile(difference[samples].mean(axis=1), [0.025, 0.975])
    denominator = baseline[samples].mean(axis=1)
    positive = denominator > 0
    relative = difference[samples[positive]].mean(axis=1) / denominator[positive]
    return {
        "subjects": len(ids),
        "baseline_mse": float(baseline.mean()),
        "candidate_mse": float(candidate.mean()),
        "mse_reduction": float(difference.mean()),
        "mse_reduction_ci95": ci.tolist(),
        "relative_reduction": float(difference.mean() / baseline.mean()) if baseline.mean() else None,
        "relative_reduction_ci95": np.quantile(relative, [0.025, 0.975]).tolist() if len(relative) else None,
    }


def route_label(index):
    return "".join("ABCD"[model] for model in ROUTES[index])


def evaluate(train, valid, seed=2026):
    learning, held_out = train["mse"], valid["mse"]
    mean_error = learning.mean(axis=0)
    fixed = int(np.argmin(mean_error))
    single = int(SAME_MODEL[np.argmin(mean_error[SAME_MODEL])])
    candidates = np.argsort(mean_error, kind="stable")[:12]
    predictor = ExtraTreesRegressor(
        n_estimators=128, max_depth=5, min_samples_leaf=24, random_state=seed, n_jobs=1
    )
    predictor.fit(train["features"], learning[:, candidates])
    chosen = candidates[np.argmin(predictor.predict(valid["features"]), axis=1)]
    prefix = int(np.argmin(learning.reshape(-1, 64, 4).min(axis=2).mean(axis=0)))
    last = held_out[:, 4 * prefix:4 * prefix + 4].min(axis=1)
    oracle = held_out.min(axis=1)
    subjects = valid["keys"][:, 0]
    fixed_vs_single = compare(held_out[:, single], held_out[:, fixed], subjects, seed)
    adaptive_vs_fixed = compare(held_out[:, fixed], held_out[np.arange(len(chosen)), chosen], subjects, seed)
    all_vs_last = compare(last, oracle, subjects, seed)
    passes = {
        "relay": fixed_vs_single["mse_reduction_ci95"][0] > 0,
        "adaptation": adaptive_vs_fixed["mse_reduction_ci95"][0] > 0,
        "multistep": (
            all_vs_last["mse_reduction_ci95"][0] > 0
            and all_vs_last["relative_reduction"] >= 0.01
        ),
    }
    if passes["adaptation"] and passes["multistep"]:
        decision = "main"
    elif passes["adaptation"]:
        decision = "fallback"
    else:
        decision = "retry_diversity_once"
    return {
        "best_single": route_label(single),
        "best_fixed": route_label(fixed),
        "best_prefix_for_last_step": route_label(4 * prefix)[:-1],
        "candidates": [route_label(index) for index in candidates],
        "fixed_vs_single": fixed_vs_single,
        "adaptive_vs_fixed": adaptive_vs_fixed,
        "oracle_all_vs_last": all_vs_last,
        "pass": passes,
        "decision": decision,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.train) as train, np.load(args.validation) as valid:
        result = evaluate(train, valid)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
