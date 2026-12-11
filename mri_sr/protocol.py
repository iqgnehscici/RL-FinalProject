"""Build the final-test manifest using validation results exclusively."""

import argparse
import csv
import json
from pathlib import Path

from mri_sr.model_cost import measure
from mri_sr.model import Denoiser


def read(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def lowest_feasible(rows, error_key="candidate_mse"):
    feasible = [row for row in rows if row["feasible"]]
    if feasible:
        return min(feasible, key=lambda row: float(row[error_key]))
    return min(rows, key=lambda row: (float(row["cost"]), float(row[error_key])))


def large_configuration(root, variant):
    rows = read(root, f"logs/{variant}-validation.json")
    return min(rows, key=lambda row: row["mse"])


def order(text):
    return ["ABCD".index(letter) for letter in text]


def main_protocol(root, price, route_run, seed):
    schedule = read(root, "checkpoints/schedule.json")["selected"]
    paths = {
        "A": "checkpoints/A/best.pt",
        "B": "checkpoints/B/best.pt",
        "C": f"checkpoints/{'C_diverse' if route_run == 'routes-retry' else 'C'}/best.pt",
        "D": f"checkpoints/D-{schedule}/best.pt",
        "large": "checkpoints/large/best.pt",
        "regression": "checkpoints/regression/best.pt",
    }
    with (root / "logs" / route_run / "rl" / "validation.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    dqn = lowest_feasible([
        {**row, "feasible": row["feasible"] == "True"} for row in rows
        if float(row["price"]) == price and row["method"] == "dqn"
    ], error_key="mse")
    fixed = read(root, f"logs/{route_run}/gate.json")["best_fixed"]
    fusion = read(root, f"logs/{route_run}/fusion/validation.json")
    adaptive = lowest_feasible([row for row in fusion if row["method"] == "adaptive_fusion"])
    budget = adaptive["budget"]
    fixed_fusion = next(row for row in fusion if row["method"] == "fixed_fusion" and row["budget"] == budget)
    large_runs = ["large"]
    if (root / "logs/large-low-validation.json").exists():
        large_runs.append("large-low")
    large_name, large_config = min(
        ((name, large_configuration(root, name)) for name in large_runs),
        key=lambda candidate: candidate[1]["mse"],
    )
    paths["large"] = f"checkpoints/{large_name}/best.pt"
    best = {
        "lq": {"type": "lq"},
        **{letter: {"type": "fixed", "order": [i] * 4} for i, letter in enumerate("ABCD")},
        "regression": {"type": "single", "model": "regression", "steps": 1, "mode": "patch"},
        "fixed": {"type": "fixed", "order": order(fixed)},
        "dqn": {"type": "dqn", "policy": "dqn"},
        "fixed_fusion": {"type": "fixed_fusion", "order": fixed_fusion["order"]},
        "adaptive_fusion": {"type": "fusion", "policy": "adaptive_fusion"},
        "adaptive_fusion_down_1": {"type": "fusion", "policy": "adaptive_fusion", "disabled": 1},
        "adaptive_fusion_down_2": {"type": "fusion", "policy": "adaptive_fusion", "disabled": 2},
        "large": {"type": "single", "model": "large", "steps": large_config["steps"],
                  "mode": large_config["mode"]},
        "large_down": {"type": "lq"},
    }
    return {
        "mode": "main", "models": paths, "methods": best, "price": price, "seed": seed,
        "small_mac": measure(Denoiser(), 64),
        "policies": {
            "dqn": f"logs/{route_run}/rl/dqn-{price:g}-{dqn['seed']}.pt",
            "adaptive_fusion": f"logs/{route_run}/fusion/fusion-{budget:g}.pt",
        },
        "selection": {
            "dqn_seed": int(dqn["seed"]), "dqn_validation_feasible": dqn["feasible"],
            "fusion_budget": budget, "fusion_validation_feasible": adaptive["feasible"],
            "large_run": large_name,
        },
        "primary_comparisons": [["dqn", "fixed"], ["adaptive_fusion", "large"]],
    }


def fallback_protocol(root, price, seed):
    rows = read(root, "logs/fallback/validation.json")
    adaptive = lowest_feasible([row for row in rows if row["method"] == "adaptive"])
    budget, mask = adaptive["budget"], adaptive["fixed_mask"]
    large = large_configuration(root, "direct_large")
    return {
        "mode": "fallback", "price": price, "seed": seed, "small_mac": measure(Denoiser(), 64),
        "models": {
            "A": "checkpoints/direct_A/best.pt", "B": "checkpoints/direct_B/best.pt",
            "C": "checkpoints/direct_C/best.pt", "D": "checkpoints/regression/best.pt",
            "large": "checkpoints/direct_large/best.pt",
        },
        "policies": {"adaptive": f"logs/fallback/direct-{budget:g}.pt"},
        "selection": {"budget": budget, "validation_feasible": adaptive["feasible"]},
        "primary_comparisons": [["adaptive", "fixed"], ["adaptive", "large"]],
        "methods": {
            "lq": {"type": "lq"},
            **{letter: {"type": "fallback_fixed", "mask": 1 << i} for i, letter in enumerate("ABCD")},
            "fixed": {"type": "fallback_fixed", "mask": mask},
            "adaptive": {"type": "fallback", "policy": "adaptive"},
            "adaptive_down_1": {"type": "fallback", "policy": "adaptive", "disabled": 1},
            "adaptive_down_2": {"type": "fallback", "policy": "adaptive", "disabled": 2},
            "large": {"type": "single", "model": "large", "steps": 1, "mode": large["mode"]},
            "large_down": {"type": "lq"},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("main", "fallback"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route-run", choices=("routes", "routes-retry"), default="routes")
    parser.add_argument("--price", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    if args.mode == "main":
        result = main_protocol(args.root, args.price, args.route_run, args.seed)
    else:
        result = fallback_protocol(args.root, args.price, args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
