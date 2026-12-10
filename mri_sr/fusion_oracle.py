"""Exact fusion path lower bounds on a small validation-only patch sample."""

import argparse
from itertools import islice, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import torch

from mri_sr.dataset import routing_patches
from mri_sr.fusion import BUDGETS, PRICE
from mri_sr.inference import FUSION_ACTIONS, action_tables
from mri_sr.route_cache import load_pool, patches_on_device
from mri_sr.routes import _model_prediction, route_noise


ACTIONS = len(FUSION_ACTIONS)


def costs(price):
    routes = np.array(list(product(range(ACTIONS), repeat=4)))
    calls, messages, next_location = action_tables(FUSION_ACTIONS)
    location = np.full(len(routes), 4)
    total = calls[routes].sum(axis=1).astype(np.float64)
    for turn in routes.T:
        total += price * messages[location, turn]
        location = next_location[location, turn]
    return total


@torch.inference_mode()
def terminal_errors(models, schedule, lq, target, scale, noise):
    batch, *shape = lq.shape
    state = schedule.initial(lq, noise[0])[:, None]
    with torch.autocast(lq.device.type, enabled=lq.is_cuda, dtype=torch.float16):
        for depth, t in enumerate((4, 3, 2, 1)):
            width = state.shape[1]
            inputs = lq[:, None].expand_as(state).reshape(-1, *shape)
            raw = [
                _model_prediction(model, state.reshape(-1, *shape), inputs, t, 128)
                .reshape(batch, width, *shape)
                for model in models
            ]
            averages = [raw[group[0]] if len(group) == 1 else (raw[group[0]] + raw[group[1]]) / 2
                        for group in FUSION_ACTIONS]
            if t == 1:
                errors = [
                    (value.float() - target[:, None]).square().mean(dim=(2, 3, 4))
                    for value in averages
                ]
                return (torch.stack(errors, dim=2).reshape(batch, -1) * scale[:, None].square()).cpu().numpy()
            predicted = torch.stack(averages, dim=2).reshape(batch, width * ACTIONS, *shape)
            state = schedule.reverse(
                state.repeat_interleave(ACTIONS, dim=1), predicted, t, noise[depth + 1, :, None]
            )
    raise AssertionError("A four-step path must have a terminal step.")


def lower_bound(errors, prices, budget):
    reduced_cost = np.unique(prices)
    quality = np.stack([errors[:, prices == charge].min(axis=1) for charge in reduced_cost], axis=1)
    excess = reduced_cost - budget
    max_weight = max(float(quality.max()) / 0.25, 1e-5)

    def loss(weight):
        return -float((quality + weight * excess).min(axis=1).mean())

    dual = minimize_scalar(loss, bounds=(0, max_weight), method="bounded",
                           options={"xatol": 1e-10})
    return max(-loss(0), -float(dual.fun))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--price", type=float, default=PRICE)
    parser.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    parser.add_argument("--diverse", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    models, schedule = load_pool(args.checkpoints, device, args.diverse)
    examples = list(routing_patches(args.data, "rl_validation", 42, 2027))
    rng = np.random.default_rng(2027)
    selected = [examples[index] for index in rng.choice(len(examples), 500, replace=False)]
    errors = []
    for batch in range(0, len(selected), 4):
        lq, target, scale, keys = patches_on_device(selected[batch:batch + 4], device)
        noise = route_noise(keys.tolist(), lq.shape[1:], device)
        errors.append(terminal_errors(models, schedule, lq, target, scale, noise))
        if batch % 40 == 0:
            print(f"Fusion oracle: {batch + len(lq)}/500", flush=True)
    mse, charge = np.concatenate(errors), costs(args.price)
    report = {
        "patches": len(mse), "routes": mse.shape[1],
        "unconstrained_oracle_mse": float(mse.min(axis=1).mean()),
        "by_budget": [{
            "budget": budget,
            "hard_budget_oracle_mse": float(mse[:, charge <= budget].min(axis=1).mean()),
            "mean_budget_mse_lower_bound": lower_bound(mse, charge, budget),
        } for budget in args.budgets],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
