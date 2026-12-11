"""Train centered-reward Double DQN on the full cached route tree."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mri_sr.checkpoint_gate import compare, route_label
from mri_sr.offline import OfflineRoutes
from mri_sr.policies import q_network
from mri_sr.routes import DEPTH_OFFSETS, HORIZON, N_MODELS


def observations(cache, device):
    states = []
    for depth, offset in enumerate(DEPTH_OFFSETS):
        prefix = np.arange(N_MODELS**depth)
        n = len(cache.mse)
        patches = np.broadcast_to(np.arange(n)[:, None], (n, len(prefix)))
        nodes = np.broadcast_to(offset + prefix, patches.shape)
        raw = cache.observations(patches, nodes)
        history = np.zeros((len(prefix), HORIZON - 1, N_MODELS), dtype=np.float32)
        for slot in range(depth):
            history[np.arange(len(prefix)), slot, prefix // N_MODELS**(depth - slot - 1) % N_MODELS] = 1
        history = np.broadcast_to(history.reshape(len(prefix), -1), (*patches.shape, history.size // len(prefix)))
        states.append(torch.as_tensor(np.concatenate((raw, history), axis=2), device=device))
    return states


@torch.inference_mode()
def predict(network, observations, patches):
    prefix = torch.zeros_like(patches)
    for depth in range(HORIZON):
        action = network(observations[depth][patches, prefix]).argmax(dim=1)
        prefix = prefix * N_MODELS + action
    return prefix


def fixed_cost_candidates(train_cache):
    """Select the best fixed route at each discrete cost using training errors."""
    costs = train_cache.route_costs
    means = train_cache.mse.mean(axis=0, dtype=np.float64)
    routes = []
    for cost in np.unique(costs):
        group = np.flatnonzero(costs == cost)
        routes.append(group[means[group].argmin()])
    return routes, means


def match_fixed_cost(target, costs, routes, means):
    """Minimize training MSE among fixed-route mixtures at the given mean cost."""
    target = float(np.clip(target, costs[routes[0]], costs[routes[-1]]))
    candidates = [(means[i], i, i, 0.0) for i in routes if costs[i] == target]
    for low in routes:
        for high in routes:
            if costs[low] < target < costs[high]:
                weight = (target - costs[low]) / (costs[high] - costs[low])
                loss = (1 - weight) * means[low] + weight * means[high]
                candidates.append((loss, low, high, weight))
    _, low, high, weight = min(candidates)
    return low, high, float(weight)


def train(train_cache, validation, budget, evaluation_budget, seed, updates, every, device, log,
          final_checkpoint=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    v_mse, subjects = validation.mse, validation.keys[:, 0]
    costs = train_cache.route_costs
    feasible = np.flatnonzero(costs <= evaluation_budget)
    fixed = int(feasible[train_cache.mse[:, feasible].mean(axis=0).argmin()])
    routes, means = fixed_cost_candidates(train_cache)
    baseline = v_mse[:, fixed]
    centered = train_cache.mse[:, fixed, None] - train_cache.mse
    scale = max(float(centered.std()), 1e-8)
    rewards = torch.as_tensor(centered / scale, device=device)
    states, validation_states = observations(train_cache, device), observations(validation, device)
    online = q_network(states[0].shape[-1]).to(device)
    target = q_network(states[0].shape[-1]).to(device)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.AdamW(online.parameters(), lr=3e-4)
    patches = torch.arange(len(v_mse), device=device)
    train_patches = torch.arange(len(train_cache.mse), device=device)
    cost_gpu = torch.as_tensor(costs, dtype=torch.float32, device=device)
    dual = 0.0
    charge = [torch.as_tensor(train_cache.charge(offset + np.arange(N_MODELS**depth)[:, None],
                                                np.arange(N_MODELS)[None]), device=device)
              for depth, offset in enumerate(DEPTH_OFFSETS)]
    best = None
    for update in range(1, updates + 1):
        depth = int(rng.integers(HORIZON))
        patch = torch.randint(len(train_cache.mse), (128,), device=device)
        prefix = torch.randint(N_MODELS**depth, (128,), device=device)
        action = torch.randint(N_MODELS, (128,), device=device)
        next_prefix = prefix * N_MODELS + action
        with torch.no_grad():
            reward = -dual * charge[depth][prefix, action]
            if depth == HORIZON - 1:
                reward = reward + rewards[patch, next_prefix]
            else:
                following = states[depth + 1][patch, next_prefix]
                best_action = online(following).argmax(dim=1, keepdim=True)
                reward = reward + target(following).gather(1, best_action).ravel()
        estimate = online(states[depth][patch, prefix]).gather(1, action[:, None]).ravel()
        loss = nn.functional.smooth_l1_loss(estimate, reward)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), 5)
        optimizer.step()
        if update % 100 == 0:
            target.load_state_dict(online.state_dict())
            if train_cache.c:
                chosen = predict(online, states, train_patches)
                dual = max(0.0, dual + 0.03 * (float(cost_gpu[chosen].mean()) - budget))
        if update % every == 0 or update == updates:
            selected = predict(online, validation_states, patches).cpu().numpy()
            error, cost = validation.outcomes(selected)
            quality = compare(baseline, error, subjects, seed=2026)
            mean_cost = float(cost.mean())
            low, high, weight = match_fixed_cost(mean_cost, costs, routes, means)
            matched_cost = (1 - weight) * costs[low] + weight * costs[high]
            if not np.isclose(matched_cost, mean_cost, rtol=0, atol=1e-9):
                raise RuntimeError("Fixed-route mixture did not match validation cost.")
            matched_error = (1 - weight) * v_mse[:, low] + weight * v_mse[:, high]
            matched = compare(matched_error, error, subjects, seed=2026)
            row = {
                "seed": seed, "price": train_cache.c, "update": update, "fixed": route_label(fixed),
                "validation_cost": mean_cost, "dual": dual,
                "mse": quality["candidate_mse"], "relative_reduction": quality["relative_reduction"],
                "relative_ci_low": quality["relative_reduction_ci95"][0],
                "relative_ci_high": quality["relative_reduction_ci95"][1],
                "training_budget": budget, "evaluation_budget": evaluation_budget,
                "budget_pass": mean_cost <= evaluation_budget + 1e-7,
                "matched_fixed_low": route_label(low), "matched_fixed_high": route_label(high),
                "matched_high_weight": weight, "matched_cost": float(matched_cost),
                "matched_mse": matched["baseline_mse"],
                "matched_mse_reduction": matched["mse_reduction"],
                "matched_mse_ci_low": matched["mse_reduction_ci95"][0],
                "matched_mse_ci_high": matched["mse_reduction_ci95"][1],
                "matched_relative_reduction": matched["relative_reduction"],
                "matched_relative_ci_low": matched["relative_reduction_ci95"][0],
                "matched_relative_ci_high": matched["relative_reduction_ci95"][1],
            }
            log.writerow(row)
            priority = (not row["budget_pass"], row["mse"])
            if best is None or priority < best[0]:
                best = priority, row
    if final_checkpoint is not None:
        temporary = final_checkpoint.with_suffix(".tmp")
        torch.save({
            "model": {key: value.detach().cpu() for key, value in online.state_dict().items()},
            "feature_center": torch.from_numpy(train_cache.feature_center),
            "feature_scale": torch.from_numpy(train_cache.feature_scale),
            "obs_scale": torch.from_numpy(train_cache.obs_scale),
            "validation": row,
        }, temporary)
        temporary.replace(final_checkpoint)
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--price", type=float, nargs="+", default=[0.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(2026, 2031)))
    parser.add_argument("--updates", type=int, default=50000)
    parser.add_argument("--every", type=int, default=1000)
    parser.add_argument("--budget", type=float, default=5.0)
    parser.add_argument("--evaluation-budget", type=float,
                        help="Validation budget and fixed reward reference; defaults to --budget.")
    parser.add_argument("--save-final", action="store_true",
                        help="Save the final update and training normalization per price and seed.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluation_budget = args.budget if args.evaluation_budget is None else args.evaluation_budget
    if min(args.updates, args.every) < 1 or min(args.budget, evaluation_budget) < 4 or min(args.price) < 0:
        parser.error("Updates, budget, or price outside the supported range")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    columns = ("seed", "price", "update", "fixed", "validation_cost", "dual", "mse",
               "relative_reduction", "relative_ci_low", "relative_ci_high",
               "training_budget", "evaluation_budget", "budget_pass",
               "matched_fixed_low", "matched_fixed_high", "matched_high_weight", "matched_cost",
               "matched_mse", "matched_mse_reduction", "matched_mse_ci_low", "matched_mse_ci_high",
               "matched_relative_reduction", "matched_relative_ci_low", "matched_relative_ci_high")
    best = []
    with (
        np.load(args.routes / "rl_train.npz") as train_data,
        np.load(args.routes / "rl_validation.npz") as valid_data,
        (args.output / "learning.csv").open("w", encoding="utf-8", newline="") as stream,
    ):
        log = csv.DictWriter(stream, fieldnames=columns)
        log.writeheader()
        for price in args.price:
            train_cache = OfflineRoutes(train_data, price)
            validation = OfflineRoutes(valid_data, price, train_cache)
            for seed in args.seeds:
                final_checkpoint = args.output / f"refit-{price:g}-{seed}.pt" if args.save_final else None
                row = train(train_cache, validation, args.budget, evaluation_budget, seed, args.updates,
                            args.every, args.device, log, final_checkpoint)
                best.append(row)
                stream.flush()
                (args.output / "best.json").write_text(
                    json.dumps(best, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                print(row, flush=True)


if __name__ == "__main__":
    main()
