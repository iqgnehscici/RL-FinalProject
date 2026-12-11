"""Double DQN over complete slices with a hard reconstruction budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mri_sr.checkpoint_gate import compare
from mri_sr.policies import q_network
from mri_sr.slice_budget import BUDGETS, gradient_policy, metrics, read_episodes, replay, subject_mean


def state(context, length, remaining, step, cheapest):
    left = length - step
    return torch.cat((context, (remaining / length)[:, None],
                      (remaining / left.clamp_min(1) - cheapest)[:, None],
                      (step / length)[:, None], (left / context.new_tensor(25))[:, None]), dim=1).float()


def legal_actions(cost, remaining, blocks_left):
    return cost <= remaining[:, None] - blocks_left[:, None] * cost[0] + 1e-8


@torch.no_grad()
def transitions(net, features, errors, lengths, remaining, cost, scale, epsilon):
    records = []
    for step in range(int(lengths.max())):
        active = lengths > step
        context = state(features[:, step], lengths, remaining, step, cost[0])
        valid = legal_actions(cost, remaining, lengths - step - 1)
        values = net(context).masked_fill(~valid, -torch.inf)
        random = torch.rand_like(values).masked_fill(~valid, -torch.inf).argmax(dim=1)
        actions = torch.where(torch.rand(len(values), device=values.device) < epsilon, random, values.argmax(dim=1))
        chosen = errors[:, step].gather(1, actions[:, None])[:, 0]
        reward = (errors[:, step, 0] - chosen) / scale
        remaining = remaining - torch.where(active, cost[actions], 0)
        later = lengths > step + 1
        future = features[:, min(step + 1, features.shape[1] - 1)]
        next_state = state(future, lengths, remaining, step + 1, cost[0])
        next_mask = legal_actions(cost, remaining, lengths - step - 2) | ~later[:, None]
        records.append(tuple(t[active] for t in (context, actions, reward, next_state, next_mask, later)))
    return tuple(torch.cat(group, dim=0) for group in zip(*records))


def fit(train, seed, rounds, device):
    torch.manual_seed(seed)
    center = train.features[train.active].mean(axis=0)
    spread = train.features[train.active].std(axis=0).clip(min=1e-7)
    features = torch.as_tensor((train.features - center) / spread, device=device)
    errors = torch.as_tensor(train.errors, device=device, dtype=torch.float32)
    length = torch.as_tensor(train.length, device=device)
    cost = torch.as_tensor(train.cost, device=device)
    budgets = torch.as_tensor(BUDGETS, dtype=torch.float64, device=device)
    scale = float(np.std((train.errors[:, :, :1] - train.errors)[train.active]).clip(min=1e-8))
    network = q_network(features.shape[-1] + 4, len(cost)).to(device)
    target = q_network(features.shape[-1] + 4, len(cost)).to(device)
    target.load_state_dict(network.state_dict())
    optimizer = torch.optim.AdamW(network.parameters(), lr=3e-4)
    for step in range(rounds):
        selected = torch.randint(len(length), (40,), device=device)
        balance = budgets[torch.randint(len(budgets), (len(selected),), device=device)] * length[selected]
        epsilon = max(0.1, 0.85 - step / (rounds * 0.8))
        data = transitions(network, features[selected], errors[selected], length[selected],
                           balance, cost, scale, epsilon)
        for _ in range(4):
            rows = torch.randint(len(data[0]), (128,), device=device)
            context, actions, reward, next_state, mask, later = (value[rows] for value in data)
            with torch.no_grad():
                future = network(next_state).masked_fill(~mask, -torch.inf).argmax(dim=1, keepdim=True)
                expected = reward + target(next_state).gather(1, future).ravel() * later
            predicted = network(context).gather(1, actions[:, None]).ravel()
            loss = nn.functional.smooth_l1_loss(predicted, expected)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5)
            optimizer.step()
        if (step + 1) % 20 == 0:
            target.load_state_dict(network.state_dict())
    return network.eval(), center, spread


def evaluate(net, valid, center, spread, budget, device):
    features = torch.as_tensor((valid.features - center) / spread, device=device)
    length = torch.as_tensor(valid.length, device=device)

    @torch.no_grad()
    def predict(rows, step, remaining):
        idx = torch.as_tensor(rows, device=device)
        st = state(features[idx, step], length[idx], torch.as_tensor(remaining, device=device),
                   step, valid.cost[0])
        return net(st).cpu().numpy()

    return replay(valid, budget, predict)


def summarize(valid, results, budget):
    mean_error, mean_cost = (np.mean(np.stack([row[i] for row in results]), axis=0)
                             for i in (0, 1))
    counts = np.sum([row[2] for row in results], axis=0)
    out = metrics(valid, (mean_error, mean_cost, counts), budget)
    for field in ("over_budget_slices", "max_slice_cost_per_patch"):
        out[field] = {"over_budget_slices": sum, "max_slice_cost_per_patch": max}[field](
            metrics(valid, row, budget)[field] for row in results
        )
    return out


def matched_gradient(train, valid, budget, target, error):
    gradients = train.features[train.active, 2]
    thresholds = np.r_[-np.inf, np.quantile(gradients, np.linspace(0, 1, 61)), np.inf]
    runs = []
    for threshold in thresholds:
        values, costs, _ = replay(valid, budget, gradient_policy(valid, threshold))
        runs.append((subject_mean(costs, valid.subject), values))
    below = [row for row in runs if row[0] <= target]
    above = [row for row in runs if row[0] >= target]
    if not below or not above:
        return {"matched": False, "cost_range": [min(row[0] for row in runs), max(row[0] for row in runs)]}
    cheap = max(below, key=lambda row: row[0])
    costly = min(above, key=lambda row: row[0])
    mix = (target - cheap[0]) / (costly[0] - cheap[0]) if costly[0] > cheap[0] else 0
    reference = (1 - mix) * cheap[1] + mix * costly[1]
    return {"matched": True, "expected_cost": float(target),
            "threshold_policy_costs": [cheap[0], costly[0]], "weight_on_costly_policy": float(mix),
            "dqn_vs_gradient": compare(reference, error, valid.subject)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(2026, 2031)))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Training rounds must be positive.")
    torch.set_num_threads(1)
    train, valid = read_episodes(args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    runs = []
    for seed in args.seeds:
        net, center, spread = fit(train, seed, args.rounds, device)
        runs.append([evaluate(net, valid, center, spread, budget, device) for budget in BUDGETS])
        temporary = args.output / f"seed-{seed}.tmp"
        torch.save({"model": net.state_dict(), "center": torch.from_numpy(center),
                    "spread": torch.from_numpy(spread), "cost": valid.cost.tolist()}, temporary)
        temporary.replace(args.output / f"seed-{seed}.pt")
        print(f"Completed seed {seed}", flush=True)
    baseline = json.loads(args.baselines.read_text(encoding="utf-8"))
    summaries = []
    for i, budget in enumerate(BUDGETS):
        outcomes = [row[i] for row in runs]
        aggregate = summarize(valid, outcomes, budget)
        mean_error = np.mean(np.stack([row[0] for row in outcomes]), axis=0)
        summaries.append({
            "budget": budget, "dqn": aggregate,
            "by_seed": [{"seed": seed, **metrics(valid, row, budget)}
                        for seed, row in zip(args.seeds, outcomes)],
            "matched_gradient": matched_gradient(train, valid, budget, aggregate["mean_cost"], mean_error),
        })
    summary = {**baseline, "dqn_rounds": args.rounds, "dqn_seeds": args.seeds, "dqn_results": summaries}
    destination = args.output / "evaluation.json"
    destination.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
