"""Exact and learned allocation with free or costly information about upgrades."""

import argparse
import csv
from functools import cache
from itertools import product
import json
from pathlib import Path

import numpy as np

from mri_sr.synthetic import call_cost, fixed_order_values, solve, tabular, transition, value_of


BLOCKS, BUDGET, UPGRADE = 4, 250, 100
HIDDEN, CLOSED = -1, -2
PRICES = (0, 0.1, 0.25, 0.5, 1, 2)


def fusion_gain(r, rho, mean):
    common = np.array([-1, 1, -1, 1])[:, None] * np.sqrt((1 + r) / 2)
    difference = np.array([-1, 1])[None, :] * np.sqrt((1 - r) / 2)
    left = mean * (1 + 0.55 * (common + difference))
    right = mean * (1 + 0.55 * (common - difference))
    fused = (left + right + 2 * rho * np.sqrt(left * right)) / 4
    return left - fused


def plan(values):
    """Equal upgrade prices make the exact early allocation a top-k selection."""
    slots = BUDGET // UPGRADE
    return np.maximum(np.sort(values, axis=-1)[..., -slots:], 0).sum(axis=-1)


class Allocation:
    def __init__(self, gain, price):
        self.gain = gain
        self.probe = round(25 + 100 * price)
        self.start = (BUDGET, (HIDDEN,) * BLOCKS)
        self.stop = 2 * BLOCKS

    def moves(self, state):
        balance, status = state
        yield self.stop, ((0.0, None),)
        for i, observed in enumerate(status):
            if observed == CLOSED:
                continue
            if balance >= UPGRADE:
                gain = self.gain[i].mean() if observed == HIDDEN else self.gain[i, observed]
                following = status[:i] + (CLOSED,) + status[i + 1:]
                yield i, ((float(gain), (balance - UPGRADE, following)),)
            if observed == HIDDEN and balance >= self.probe + UPGRADE:
                yield BLOCKS + i, tuple(
                    (0.0, (balance - self.probe, status[:i] + (signal,) + status[i + 1:]))
                    for signal in (0, 1)
                )

    def value(self, policy=None):
        @cache
        def visit(state):
            if state is None:
                return 0.0
            actions = dict(self.moves(state))
            if policy is not None:
                actions = {policy[state]: actions[policy[state]]}
            return max(np.mean([gain + visit(following) for gain, following in branches])
                       for branches in actions.values())

        return float(visit(self.start))

    def training_arrays(self):
        states, indices = [self.start], {self.start: 0}
        examples = []
        for state in states:
            for action, branches in self.moves(state):
                pair = []
                for gain, following in branches:
                    if following is not None and following not in indices:
                        indices[following] = len(states)
                        states.append(following)
                    pair.append((gain, indices.get(following, 0), following is not None))
                examples.append((indices[state], action, pair[0], pair[-1]))
        balance = np.array([s[0] for s in states])[:, None] / BUDGET
        patch_state = np.array([s[1] for s in states])
        design = np.column_stack((balance, np.eye(4)[patch_state + 2].reshape(len(states), -1)))
        mask = np.zeros((len(states), self.stop + 1), dtype=bool)
        mask[tuple(np.array([(s, a) for s, a, _, _ in examples]).T)] = True
        return states, design, mask, examples


def learn(env, steps, seed, reward_unit):
    import torch
    from mri_sr.policies import q_network

    torch.manual_seed(seed)
    states, design, mask, examples = env.training_arrays()
    current, action, first, second = zip(*examples)
    current, action = (torch.tensor(values) for values in (current, action))
    branches = torch.tensor(np.array([first, second]).transpose(1, 0, 2), dtype=torch.float32)
    design, mask = torch.tensor(design, dtype=torch.float32), torch.tensor(mask)
    online = q_network(design.shape[1], mask.shape[1])
    target = q_network(design.shape[1], mask.shape[1])
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.AdamW(online.parameters(), lr=0.001)
    for step in range(steps):
        rows = torch.randint(len(examples), (96,))
        gain, following, live = branches[rows, torch.randint(2, (len(rows),))].T
        following = following.long()
        with torch.no_grad():
            chosen = online(design[following]).masked_fill(~mask[following], -torch.inf).argmax(1, keepdim=True)
            expected = gain / reward_unit + live * target(design[following]).gather(1, chosen).ravel()
        estimate = online(design[current[rows]]).gather(1, action[rows, None]).ravel()
        loss = torch.nn.functional.smooth_l1_loss(estimate, expected)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 50 == 0:
            target.load_state_dict(online.state_dict())
    with torch.no_grad():
        actions = online(design).masked_fill(~mask, -torch.inf).argmax(1).tolist()
    return env.value(dict(zip(states, actions)))


def experiment(correlations, route_reference, steps):
    with correlations.open(encoding="utf-8", newline="") as stream:
        observed = list(csv.DictReader(stream))
    terminal = [row for row in observed if int(row["step"]) == 1]
    r_mri, rho_mri = (float(np.median([float(row[key]) for row in terminal]))
                      for key in ("difficulty_r", "direction_rho"))
    mean = float(np.mean([float(row[key]) for row in terminal for key in ("left_mse", "right_mse")]))
    samples = np.array(list(product((0, 1), repeat=BLOCKS)))
    rows = []
    for r, price in product(sorted({0, 0.25, 0.5, 0.75, 0.9, 0.98, r_mri, 1}), PRICES):
        gain = fusion_gain(r, rho_mri, mean)
        visible = float(plan(gain[np.arange(BLOCKS), samples]).mean())
        blind = float(plan(gain.mean(axis=1)))
        env = Allocation(gain, price)
        paid = env.value()
        assert blind <= paid + 1e-12 and paid <= visible + 1e-12
        learned = []
        if (r, price) in {(0.5, 0.25), (r_mri, 0.25), (0.5, 1)}:
            learned = [learn(env, steps, seed, mean) for seed in (2026, 2027, 2028)]
            assert all(value <= paid + 1e-12 for value in learned)
        rows.append({"r": r, "c": price, "early_plan": visible, "blind_plan": blind,
                     "paid_dp": paid, "paid_dqn": learned})

    route_scan = []
    axis = sorted({*np.linspace(0, 1, 51), r_mri})
    for r, price in product(axis, PRICES):
        single, actions = transition(r, rho_mri)
        costs, destinations = call_cost(actions, price)
        optimal = solve(single, costs, destinations, 0.15)[1]
        fixed = fixed_order_values(single, price, 0.15).mean(axis=0).min()
        fused, actions = transition(r, rho_mri, fusion=True)
        costs, destinations = call_cost(actions, price)
        fusion = solve(fused, costs, destinations, 0.15)[1]
        route_scan.append({"r_proxy": r, "c": price, "fixed": fixed, "dp": optimal, "fusion_dp": fusion})
    with route_reference.open(encoding="utf-8", newline="") as stream:
        route_q = [{"r_proxy": float(row["r"]), "c": float(row["c"]),
                    "gain": float(row["fixed"]) - float(row["q"])} for row in csv.DictReader(stream)]
    for price in PRICES:
        probabilities, actions = transition(r_mri, rho_mri)
        costs, destinations = call_cost(actions, price)
        policy = tabular(probabilities, costs, destinations, 0.15, 20000, 2026)
        fixed = fixed_order_values(probabilities, price, 0.15).mean(axis=0).min()
        route_q.append({"r_proxy": r_mri, "c": price,
                        "gain": float(fixed - value_of(policy, probabilities, costs, destinations, 0.15))})
    return {
        "calibration": {"step": 1, "r_median": r_mri, "rho_median": rho_mri, "mean_mse": mean,
                        "r_range": [min(float(x["difficulty_r"]) for x in observed),
                                    max(float(x["difficulty_r"]) for x in observed)],
                        "rho_range": [min(float(x["direction_rho"]) for x in observed),
                                      max(float(x["direction_rho"]) for x in observed)]},
        "budget": BUDGET / UPGRADE, "probe_cost": "0.25+c", "updates": steps,
        "information": rows, "route_scan": route_scan, "route_q": route_q,
    }


def draw(result, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    r_mri = result["calibration"]["r_median"]
    rho = result["calibration"]["rho_median"]
    rows = result["information"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, routes, title in (
        (axes[0, 0], result["route_q"], "Four-step tabular Q vs fixed route"),
        (axes[0, 1], [{**row, "gain": row["fixed"] - row["fusion_dp"]}
                      for row in result["route_scan"]], rf"Four-step fusion DP ($\rho={rho:.3f}$)"),
    ):
        r_axis = sorted({row["r_proxy"] for row in routes})
        gains = np.array([row["gain"] for row in sorted(routes, key=lambda row: (row["r_proxy"], row["c"]))])
        limit = abs(gains).max()
        pixels = ax.pcolormesh(PRICES, r_axis, gains.reshape(len(r_axis), len(PRICES)),
                               shading="nearest", cmap="RdBu", vmin=-limit, vmax=limit)
        ax.scatter(PRICES, [r_mri] * len(PRICES), c="black", marker="x", s=23, label="MRI numeric anchor")
        ax.set(title=title, xlabel="Communication cost c", ylabel="Specialization proxy r")
        ax.legend(loc="lower left", fontsize=8)
        fig.colorbar(pixels, ax=ax, label="Penalized loss reduction")
    for price in (0, 0.25, 0.5, 1):
        group = sorted((row for row in result["route_q"] if row["c"] == price), key=lambda row: row["r_proxy"])
        axes[1, 0].plot([row["r_proxy"] for row in group], [row["gain"] for row in group],
                        marker=".", label=f"c={price:g}")
    axes[1, 0].axhline(0, color="0.6", linewidth=0.8)
    axes[1, 0].axvline(r_mri, color="0.3", ls="--")
    axes[1, 0].set(xlabel="Specialization proxy r", ylabel="Penalized loss reduction",
                   title="Learned routing gain over fixed as r varies")
    axes[1, 0].legend()
    group = [row for row in rows if row["c"] == 0.25]
    for key, label, style in (("early_plan", "Early exact plan", "-o"),
                              ("paid_dp", "Paid adaptive DP", "-s"),
                              ("blind_plan", "Blind plan", "--")):
        axes[1, 1].plot([row["r"] for row in group], [1e6 * row[key] for row in group], style, label=label)
    learned = [row for row in group if row["paid_dqn"]]
    axes[1, 1].scatter([row["r"] for row in learned], [1e6 * np.mean(row["paid_dqn"]) for row in learned],
                       marker="x", color="black", s=55, zorder=5, label="Paid Double DQN (3 seeds)")
    axes[1, 1].axvline(r_mri, color="0.3", ls="--")
    axes[1, 1].set(xlabel="Modeled difficulty correlation r", ylabel="Expected summed MSE gain, x 10^6",
                   title="Information timing at c=0.25")
    axes[1, 1].legend(fontsize=8)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correlations", type=Path, default=Path("results/error_correlations.csv"))
    parser.add_argument("--route-reference", type=Path, default=Path("results/synthetic_routes.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=8000)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    result = experiment(args.correlations, args.route_reference, args.updates)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "synthetic_information.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    draw(result, args.output / "synthetic_information.png")


if __name__ == "__main__":
    main()
