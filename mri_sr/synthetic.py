"""Four-stage binary residual dynamics with a fully observed exact DP."""

import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np


MODELS, STEPS, START = 4, 4, 4
ORDERS = np.array(list(product(range(MODELS), repeat=STEPS)), dtype=int)


def transition(r, rho, fusion=False):
    if not 0 <= r <= 1 or not -1 <= rho <= 1:
        raise ValueError("r and rho are outside their admissible ranges")
    actions = [(i,) for i in range(MODELS)]
    if fusion:
        actions.extend(combinations(range(MODELS), 2))
    probability = np.empty((STEPS, MODELS, 2, len(actions)))
    for t, kind, bad in product(range(STEPS), range(MODELS), range(2)):
        specialty = (kind + t + bad) % MODELS
        base = 0.30 + 0.36 * bad
        values = np.full(MODELS, base)
        values[specialty] -= 0.27 * (1 - r)
        for a, group in enumerate(actions):
            i = group[0]
            if len(group) == 1:
                probability[t, kind, bad, a] = values[i]
            else:
                j = group[1]
                probability[t, kind, bad, a] = (
                    values[i] + values[j] + 2 * rho * np.sqrt(values[i] * values[j])
                ) / 4
    return probability, actions


def call_cost(actions, c):
    result = np.empty((MODELS + 1, len(actions)))
    destinations = np.empty_like(result, dtype=int)
    for location, (a, group) in product(range(MODELS + 1), enumerate(actions)):
        destination = location if location in group else group[0]
        messages = 2 * (len(group) - 1) + int(location not in group and location != START)
        result[location, a] = len(group) + c * messages
        destinations[location, a] = destination
    return result, destinations


def solve(probabilities, cost, destinations, price):
    shape = (STEPS + 1, MODELS, 2, MODELS + 1)
    values = np.zeros(shape)
    values[-1, :, 1] = 1
    decisions = np.zeros(shape[:-1] + (MODELS + 1,), dtype=int)[:-1]
    for t in reversed(range(STEPS)):
        for kind in range(MODELS):
            left = values[t + 1, kind, 0][destinations]
            right = values[t + 1, kind, 1][destinations]
            for bad in range(2):
                p = probabilities[t, kind, bad]
                options = (1 - p) * left + p * right + price * cost
                decisions[t, kind, bad] = options.argmin(axis=-1)
                values[t, kind, bad] = options.min(axis=-1)
    return decisions, values[0, :, 1, START].mean()


def tabular(probabilities, cost, destinations, price, episodes, seed):
    rng = np.random.default_rng(seed)
    q = np.zeros((STEPS, MODELS, 2, MODELS + 1, probabilities.shape[-1]))
    visits = np.zeros(q.shape, dtype=np.int32)
    kinds = rng.integers(MODELS, size=episodes)
    draws = rng.random((episodes, STEPS))
    sampled_actions = rng.integers(q.shape[-1], size=(episodes, STEPS))
    for kind, noises, actions in zip(kinds, draws, sampled_actions):
        bad, location = 1, START
        for t, (noise, action) in enumerate(zip(noises, actions)):
            state = (t, kind, bad, location, action)
            next_bad = int(noise < probabilities[t, kind, bad, action])
            next_location = destinations[location, action]
            future = next_bad if t == STEPS - 1 else q[t + 1, kind, next_bad, next_location].min()
            visits[state] += 1
            q[state] += (future + price * cost[location, action] - q[state]) / visits[state] ** 0.65
            bad, location = next_bad, next_location
    return q.argmin(axis=-1)


def value_of(policy, probabilities, cost, destinations, price):
    error, charge = np.zeros(2)
    for kind in range(MODELS):
        mass = np.zeros((2, MODELS + 1))
        mass[1, START] = 1
        for t in range(STEPS):
            after = np.zeros_like(mass)
            for bad, location in product(range(2), range(MODELS + 1)):
                action = policy[t, kind, bad, location]
                p = probabilities[t, kind, bad, action]
                dest = destinations[location, action]
                probability = mass[bad, location]
                after[:, dest] += probability * np.array([1 - p, p])
                charge += probability * cost[location, action]
            mass = after
        error += mass[1].sum()
    return (error + price * charge) / MODELS


def fixed_order_values(probabilities, c, price):
    bad = np.ones((MODELS, len(ORDERS)))
    for t, actions in enumerate(ORDERS.T):
        p = np.take(probabilities[t], actions, axis=-1)
        bad = (1 - bad) * p[:, 0] + bad * p[:, 1]
    charge = STEPS + c * (ORDERS[:, 1:] != ORDERS[:, :-1]).sum(axis=1)
    return bad + price * charge


def one_hot_linucb(values, c, price, seed, episodes=6000):
    # Ridge-UCB reduces to disjoint sample counts with one-hot context.
    rng = np.random.default_rng(seed)
    shortlist = np.argsort(values.mean(axis=0), kind="stable")[:12]
    candidate = values[:, shortlist]
    count = np.ones_like(candidate)
    reward = np.zeros_like(candidate)
    upper_loss = 1 + price * (STEPS + c * (STEPS - 1))
    charges = STEPS + c * (ORDERS[shortlist, 1:] != ORDERS[shortlist, :-1]).sum(axis=1)
    p_bad = candidate - price * charges
    for kind, noise in zip(rng.integers(MODELS, size=episodes), rng.random(episodes)):
        score = reward[kind] / count[kind] + 0.35 / np.sqrt(count[kind])
        selected = int(score.argmax())
        error = int(noise < p_bad[kind, selected])
        reward[kind, selected] += 1 - (error + price * charges[selected]) / upper_loss
        count[kind, selected] += 1
    greedy = (reward / count).argmax(axis=1)
    return candidate[np.arange(MODELS), greedy].mean()


def draw(rows, output, axis, c_grid):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    shape = (len(axis), len(c_grid))
    gains = (
        [row["fixed"] - row["q"] for row in rows],
        [row["linucb"] - row["q"] for row in rows],
        [row["q"] - row["dp"] for row in rows],
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    titles = ("Q gain over fixed", "Q gain over LinUCB", "Q excess loss over optimal")
    for ax, title, values in zip(axes, titles, gains):
        matrix = np.reshape(values, shape)
        palette = "RdBu" if matrix.min() < 0 else "Blues"
        chart = ax.pcolormesh(c_grid, axis, matrix, shading="nearest", cmap=palette)
        ax.set(xlabel="Communication price c", title=title)
        fig.colorbar(chart, ax=ax)
    axes[0].set_ylabel("Shared error difficulty r")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    axis, c_grid = np.linspace(0, 1, 7), (0, 0.1, 0.25, 0.5, 1, 2)
    rows = []
    for r, c in product(axis, c_grid):
        price = 0.15
        probabilities, actions = transition(r, rho=0.5)
        cost, destinations = call_cost(actions, c)
        policy, optimum = solve(probabilities, cost, destinations, price)
        assert np.isclose(value_of(policy, probabilities, cost, destinations, price), optimum)
        learning = tabular(probabilities, cost, destinations, price, args.episodes, 2026)
        learned = value_of(learning, probabilities, cost, destinations, price)
        values = fixed_order_values(probabilities, c, price)
        row = dict(r=r, c=c, fixed=values.mean(axis=0).min(),
                   linucb=one_hot_linucb(values, c, price, 2026), q=learned, dp=optimum)
        for rho in (0.0, 0.5, 0.9):
            conditional, pairs = transition(r, rho, fusion=True)
            charge, nexts = call_cost(pairs, c)
            row[f"fusion_dp_rho_{rho}"] = solve(conditional, charge, nexts, price)[1]
        rows.append(row)
    with (args.output / "synthetic_routes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, args.output / "synthetic_regions.png", axis, c_grid)


if __name__ == "__main__":
    main()
