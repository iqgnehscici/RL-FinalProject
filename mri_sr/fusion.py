"""Train and validate two-network actions with online MRI model inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mri_sr.checkpoint_gate import compare
from mri_sr.dataset import routing_patches
from mri_sr.inference import FUSION_ACTIONS, action_tables, fixed_policy, run_pool
from mri_sr.policies import q_network
from mri_sr.route_cache import load_pool, patches_on_device
from mri_sr.train import checkpoint, image_mse


BUDGETS = (4.5, 6.0, 8.0, 10.0)
PRICE = 0.25
INPUTS = 17


def observations(depth, context, location, cost, progress, divergence, price):
    steps = F.one_hot(torch.full_like(location, depth), 4).float()
    current = F.one_hot(location, 5)[:, :4].float()
    signal_scale = context.new_tensor([0.3, 0.15, 0.06, 0.04])
    return torch.cat((
        context / signal_scale, steps, current, cost[:, None].float() / (8 + 11 * price),
        progress / 0.05, divergence[:, None].clamp_min(0) / 0.05,
        (divergence < 0).float()[:, None],
    ), dim=1)


def deployed_policy(model, price):
    def select(depth, context, location, cost, progress, divergence):
        features = observations(depth, context, location, cost, progress, divergence, price)
        with torch.autocast(context.device.type, enabled=False):
            return model(features).argmax(dim=1)

    return select


class Replay:
    def __init__(self, capacity, device):
        self.start, self.size = 0, 0
        self.current = torch.empty(capacity, INPUTS, device=device)
        self.following = torch.empty_like(self.current)
        self.action = torch.empty(capacity, dtype=torch.long, device=device)
        self.reward = torch.empty(capacity, device=device)
        self.cost = torch.empty_like(self.reward)
        self.done = torch.empty_like(self.reward)

    def append(self, current, following, action, reward, cost, done):
        n, capacity = len(action), len(self.action)
        indices = (torch.arange(n, device=action.device) + self.start) % capacity
        for storage, data in zip(
            (self.current, self.following, self.action, self.reward, self.cost, self.done),
            (current, following, action, reward, cost, done),
        ):
            storage[indices] = data
        self.start, self.size = (self.start + n) % capacity, min(self.size + n, capacity)

    def draw(self, batch, generator):
        idx = torch.randint(self.size, (batch,), device=self.action.device, generator=generator)
        return tuple(data[idx] for data in (
            self.current, self.following, self.action, self.reward, self.cost, self.done
        ))


def fit(models, schedule, examples, device, price, budget, error_scale, batches, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    online, target = (q_network(INPUTS, len(FUSION_ACTIONS)).to(device) for _ in range(2))
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.AdamW(online.parameters(), lr=5e-4)
    replay = Replay(75000, device)
    calls, messages, _ = (torch.as_tensor(x, device=device) for x in action_tables(FUSION_ACTIONS))
    size, dual = 32, 0.0
    for batch in range(1, batches + 1):
        rows = [examples[i] for i in rng.integers(len(examples), size=size)]
        lq, expected, k, keys = patches_on_device(rows, device)
        states, moves, charges = [], [], []

        def select(depth, context, location, cost, progress, divergence):
            inputs = observations(depth, context, location, cost, progress, divergence, price)
            with torch.autocast(device.type, enabled=False):
                greedy = online(inputs).argmax(dim=1)
            probability = max(0.12, 0.9 * (1 - batch / (batches * 0.65)))
            explore = torch.rand(size, device=device, generator=generator) < probability
            random = torch.randint(len(FUSION_ACTIONS), (size,), device=device, generator=generator)
            action = torch.where(explore, random, greedy)
            states.append(inputs)
            moves.append(action)
            charges.append(calls[action] + price * messages[location, action])
            return action

        prediction, spent_calls, transfers, _ = run_pool(
            models, schedule, lq, keys.tolist(), select, FUSION_ACTIONS, price
        )
        reward = lq.new_zeros(4, size)
        reward[-1] = -image_mse(prediction, expected, k) / error_scale
        done = lq.new_zeros(4, size)
        done[-1] = 1
        replay.append(
            torch.cat(states), torch.cat((*states[1:], torch.zeros_like(states[-1]))),
            torch.cat(moves), reward.flatten(), torch.cat(charges), done.flatten(),
        )
        for _ in range(4):
            current, following, action, utility, cost, final = replay.draw(128, generator)
            with torch.no_grad():
                chosen = online(following).argmax(dim=1, keepdim=True)
                next_value = target(following).gather(1, chosen)[:, 0]
                value = utility - dual * cost + (1 - final) * next_value
            output = online(current).gather(1, action[:, None])[:, 0]
            loss = F.smooth_l1_loss(output, value)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), 5)
            optimizer.step()
        if batch % 20 == 0:
            target.load_state_dict(online.state_dict())
            _, calls_used, transfers_used, _ = run_pool(
                models, schedule, lq, keys.tolist(), deployed_policy(online, price),
                FUSION_ACTIONS, price,
            )
            spend = float((calls_used + price * transfers_used).mean())
            dual = max(0.0, dual + 0.04 * (spend - budget))
        if batch % 100 == 0:
            print(f"budget={budget} batch={batch} dual={dual:.4f}", flush=True)
    return online.eval(), dual


def measure(models, schedule, examples, device, price, select):
    errors, calls, messages, routes = [], [], [], []
    for i in range(0, len(examples), 128):
        lq, expected, k, keys = patches_on_device(examples[i:i + 128], device)
        result, n, m, path = run_pool(
            models, schedule, lq, keys.tolist(), select, FUSION_ACTIONS, price
        )
        errors.append(image_mse(result, expected, k).cpu().numpy())
        calls.append(n.cpu().numpy())
        messages.append(m.cpu().numpy())
        routes.append(path.cpu().numpy())
    return tuple(np.concatenate(values) for values in (errors, calls, messages, routes))


def cost_of(order, price):
    calls, transfers, nexts = action_tables(FUSION_ACTIONS)
    total, location = 0.0, 4
    for action in order:
        total += calls[action] + price * transfers[location, action]
        location = nexts[location, action]
    return total


def run(args):
    device = torch.device(args.device)
    models, schedule = load_pool(args.checkpoints, device, args.diverse)
    train = list(routing_patches(args.data, "rl_train", 64, 2026))
    valid = list(routing_patches(args.data, "rl_validation", 64, 2026))
    subjects = np.array([item[3][0] for item in valid])
    error_scale = float(np.mean([np.square((x - y) * k).mean() for x, y, k, _ in train]))
    fixed = tuple("ABCD".index(value) for value in args.fixed)
    reference, _, _, _ = measure(models, schedule, valid, device, args.price, fixed_policy(fixed))
    options = [fixed]
    for index in range(4, len(FUSION_ACTIONS)):
        options.extend((*fixed[:i], index, *fixed[i + 1:]) for i in range(4))
        options.append((index,) * 4)
    reference_subset = train[::4]
    quality = [
        measure(models, schedule, reference_subset, device, args.price, fixed_policy(order))[0].mean()
        for order in options
    ]
    results = []
    args.output.mkdir(parents=True, exist_ok=True)
    for budget in args.budgets:
        net, dual = fit(
            models, schedule, train, device, args.price, budget, error_scale, args.batches, args.seed
        )
        fixed_order = min(
            (i for i, option in enumerate(options) if cost_of(option, args.price) <= budget),
            key=quality.__getitem__,
        )
        methods = {
            "fixed_fusion": fixed_policy(options[fixed_order]),
            "adaptive_fusion": deployed_policy(net, args.price),
        }
        for name, policy in methods.items():
            error, calls, messages, routes = measure(models, schedule, valid, device, args.price, policy)
            cost = float((calls + args.price * messages).mean())
            row = {
                "budget": budget, "method": name, "cost": cost, "feasible": cost <= budget + 1e-7,
                "calls": float(calls.mean()), "transfers": float(messages.mean()),
                "selection": [np.bincount(step, minlength=len(FUSION_ACTIONS)).tolist() for step in routes.T],
                **compare(reference, error, subjects),
            }
            if name == "fixed_fusion":
                row["order"] = options[fixed_order]
            results.append(row)
        checkpoint(args.output / f"fusion-{budget:g}.pt", {
            "state": net.state_dict(), "price": args.price, "dual": dual, "budget": budget,
            "fixed_order": options[fixed_order],
        })
        (args.output / "validation.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed", default="DDDD")
    parser.add_argument("--price", type=float, default=PRICE)
    parser.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    parser.add_argument("--batches", type=int, default=400)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--diverse", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if len(args.fixed) != 4 or any(model not in "ABCD" for model in args.fixed):
        parser.error("--fixed requires four letters from ABCD.")
    if min(args.budgets) < cost_of(tuple("ABCD".index(x) for x in args.fixed), args.price):
        parser.error("The reference order must fit every requested budget.")
    run(args)


if __name__ == "__main__":
    main()
