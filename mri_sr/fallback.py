"""One-step small-model ensemble with an adaptive stopping action."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mri_sr.checkpoint_gate import compare
from mri_sr.dataset import routing_patches
from mri_sr.policies import q_network
from mri_sr.route_cache import patches_on_device
from mri_sr.routes import lq_features
from mri_sr.train import checkpoint, image_mse, restore_model


STOP, SUBSETS, INPUTS = 4, 16, 11
MEMBERSHIP = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(bool)
NUM_MEMBERS = MEMBERSHIP.sum(axis=1)
LEGAL = np.column_stack((~MEMBERSHIP, NUM_MEMBERS > 0))
NEXT = np.column_stack((np.arange(16)[:, None] | (1 << np.arange(4)), np.arange(16)))


def pool(root, device):
    variants = ("direct_A", "direct_B", "direct_C", "regression")
    return [restore_model(root / name / "best.pt", device)[0] for name in variants]


def set_features(lq, prediction, membership, c):
    count = membership.sum(dim=1, keepdim=True)
    weights = membership[:, :, None, None, None].float()
    average = (prediction * weights).sum(dim=1) / count.clamp_min(1)[:, :, None, None]
    spread = ((prediction - average[:, None]).square() * weights).sum(dim=1)
    spread = spread.mean(dim=(1, 2, 3)).sqrt() / count[:, 0].clamp_min(1).sqrt()
    delta = (average - lq).square().mean(dim=(1, 2, 3)).sqrt() * (count[:, 0] > 0)
    cost = count + c * (count - 1).clamp_min(0)
    return torch.cat((
        lq_features(lq) / lq.new_tensor([0.3, 0.15, 0.06, 0.04]), membership.float(),
        cost.float() / (4 + 3 * c), delta[:, None] / 0.05, spread[:, None] / 0.05,
    ), dim=1)


@torch.inference_mode()
def cache(models, source, device, c):
    features, errors, lq_errors, subjects = [], [], [], []
    membership = torch.as_tensor(MEMBERSHIP, device=device)
    while batch := list(islice(source, 96)):
        lq, target, k, keys = patches_on_device(batch, device)
        steps = torch.zeros(len(lq), dtype=torch.long, device=device)
        with torch.autocast(device.type, enabled=lq.is_cuda, dtype=torch.float16):
            predictions = torch.stack([model(lq, lq, steps) for model in models], dim=1)
        per_state, per_error = [], []
        for mask, included in enumerate(MEMBERSHIP):
            per_state.append(set_features(lq, predictions, membership[mask].expand(len(lq), -1), c))
            output = predictions[:, included].mean(dim=1) if mask else lq
            per_error.append(image_mse(output, target, k))
        features.append(torch.stack(per_state, dim=1).cpu().numpy())
        errors.append(torch.stack(per_error, dim=1).cpu().numpy())
        lq_errors.append(per_error[0].cpu().numpy())
        subjects.append(keys[:, 0])
    return tuple(np.concatenate(x) for x in (features, errors, lq_errors, subjects))


def charges(mask, action, c):
    return (action != STOP) * (1 + c * (mask != 0))


@torch.inference_mode()
def predict(model, states, device):
    patch, mask = np.arange(len(states)), np.zeros(len(states), dtype=int)
    done = np.zeros(len(states), dtype=bool)
    for _ in range(4):
        value = model(torch.as_tensor(states[patch, mask], device=device))
        allowed = torch.as_tensor(LEGAL[mask], device=device)
        action = value.masked_fill(~allowed, -torch.inf).argmax(dim=1).cpu().numpy()
        mask = np.where(done, mask, NEXT[mask, action])
        done |= (action == STOP)
    return mask


@torch.inference_mode()
def deploy(models, lq, model, price, fixed_mask=0, available=(True,) * 4):
    prediction = lq.new_zeros(len(lq), 4, *lq.shape[1:])
    mask = torch.zeros(len(lq), dtype=torch.long, device=lq.device)
    done = torch.zeros_like(mask, dtype=torch.bool)
    membership = torch.as_tensor(MEMBERSHIP, device=lq.device)
    legal = torch.as_tensor(LEGAL, device=lq.device)
    enabled = torch.as_tensor((*available, True), device=lq.device)
    for _ in range(4):
        if model is None:
            choices = legal[mask] & enabled
            fixed = torch.as_tensor((*MEMBERSHIP[fixed_mask].tolist(), True), device=lq.device)
            actions = (choices & fixed).to(torch.int32).argmax(dim=1)
        else:
            features = set_features(lq, prediction, membership[mask], price)
            actions = model(features).masked_fill(~(legal[mask] & enabled), -torch.inf).argmax(dim=1)
        active = ~done
        for i, network in enumerate(models):
            selected = (actions == i) & active
            x = lq[selected]
            if len(x):
                t = torch.zeros(len(x), dtype=torch.long, device=lq.device)
                with torch.autocast(lq.device.type, enabled=lq.is_cuda, dtype=torch.float16):
                    prediction[selected, i] = network(x, x, t)
                mask[selected] |= 1 << i
        done |= actions == STOP
        if done.all():
            break
    count = membership[mask].sum(dim=1)
    out = prediction.sum(dim=1) / count.clamp_min(1)[:, None, None, None]
    result = torch.where(count[:, None, None, None] > 0, out, lq)
    return result, count, (count - 1).clamp_min(0), mask


def train(states, errors, scale, budget, price, updates, seed, device):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model, target = (q_network(INPUTS, 5).to(device) for _ in range(2))
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    dual = 0.0
    for step in range(1, updates + 1):
        patch = rng.integers(len(states), size=128)
        mask = rng.integers(15, size=len(patch))
        action = (rng.random((len(patch), 5)) * LEGAL[mask]).argmax(axis=1)
        following = NEXT[mask, action]
        done = (action == STOP) | (following == 15)
        cost = charges(mask, action, price)
        reward = -np.where(done, errors[patch, following] / scale, 0) - dual * cost
        x = torch.as_tensor(states[patch, mask], device=device)
        y = torch.as_tensor(states[patch, following], device=device)
        with torch.no_grad():
            feasible = torch.as_tensor(LEGAL[following], device=device)
            best = model(y).masked_fill(~feasible, -torch.inf).argmax(dim=1, keepdim=True)
            next_value = target(y).gather(1, best)[:, 0]
            desired = torch.as_tensor(reward, device=device, dtype=torch.float32) + (
                torch.as_tensor(~done, device=device) * next_value
            )
        estimate = model(x).gather(1, torch.as_tensor(action[:, None], device=device))[:, 0]
        loss = F.smooth_l1_loss(estimate, desired)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % 100 == 0:
            target.load_state_dict(model.state_dict())
            chosen = predict(model, states[:256], device)
            calls = NUM_MEMBERS[chosen]
            cost = calls + price * (calls - 1)
            dual = max(0, dual + 0.05 * (cost.mean() - budget))
    return model, dual


def run(args):
    device = torch.device(args.device)
    models = pool(args.checkpoints, device)
    train_data = cache(models, routing_patches(args.data, "rl_train", 64, 2026), device, args.price)
    valid = cache(models, routing_patches(args.data, "rl_validation", 64, 2026), device, args.price)
    args.output.mkdir(parents=True, exist_ok=True)
    costs = NUM_MEMBERS + args.price * (NUM_MEMBERS - 1).clip(min=0)
    rows = []
    for budget in args.budgets:
        states, errors, lq, _ = train_data
        finite = np.flatnonzero((costs <= budget) & (NUM_MEMBERS > 0))
        fixed = int(finite[errors[:, finite].mean(axis=0).argmin()])
        model, dual = train(states, errors, lq.mean(), budget, args.price, args.updates, args.seed, device)
        states, errors, _, subjects = valid
        n = len(states)
        chosen = predict(model, states, device)
        options = {
            "fixed": np.full(n, fixed), "adaptive": chosen,
            "oracle": finite[errors[:, finite].argmin(axis=1)],
        }
        for method, masks in options.items():
            average_cost = float(costs[masks].mean())
            rows.append({
                "budget": budget, "method": method, "cost": average_cost,
                "feasible": average_cost <= budget + 1e-7, "fixed_mask": fixed,
                "selection": np.bincount(masks, minlength=16).tolist(),
                **compare(errors[:, fixed], errors[np.arange(n), masks], subjects),
            })
        checkpoint(args.output / f"direct-{budget:g}.pt", {
            "state": model.state_dict(), "dual": float(dual), "price": args.price,
            "budget": budget, "fixed_mask": fixed,
        })
    (args.output / "validation.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--price", type=float, default=0.25)
    parser.add_argument("--budgets", type=float, nargs="+", default=(1.5, 2.5, 3.5, 4.75))
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.budgets) < 1 or args.price < 0:
        parser.error("Every budget must allow at least one call.")
    run(args)


if __name__ == "__main__":
    main()
