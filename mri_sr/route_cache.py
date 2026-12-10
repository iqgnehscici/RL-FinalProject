"""Enumerate MRI routes and measure paired per-step error correlations."""

import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from mri_sr.dataset import routing_patches
from mri_sr.routes import enumerate_routes, route_noise
from mri_sr.train import restore_model


def load_pool(root, device, diverse=False):
    name = json.loads((root / "schedule.json").read_text(encoding="utf-8"))["selected"]
    paths = [root / variant / "best.pt" for variant in "ABC"] + [root / f"D-{name}" / "best.pt"]
    if diverse:
        paths[2] = root / "C_diverse" / "best.pt"
    pairs = [restore_model(path, device) for path in paths]
    if any(schedule != pairs[0][1] for _, schedule, _ in pairs):
        raise ValueError("All models must use the selected schedule.")
    return [model for model, _, _ in pairs], pairs[0][1]


def patches_on_device(rows, device):
    lq, target, k, keys = zip(*rows)
    return (
        torch.as_tensor(np.stack(lq), device=device),
        torch.as_tensor(np.stack(target), device=device),
        torch.as_tensor(np.array(k), device=device),
        np.array(keys, dtype=np.int32),
    )


@torch.inference_mode()
def conditional_errors(models, schedule, lq, target, scale, noises):
    rows = []
    inner_products = []
    with torch.autocast(lq.device.type, enabled=lq.is_cuda, dtype=torch.float16):
        for depth, t in enumerate((4, 3, 2, 1)):
            step = torch.full((len(lq),), t, dtype=torch.long, device=lq.device)
            state = schedule.forward_state(target, lq, step, noises[depth])
            errors = torch.stack([
                ((model(state, lq, step).float() - target) * scale[:, None, None, None]).flatten(1)
                for model in models
            ])
            rows.append(errors.square().mean(dim=-1).T.cpu().numpy())
            vectors = errors.reshape(len(models), -1).double()
            inner_products.append((vectors @ vectors.T).cpu().numpy())
    return np.stack(rows, axis=1), np.stack(inner_products)


def run(args):
    device = torch.device(args.device)
    models, schedule = load_pool(args.checkpoints, device, args.diverse)
    examples = routing_patches(args.data, args.split, args.per_subject, args.seed)
    groups = []
    dot_products = np.zeros((4, 4, 4))
    while batch := list(islice(examples, args.batch_size)):
        lq, target, scales, keys = patches_on_device(batch, device)
        noise = route_noise(keys.tolist(), lq.shape[1:], device, args.seed)
        conditional, dot = conditional_errors(models, schedule, lq, target, scales, noise)
        dot_products += dot
        group = {"keys": keys, "conditional_mse": conditional}
        if not args.correlations_only:
            mse, obs, features, lq_mse = enumerate_routes(models, schedule, lq, target, scales, noise)
            group.update(mse=mse.cpu().numpy(), obs=obs.cpu().numpy(),
                         features=features.cpu().numpy(), lq_mse=lq_mse.cpu().numpy())
        groups.append(group)
        if len(groups) % 8 == 0:
            print(f"Processed {len(groups) * args.batch_size} patches", flush=True)
    arrays = {name: np.concatenate([group[name] for group in groups]) for name in groups[0]}
    direction_denominator = np.sqrt(dot_products.diagonal(axis1=-2, axis2=-1))
    arrays["direction"] = dot_products / (
        direction_denominator[:, :, None] * direction_denominator[:, None, :]
    )
    arrays["difficulty"] = np.stack([
        np.corrcoef(matrix.T) for matrix in arrays["conditional_mse"].transpose(1, 0, 2)
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(args.output)
    print(f"Saved {len(arrays['keys'])} patches to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("rl_train", "rl_validation"), required=True)
    parser.add_argument("--per-subject", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--correlations-only", action="store_true")
    parser.add_argument("--diverse", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
