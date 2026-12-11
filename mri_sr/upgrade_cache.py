"""Cache the four fixed reconstruction choices on the original routing patches."""

import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from mri_sr.dataset import routing_patches, routing_slice_patches
from mri_sr.evaluate_models import CONFIGS
from mri_sr.freeze import digest
from mri_sr.inference import FUSION_ACTIONS, action_tables, fixed_policy, run_pool, single_inference
from mri_sr.model_cost import measure
from mri_sr.route_cache import patches_on_device
from mri_sr.routes import lq_features
from mri_sr.train import image_mse, restore_model


METHODS = ("regression", "large", "fixed", "fixed_fusion")
SPLITS = ("rl_train", "rl_validation")


def route_cost(order, macs, price):
    _, transfers, anchors = action_tables(FUSION_ACTIONS)
    location, cost = 4, 0.0
    for action in order:
        cost += sum(macs[i] for i in FUSION_ACTIONS[action]) + price * transfers[location, action]
        location = anchors[location, action]
    return cost


def cache_split(args, split, models, metadata):
    protocol, costs = metadata
    pool = [models[name][0] for name in "ABCD"]
    schedule = models["D"][1]
    if args.slices_per_subject:
        items = routing_slice_patches(args.root / "data", split, args.slices_per_subject, args.slice_seed)
    else:
        items = routing_patches(args.root / "data", split, 64, protocol["seed"])
    rows = {name: [] for name in ("keys", "lq", "after_regression", "mse")}
    price, seed = protocol["price"], protocol["seed"]
    while batch := list(islice(items, 32)):
        lq, target, scale, keys = patches_on_device(batch, args.device)
        prediction = {}
        for name in METHODS[:2]:
            model, timing, _ = models[name]
            steps = protocol["methods"][name]["steps"]
            prediction[name] = single_inference(
                model, timing, lq, keys.tolist(), CONFIGS[steps], regression=name == "regression", seed=seed
            )
        for name in METHODS[2:]:
            order = protocol["methods"][name]["order"]
            prediction[name] = run_pool(
                pool, schedule, lq, keys.tolist(), fixed_policy(order), FUSION_ACTIONS, price, seed
            )[0]
        regression = prediction["regression"]
        delta = regression - lq
        context = lq_features(lq)
        features = torch.cat((
            context, lq_features(regression), delta.abs().mean(dim=(1, 2, 3))[:, None],
            delta.square().mean(dim=(1, 2, 3)).sqrt()[:, None],
        ), dim=1)
        rows["keys"].append(keys)
        rows["lq"].append(context.cpu().numpy())
        rows["after_regression"].append(features.cpu().numpy())
        rows["mse"].append(torch.stack([
            image_mse(prediction[name], target, scale) for name in METHODS
        ], dim=1).cpu().numpy())
    arrays = {name: np.concatenate(blocks) for name, blocks in rows.items()}
    if args.routes:
        with np.load(args.routes / f"{split}.npz") as old:
            before, after = old["keys"], arrays["keys"]
            if args.slices_per_subject:
                positions = {tuple(key): i for i, key in enumerate(after)}
                pairs = [(i, positions[tuple(key)]) for i, key in enumerate(before) if tuple(key) in positions]
                old_rows, new_rows = np.array(pairs, dtype=int).reshape(-1, 2).T
                if not len(pairs):
                    raise ValueError("No overlapping patches found for the old/new cache check.")
            else:
                np.testing.assert_array_equal(after, before)
                old_rows = new_rows = np.arange(len(before))
            np.testing.assert_allclose(arrays["lq"][new_rows], old["features"][old_rows], rtol=1e-5, atol=1e-7)
            route = protocol["methods"]["fixed"]["order"]
            column = np.ravel_multi_index(tuple(route), (4,) * 4)
            # V100 batching and FP16 kernel order can vary across inference paths.
            if np.mean(np.abs(arrays["mse"][new_rows, 2] - old["mse"][old_rows, column])) > 1e-6:
                raise ValueError("The fixed route differs materially from the original cache.")
    output = args.output / f"{split}.npz"
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays, methods=np.array(METHODS), direct_cost=costs,
                            price=price, protocol_sha256=digest(args.frozen),
                            slices_per_subject=args.slices_per_subject, slice_seed=args.slice_seed)
    temporary.replace(output)
    print(f"{split}: cached {len(arrays['keys'])} patches across "
          f"{len(np.unique(arrays['keys'][:, :2], axis=0))} slices", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--slices-per-subject", type=int, default=0)
    parser.add_argument("--slice-seed", type=int, default=2031)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    args = parser.parse_args()
    if args.slices_per_subject < 0 or not (args.routes or args.slices_per_subject):
        parser.error("Provide the original routes, a positive slice count, or both.")
    torch.set_num_threads(1)
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    protocol = frozen["protocol"]
    models, macs = {}, {}
    for name, path in protocol["models"].items():
        weight = args.root / path
        if digest(weight) != frozen["sha256"][path]:
            raise ValueError(f"Unexpected checkpoint contents: {name}")
        model, timing, variant = restore_model(weight, "cpu")
        macs[name] = measure(model, 64) / protocol["small_mac"]
        models[name] = model.to(args.device, memory_format=torch.channels_last), timing, variant
    costs = np.array([
        macs["regression"], macs["large"] * protocol["methods"]["large"]["steps"],
        *(route_cost(protocol["methods"][name]["order"], [macs[i] for i in "ABCD"],
                     protocol["price"]) for name in METHODS[2:]),
    ])
    args.output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        cache_split(args, split, models, (protocol, costs))


if __name__ == "__main__":
    main()
