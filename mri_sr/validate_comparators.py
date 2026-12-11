"""Score the selected large denoiser and direct baseline on the routing validation patches."""

import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from mri_sr.checkpoint_gate import compare
from mri_sr.dataset import routing_patches
from mri_sr.evaluate_models import CONFIGS
from mri_sr.inference import single_inference
from mri_sr.model_cost import measure
from mri_sr.protocol import large_configuration
from mri_sr.route_cache import patches_on_device
from mri_sr.train import image_mse, restore_model


def run(root, device):
    metadata = [(name, large_configuration(root, name)) for name in ("large", "large-low")]
    winner, settings = min(metadata, key=lambda row: row[1]["mse"])
    variants = {
        "large": (winner, settings["steps"]),
        "regression": ("regression", 1),
    }
    output = {}
    for label, (name, steps) in variants.items():
        model, schedule, _ = restore_model(root / "checkpoints" / name / "best.pt", "cpu")
        per_patch = measure(model, 64)
        model.to(device, memory_format=torch.channels_last)
        examples = routing_patches(root / "data", "rl_validation", 64, 2026)
        score, reference, subjects = [], [], []
        while batch := list(islice(examples, 32)):
            lq, target, scales, keys = patches_on_device(batch, device)
            result = single_inference(
                model, schedule, lq, keys.tolist(), CONFIGS[steps], regression=label == "regression",
            )
            score.extend(image_mse(result, target, scales).cpu().numpy())
            reference.extend(image_mse(lq, target, scales).cpu().numpy())
            subjects.extend(keys[:, 0])
        output[label] = {
            "checkpoint": name, "steps": steps, "comparison_mode": "patch",
            "selected_whole_image_mode": settings["mode"] if label == "large" else "patch",
            "macs_per_patch": per_patch * steps,
            **compare(np.array(reference), np.array(score), np.array(subjects)),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = json.dumps(run(args.root, torch.device(args.device)), indent=2, allow_nan=False)
    args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
