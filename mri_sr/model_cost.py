"""Count multiply-accumulate operations for an actual model forward pass."""

import argparse
import json
from math import prod

import torch
from torch import nn

from mri_sr.model import Denoiser
from mri_sr.train import MODELS


def measure(model, size):
    macs = 0

    def count(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            macs += output.numel() * (module.in_channels // module.groups) * prod(module.kernel_size)
        elif isinstance(module, nn.Linear):
            macs += output.numel() * module.in_features
        elif isinstance(module, nn.MultiheadAttention):
            _, length, channels = inputs[0].shape
            macs += 4 * length * channels**2 + 2 * length**2 * channels

    counted = (nn.Conv2d, nn.Linear, nn.MultiheadAttention)
    hooks = [
        layer.register_forward_hook(count) for layer in model.modules()
        if isinstance(layer, counted)
    ]
    try:
        with torch.inference_mode():
            x = torch.zeros(1, 1, size, size)
            model.eval()(x, x, torch.tensor([4]))
    finally:
        for hook in hooks:
            hook.remove()
    return macs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = {}
    for name, settings in MODELS.items():
        model = Denoiser(**settings)
        rows[name] = {
            **settings,
            "macs": measure(model, args.size),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
        }
    for row in rows.values():
        row["relative_to_D"] = row["macs"] / rows["D"]["macs"]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
