from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from metrics import write_json
from models import Denoiser
from train_diffusion import evaluate, files

RUN = Path('runs')


def load_model(name):
    root = RUN / name
    cfg = yaml.safe_load((root / 'config.yaml').read_text())
    model = Denoiser(cfg).to(device='cuda', memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(root / 'best.pth', map_location='cuda', weights_only=True))
    return model, cfg


def collect(name, steps):
    valid, keys = files('valid')
    model, cfg = load_model(name)
    root = RUN / name
    metrics = json.loads((root / 'metrics.json').read_text())
    measured = {}
    for ts in steps:
        stats, scores = evaluate(model, valid, keys, ts, cfg['diffusion']['noise_seeds'], batch=16)
        measured[str(ts)] = stats
        # Saved per-image paired scores permit all follow-up comparisons without a rerun.
        np.save(root / f'valid_t{ts}_scores.npy', scores)
        print(f"{name} T={ts}: {stats['psnr_db']:.6f} dB | SSIM {stats['ssim']:.6f}", flush=True)
    metrics['validation'] = measured
    write_json(root / 'metrics.json', metrics)
    if len(steps) > 1:
        out = Path('results') / name
        out.mkdir(parents=True, exist_ok=True)
        ordered = sorted(steps)
        fig, ax = plt.subplots(figsize=(6.8, 4), layout='constrained')
        ax.plot(ordered, [measured[str(n)]['psnr_db'] for n in ordered], 'o-')
        ax.set(xlabel='DDIM updates', ylabel='Subject-weighted validation PSNR (dB)', xticks=ordered)
        ax.grid(alpha=.25)
        fig.savefig(out / 'validation_psnr_vs_steps.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--steps', nargs='+', type=int, choices=(5, 10, 20), required=True)
    args = parser.parse_args()
    collect(args.run, args.steps)
