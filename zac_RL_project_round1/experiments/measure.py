from argparse import ArgumentParser
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn
import thop
import yaml

from metrics import write_json
from models import Denoiser

CONFIGS = Path('configs')
RUNS = Path('runs')


def calculate(model, shape, device, include_thop=False):
    h, w, c = shape
    lq = torch.zeros((1, c, h, w), device=device).contiguous(memory_format=torch.channels_last)
    time_vec = torch.full((1,), 125., device=device)
    attention = []
    handles = []
    base = []
    def count_conv(module, inputs, output):
        base.append(output.numel() * module.in_channels * module.kernel_size[0] * module.kernel_size[1] // module.groups)
    def count_linear(module, inputs, output):
        base.append(output.numel() * module.in_features)
    def count_attention(module, inputs, output):
        attention.append(module.matmul_macs(inputs[0]))
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(count_conv))
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(count_linear))
        if hasattr(module, 'matmul_macs'):
            handles.append(module.register_forward_hook(count_attention))
    with torch.inference_mode():
        model(lq, lq, time_vec)
    for handle in handles:
        handle.remove()
    # THOP profiles leaf conv/linear plus registered normalization. Explicit attention
    # channel products are invisible to THOP and are added to its reported operations.
    result = dict(kernel_macs=sum(base) + sum(attention), explicit_attention_macs=sum(attention),
                  parameters=sum(p.numel() for p in model.parameters()))
    if include_thop:
        with torch.inference_mode():
            raw, _ = thop.profile(model, inputs=(lq, lq, time_vec), verbose=False)
        result.update(thop_raw_ops=int(raw), macs=int(raw) + sum(attention))
    return result


def latency(model, shape):
    h, w, c = shape
    x = torch.zeros((1, c, h, w), device='cuda').contiguous(memory_format=torch.channels_last)
    timestep = torch.full((1,), 125., device='cuda')
    model.eval()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for _ in range(50):
            model(x, x, timestep)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(200)]
        started = time.perf_counter()
        for a, b in events:
            a.record()
            model(x, x, timestep)
            b.record()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    delays = [a.elapsed_time(b) for a, b in events]
    return dict(median_ms=float(np.median(delays)), p95_ms=float(np.quantile(delays, .95)),
                allocated_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                local_forwards_per_second=200 / elapsed, batch=1, warmup=50, timed=200)


def create_configs():
    audit = json.loads((RUNS / 'e0_audit/metrics.json').read_text())
    if audit['gate'] != 'pass':
        raise RuntimeError('G0 did not pass')
    shape = audit['shape']
    diffusion = dict(steps=250, beta='cosine', objective='v', ddim_eta=0.,
                     noise_seeds=[2026, 2027, 2028, 2029], condition_prior_sigma=.075)
    default_train = dict(batch=16, crop=128, lr=0.0002, min_lr=0.000025, weight_decay=0.0001,
                         planned_steps=30000, minimum_steps=30000, max_steps=45000, eval_every=2500,
                         patience=5, meaningful_delta_db=0.02, checkpoint_every=1000, ema=0.999,
                         panel_per_subject=6, structural_loss_weight=0.)
    common = dict(protocol='S', shape=shape, seed=2026, diffusion=diffusion)
    from diffusion import Schedule
    schedule = Schedule(250, 'cosine')
    common['ddim_grids'] = {str(steps): schedule.grid(steps) for steps in (5, 10, 20)}

    def model_cost(model):
        with torch.device('meta'):
            net = Denoiser(dict(common, model=model))
        return calculate(net, shape, 'meta')['kernel_macs']

    reference = dict(architecture='unet', width=16, levels=3, max_width=128)
    unit = model_cost(reference)
    groups = {
        'd_big': (6, [dict(architecture='unet', width=48, levels=4, max_width=cap)
                       for cap in range(64, 257, 8)]),
        'unet_s': (1, [reference]),
        'nafnet_t': (1, [dict(architecture='nafnet', width=width, counts=list(counts))
                         for width in (16, 20, 24) for counts in (
                             (1, 1, 2, 1, 1), (2, 1, 2, 1, 1), (1, 2, 2, 1, 1), (2, 2, 2, 2, 2))]),
        'restormer_t': (1, [dict(architecture='restormer', width=width, counts=list(counts))
                            for width in (12, 16, 20, 24) for counts in (
                                (1, 1, 1, 1, 1), (1, 1, 2, 1, 1), (1, 2, 2, 2, 1), (2, 1, 2, 1, 2))]),
        'srresnet_t': (1, [dict(architecture='srresnet', width=width, dilations=dilations)
                           for width in (16, 20, 24) for dilations in (
                               [1, 2, 3, 3, 2, 1], [1, 2, 3, 4, 3, 2, 1], [1, 2, 3, 2, 1])]),
    }
    base_settings = {}
    profiled = {}
    for name, (target, candidates) in groups.items():
        selected = min(candidates, key=lambda model: abs(model_cost(model) / unit - target))
        settings = default_train.copy()
        if name == 'd_big':
            settings.update(batch=8, planned_steps=50000, minimum_steps=50000, max_steps=75000)
        if name == 'srresnet_t':
            settings['structural_loss_weight'] = .02
        config = dict(common, exp_id=name, model=selected, train=settings)
        base_settings[name] = config
        model = Denoiser(config)
        profiled[name] = calculate(model, shape, 'cpu', include_thop=True)
    u = profiled['unet_s']['macs']
    for name, row in profiled.items():
        row['cost_u'] = row['macs'] / u
        if name != 'd_big' and abs(row['cost_u'] - 1.) > .15:
            raise ValueError(f'Candidate {name} outside ±15% MAC target: {row}')
        row['method'] = 'THOP operations plus explicit attention matmuls; kernel_macs is a conv/linear cross-check'
        exp_dir = RUNS / name
        exp_dir.mkdir(parents=True, exist_ok=True)
        write_json(exp_dir / 'mac_profile.json', row)
        target = CONFIGS / f'{name}.yaml'
        settings = yaml.safe_dump(base_settings[name], sort_keys=False)
        if target.exists() and target.read_text() != settings:
            raise RuntimeError(f'Existing configuration differs: {target}')
        target.write_text(settings)
        print(name, base_settings[name]['model'], row, flush=True)


def cli():
    parser = ArgumentParser()
    parser.add_argument('--make-configs', action='store_true')
    parser.add_argument('--run')
    args = parser.parse_args()
    if args.make_configs:
        create_configs()
    else:
        run = RUNS / args.run
        cfg = yaml.safe_load((run / 'config.yaml').read_text())
        model = Denoiser(cfg).to(device='cuda', memory_format=torch.channels_last)
        model.load_state_dict(torch.load(run / 'best.pth', map_location='cuda', weights_only=True))
        profile = json.loads((run / 'mac_profile.json').read_text())
        profile.update(latency(model, cfg['shape']))
        write_json(run / 'inference_profile.json', profile)
        print(profile)


if __name__ == '__main__':
    torch.set_num_threads(1)
    cli()
