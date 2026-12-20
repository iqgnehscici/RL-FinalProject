from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from diffusion import initial_noise, predict, scaled
from eval_diffusion import load_model
from metrics import aggregate, as_bchw, image_scores, write_json
from train_diffusion import choose_indices, durable_weights, files, sample_patches

RUN = Path('runs')


def perturb(peer, schedule, clean, condition, timestep, noise, alpha):
    # Roll the true noisy state from a nearby earlier point along a frozen peer's path.
    # Recompute v for this modified state, preserving the common parameterization.
    with torch.no_grad():
        prior_time = (timestep + 8).clamp(max=schedule.steps-1)
        earlier, _ = schedule.training_example(clean, prior_time, noise)
        a, s = schedule.vector_factors(prior_time, earlier)
        to_a, to_s = schedule.vector_factors(timestep, earlier)
        with torch.autocast('cuda', dtype=torch.float16):
            velocity = peer(earlier, condition, prior_time)
        y = to_a * (a * earlier - s * velocity) + to_s * (s * earlier + a * velocity)
        original, _ = schedule.training_example(clean, timestep, noise)
        changed = original + (2 * alpha) * (y - original).clamp(min=-to_s, max=to_s)
        new_eps = (changed - to_a * clean) / to_s.clamp_min(1e-6)
        target = to_a * new_eps - to_s * clean
        with torch.autocast('cuda', dtype=torch.float16):
            other = peer(changed, condition, timestep)
    return changed, target, other


def finetune(members, trial):
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 8
    frozen = [load_model(name)[0].requires_grad_(False) for name in members]
    data, _ = files('train')
    data = torch.from_numpy(np.array(data, copy=True)).to('cuda')
    if trial == 1:
        steps, max_alpha = 4000, .5
    elif trial == 2:
        steps, max_alpha = 6000, .6
    else:
        steps, max_alpha = 8000, .7
    trained = []
    for i, source in enumerate(members):
        started = time.monotonic()
        net, config = load_model(source)
        net.train()
        ema = deepcopy(net).eval().requires_grad_(False)
        train = config['train']
        optimizer = torch.optim.AdamW(net.parameters(), lr=.00005, foreach=True)
        scaler = torch.cuda.amp.GradScaler()
        name = f'{source}_dropout_r{trial}'
        dest = RUN / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'config.yaml').write_bytes((RUN / source / 'config.yaml').read_bytes())
        write_json(dest / 'mac_profile.json', json.loads((RUN / source / 'mac_profile.json').read_text()))
        checkpoint = dest / 'last.pth'
        start_step = 0
        elapsed_prior = 0.
        if checkpoint.exists():
            state = torch.load(checkpoint, weights_only=True)
            net.load_state_dict(state['model'])
            ema.load_state_dict(state['ema'])
            optimizer.load_state_dict(state['optimizer'])
            scaler.load_state_dict(state['scaler'])
            start_step, elapsed_prior = state['step'], state['elapsed']
            del state
        for step in range(start_step + 1, steps + 1):
            uniform = torch.Generator(device='cuda').manual_seed(2026 * 1_000_007 + 10_000 * trial + step)
            patch = sample_patches(data, train['crop'], train['batch'], uniform)
            cond, x0 = patch.chunk(2, 1)
            timesteps = torch.randint(net.schedule.steps, (len(cond),), device='cuda', generator=uniform)
            eps = torch.randn(x0.shape, device='cuda', generator=uniform)
            mixed = torch.rand((len(cond), 1, 1, 1), device='cuda', generator=uniform)
            alpha = max_alpha * mixed * (torch.rand(mixed.shape, device='cuda', generator=uniform) < .5)
            offsets = [j for j in range(len(members)) if j != i]
            peer_id = offsets[int(np.random.default_rng(step + 2026 * trial).integers(len(offsets)))]
            xt, target, peer = perturb(frozen[peer_id], net.schedule, x0, cond, timesteps, eps, alpha)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                predicted = net(xt, cond, timesteps)
            velocity = (1 - alpha) * predicted + alpha * peer
            loss = F.mse_loss(velocity, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .002)
            if step % 500 == 0 or step == steps:
                elapsed = elapsed_prior + time.monotonic() - started
                durable_weights(checkpoint, dict(step=step, model=net.state_dict(), ema=ema.state_dict(),
                                                optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), elapsed=elapsed))
                print(f'{name} dropout step {step}, loss {float(loss):.6f}', flush=True)
        durable_weights(dest / 'best.pth', ema.state_dict())
        write_json(dest / 'metrics.json', {'origin_run': source, 'steps': steps, 'best_step': steps,
                   'alpha_bounds': [0., max_alpha], 'peer_mix_probability': .5,
                   'same_process': config['diffusion'], 'train_gpu_hours': (elapsed_prior + time.monotonic() - started) / 3600})
        trained.append(name)
    return trained


def run_trajectory(models, condition, start, sequence):
    schedule = models[0].schedule
    grid = schedule.grid(len(sequence))
    x = start
    for i, (t, to_t) in enumerate(zip(grid, grid[1:])):
        v = predict(models[sequence[i]], x, condition, t)
        x = schedule.update(x, v, t, to_t)
    return (x * .5 + .5).clamp(0, 1)


def panel_indices(keys, count=50):
    rng = np.random.default_rng(2026)
    first = choose_indices(keys, 1)
    remaining = np.setdiff1d(np.arange(len(keys)), first)
    chosen = sorted(first.tolist() + rng.choice(remaining, count-len(first), replace=False).tolist())
    return np.asarray(chosen)


def montage(path, samples, names, panel_keys):
    labels = ['LQ', 'HQ'] + names
    side = 128
    canvas = Image.new('RGB', (side * len(labels), 22 + side * len(samples)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(labels):
        draw.text((i * side + 2, 3), label, fill=(12, 12, 12))
    for row, arrays in enumerate(samples):
        for col, arr in enumerate(arrays):
            image = np.uint8(np.clip(arr[0], 0., 1.) * 255 + .5)
            tile = Image.fromarray(image).resize((side, side), Image.Resampling.BILINEAR)
            canvas.paste(tile, (side * col, 22 + side * row))
        draw.text((3, 25 + side * row), str(tuple(panel_keys[row])), fill=(255, 240, 180))
    canvas.save(path)


@torch.inference_mode()
def check(members, trial, emit_images=True):
    nets = [load_model(name)[0] for name in members]
    valid, keys = files('valid')
    panel = panel_indices(keys)
    seeds = [2026, 2027, 2028, 2029]
    schedules = {
        'all_A': [0] * 20, 'all_B': [1] * 20,
        'cycle_ABCD': [i % len(members) for i in range(20)],
        'A60_C40': [0] * 12 + [2] * 8,
    }
    scores = {name: [] for name in schedules}
    first_draw = []
    for start in range(0, len(panel), 8):
        batch = panel[start:start+8]
        lq, hq = as_bchw(valid[batch], 'cuda').chunk(2, 1)
        condition = scaled(lq)
        accumulators = {name: [] for name in schedules}
        for seed in seeds:
            noise = initial_noise(condition, keys[batch], seed)
            all_results = []
            for name, sequence in schedules.items():
                result = run_trajectory(nets, condition, noise, sequence)
                accumulators[name].append(image_scores(result, hq).cpu().numpy())
                if seed == seeds[0]:
                    all_results.append(result.cpu().numpy())
            if seed == seeds[0]:
                first_draw.extend(zip(lq.cpu().numpy(), hq.cpu().numpy(), *all_results))
        for k in schedules:
            scores[k].append(np.stack(accumulators[k]).mean(0))
    by_case = {name: np.concatenate(values) for name, values in scores.items()}
    reduced = {name: aggregate(values, keys[panel, 0]) for name, values in by_case.items()}
    fixed = (reduced['all_A']['psnr_db'] + reduced['all_B']['psnr_db']) / 2
    drop = {key: fixed - reduced[key]['psnr_db'] for key in ('cycle_ABCD', 'A60_C40')}
    excessive = np.maximum(by_case['all_A'][:, 0], by_case['all_B'][:, 0]) - np.minimum(
        by_case['cycle_ABCD'][:, 0], by_case['A60_C40'][:, 0])
    worst = np.argsort(excessive)[-6:][::-1]
    report = {'selected_models': members, 'metrics': reduced, 'drops_db': drop,
              'numerical_gate': 'pass' if all(val <= .5 for val in drop.values()) else 'fail',
              'structural_review': 'pending' if emit_images else 'not_requested',
              'steps': 20, 'noise_seeds': seeds, 'images': len(panel), 'panel_ids': keys[panel].tolist(),
              'schedules': schedules}
    if emit_images:
        plot = Path('results') / f'e3_swap_r{trial}.png'
        montage(plot, [first_draw[index] for index in worst], list(schedules), keys[panel][worst])
        report['montage'] = str(plot)
    write_json(RUN / f'e3_swap_r{trial}' / 'metrics.json', report)
    print(report['drops_db'], report['numerical_gate'], report.get('montage'), flush=True)
    return report


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--models', required=True, nargs='+')
    parser.add_argument('--trial', type=int, default=1)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    members = args.models if args.check_only else finetune(args.models, args.trial)
    check(members, args.trial)
