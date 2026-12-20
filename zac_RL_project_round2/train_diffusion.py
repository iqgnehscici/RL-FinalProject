from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import json
import math
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from data.audit import CACHE
from diffusion import initial_noise, sample, scaled
from metrics import aggregate, as_bchw, image_scores, write_json
from models import Denoiser


def choose_indices(keys, per_subject, seed=2026):
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([
        rng.choice(members, min(len(members), per_subject), replace=False)
        for subject in np.unique(keys[:, 0]) for members in [np.flatnonzero(keys[:, 0] == subject)]
    ]))


def files(split):
    if split not in ('train', 'valid'):
        raise ValueError('Only training and validation caches can be used here.')
    return np.load(CACHE / f'{split}.npy', mmap_mode='r'), np.load(CACHE / f'{split}_ids.npy')


def sample_patches(train, size, batch, generator):
    n, h, w, _ = train.shape
    if size > min(h, w):
        raise ValueError(f'Patch {size} larger than {h}×{w} data')
    selected = torch.randint(n, (batch, 1, 1), device='cuda', generator=generator)
    grid = torch.arange(size, device='cuda')
    yy = torch.randint(h - size + 1, (batch, 1, 1), device='cuda', generator=generator) + grid[None, :, None]
    xx = torch.randint(w - size + 1, (batch, 1, 1), device='cuda', generator=generator) + grid[None, None, :]
    patch = train[selected, yy, xx].permute(0, 3, 1, 2)
    return scaled(patch).contiguous(memory_format=torch.channels_last)


def opt_step(model, ema, optimizer, scaler, train, settings, seed, step):
    g = torch.Generator(device='cuda').manual_seed(seed * 1_000_007 + step)
    patch = sample_patches(train, settings['crop'], settings['batch'], g)
    condition, clean = patch.chunk(2, dim=1)
    timestep = torch.randint(model.schedule.steps, (len(clean),), device='cuda', generator=g)
    noise = torch.randn(clean.shape, device='cuda', generator=g)
    noisy, v = model.schedule.training_example(clean, timestep, noise)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.float16):
        vhat = model(noisy, condition, timestep)
    loss = F.mse_loss(vhat.float(), v)
    structural = settings['structural_loss_weight']
    if structural:
        a = model.schedule.alpha[timestep, None, None, None]
        sigma = model.schedule.sigma[timestep, None, None, None]
        residual = a * noisy - sigma * vhat - clean
        gradient = (residual.diff(dim=2).abs().mean() + residual.diff(dim=3).abs().mean()) * .5
        pooled = F.avg_pool2d(residual, 4).abs().mean()
        loss = loss + structural * (gradient + pooled)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    scaler.step(optimizer)
    scaler.update()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1. - settings['ema'])
    return float(loss.detach())


@torch.inference_mode()
def evaluate(model, data, keys, step_count, seeds, batch=16, panel=None, want_ssim=True):
    chosen = np.arange(len(keys)) if panel is None else panel
    result = np.empty((len(seeds), len(chosen), 3 if want_ssim else 2), dtype='float32')
    for start in range(0, len(chosen), batch):
        subset = chosen[start:start + batch]
        pairs = as_bchw(data[subset], 'cuda')
        lq, target = pairs.chunk(2, dim=1)
        cond = scaled(lq).contiguous(memory_format=torch.channels_last)
        for i, seed in enumerate(seeds):
            noise = initial_noise(cond, keys[subset], seed)
            estimate = sample(model, model.schedule, cond, noise, step_count)
            result[i, start:start + len(subset)] = image_scores(estimate, target, include_ssim=want_ssim).cpu().numpy()
    stats = aggregate(result.mean(0), keys[chosen, 0])
    stats['per_seed'] = {str(seed): aggregate(row, keys[chosen, 0]) for seed, row in zip(seeds, result)}
    stats['images'] = len(chosen)
    stats['subjects'] = len(np.unique(keys[chosen, 0]))
    return stats, result


def durable_weights(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def setup(config):
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 8
    settings = config['train']
    model = Denoiser(config).to(device='cuda', memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'], foreach=True)
    scaler = torch.cuda.amp.GradScaler()
    return model, ema, optimizer, scaler


def benchmark(config):
    model, ema, optimizer, scaler = setup(config)
    array, _ = files('train')
    train = as_bchw(array[:64], 'cuda').permute(0, 2, 3, 1)
    settings = config['train']
    for step in range(6):
        opt_step(model, ema, optimizer, scaler, train, settings, config['seed'], step)
    torch.cuda.synchronize()
    results = []
    for step in range(24):
        begin = time.perf_counter()
        opt_step(model, ema, optimizer, scaler, train, settings, config['seed'], 6 + step)
        torch.cuda.synchronize()
        results.append(time.perf_counter() - begin)
    path = Path('runs') / config['exp_id'] / 'benchmark.json'
    report = {
        'gpu': torch.cuda.get_device_name(0), 'batch': settings['batch'], 'patch': settings['crop'],
        'median_seconds_per_step': float(np.median(results)),
        'p95_seconds_per_step': float(np.quantile(results, .95)),
        'target_step_count': settings['planned_steps'],
        'projected_training_hours': float(np.median(results) * settings['planned_steps'] / 3600),
        'timed_warmup': [24, 6],
    }
    write_json(path, report)
    print(config['exp_id'], report, flush=True)


def run(config, raw, extend_to=None, anneal=None):
    settings = config['train'].copy()
    if extend_to is not None:
        settings['max_steps'] = extend_to
    model, ema, optimizer, scaler = setup(config)
    train, _ = files('train')
    valid, ids = files('valid')
    train = torch.from_numpy(np.array(train, copy=True)).to('cuda')
    out = Path('runs') / config['exp_id']
    out.mkdir(parents=True, exist_ok=True)
    settings_copy = out / 'config.yaml'
    if settings_copy.exists() and settings_copy.read_text() != raw:
        raise RuntimeError('Existing experiment config differs')
    settings_copy.write_text(raw)
    ckpt = out / 'last.pth'
    history = []
    best_step = 0
    best_score = -math.inf
    last_gain_step = 0
    last_gain_score = -math.inf
    starting_step = 0
    accumulated = 0.
    stem = out / 'best.pth'
    if ckpt.is_file():
        from_checkpoint = torch.load(ckpt, map_location='cuda', weights_only=True)
        for name, target in [('model', model), ('ema', ema), ('optimizer', optimizer), ('scaler', scaler)]:
            target.load_state_dict(from_checkpoint[name])
        history, best_step, best_score = (from_checkpoint[k] for k in ('history', 'best_step', 'best_score'))
        last_gain_step, last_gain_score = (from_checkpoint[k] for k in ('last_gain_step', 'last_gain_score'))
        starting_step, accumulated = (from_checkpoint[k] for k in ('step', 'active_seconds'))
        if from_checkpoint['done']:
            metrics_path = out / 'metrics.json'
            if extend_to is None or starting_step >= extend_to:
                return
            existing = json.loads(metrics_path.read_text())
            if existing['converged'] or not existing['step_cap_reached']:
                raise RuntimeError('Extend only an unconverged run that hit its step cap')
            write_json(out / 'extension.json', {'previous_step_cap': starting_step, 'new_step_cap': extend_to,
                                              'reason': 'Continue the original scratch-trained checkpoint at its terminal learning rate'})
        del from_checkpoint
        print(f'Resume at step {starting_step}', flush=True)
    started = time.monotonic()
    panel = choose_indices(ids, settings['panel_per_subject'])
    print(f"{config['exp_id']} seed {config['seed']} | train {tuple(train.shape)} | early-stop panel {len(panel)} images", flush=True)

    def elapsed():
        return accumulated + time.monotonic() - started

    def save(step, done):
        payload = dict(step=step, history=history, active_seconds=elapsed(),
                       model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                       scaler=scaler.state_dict(), best_score=best_score, best_step=best_step,
                       last_gain_step=last_gain_step, last_gain_score=last_gain_score, done=done)
        durable_weights(ckpt, payload)

    for step in range(starting_step + 1, settings['max_steps'] + 1):
        progress = min(1., step / settings['planned_steps'])
        rate = settings['min_lr'] + (settings['lr'] - settings['min_lr']) * (1 + math.cos(math.pi * progress)) / 2
        if anneal is not None and step > anneal[0]:
            fraction = min(1., (step - anneal[0]) / anneal[1])
            rate = anneal[2] + (settings['min_lr'] - anneal[2]) * (1 + math.cos(math.pi * fraction)) / 2
        optimizer.param_groups[0]['lr'] = rate
        loss = opt_step(model, ema, optimizer, scaler, train, settings, config['seed'], step)
        if not math.isfinite(loss):
            raise FloatingPointError(f'Nonfinite v-target loss at step {step}')
        if step % settings['eval_every'] != 0 and step != settings['max_steps']:
            if step % settings['checkpoint_every'] == 0:
                save(step, False)
                print(f'step={step} v_loss={loss:.6f}', flush=True)
            continue
        metric, _ = evaluate(ema, valid, ids, 20, config['diffusion']['noise_seeds'], panel=panel, want_ssim=False)
        psnr = metric['psnr_db']
        history.append({'step': step, 'psnr_db': psnr, 'v_loss': loss, 'elapsed_sec': elapsed()})
        if psnr > best_score:
            best_step, best_score = step, psnr
            durable_weights(stem, ema.state_dict())
        if psnr >= last_gain_score + settings['meaningful_delta_db']:
            last_gain_step, last_gain_score = step, psnr
        converged = (step >= settings['minimum_steps'] and
                     step - last_gain_step >= settings['patience'] * settings['eval_every'])
        cap_reached = step == settings['max_steps']
        done = converged or cap_reached
        save(step, done)
        report = {'seed': config['seed'], 'steps': step, 'best_step': best_step, 'best_panel_psnr_db': best_score,
                  'train_gpu_hours': elapsed() / 3600, 'converged': converged, 'step_cap_reached': cap_reached,
                  'from_random_initialization': True, 'panel_images': len(panel), 'noise_seeds': config['diffusion']['noise_seeds'],
                  'history': history}
        write_json(out / 'metrics.json', report)
        print(f"step={step} v_loss={loss:.6f} val_panel_20={psnr:.5f} best={best_score:.5f} converged={converged} cap={cap_reached}", flush=True)
        if done:
            return


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--extend-to', type=int)
    parser.add_argument('--anneal-from', type=int)
    parser.add_argument('--anneal-steps', type=int, default=10000)
    parser.add_argument('--anneal-floor', type=float, default=0.0000025)
    args = parser.parse_args()
    raw = args.config.read_text()
    config = yaml.safe_load(raw)
    if args.benchmark:
        benchmark(config)
    else:
        anneal = None if args.anneal_from is None else (args.anneal_from, args.anneal_steps, args.anneal_floor)
        if anneal is not None and (args.extend_to is None or not 0 < anneal[2] <= config['train']['min_lr'] or anneal[1] <= 0):
            parser.error('An annealed continuation requires an extension target and a valid positive learning rate')
        run(config, raw, args.extend_to, anneal)
