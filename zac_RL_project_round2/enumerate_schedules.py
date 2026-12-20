from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from diffusion import initial_noise, predict, scaled
from eval_diffusion import load_model
from metrics import as_bchw, write_json
from schedules import STEPS, assert_budget, library, restore, serialise
from train_diffusion import choose_indices, files


def fingerprint(path):
    import hashlib
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


class Tree:
    def __init__(self, schedules):
        self.edges = defaultdict(lambda: defaultdict(list))
        self.leaves = []
        self.last = 0
        children = {}
        for trace in schedules:
            node, slot = 0, 0
            for move in trace:
                edge = (node, move)
                if edge not in children:
                    self.last += 1
                    children[edge] = self.last
                    self.edges[slot][move].append((node, self.last))
                node, slot = children[edge], move.target
            self.leaves.append(node)


def conditional_prior(network, state, cond, time):
    a, s = network.schedule.factors(time, state)
    variance = network.prior_sigma**2
    return a * s * (1 - variance) / (a.square() * variance + s.square()) * (state - a * cond) - s * cond


def velocity(models, members, state, condition, time):
    if not members:
        return conditional_prior(models[0], state, condition, time)
    prediction = predict(models[members[0]], state, condition, time)
    for model in members[1:]:
        prediction = prediction + predict(models[model], state, condition, time)
    return prediction / len(members)


@torch.inference_mode()
def one_trace(models, trace, condition, starting):
    schedule = models[0].schedule
    grid = schedule.grid(STEPS)
    slot = 0
    output = starting
    for move in trace:
        t, dest = grid[slot], grid[move.target]
        result = velocity(models, move.members, output, condition, t)
        output = schedule.update(output, result, t, dest)
        slot = move.target
    return (output * .5 + .5).clamp(0, 1)


@torch.inference_mode()
def batch_scores(models, tree, cond, start, reference, max_forward_batch=64):
    schedule = models[0].schedule
    grid = schedule.grid(STEPS)
    current = {0: start}
    image_count = len(cond)
    block = max(1, max_forward_batch // image_count)
    for slot in range(STEPS):
        branches = tree.edges.get(slot, {})
        needed = defaultdict(set)
        used = set()
        for move, edges in branches.items():
            parents = {old for old, _ in edges}
            used.update(parents)
            for member in move.members:
                needed[member].update(parents)
        predictions = {}
        for member, sources in needed.items():
            sources = sorted(sources)
            for first in range(0, len(sources), block):
                chosen = sources[first:first+block]
                noisy = torch.cat([current[old] for old in chosen])
                condition = cond.repeat(len(chosen), 1, 1, 1)
                output = predict(models[member], noisy, condition, grid[slot])
                predictions.update(((old, member), item) for old, item in zip(chosen, output.split(image_count)))
        for move, edges in branches.items():
            for first in range(0, len(edges), block):
                items = edges[first:first+block]
                noisy = torch.cat([current[old] for old, _ in items])
                if move.members:
                    result = torch.cat([sum(predictions[old, k] for k in move.members) / len(move.members)
                                        for old, _ in items])
                else:
                    condition = cond.repeat(len(items), 1, 1, 1)
                    result = conditional_prior(models[0], noisy, condition, grid[slot])
                updated = schedule.update(noisy, result, grid[slot], grid[move.target])
                current.update((child, item) for (_, child), item in zip(items, updated.split(image_count)))
        del predictions
        for node in used:
            del current[node]
    summaries = []
    for start_ix in range(0, len(tree.leaves), block):
        output = torch.stack([current[j] for j in tree.leaves[start_ix:start_ix+block]], 1)
        x0 = (output * .5 + .5).clamp(0, 1)
        mse = (x0 - reference.unsqueeze(1)).square().mean((2, 3, 4))
        summaries.append(torch.stack([-10 * torch.log10(mse.clamp_min(1e-12)), mse], dim=-1).cpu().numpy())
    return np.concatenate(summaries, axis=1)


def prior_scores(manifest, split, requested_ids):
    if manifest['mode'] == 'q1':
        return set(), []
    root = Path('runs/library_q1')
    status = root / f'{split}_status.json'
    if not status.is_file() or not json.loads(status.read_text())['complete']:
        return set(), []
    prior = json.loads((root / 'library.json').read_text())
    for field in ('weight_sha256','noise_seeds','members','steps'):
        if manifest[field] != prior[field]:
            raise ValueError(f'Inconsistent reusable library field {field}')
    if not np.array_equal(np.load(root / f'{split}_keys.npy'),requested_ids):
        raise ValueError('The two libraries do not use the same images.')
    indexes = {restore(seq):i for i,seq in enumerate(prior['schedules'])}
    source,dest = [],[]
    for i,arm in enumerate(manifest['schedules']):
        trace=restore(arm)
        if trace in indexes:
            source.append(indexes[trace])
            dest.append(i)
    if not dest:
        return set(), []
    data = np.load(root / f'{split}_scores.npy',mmap_mode='r')
    return set(dest),[(np.asarray(dest),np.asarray(source),data)]


def descriptor(model_names, mode, big_name):
    forward_costs = [json.loads(Path('runs', name, 'mac_profile.json').read_text())['cost_u'] for name in model_names]
    big = json.loads(Path('runs', big_name, 'mac_profile.json').read_text())['cost_u']
    schedules, cap = library(forward_costs, big, mode)
    return dict(mode=mode, members=model_names, big_model=big_name, big_cost_u=big, cost_u=[assert_budget(x,forward_costs,cap) for x in schedules],
                model_cost_u=forward_costs, budget_u=cap, steps=STEPS, noise_seeds=[2026, 2027, 2028, 2029],
                weight_sha256={name: fingerprint(Path('runs',name,'best.pth')) for name in model_names},
                schedules=[serialise(x) for x in schedules])


def run(mode, split, batch, pilot=False):
    selected = json.loads(Path('runs/e3_review/metrics.json').read_text())
    if selected['review'] == 'pending':
        raise RuntimeError('Complete visual evaluation before running policy experiments.')
    best_big = json.loads(Path('runs/e1_gate/metrics.json').read_text())['model']
    manifest = descriptor(selected['models'], mode, best_big)
    output = Path('runs') / ('library_' + mode)
    output.mkdir(parents=True, exist_ok=True)
    key = output / 'library.json'
    if key.exists() and json.loads(key.read_text()) != manifest:
        raise ValueError('Schedule manifest differs from the stored manifest.')
    write_json(key, manifest)
    data, jobs = files(split)
    chosen = choose_indices(jobs, 5) if split == 'train' else np.arange(len(jobs))
    reused, shared = prior_scores(manifest, split, jobs[chosen])
    active = [i for i in range(len(manifest['schedules'])) if i not in reused]
    tree = Tree([restore(manifest['schedules'][i]) for i in active])
    arms = len(manifest['schedules'])
    models = [load_model(name)[0] for name in selected['models']]
    num_seeds = len(manifest['noise_seeds'])
    num_targets = len(chosen)
    if pilot:
        blocks = 2
        path = output / f'{split}_pilot.json'
        timings = []
    else:
        path = output / f'{split}_status.json'
        metrics_path = output / f'{split}_scores.npy'
        if path.exists():
            status = json.loads(path.read_text())
            offset = status['next_image']
            data_store = np.lib.format.open_memmap(metrics_path, mode='r+')
        else:
            data_store = np.lib.format.open_memmap(metrics_path, mode='w+', dtype='float32',
                                                   shape=(num_seeds, num_targets, arms, 2))
            offset = 0
            np.save(output / f'{split}_keys.npy', jobs[chosen])
        if offset and not np.array_equal(np.load(output / f'{split}_keys.npy'), jobs[chosen]):
            raise RuntimeError('Prediction score manifest does not match dataset index.')
    offset = 0 if pilot else offset
    take = min(offset + blocks * batch, num_targets) if pilot else num_targets
    for i in range(offset, take, batch):
        picked = chosen[i:min(i+batch, take)]
        pair = as_bchw(data[picked], 'cuda')
        condition, target = pair.chunk(2, 1)
        condition = scaled(condition)
        timer = time.monotonic()
        results = np.empty((num_seeds,len(picked),arms,2),dtype='float32')
        if active:
            for j, seed in enumerate(manifest['noise_seeds']):
                noise = initial_noise(condition, jobs[picked], seed)
                results[j][:,active,:] = batch_scores(models, tree, condition, noise, target)
        for destination, source, scores in shared:
            results[:,:,destination,:] = scores[:,i:i+len(picked),source,:]
        elapsed = time.monotonic() - timer
        if pilot:
            timings.append(elapsed)
        else:
            data_store[:, i:i+len(picked)] = results
            data_store.flush()
            write_json(path, {'next_image': i+len(picked), 'images': num_targets, 'arms': arms, 'reused_arms': len(reused),
                              'physical_tree_edges_per_image_seed': tree.last, 'complete': i+len(picked) == num_targets})
        print(f'{mode} {split} {i+len(picked)}/{num_targets}, {arms} schedules ({len(reused)} reused), seed-complete batch {elapsed:.2f}s', flush=True)
    if pilot:
        write_json(path, {'batch_seconds': timings, 'batch_size': batch, 'images': num_targets,
                          'schedules': arms, 'tree_edges': tree.last,
                          'estimated_gpu_hours': timings[-1] * (math.ceil(num_targets/batch)) / 3600})


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--mode', choices=['q1','q2_avg','q2_split','q3_10','q3_5'], required=True)
    p.add_argument('--split', choices=['train', 'valid'], required=True)
    p.add_argument('--batch', default=12, type=int)
    p.add_argument('--pilot', action='store_true')
    args = p.parse_args()
    run(args.mode, args.split, args.batch, args.pilot)
