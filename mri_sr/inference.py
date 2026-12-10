"""Deployable patch policies, consistent action charging, and whole-image sampling."""

from itertools import combinations

import numpy as np
import torch

from mri_sr.diffusion import sample
from mri_sr.patches import extract_patches, foreground, stitch
from mri_sr.routes import lq_features, prefix_features, route_noise


SINGLES = tuple((i,) for i in range(4))
FUSION_ACTIONS = (*SINGLES, *combinations(range(4), 2))
UNASSIGNED = 4


def action_tables(actions):
    anchors = np.empty((5, len(actions)), dtype=np.int64)
    transfers = np.empty_like(anchors)
    calls = np.array([len(group) for group in actions])
    for location in range(5):
        for action, group in enumerate(actions):
            anchors[location, action] = location if location in group else group[0]
            relocate = int(location != UNASSIGNED and location not in group)
            transfers[location, action] = 2 * (len(group) - 1) + relocate
    return calls, transfers, anchors


def fixed_policy(action):
    def select(depth, lq, location, cost, features, divergence):
        choice = action[depth]
        return torch.full((len(lq),), choice, dtype=torch.long, device=lq.device)

    return select


def action_predictions(models, noisy, lq, choices, actions, step):
    total = torch.zeros_like(lq)
    first = torch.zeros_like(lq)
    has_first = torch.zeros(len(lq), dtype=torch.bool, device=lq.device)
    divergence = torch.full((len(lq),), -1.0, dtype=lq.dtype, device=lq.device)
    for index, model in enumerate(models):
        eligible = torch.zeros(len(actions), dtype=torch.bool, device=lq.device)
        eligible[:] = torch.tensor([index in group for group in actions], device=lq.device)
        rows = eligible[choices].nonzero().flatten()
        if len(rows) == 0:
            continue
        ts = torch.full((len(rows),), step, dtype=torch.long, device=lq.device)
        prediction = model(noisy[rows], lq[rows], ts)
        overlap = has_first[rows]
        paired = rows[overlap]
        divergence[paired] = (
            (first[paired] - prediction[overlap]).square().mean(dim=(1, 2, 3)).sqrt()
        )
        first[rows] = prediction
        has_first[rows] = True
        total[rows] += prediction
    return total, divergence


@torch.inference_mode()
def run_pool(models, schedule, lq, keys, policy, actions=SINGLES, c=0.0, seed=2026):
    n = len(lq)
    calls_np, transfers_np, anchors_np = action_tables(actions)
    calls, transfers, anchors = (
        torch.as_tensor(table, device=lq.device) for table in (calls_np, transfers_np, anchors_np)
    )
    noise = route_noise(keys, lq.shape[1:], lq.device, seed)
    state = schedule.initial(lq, noise[0])
    location = torch.full((n,), UNASSIGNED, dtype=torch.long, device=lq.device)
    total_calls, messages = torch.zeros_like(location), torch.zeros_like(location)
    progress = lq.new_zeros((n, 2))
    divergence = lq.new_full((n,), -1)
    context, prefix, history = lq_features(lq), None, []
    with torch.autocast(lq.device.type, enabled=lq.is_cuda, dtype=torch.float16):
        for depth, step in enumerate((4, 3, 2, 1)):
            selected = policy(depth, context, location, total_calls + c * messages, progress, divergence)
            summed, divergence = action_predictions(models, state, lq, selected, actions, step)
            predicted = summed / calls[selected, None, None, None]
            progress = prefix_features(predicted, lq, prefix)
            state = schedule.reverse(state, predicted, step, noise[min(depth + 1, 3)])
            prefix = predicted
            messages += transfers[location, selected]
            total_calls += calls[selected]
            location = anchors[location, selected]
            history.append(selected)
    return state, total_calls, messages, torch.stack(history, dim=1)


def dqn_policy(saved, model):
    center = saved["feature_center"]
    amount = saved["feature_scale"].clamp_min(1e-8)
    progress_scale = saved["obs_scale"].clamp_min(1e-8)

    def select(depth, context, location, cost, progress, divergence):
        steps = torch.nn.functional.one_hot(torch.full_like(location, depth), 4).float()
        anchor = torch.nn.functional.one_hot(location, 5)[:, :4].float()
        observations = torch.cat((
            (context - center) / amount, steps, anchor,
            cost[:, None].float() / (4 + 3 * saved["price"]), progress / progress_scale,
        ), dim=1)
        with torch.autocast(context.device.type, enabled=False):
            return model(observations).argmax(dim=1)

    return select


@torch.inference_mode()
def single_inference(model, schedule, lq, keys, timesteps, regression=False, seed=2026):
    with torch.autocast(lq.device.type, enabled=lq.is_cuda, dtype=torch.float16):
        if regression:
            return model(lq, lq, torch.zeros(len(lq), device=lq.device, dtype=torch.long))
        noise = route_noise(keys, lq.shape[1:], lq.device, seed)
        return sample(model, lq, schedule, noise, timesteps)


def patch_batch(lq, subject, indices, device):
    patches = extract_patches(lq)
    selected = foreground(patches)
    slices, blocks = np.where(selected)
    keys = [(int(subject), int(indices[slice_idx]), int(block)) for slice_idx, block in zip(slices, blocks)]
    active = torch.as_tensor(patches[selected, None], device=device)
    return active, keys, patches, selected


def reconstruct(patches, selected, predictions):
    patches[selected] = predictions[:, 0].cpu().numpy()
    return stitch(patches)
