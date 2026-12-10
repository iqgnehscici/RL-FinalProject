"""Prefix tree for fixed schedules and cached route observations."""

from itertools import product

import numpy as np
import torch

from mri_sr.train import image_mse


N_MODELS = 4
HORIZON = 4
ROUTES = np.array(list(product(range(N_MODELS), repeat=HORIZON)), dtype=np.int8)
DEPTH_OFFSETS = tuple(sum(N_MODELS**width for width in range(depth)) for depth in range(HORIZON))


def lq_features(lq):
    gradient_y = lq.diff(dim=-2).square().mean(dim=(-1, -2, -3))
    gradient_x = lq.diff(dim=-1).square().mean(dim=(-1, -2, -3))
    high = lq - torch.nn.functional.avg_pool2d(lq, 3, stride=1, padding=1, count_include_pad=False)
    return torch.stack((
        lq.mean(dim=(-1, -2, -3)),
        lq.std(dim=(-1, -2, -3)),
        (gradient_x + gradient_y).sqrt(),
        high.square().mean(dim=(-1, -2, -3)).sqrt(),
    ), dim=1)


def route_noise(keys, shape, device, seed=2026):
    # Noise follows the patch across all candidate orders and batching choices.
    values = [
        np.random.default_rng([seed, *key]).standard_normal((4, *shape), dtype=np.float32)
        for key in keys
    ]
    return torch.as_tensor(np.stack(values, axis=1), device=device)


def prefix_features(prediction, lq, previous):
    difference = prediction - lq
    change = torch.zeros_like(difference) if previous is None else prediction - previous
    return torch.stack((
        difference.square().mean(dim=(-1, -2, -3)).sqrt(),
        change.square().mean(dim=(-1, -2, -3)).sqrt(),
    ), dim=-1)


def _model_prediction(model, state, lq, t, chunk):
    step = torch.full((len(state),), t, dtype=torch.long, device=state.device)
    return torch.cat([
        model(state[start:start + chunk], lq[start:start + chunk], step[start:start + chunk])
        for start in range(0, len(state), chunk)
    ])


@torch.inference_mode()
def enumerate_routes(models, schedule, lq, target, k, noise, chunk=128):
    n, *shape = lq.shape
    state = schedule.initial(lq, noise[0])[:, None]
    previous = None
    observed = [lq.new_zeros(n, 1, 2)]
    use_cuda = lq.device.type == "cuda"
    with torch.autocast(lq.device.type, enabled=use_cuda, dtype=torch.float16):
        for depth, t in enumerate((4, 3, 2, 1)):
            width = state.shape[1]
            inputs = lq[:, None].expand_as(state).reshape(-1, *shape)
            predictions = [
                _model_prediction(model, state.reshape(-1, *shape), inputs, t, chunk)
                for model in models
            ]
            predicted = torch.stack(predictions, dim=1).reshape(n, width * N_MODELS, *shape)
            if t == 1:
                break
            old = None if previous is None else previous.repeat_interleave(N_MODELS, dim=1)
            observed.append(prefix_features(predicted, lq[:, None], old))
            parent = state.repeat_interleave(N_MODELS, dim=1)
            state = schedule.reverse(parent, predicted, t, noise[depth + 1, :, None])
            previous = predicted
    errors = (predicted.float() - target[:, None]).square().mean(dim=(-1, -2, -3)) * k[:, None].square()
    return errors, torch.cat(observed, dim=1), lq_features(lq), image_mse(lq, target, k)
