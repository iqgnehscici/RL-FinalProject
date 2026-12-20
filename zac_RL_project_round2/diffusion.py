import math

import torch
from torch import nn


class Schedule(nn.Module):
    def __init__(self, steps=250, beta='cosine'):
        super().__init__()
        if beta != 'cosine' or not 1 < steps <= 500:
            raise ValueError('This run uses a cosine schedule with 2 to 500 training timesteps.')
        phases = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
        curve = torch.cos((phases / steps + 0.008) / 1.008 * math.pi / 2).square()
        curve = curve / curve[0]
        betas = (1 - curve[1:] / curve[:-1]).clamp(1e-8, 0.999)
        product = (1 - betas).cumprod(0).float()
        self.steps = steps
        self.register_buffer('alpha', product.sqrt(), persistent=False)
        self.register_buffer('sigma', (1 - product).sqrt(), persistent=False)

    def grid(self, count):
        if not 1 <= count <= min(20, self.steps):
            raise ValueError('DDIM supports at most 20 updates per experimental trajectory.')
        if count == 1:
            return [self.steps - 1, -1]
        return torch.linspace(self.steps - 1, 0, count, dtype=torch.float64).round().int().tolist() + [-1]

    def training_example(self, clean, timestep, noise):
        a = self.alpha[timestep, None, None, None]
        s = self.sigma[timestep, None, None, None]
        return a * clean + s * noise, a * noise - s * clean

    def factors(self, time, like):
        if isinstance(time, int):
            if time < 0:
                return 1., 0.
            return self.alpha[time], self.sigma[time]
        # Midpoints are used for half updates in the step-split diagnostic.
        pos = torch.as_tensor(time, dtype=torch.float32, device=like.device)
        floor = pos.floor().long().clamp(min=0, max=self.steps-1)
        ceil = (floor + 1).clamp(max=self.steps-1)
        fraction = pos - floor
        angles = torch.atan2(self.sigma, self.alpha)
        angle = torch.lerp(angles[floor], angles[ceil], fraction)
        return torch.where(pos < 0, 1., angle.cos()), torch.where(pos < 0, 0., angle.sin())

    def vector_factors(self, time, x):
        a, s = self.factors(time, x)
        return a[:, None, None, None], s[:, None, None, None]

    def update(self, noisy, v, time, destination):
        a, s = self.factors(time, noisy)
        ap, sp = self.factors(destination, noisy)
        estimate = a * noisy - s * v.float()
        noise = s * noisy + a * v.float()
        return ap * estimate + sp * noise


def initial_noise(example, keys, seed):
    tensors = []
    for subject, section in keys:
        generator = torch.Generator(device='cpu')
        generator.manual_seed(int(seed) * 10_000_019 + int(subject) * 4099 + int(section))
        tensors.append(torch.randn(example.shape[1:], generator=generator, dtype=torch.float32))
    return torch.stack(tensors).to(example.device).contiguous(memory_format=torch.channels_last)


def scaled(data):
    return 2. * data - 1.


def predict(model, noisy, condition, time):
    timesteps = torch.full((len(noisy),), float(time), device=noisy.device)
    with torch.autocast('cuda', dtype=torch.float16):
        return model(noisy, condition, timesteps).float()


def sample(model, schedule, condition, noise, steps):
    path = schedule.grid(steps)
    noisy = noise
    for source, dest in zip(path, path[1:]):
        v = predict(model, noisy, condition, source)
        noisy = schedule.update(noisy, v, source, dest)
    return (noisy * .5 + .5).clamp(0, 1)
