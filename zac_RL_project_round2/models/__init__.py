import math

import torch
from torch import nn
from torch.nn import functional as F

from diffusion import Schedule


def convolution(cin, cout, dilation=1, *, groups=1):
    return nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, groups=groups)


class TimeConv(nn.Module):
    def __init__(self, ci, co, emb):
        super().__init__()
        self.pre = convolution(ci, co)
        self.time = nn.Linear(emb, co)
        self.post = convolution(co, co)

    def forward(self, x, time):
        main = self.pre(x)
        main = F.silu(main + self.time(time).to(main.dtype)[:, :, None, None])
        return F.silu(self.post(main))


class UNet(nn.Module):
    def __init__(self, channels, width, levels, max_width, emb):
        super().__init__()
        widths = [min(width * 2**stage, max_width) for stage in range(levels + 1)]
        self.encoder = nn.ModuleList(TimeConv(ci, co, emb) for ci, co in zip([2 * channels] + widths[:-1], widths))
        self.reduce = nn.ModuleList(nn.Conv2d(ci, co, 1) for ci, co in zip(reversed(widths[1:]), reversed(widths[:-1])))
        self.decoder = nn.ModuleList(TimeConv(2 * co, co, emb) for co in reversed(widths[:-1]))
        self.output = convolution(widths[0], channels)

    def forward(self, x, time):
        skips = []
        for block in self.encoder[:-1]:
            x = block(x, time)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.encoder[-1](x, time)
        for reduce, block, skip in zip(self.reduce, self.decoder, reversed(skips)):
            x = F.interpolate(reduce(x), size=skip.shape[-2:], mode='nearest')
            x = block(torch.cat((skip, x), 1), time)
        return self.output(x)


class Norm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class NAF(nn.Module):
    def __init__(self, c, time_channels):
        super().__init__()
        self.time = nn.Linear(time_channels, c)
        self.first = Norm(c)
        self.expand = nn.Conv2d(c, 2 * c, 1)
        self.depth = convolution(2 * c, 2 * c, groups=2 * c)
        self.channel = nn.Conv2d(c, c, 1)
        self.project = nn.Conv2d(c, c, 1)
        self.second = Norm(c)
        self.ff_in = nn.Conv2d(c, c * 2, 1)
        self.ff_out = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.full((1, c, 1, 1), 0.1))
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

    def forward(self, x, time):
        f = self.first(x) + self.time(time).to(x.dtype)[:, :, None, None]
        left, right = self.depth(self.expand(f)).chunk(2, 1)
        gate = left * right
        x = x + self.beta.to(x.dtype) * self.project(gate * self.channel(gate.mean((2, 3), keepdim=True)))
        left, right = self.ff_in(self.second(x)).chunk(2, 1)
        return x + self.gamma.to(x.dtype) * self.ff_out(left * right)


class Attention(nn.Module):
    def __init__(self, c, heads, time_channels):
        super().__init__()
        self.heads = heads
        self.time = nn.Linear(time_channels, c)
        self.first = Norm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.depth = convolution(3 * c, 3 * c, groups=3 * c)
        self.project = nn.Conv2d(c, c, 1)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.second = Norm(c)
        self.ff_in = nn.Conv2d(c, 4 * c, 1)
        self.ff_depth = convolution(4 * c, 4 * c, groups=4 * c)
        self.ff_out = nn.Conv2d(2 * c, c, 1)

    def matmul_macs(self, x):
        return x.shape[0] * 2 * x.shape[-2] * x.shape[-1] * x.shape[1] ** 2 // self.heads

    def forward(self, x, time):
        n, c, h, w = x.shape
        normalized = self.first(x) + self.time(time).to(x.dtype)[:, :, None, None]
        q, k, v = self.depth(self.qkv(normalized)).chunk(3, 1)
        q = F.normalize(q.reshape(n, self.heads, c // self.heads, h * w), dim=-1, eps=1e-5)
        k = F.normalize(k.reshape(n, self.heads, c // self.heads, h * w), dim=-1, eps=1e-5)
        v = v.reshape(n, self.heads, c // self.heads, h * w)
        weights = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(-1).to(v.dtype)
        x = x + self.project((weights @ v).reshape(n, c, h, w))
        left, right = self.ff_depth(self.ff_in(self.second(x))).chunk(2, 1)
        return x + self.ff_out(F.gelu(left) * right)


class Pyramid(nn.Module):
    def __init__(self, channels, width, counts, emb, architecture):
        super().__init__()
        levels = (len(counts) - 1) // 2
        widths = [width * 2**i for i in range(levels + 1)]
        self.stem = convolution(2 * channels, width)
        self.output = convolution(width, channels)
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths[:-1], widths[1:]))
        self.up = nn.ModuleList(nn.Sequential(nn.Conv2d(b, 4 * a, 1), nn.PixelShuffle(2))
                                for a, b in reversed(list(zip(widths[:-1], widths[1:]))))
        order = list(range(levels + 1)) + list(reversed(range(levels)))
        self.blocks = nn.ModuleList(nn.ModuleList(
            NAF(widths[layer], emb) if architecture == 'nafnet' else Attention(widths[layer], 2**layer, emb)
            for _ in range(count)) for layer, count in zip(order, counts))

    def forward(self, x, time):
        x = self.stem(x)
        skips = []
        depth = len(self.down)
        for blocks, down in zip(self.blocks[:depth], self.down):
            for block in blocks:
                x = block(x, time)
            skips.append(x)
            x = down(x)
        for block in self.blocks[depth]:
            x = block(x, time)
        for up, skip, blocks in zip(self.up, reversed(skips), self.blocks[depth + 1:]):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='nearest')
            x = x + skip
            for block in blocks:
                x = block(x, time)
        return self.output(x)


class SRBlock(nn.Module):
    def __init__(self, width, emb, dilation):
        super().__init__()
        self.pre = convolution(width, width, dilation)
        self.post = convolution(width, width, dilation)
        self.time = nn.Linear(emb, width)

    def forward(self, x, time):
        first = self.pre(x) + self.time(time).to(x.dtype)[:, :, None, None]
        return x + 0.2 * self.post(F.leaky_relu(first, 0.1))


class SRResNet(nn.Module):
    def __init__(self, channels, width, dilations, emb):
        super().__init__()
        self.stem = convolution(2 * channels, width)
        self.blocks = nn.ModuleList(SRBlock(width, emb, dilation) for dilation in dilations)
        self.combine = convolution(width, width)
        self.output = convolution(width, channels)

    def forward(self, x, time):
        initial = F.leaky_relu(self.stem(x), .1)
        x = initial
        for block in self.blocks:
            x = block(x, time)
        return self.output(initial + self.combine(x))


class Denoiser(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.schedule = Schedule(config['diffusion']['steps'], config['diffusion']['beta'])
        self.prior_sigma = config['diffusion']['condition_prior_sigma']
        model = config['model']
        architecture = model['architecture']
        c = config['shape'][2]
        width = model['width']
        emb = 64
        self.time = nn.Sequential(nn.Linear(emb, emb * 2), nn.SiLU(), nn.Linear(emb * 2, emb))
        self.register_buffer('frequencies', torch.exp(-math.log(10000) * torch.arange(emb // 2) / (emb // 2 - 1)),
                             persistent=False)
        if architecture == 'unet':
            self.core = UNet(c, width, model['levels'], model['max_width'], emb)
        elif architecture in ('nafnet', 'restormer'):
            self.core = Pyramid(c, width, model['counts'], emb, architecture)
        elif architecture == 'srresnet':
            self.core = SRResNet(c, width, model['dilations'], emb)
        else:
            raise ValueError(f'Invalid architecture {architecture}')
        nn.init.zeros_(self.core.output.bias)
        # Shared analytic conditional term supplies a finite prior at all noise levels.
        # Each network learns its own residual correction to the same v target.
        nn.init.normal_(self.core.output.weight, mean=0., std=0.002)

    def forward(self, noisy, condition, timestep):
        t = timestep[:, None] * self.frequencies[None]
        embedding = self.time(torch.cat((t.sin(), t.cos()), 1))
        a, s = self.schedule.vector_factors(timestep, noisy)
        variance = self.prior_sigma ** 2
        coefficient = a * s * (1. - variance) / (a.square() * variance + s.square()).clamp_min(1e-8)
        baseline = coefficient * (noisy - a * condition) - s * condition
        net = torch.cat((noisy, condition), 1).contiguous(memory_format=torch.channels_last)
        return baseline + self.core(net, embedding).float()
