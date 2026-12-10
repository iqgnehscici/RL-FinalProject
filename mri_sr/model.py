"""Time-conditioned pixel-space residual U-Net."""

from math import gcd

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_channels):
        super().__init__()
        self.input = nn.Sequential(
            nn.GroupNorm(gcd(8, in_channels), in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.time = nn.Linear(time_channels, out_channels)
        self.output = nn.Sequential(
            nn.GroupNorm(gcd(8, out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x, time):
        hidden = self.input(x) + self.time(time)[:, :, None, None]
        return self.skip(x) + self.output(hidden)


class Denoiser(nn.Module):
    def __init__(self, width=40, levels=3, attention=False):
        super().__init__()
        channels = [width * 2**level for level in range(levels)]
        time_channels = width * 4
        self.time = nn.Sequential(
            nn.Embedding(5, width), nn.Linear(width, time_channels), nn.SiLU()
        )
        self.stem = nn.Conv2d(2, width, 3, padding=1)
        self.encoder = nn.ModuleList(
            ResidualBlock(channel, channel, time_channels) for channel in channels
        )
        self.down = nn.ModuleList(
            nn.Conv2d(source, target, 4, stride=2, padding=1)
            for source, target in zip(channels, channels[1:])
        )
        self.attention = (
            nn.MultiheadAttention(channels[-1], 4, batch_first=True) if attention else None
        )
        self.up = nn.ModuleList(
            nn.Conv2d(source, target, 1)
            for source, target in zip(reversed(channels[1:]), reversed(channels[:-1]))
        )
        self.decoder = nn.ModuleList(
            ResidualBlock(channel * 2, channel, time_channels)
            for channel in reversed(channels[:-1])
        )
        self.output = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, noisy, lq, step):
        time = self.time(step)
        hidden = self.stem(torch.cat((noisy, lq), dim=1))
        skips = []
        for block, down in zip(self.encoder[:-1], self.down):
            hidden = block(hidden, time)
            skips.append(hidden)
            hidden = down(hidden)
        hidden = self.encoder[-1](hidden, time)
        if self.attention is not None:
            sequence = hidden.flatten(2).transpose(1, 2)
            mixed = self.attention(sequence, sequence, sequence, need_weights=False)[0]
            hidden = hidden + mixed.transpose(1, 2).reshape_as(hidden)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            hidden = up(F.interpolate(hidden, size=skip.shape[-2:], mode="nearest"))
            hidden = block(torch.cat((hidden, skip), dim=1), time)
        return lq + self.output(hidden)
