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


