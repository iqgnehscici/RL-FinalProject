"""Benchmark the candidate D training update with synthetic 64-pixel patches."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from mri_sr.model import Denoiser


def benchmark(steps, batch_size, warmup):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Submit this benchmark through Slurm.")
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    model = Denoiser().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    scaler = torch.amp.GradScaler("cuda")
    lq = torch.rand(batch_size, 1, 64, 64, device=device)
    target = lq + 0.025 * torch.randn_like(lq)
    eta = torch.tensor([0.02, 0.15, 0.5, 0.9999], device=device)

    def update():
        step = torch.randint(1, 5, (batch_size,), device=device)
        mix = eta[step - 1, None, None, None]
        noisy = target.lerp(lq, mix) + 0.10 * mix.sqrt() * torch.randn_like(lq)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.mse_loss(model(noisy, lq, step), target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return loss

    for _ in range(warmup):
        update()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(steps):
        loss = update()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if not loss.isfinite().item():
        raise RuntimeError("Benchmark produced a non-finite loss.")
    return {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "dtype": "AMP FP16",
        "seed": 2026,
        "steps": steps,
        "warmup_steps": warmup,
        "batch_size": batch_size,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "last_loss": loss.item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) <= 0 or args.warmup < 0:
        parser.error("steps and batch size must be positive, warmup nonnegative")
    result = json.dumps(benchmark(args.steps, args.batch_size, args.warmup), indent=2)
    args.output.write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
