"""Train a single network and select checkpoints with denoiser validation only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from mri_sr.dataset import ParticipantPatches
from mri_sr.diffusion import SCHEDULES, sample
from mri_sr.model import Denoiser


SEED = 2026
MODELS = {
    "A": {"width": 32, "levels": 4, "attention": True},
    "B": {"width": 52, "levels": 2},
    "C": {"width": 40, "levels": 3},
    "D": {"width": 40, "levels": 3},
    "regression": {"width": 40, "levels": 3},
    "large": {"width": 128, "levels": 3},
    "medium": {"width": 56, "levels": 3},
}
MODELS.update({f"direct_{name}": settings for name, settings in list(MODELS.items())
               if name != "regression"})
MODELS["C_diverse"] = MODELS["C"]
STEP_PROBABILITIES = {
    "A": (0.1, 0.1, 0.4, 0.4),
    "B": (0.4, 0.4, 0.1, 0.1),
}


def checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Denoiser(**MODELS[saved["variant"]]).to(device, memory_format=torch.channels_last)
    model.load_state_dict(saved["model"])
    return model.eval(), SCHEDULES[saved["schedule"]], saved["variant"]


def image_mse(output, target, k):
    return ((output.float() - target.float()).square().mean(dim=(1, 2, 3)) * k.square())


def direct_variant(name):
    return name == "regression" or name.startswith("direct_")


def training_loss(prediction, target, variant):
    loss = F.mse_loss(prediction, target)
    if variant in ("C", "C_diverse", "direct_B", "direct_C"):
        weight = {"C": 0.5, "C_diverse": 1.5, "direct_B": 1.0, "direct_C": 0.5}[variant]
        axes = (-1, -2) if variant != "direct_B" else (-1,)
        for axis in axes:
            loss = loss + weight * F.mse_loss(
                torch.diff(prediction.float(), dim=axis), torch.diff(target, dim=axis)
            )
    if variant == "direct_A":
        low_prediction = F.avg_pool2d(prediction.float(), 4)
        low_target = F.avg_pool2d(target, 4)
        loss = loss + 0.5 * F.mse_loss(low_prediction, low_target)
    return loss


@torch.inference_mode()
def validate(model, loader, schedule, regression, device):
    generator = torch.Generator(device=device).manual_seed(SEED + 2)
    model.eval()
    grouped = {}
    for lq, target, k, subjects in loader:
        lq, target, k = (item.to(device, non_blocking=True) for item in (lq, target, k))
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            if regression:
                output = model(lq, lq, torch.zeros(len(lq), dtype=torch.long, device=device))
            else:
                noises = tuple(
                    torch.randn(lq.shape, generator=generator, device=device) for _ in range(4)
                )
                output = sample(model, lq, schedule, noises)
        errors = torch.stack([image_mse(output, target, k), image_mse(lq, target, k)], dim=1)
        for subject, pair in zip(subjects.tolist(), errors.cpu().numpy()):
            grouped.setdefault(subject, []).append(pair)
    per_subject_mse = np.stack([np.mean(rows, axis=0) for rows in grouped.values()])
    per_subject_psnr = -10 * np.log10(np.maximum(per_subject_mse, 1e-20))
    return {
        "subjects": len(grouped),
        "mse": float(per_subject_mse[:, 0].mean()),
        "lq_mse": float(per_subject_mse[:, 1].mean()),
        "mean_subject_psnr": float(per_subject_psnr[:, 0].mean()),
        "mean_subject_lq_psnr": float(per_subject_psnr[:, 1].mean()),
    }


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Training requires an allocated CUDA GPU.")
    schedule = SCHEDULES[args.schedule]
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    model = Denoiser(**MODELS[args.variant]).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    probabilities = torch.tensor(STEP_PROBABILITIES.get(args.variant, (0.25,) * 4), device=device)
    rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    regression = direct_variant(args.variant)
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pt"
    best, step, stale = float("inf"), 0, 0
    run_settings = {
        "variant": args.variant, "schedule": args.schedule, "batch_size": args.batch_size,
        "seed": args.seed, "architecture": MODELS[args.variant],
        "validation_patches": args.validation_patches,
    }
    if args.learning_rate != 2e-4:
        run_settings["learning_rate"] = args.learning_rate
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["settings"] != run_settings:
            raise ValueError(f"Saved settings differ from this run: {latest}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.set_state(state["rng"])
        best, step = state["best"], state["step"]
        stale = state.get("stale", 0)
        print(f"Resuming at step {step}", flush=True)
    if step >= args.steps or (args.patience and stale >= args.patience):
        return

    training = ParticipantPatches(
        args.data, "denoiser_train", (args.steps - step) * args.batch_size,
        args.seed, offset=step * args.batch_size,
    )
    validation = ParticipantPatches(
        args.data, "denoiser_validation", 16 * args.validation_patches,
        SEED + 1, patches_per_subject=args.validation_patches,
    )
    loader_options = {
        "batch_size": args.batch_size, "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    batches = DataLoader(training, **loader_options)
    validation_batches = DataLoader(validation, **loader_options)
    model.train()
    for step, (lq, target, _, _) in enumerate(batches, start=step + 1):
        lq, target = lq.to(device, non_blocking=True), target.to(device, non_blocking=True)
        t = torch.multinomial(probabilities, len(lq), replacement=True, generator=rng) + 1
        noise = torch.randn(lq.shape, generator=rng, device=device)
        state = schedule.forward_state(target, lq, t, noise)
        if regression:
            t, state = torch.zeros_like(t), lq
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            prediction = model(state, lq, t)
            loss = training_loss(prediction, target, args.variant)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % args.validate_every and step != args.steps:
            continue
        stats = {"step": step, "train_loss": float(loss.detach()), **validate(
            model, validation_batches, schedule, regression, device,
        )}
        if not np.isfinite(list(stats.values())).all():
            raise RuntimeError("Training or validation produced a non-finite metric.")
        improved = stats["mse"] < best
        best = min(best, stats["mse"])
        stale = 0 if improved else stale + 1
        payload = {
            **run_settings, "settings": run_settings, "step": step, "best": best, "stale": stale,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "rng": rng.get_state(), "metrics": stats,
        }
        checkpoint(latest, payload)
        if improved:
            checkpoint(args.output / "best.pt", payload)
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(stats) + "\n")
        print(json.dumps(stats), flush=True)
        if args.patience and stale >= args.patience:
            print(f"Early stop after {stale} validations without improvement.", flush=True)
            break
        model.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=MODELS, default="D")
    parser.add_argument("--schedule", choices=SCHEDULES, default="reference")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--validate-every", type=int, default=2000)
    parser.add_argument("--validation-patches", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.steps, args.validate_every, args.validation_patches, args.batch_size) <= 0:
        parser.error("step counts, validation patch count and batch size must be positive")
    if not 0 < args.learning_rate < 1:
        parser.error("learning rate must be between zero and one")
    train(args)


if __name__ == "__main__":
    main()
