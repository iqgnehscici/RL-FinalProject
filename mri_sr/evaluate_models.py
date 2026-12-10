"""Profile single-model MRI baselines on validation subjects."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage.metrics import structural_similarity
import torch

from mri_sr.inference import patch_batch, reconstruct, single_inference
from mri_sr.model_cost import measure
from mri_sr.train import direct_variant, restore_model


CONFIGS = {1: (4,), 2: (4, 2), 4: (4, 3, 2, 1)}


def evaluate_image(reference, prediction, lq):
    error = np.asarray(prediction, dtype=np.float64) - reference
    square = np.square(error)
    mse = square.mean()
    mask = lq > 0.05
    foreground_mse = square[mask].mean() if mask.any() else mse
    high = sum(np.square(np.diff(error, axis=axis)).mean() for axis in (0, 1)) / 2
    return {
        "psnr": float(-10 * np.log10(max(mse, 1e-30))),
        "ssim": float(structural_similarity(reference, prediction, data_range=1)),
        "foreground_psnr": float(-10 * np.log10(max(foreground_mse, 1e-30))),
        "mse": float(mse),
        "high_frequency_mse": float(high),
    }


def participant_data(root, split):
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    participants = json.loads((root / "participants.json").read_text(encoding="utf-8"))
    rows = {row["subject"]: row for row in participants}
    for subject in splits[split]:
        row = rows[subject]
        yield row, np.load(root / row["path"], mmap_mode="r")


def baseline(model, schedule, variant, lq, subject, indices, steps, mode, device):
    if mode == "whole":
        source = torch.as_tensor(np.array(lq[:, None]), device=device)
        keys = [(subject, int(index), 25) for index in indices]
        result = single_inference(model, schedule, source, keys, CONFIGS[steps], direct_variant(variant))
        return result[:, 0].cpu().numpy(), np.ones(len(lq), dtype=int) * steps
    source, keys, patches, selected = patch_batch(lq, subject, indices, device)
    if not len(source):
        return lq.copy(), np.zeros(len(lq), dtype=int)
    results = [
        single_inference(model, schedule, source[i:i + 96], keys[i:i + 96],
                         CONFIGS[steps], direct_variant(variant))
        for i in range(0, len(source), 96)
    ]
    return reconstruct(patches, selected, torch.cat(results)), selected.sum(axis=1) * steps


def run(args):
    device = torch.device(args.device)
    model, schedule, variant = restore_model(args.model, device)
    model.cpu()
    macs = {mode: measure(model, size) for mode, size in (("patch", 64), ("whole", 240))}
    model.to(device, memory_format=torch.channels_last)
    steps = (1,) if direct_variant(variant) else (1, 2, 4)
    samples = list(participant_data(args.data, args.split))
    rows = []
    for mode in ("patch", "whole"):
        for step in steps:
            per_subject = []
            times, batch_time = [], []
            for row, volume in samples:
                indices = np.linspace(0, volume.shape[1] - 1, args.slices, dtype=int)
                hq, lq = np.array(volume[:, indices])
                subject = row["subject"]
                if lq.shape[0] > 0:
                    baseline(model, schedule, variant, lq[:1], subject, indices[:1], step, mode, device)
                predictions, calls = [], []
                for i, index in enumerate(indices):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    out, count = baseline(
                        model, schedule, variant, lq[i:i + 1], subject, [index], step, mode, device
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    times.append(perf_counter() - start)
                    predictions.append(out[0] * row["k"])
                    calls.append(count[0])
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = perf_counter()
                baseline(model, schedule, variant, lq, subject, indices, step, mode, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                batch_time.append(perf_counter() - start)
                values = [evaluate_image(truth, output, raw)
                          for truth, output, raw in zip(hq, predictions, lq)]
                per_subject.append({
                    "subject": subject, "macs": float(np.mean(calls) * macs[mode]),
                    **{metric: float(np.mean([v[metric] for v in values])) for metric in values[0]},
                })
            average = {key: float(np.mean([row[key] for row in per_subject]))
                       for key in per_subject[0] if key != "subject"}
            rows.append({
                "variant": variant, "mode": mode, "steps": step, **average,
                "latency_ms_median": float(np.median(times) * 1000),
                "throughput_slices_per_s": float(len(times) / sum(batch_time)),
                "per_subject": per_subject,
            })
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "per_subject"}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("denoiser_validation", "rl_validation"), required=True)
    parser.add_argument("--slices", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
