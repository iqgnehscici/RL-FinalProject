"""Collect the best validation metrics for the fixed training cohort."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    schedule = json.loads((args.checkpoints / "schedule.json").read_text(encoding="utf-8"))["selected"]
    folders = {"A": "A", "B": "B", "C": "C", "D": f"D-{schedule}", "Regression": "regression"}
    records = {}
    for label, directory in folders.items():
        first = args.checkpoints / directory
        weight = torch.load(first / "best.pt", map_location="cpu", weights_only=True)
        log = [json.loads(line) for line in (first / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        metrics = weight["metrics"]
        records[label] = {
            "step": weight["step"],
            "steps_completed": log[-1]["step"],
            "psnr": metrics["mean_subject_psnr"],
            "lq_psnr": metrics["mean_subject_lq_psnr"],
            "mse": metrics["mse"],
            "lq_mse": metrics["lq_mse"],
        }
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
