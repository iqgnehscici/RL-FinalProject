"""Screen short D runs and select the schedule by subject-weighted validation MSE."""

import argparse
import json
from pathlib import Path

from mri_sr.diffusion import SCHEDULES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--screen-steps", type=int, required=True)
    args = parser.parse_args()
    scores = {}
    for name in SCHEDULES:
        lines = (args.root / f"D-{name}" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        candidates = [json.loads(line) for line in lines]
        row = next(row for row in candidates if row["step"] == args.screen_steps)
        scores[name] = row
    selected = min(scores, key=lambda name: scores[name]["mse"])
    summary = json.dumps({"selected": selected, "metrics": scores}, indent=2) + "\n"
    temporary = args.root / "schedule.tmp"
    temporary.write_text(summary, encoding="utf-8")
    temporary.replace(args.root / "schedule.json")
    print(selected)


if __name__ == "__main__":
    main()
