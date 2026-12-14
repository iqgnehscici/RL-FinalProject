#!/usr/bin/env bash
# Run from the code directory via sbatch with an approved V100 and 4 CPUs.
set -euo pipefail
umask 077
root="$(realpath ../data)/.."
base="$(realpath ../logs)/raw-target"
mkdir -p "$base/data"
export PYTHONPATH="$PWD"
python_bin="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
"$python_bin" - "$root/data" "$base/data" <<'PY'
import json
import sys
from pathlib import Path
src, dest = map(Path,sys.argv[1:])
splits = json.loads((src/'splits.json').read_text())
splits = {key:splits[key] for key in ('denoiser_train','denoiser_validation')}
ids = set(sum(splits.values(), []))
rows = [dict(subject=r['subject'], path=str((src/r['path']).resolve()), k=1.0)
        for r in json.loads((src/'participants.json').read_text()) if r['subject'] in ids]
assert len(rows) == len(ids) == 101
(dest/'participants.json').write_text(json.dumps(rows))
(dest/'splits.json').write_text(json.dumps(splits))
PY
bash cluster/gpu.slurm -m mri_sr.train --data "$base/data" --output "$base/regression" \
    --variant regression --schedule late_shift --steps 12000 --seed 2026
bash cluster/gpu.slurm "${1:-mri_sr/brightness_eval.py}" "$root" "$base/refit.csv" \
    --refit "$base/regression/best.pt"
