#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
py="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
root="${RAW_RUN_ROOT:?Set RAW_RUN_ROOT to the uncalibrated experiment root}"
out="$root/logs/subject_dqn"
scripts="${1:-mri_sr}"
if [[ "${2:-train}" == train ]]; then
    "$py" -u "$scripts/subject_features.py" "$root" "$out"
    "$py" -u -m mri_sr.route_dqn_refit --routes "$out" --output "$out/refit" --price 0.25 \
        --budget 4.9 --evaluation-budget 5 --updates 50000 --seeds 2026 2027 2028 2029 2030 --save-final
elif [[ "$2" == eval ]]; then
    "$py" -u "$scripts/subject_eval.py" "$root"
elif [[ "$2" == valid32 ]]; then
    "$py" -u -m mri_sr.valid32 "$root"
else
    exit 2
fi
