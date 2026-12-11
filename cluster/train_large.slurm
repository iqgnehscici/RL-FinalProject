#!/usr/bin/env bash
#SBATCH --job-name=ixi-large
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100S-PCIE-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
export IXI_RUN_ROOT="$run_root"
env_python="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
schedule="$("$env_python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"])' "$run_root/checkpoints/schedule.json")"
variant="${1:-large}"
case "$variant" in large|medium|direct_large|direct_medium) ;; *) exit 2 ;; esac
name="${2:-$variant}"
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
bash cluster/gpu.slurm -m mri_sr.train --data "$run_root/data" \
    --output "$run_root/checkpoints/$name" --variant "$variant" --schedule "$schedule" \
    --steps "${IXI_LARGE_STEPS:-30000}" --patience 5 --learning-rate "${IXI_LARGE_LR:-0.0001}"
exec bash cluster/gpu.slurm -m mri_sr.evaluate_models --data "$run_root/data" \
    --model "$run_root/checkpoints/$name/best.pt" --split rl_validation \
    --output "$run_root/logs/$name-validation.json"
