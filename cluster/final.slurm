#!/usr/bin/env bash
#SBATCH --job-name=ixi-final
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100S-PCIE-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
export IXI_RUN_ROOT="$run_root"
frozen="${1:?Path to a frozen final protocol required}"
exec flock -n "$run_root/logs/final.lock" bash cluster/gpu.slurm -m mri_sr.test_final \
    --frozen "$frozen" --root "$run_root" --data "$run_root/data" --output "$run_root/logs/final"
