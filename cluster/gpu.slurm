#!/usr/bin/env bash
#SBATCH --job-name=ixi-mri
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100S-PCIE-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
export IXI_RUN_ROOT="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg
env_python="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
printf 'commit=%s job=%s partition=%s\n' "$(git rev-parse HEAD)" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$env_python" "$@"
