#!/usr/bin/env bash
#SBATCH --job-name=ixi-pack
#SBATCH --partition=bme_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
source ./.ixi.local
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
env_python="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
printf 'commit=%s job=%s\n' "$(git rev-parse HEAD)" "$SLURM_JOB_ID"
exec "$env_python" -m mri_sr.preprocess --source "${IXI_SOURCE_ROOT:?}" \
    --output "$run_root/data" --workers "${SLURM_CPUS_PER_TASK:-1}"
