#!/usr/bin/env bash
#SBATCH --job-name=ixi-pack-probe
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100-SXM2-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
probe_root="$run_root/pack-probe-$SLURM_JOB_ID"
mkdir -m 700 -p -- "$probe_root"
IXI_RUN_ROOT="$probe_root" bash cluster/preprocess.slurm
IXI_RUN_ROOT="$run_root" bash cluster/gpu.slurm -m mri_sr.train \
    --data "$probe_root/data" --output "$probe_root/probe-checkpoint" \
    --variant D --steps 20 --validate-every 20 --validation-patches 2
