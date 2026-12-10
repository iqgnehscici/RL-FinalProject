#!/usr/bin/env bash
#SBATCH --job-name=ixi-d
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100S-PCIE-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
export IXI_RUN_ROOT="$run_root"
screen_steps="${IXI_SCREEN_STEPS:-4000}"
full_steps="${IXI_D_STEPS:-12000}"
env_python="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
for schedule in reference low_noise late_shift; do
    bash cluster/gpu.slurm -m mri_sr.train --data "$run_root/data" \
        --output "$run_root/checkpoints/D-$schedule" --variant D --schedule "$schedule" \
        --steps "$screen_steps"
done
schedule="$("$env_python" -m mri_sr.select_schedule "$run_root/checkpoints" --screen-steps "$screen_steps")"
printf 'Selected schedule: %s\n' "$schedule"
exec bash cluster/gpu.slurm -m mri_sr.train --data "$run_root/data" \
    --output "$run_root/checkpoints/D-$schedule" --variant D --schedule "$schedule" \
    --steps "$full_steps"
