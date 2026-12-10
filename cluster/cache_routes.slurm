#!/usr/bin/env bash
#SBATCH --job-name=ixi-routes
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100S-PCIE-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
export IXI_RUN_ROOT="$run_root"
env_python="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
route_dir="$run_root/logs/routes${1:+-retry}"
options=()
if [[ "${1:-}" = diverse ]]; then
    options+=(--diverse)
fi
for split in rl_train rl_validation; do
    bash cluster/gpu.slurm -m mri_sr.route_cache --data "$run_root/data" \
        --checkpoints "$run_root/checkpoints" --split "$split" --output "$route_dir/$split.npz" "${options[@]}"
done
"$env_python" -m mri_sr.correlations --cache "$route_dir/rl_validation.npz" --output "$route_dir"
exec "$env_python" -m mri_sr.checkpoint_gate --train "$route_dir/rl_train.npz" \
    --validation "$route_dir/rl_validation.npz" --output "$route_dir/gate.json"
