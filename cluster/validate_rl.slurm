#!/usr/bin/env bash
#SBATCH --job-name=ixi-rl
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100S-PCIE-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
export IXI_RUN_ROOT="$run_root"
mode="${1:?Specify main or fallback}"
if [[ "$mode" == fallback ]]; then
    exec bash cluster/gpu.slurm -m mri_sr.fallback --data "$run_root/data" \
        --checkpoints "$run_root/checkpoints" --output "$run_root/logs/fallback"
fi
[[ "$mode" = main ]]
route_dir="$run_root/logs/routes${2:+-retry}"
env_python="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
read_simple='import json, sys; g=json.load(open(sys.argv[1])); r=g["best_fixed"]; print(r if sum(a!=b for a,b in zip(r,r[1:]))<=2 else g["best_single"])'
fixed="$("$env_python" -c "$read_simple" "$route_dir/gate.json")"
options=()
if [[ "${2:-}" = diverse ]]; then
    options+=(--diverse)
fi
bash cluster/gpu.slurm -m mri_sr.offline_experiment --train "$route_dir/rl_train.npz" \
    --validation "$route_dir/rl_validation.npz" --output "$route_dir/rl"
bash cluster/gpu.slurm -m mri_sr.fusion --data "$run_root/data" \
    --checkpoints "$run_root/checkpoints" --output "$route_dir/fusion" --fixed "$fixed" "${options[@]}"
exec bash cluster/gpu.slurm -m mri_sr.fusion_oracle --data "$run_root/data" \
    --checkpoints "$run_root/checkpoints" --output "$route_dir/fusion/oracle.json" "${options[@]}"
