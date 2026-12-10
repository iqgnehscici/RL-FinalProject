#!/usr/bin/env bash
#SBATCH --job-name=ixi-pool
#SBATCH --partition=bme_gpupub
#SBATCH --gres=gpu:TeslaV100S-PCIE-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:20:00
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?}"
run_root="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
export IXI_RUN_ROOT="$run_root"
env_python="${IXI_PYTHON:-$HOME/anaconda3/envs/ixi-mri-sr/bin/python}"
schedule="$("$env_python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"])' "$run_root/checkpoints/schedule.json")"
if (( $# == 0 )); then
    set -- A B C regression
fi
for variant in "$@"; do
    case "$variant" in A|B|C|regression|C_diverse|direct_A|direct_B|direct_C|direct_D) ;;
        *) printf 'Unsupported variant: %s\n' "$variant" >&2; exit 2 ;;
    esac
    bash cluster/gpu.slurm -m mri_sr.train --data "$run_root/data" \
        --output "$run_root/checkpoints/$variant" --variant "$variant" \
        --schedule "$schedule" --steps "${IXI_D_STEPS:-12000}"
done
