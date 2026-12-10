#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

partition="${IXI_GPU_PARTITION:-bme_gpupub}"
gpu="${IXI_GPU_GRES:-TeslaV100S-PCIE-32GB}"
case "$partition:$gpu" in
    bme_gpu:TeslaV100S-PCIE-32GB|bme_gpu:TeslaV100-SXM2-32GB|bme_gpupub:TeslaV100S-PCIE-32GB|bme_gpupub:TeslaV100-SXM2-32GB) ;;
    *) printf 'Unsupported GPU request: %s:%s\n' "$partition" "$gpu" >&2; exit 2 ;;
esac
export IXI_RUN_ROOT="${IXI_RUN_ROOT:-$(cd .. && pwd)}"
mkdir -p -- "$IXI_RUN_ROOT/logs"
exec sbatch --parsable --partition="$partition" --gres="gpu:$gpu:1" \
    --time="${IXI_GPU_TIME:-02:00:00}" --output="$IXI_RUN_ROOT/logs/%x-%j.out" \
    cluster/gpu.slurm "$@"
