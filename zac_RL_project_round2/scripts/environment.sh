#!/bin/bash
set -euo pipefail
umask 077
base=/public_bme2/bme-wangqian2/zhongach2024
export R1="$base/zac_RL_project_round1" R2="$base/zac_RL_project_round2"
cd "$R2"
test "$(pwd -P)" = "$R2"
export PYTHONPATH="$R2:$R1/.runtime/packages" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$R2/.runtime/cache" XDG_CONFIG_HOME="$R2/.runtime/config" XDG_DATA_HOME="$R2/.runtime/data"
export TMPDIR="$R2/.runtime/tmp" TEMP="$R2/.runtime/tmp" TMP="$R2/.runtime/tmp" MPLCONFIGDIR="$R2/.runtime/matplotlib"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" HF_HOME="$XDG_CACHE_HOME/hf" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export PATH="$HOME/anaconda3/envs/MambaIR/bin:$PATH" TZ=Asia/Shanghai PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX="$R2/.runtime/cache/pyc"
if test "$SLURM_JOB_ID" = 4488802; then
    test "$(hostname -s)" = bme_gpu01
else
    echo "$SLURM_JOB_ID" > .runtime/replacement_job
fi
