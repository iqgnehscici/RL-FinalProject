#!/bin/bash
set -euo pipefail
umask 077
cd /public_bme2/bme-wangqian2/zhongach2024/zac_RL_project_round2
test "$(pwd -P)" = /public_bme2/bme-wangqian2/zhongach2024/zac_RL_project_round2
exec 8>.runtime/replacement.lock
flock -n 8 || exit 0
old=4488802
echo "$(date -Is) Watching $old, no GPU requested yet"
while true; do
    if test -e .runtime/complete || test -e runs/e13_test/execution_started.json || test -e .runtime/replacement_job; then
        echo "$(date -Is) no additional allocation needed"; exit 0
    fi
    if queue="$(squeue -u "$(id -un)" -h -o '%i')"; then
        if ! grep -Fxq "$old" <<<"$queue"; then break; fi
    fi
    sleep 90
done
test ! -e .runtime/complete && test ! -e runs/e13_test/execution_started.json || exit 0
echo "$(date -Is) previous allocation ended, requesting continuation"
exec salloc -N 1 --cpus-per-task=8 -t 120:00:00 -p bme_gpupub --gres=gpu \
    srun -N1 -n1 -c8 --gres=gpu:1 --chdir="$PWD" bash scripts/resume.sh
