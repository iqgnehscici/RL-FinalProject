#!/bin/bash
set -euo pipefail
umask 077
exec >>logs/pipeline.log 2>&1
echo "$(date -Is) Resume $SLURM_JOB_ID on $(hostname)"
source scripts/environment.sh
exec 9>.runtime/training.lock
flock -n 9 || exit 1
python -c "import torch; assert torch.cuda.device_count()==1 and 'V100' in torch.cuda.get_device_name(); print(torch.cuda.get_device_name())"
echo "$SLURM_JOB_ID" > .runtime/active_job
if ! test -s runs/e2_resume/metrics.json; then python -u scripts/train.py; fi
if ! test -s runs/e3_review/metrics.json; then python -u scripts/swaps.py; fi
bash scripts/q2.sh
