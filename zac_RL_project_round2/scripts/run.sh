#!/bin/bash
source scripts/environment.sh
exec 9>.runtime/training.lock
flock -n 9 || exit 1
trap 'echo "$(date -Is) exit=$? line=$LINENO" ' EXIT
date -Is
python -u scripts/train.py
python -u scripts/swaps.py
bash scripts/q2.sh
