#!/bin/bash
set -euo pipefail
python -u scripts/report.py
echo "$(date -Is) Waiting for E3 montage review in runs/e3_review/metrics.json"
while grep -q '"review": "pending"' runs/e3_review/metrics.json; do sleep 60; done
python -c 'import json; assert json.load(open("runs/e3_review/metrics.json"))["review"] in ("pass","fail")'
for mode in q1 q2_avg q2_split; do
    echo "$(date -Is) Q2 $mode"
    for split in valid train; do
        status="runs/library_$mode/$split""_status.json"
        if ! test -s "$status" || ! grep -q '"complete": true' "$status"; then
            python -u enumerate_schedules.py --mode "$mode" --split "$split" --batch 12
        fi
    done
    p=runs/policy_$mode/metrics.json
    if ! test -s "$p"; then python -u bandit.py --mode "$mode"; fi
    if ! grep -q '"trajectory_timing"' "$p"; then python -u evaluate_policies.py --mode "$mode"; fi
    python -u scripts/report.py
done
if ! test -s frozen.json; then python -u final_test.py --freeze; fi
if ! test -s runs/e13_test/metrics.json; then
    test ! -e runs/e13_test/execution_started.json || { echo 'Single-use test already started. Inspect before proceeding.'; exit 3; }
    python -u final_test.py --run
fi
python -u scripts/report.py
date -Is >.runtime/complete
echo "$(date -Is) DONE"
