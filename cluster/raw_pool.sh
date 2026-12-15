#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD" MPLBACKEND=Agg OMP_NUM_THREADS=2
py="$HOME/anaconda3/envs/ixi-mri-sr/bin/python"
base="${RAW_RUN_ROOT:-$(realpath ../logs)/raw-pool-v1}"
export IXI_RUN_ROOT="$base"
mkdir -p "$base"/{data,checkpoints,logs}
"$py" - "$(realpath ../data)" "$base" <<'PY'
from pathlib import Path
import sys,json
src,base=map(Path,sys.argv[1:])
s=json.loads((src/'splits.json').read_text())
splits={k:s[k] for k in ['denoiser_train','denoiser_validation','rl_train','rl_validation']}
ids=set(sum(splits.values(),[]))
assert len(ids)==133 and ids.isdisjoint(s['test'])
rows=[dict(subject=r['subject'],path=str((src/r['path']).resolve()),k=1.) for r in json.loads((src/'participants.json').read_text()) if r['subject'] in ids]
assert len(rows)==133 and all(Path(r['path']).is_file() for r in rows)
for path,obj in [('data/participants.json',rows),('data/splits.json',splits),('checkpoints/schedule.json',{'selected':'late_shift'})]:
    f=base/path
    if f.exists(): assert json.loads(f.read_text())==obj
    else: f.write_text(json.dumps(obj))
PY
train_model(){
    local name=$1 variant=$2 steps=$3
    shift 3
    "$py" -u -m mri_sr.train --data "$base/data" --output "$base/checkpoints/$name" --variant "$variant" --steps "$steps" --schedule late_shift "$@"
}
if [[ $1 == pool ]]; then
    for n in A B C D; do
        name=$n
        if [[ $n == D ]]; then name=D-late_shift; fi
        echo "Training $n"
        train_model "$name" "$n" 12000
    done
    bash cluster/cache_routes.slurm
    r="$base/logs/routes"
    "$py" -u -m mri_sr.offline_experiment --train "$r/rl_train.npz" --validation "$r/rl_validation.npz" --output "$r/rl" --seeds 2026 --prices 0.25 --budget 5
    "$py" -u -m mri_sr.route_dqn_refit --routes "$r" --output "$r/refit" --price 0.25 --budget 4.9 --evaluation-budget 5 --save-final
elif [[ $1 == large ]]; then
    train_model large-low large 30000 --patience 5 --learning-rate 0.0001
elif [[ $1 == eval ]]; then
    "$py" -u "${2:-mri_sr/raw_pool_eval.py}" "$base"
else
    exit 2
fi
