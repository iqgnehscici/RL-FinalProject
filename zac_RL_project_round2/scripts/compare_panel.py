"""Descriptive comparison only. Reuse archived per-slice scores, never load the big model."""
from pathlib import Path
import os, json
import numpy as np
def read(path): return json.loads(Path(path).read_text())
trial=read('runs/e3_review/metrics.json')['trial']
a,b=[read(f'runs/e3_swap_r{i}/metrics.json') for i in (0,trial)]
assert a['panel_ids']==b['panel_ids'] and a['noise_seeds']==b['noise_seeds']==[2026,2027,2028,2029]
r1=Path(os.environ.get('R1',Path.cwd().parent/'zac_RL_project_round1'))
keys=np.load(r1/'.runtime/tensors/valid_ids.npy')
scores=np.load('runs/d_big/valid_t20_scores.npy')
assert scores.shape==(4,len(keys),3)
index={tuple(v):i for i,v in enumerate(keys)}
ids=np.array([index[tuple(v)] for v in b['panel_ids']])
assert len(index)==len(keys) and len(set(ids))==50
def avg(x,k):
    return dict(zip(['psnr_db','mse','ssim'],np.mean([x[k==i].mean(0,dtype=np.float64) for i in np.unique(k)],axis=0).tolist()))
full=avg(scores.mean(0),keys[:,0])
assert abs(full['psnr_db']-read('planning/reference.json')['big_validation']['psnr_db'])<1e-6
big=avg(scores.mean(0)[ids],keys[ids,0])
data=dict(images=len(ids),subjects=len(set(keys[ids,0])),source='runs/d_big/valid_t20_scores.npy',archived_big=big,
          before=a['metrics'],after=b['metrics'],validation_only=True,
          delta_db={n:row['psnr_db']-big['psnr_db'] for n,row in b['metrics'].items()})
Path('runs/e3_review/panel_comparison.json').write_text(json.dumps(data,indent=2)+'\n')
print(data)
