"""Check frozen artifacts, scores, route prices and test split without model inference."""
from pathlib import Path
import hashlib,json,os
import numpy as np
def read(p):
    return json.loads(Path(p).read_text())
def fingerprint(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
r=Path('runs/e13_test')
m=read(r/'metrics.json')
plan=read('frozen.json')
ref=read('planning/reference.json')
start=read(r/'execution_started.json')
assert start['freeze_sha256']==fingerprint('frozen.json')==m['freeze_sha256']==Path('frozen.sha256').read_text().strip()
for f,h in plan['file_sha256'].items():
    assert fingerprint(f)==h,f
print('Verified',len(plan['file_sha256']),'frozen files')
keys=np.load(r/'keys.npy')
ids=keys[:,0]
people=np.unique(ids)
assert len(set(map(tuple,keys)))==len(keys)==m['test_pairs']==4128
assert len(people)==m['test_subjects']==43
prev=Path('../zac_RL_project_round1')
for split in ['valid','train']:
    assert not set(people).intersection(np.load(prev/'.runtime/tensors'/(split+'_ids.npy'))[:,0])
old=read(prev/'runs/e13_test/metrics.json')['rows']
base=ref['big_test']
assert old['q1']['big']==base
print('verified disjoint test subjects and archived baseline')
for mode,rows in m['rows'].items():
    assert read(r/(mode+'.json'))==rows
    assert rows['big']==base
    assert ref['modes'][mode]['test']==old[mode]['learned']
    spec=plan['validated_policies'][mode]
    lib=read(spec['manifest'])
    vs={}
    for name,stats in rows.items():
        if name=='big':continue
        scores=np.load(r/f'{mode}_{name}_scores.npy')
        arms=np.load(r/f'{mode}_{name}_choices.npy')
        assert arms.shape==(len(keys),) and scores.shape==(4,len(keys),3)
        assert np.isfinite(scores).all() and arms.min()>=0 and arms.max()<len(lib['cost_u'])
        charges=np.asarray(lib['cost_u'])[arms]
        assert np.max(charges)<=lib['budget_u']+1e-8 and abs(charges.mean()-stats['mean_cost_u'])<1e-8
        if name!='learned': assert np.all(arms==spec[name+'_arm'])
        scores=scores.mean(0)
        v=np.stack([scores[ids==i].mean(axis=0,dtype=np.float64) for i in people])
        vs[name]=v[:,0]
        assert np.allclose(v.mean(0),[stats[t] for t in ('psnr_db','mse','ssim')],atol=1e-10,rtol=0)
        print(mode,name,*[round(x,8) for x in v.mean(0)],round(charges.mean(),5),'dB vs big',round(stats['psnr_db']-base['psnr_db'],6),'saving%',round(100*(1-charges.mean()/base['mean_cost_u']),3),'MSE reduction%',round(100*(1-stats['mse']/base['mse']),3),'distinct arms',len(np.unique(arms)),'same as fixed',sum(arms==spec['fixed_arm']))
    diff=vs['learned']-vs['fixed']
    boot=np.random.default_rng(2026).integers(0,len(diff),size=(5000,len(diff)))
    assert np.allclose(np.quantile(diff[boot].mean(1),[.025,.975]),rows['learned']['vs_fixed']['psnr_ci_95'])
    print('vs fixed',diff.mean(),rows['learned']['vs_fixed']['psnr_ci_95'],'old',old[mode]['learned']['psnr_db'],'gain',rows['learned']['psnr_db']-old[mode]['learned']['psnr_db'],'fixed arm',spec['fixed_arm'],[''.join('ABCD'[i] for i in v['members']) for v in lib['schedules'][spec['fixed_arm']]])
print('All checks passed.')

