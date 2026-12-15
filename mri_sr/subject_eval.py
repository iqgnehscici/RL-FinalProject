"""Evaluate the subject-aware route policy without exposing HQ to action selection."""
import csv
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

from mri_sr.checkpoint_gate import compare
from mri_sr.inference import SINGLES
from mri_sr.offline import OfflineRoutes
from mri_sr.policies import q_network
from mri_sr.route_cache import load_pool
from mri_sr.route_dqn_refit import observations, predict
from mri_sr.routes import DEPTH_OFFSETS
from mri_sr.test_final import diffusion_patches, participant_data
try:
    from mri_sr.raw_pool_eval import history_policy
    from mri_sr.brightness_eval import scores
    from mri_sr.subject_features import scan_features
except ModuleNotFoundError:
    from raw_pool_eval import history_policy
    from brightness_eval import scores
    from subject_features import scan_features


def contextual(policy, vector):
    def choose(depth, context, *rest):
        full = torch.cat([context, vector.expand(len(context), -1)], 1)
        return policy(depth, full, *rest)
    return choose


def caches(path):
    train = OfflineRoutes(np.load(path/'rl_train.npz'), .25)
    valid = OfflineRoutes(np.load(path/'rl_validation.npz'), .25, train)
    return train, valid


def replay(cache, choose, device):
    ix = np.arange(len(cache.mse))
    prefix = np.zeros(len(ix), int)
    def tensor(x):
        return torch.as_tensor(x, device=device)
    for depth, offset in enumerate(DEPTH_OFFSETS):
        node = prefix + offset
        loc = np.where(depth == 0, 4, prefix % 4)
        spent = cache.observations(ix, node)[:, -3]*4.75
        a = choose(depth, tensor(cache.features), tensor(loc), tensor(spent),
                   tensor(cache.obs[ix, node].astype(np.float32)), None)
        prefix = prefix*4 + a.cpu().numpy()
    return prefix


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    device = torch.device('cuda')
    out = root/'logs/subject_dqn'
    old = root/'logs/routes'
    train, val = caches(out)
    old_train, old_val = caches(old)
    for a,b in [(train, old_train),(val, old_val)]:
        assert a.features.shape[1] == 14
        for field in ('keys','mse','obs'):
            assert np.array_equal(getattr(a,field),getattr(b,field))
        assert np.array_equal(a.features[:,:4], b.features)
    groups = val.keys[:,0]
    fixed = train.mse.mean(0).argmin()
    base = val.mse[:,fixed]
    oracle = val.mse.min(1)
    subj_oracle = np.empty_like(base)
    for s in np.unique(groups):
        block = val.mse[groups==s]
        subj_oracle[groups==s] = block[:,block.mean(0).argmin()]
    indices = torch.arange(len(base),device=device)
    data = {k:[] for k in ['local','subject','masked','matched']}
    rows, policies = [], []
    for folder, cache, label in [(old,old_val,'local'),(out,val,'subject')]:
        states = observations(cache, device)
        for seed in range(2026,2031):
            saved = torch.load(folder/f'refit/refit-0.25-{seed}.pt',map_location=device,weights_only=True)
            row = saved['validation']
            assert row['update']==50000 and row['seed']==seed and row['price']==.25
            saved['price'] = .25
            net = q_network(states[0].shape[-1]).to(device).eval()
            net.load_state_dict(saved['model'])
            choice = predict(net,states,indices).cpu().numpy()
            err,cost = cache.outcomes(choice)
            assert abs(float(cost.mean())-row['validation_cost']) < 1e-7
            assert abs(float(err.mean())-row['mse']) < 1e-8
            data[label].append(err)
            if label=='local':
                continue
            choose = history_policy(saved,net)
            assert np.array_equal(choice,replay(cache,choose,device))
            policies.append(choose)
            # Counterfactual: suppress all subject information at inference.
            masked = [x.clone() for x in states]
            for x in masked:
                x[:,:,4:14] = 0
            blank = predict(net,masked,indices).cpu().numpy()
            blank_err,blank_cost = cache.outcomes(blank)
            data['masked'].append(blank_err)
            def idx(route):
                return int(''.join(str('ABCD'.index(a)) for a in route),4)
            w = row['matched_high_weight']
            match = (1-w)*val.mse[:,idx(row['matched_fixed_low'])]+w*val.mse[:,idx(row['matched_fixed_high'])]
            assert abs(match.mean()-row['matched_mse']) < 1e-8
            data['matched'].append(match)
            rows.append(dict(seed=seed, cost=cost.mean(), mse=err.mean(), local_mse=data['local'][seed-2026].mean(),
                             matched_mse=match.mean(), masked_mse=blank_err.mean(), masked_cost=blank_cost.mean(),
                             changed_route_fraction=np.mean(blank!=choice)))
    means = {k:np.mean(v,axis=0) for k,v in data.items()}
    summary = {k:compare(v,means['subject'],groups) for k,v in
               dict(local=means['local'],fixed=base,matched=means['matched'],masked=means['masked']).items()}
    summary['oracle'] = compare(base,oracle,groups)
    summary['subject_oracle'] = compare(base,subj_oracle,groups)
    summary['gap_fraction'] = float((base.mean()-means['subject'].mean())/(base.mean()-oracle.mean()))
    write_csv(out/'paired.csv',rows)
    (out/'patch.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Patch checks passed',flush=True)
    pool,schedule = load_pool(root/'checkpoints', device)
    scans = []
    for meta,vol in participant_data(root/'data','rl_validation'):
        assert meta['k']==1 and vol.shape==(2,96,240,240)
        vector = scan_features(vol[1])
        assert np.all(val.features[groups==meta['subject'],4:]==vector)
        predictors = [partial(diffusion_patches,pool,schedule,SINGLES,
                      contextual(p,torch.tensor(vector,device=device)),np.ones(4),0,.25,2026,device)
                      for p in policies]
        batches = []
        for start in range(0,96,8):
            ids = np.arange(start,start+8)
            hq,lq = np.array(vol[:,ids])
            y = torch.as_tensor(hq,device=device)[:,None]
            batch = []
            for fn in predictors:
                img = fn(lq,meta['subject'],ids)[0]
                x = torch.as_tensor(img,device=device)[:,None].clamp(0,1)
                batch.append(scores(x,y))
            batches.append(torch.stack(batch).cpu().numpy())
        scans.append(np.concatenate(batches,axis=1).mean(axis=1,dtype=np.float64))
        print(len(scans),'scans evaluated',flush=True)
    scans = np.array(scans)
    prior = np.load(root/'subjects.npy')
    assert scans.shape==(12,5,3) and prior.shape==(12,14,3) and np.isfinite(scans).all()
    np.save(out/'subjects.npy',scans)
    whole = []
    for i,v in enumerate([*scans.mean(0),scans.mean((0,1))]):
        whole.append(dict(seed=2026+i if i<5 else 'mean', psnr_db=v[0],mse=v[1],ssim=v[2]))
    write_csv(out/'whole.csv',whole)
    draw = np.random.default_rng(2026).integers(12,size=(10000,12))
    diff = scans.mean(1) - prior[:,-5:].mean(1)
    stats = dict(delta=diff.mean(0).tolist(),ci95=np.quantile(diff[draw].mean(1),[.025,.975],axis=0).tolist())
    (out/'paired_whole.json').write_text(json.dumps(stats,indent=2,allow_nan=False))


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
