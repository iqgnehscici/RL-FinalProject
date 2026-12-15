"""Paired aggregate diagnostics for the raw-HQ subject routing experiment."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mri_sr.offline import OfflineRoutes
from mri_sr.route_dqn_refit import observations, predict
from mri_sr.policies import q_network


def split_oracle(cache, fixed):
    # For diagnosis only: use HQ from half of each person's sampled blocks.
    # Labelled blocks and held-out blocks may be from the same slice.
    rng = np.random.default_rng(2026)
    ids = np.unique(cache.keys[:,0])
    errors, reference = [], []
    for s in ids:
        m = cache.mse[cache.keys[:,0]==s]
        assert len(m)==64
        shuffles = np.stack([rng.permutation(64) for _ in range(100)])
        actions = m[shuffles[:,:32]].mean(1).argmin(1)
        errors.append(m[shuffles[:,32:],actions[:,None]].mean())
        reference.append(m[shuffles[:,32:],fixed].mean())
    return dict(oracle_mse=float(np.mean(errors)), fixed_mse=float(np.mean(reference)),
                relative_reduction=float(1-np.mean(errors)/np.mean(reference)))


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    result = {}
    for mode,folder in [('local','routes'),('subject','subject_dqn')]:
        path = root/'logs'/folder
        train = OfflineRoutes(np.load(path/'rl_train.npz'), .25)
        valid = OfflineRoutes(np.load(path/'rl_validation.npz'), .25,train)
        fixed = train.mse.mean(0).argmin()
        for name,cache in [('train',train),('valid',valid)]:
            states = observations(cache,'cpu')
            scores, costs = [], []
            for seed in range(2026,2031):
                saved = torch.load(path/f'refit/refit-0.25-{seed}.pt',map_location='cpu',weights_only=True)
                net = q_network(states[0].shape[-1]).eval()
                net.load_state_dict(saved['model'])
                decisions = predict(net,states,torch.arange(len(cache.mse))).numpy()
                errors,cost = cache.outcomes(decisions)
                scores.append(errors)
                costs.append(cost)
            avg = np.mean(scores,0)
            base = cache.mse[:,fixed]
            result[mode+'_'+name] = dict(mse=float(avg.mean()), cost=float(np.mean(costs)),
                fixed_mse=float(base.mean()), relative_reduction=float(1-avg.mean()/base.mean()),
                better_than_fixed=int(sum(avg[cache.keys[:,0]==s].mean()<base[cache.keys[:,0]==s].mean()
                                          for s in np.unique(cache.keys[:,0]))))
    result['diagnostic_half_labelled'] = split_oracle(valid, fixed)
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
