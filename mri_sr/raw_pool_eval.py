"""Raw-HQ validation only. Use the training split to choose the fixed route."""
import csv
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

try:
    from mri_sr.brightness_eval import scores
except ModuleNotFoundError:
    from brightness_eval import scores
from mri_sr.checkpoint_gate import compare
from mri_sr.inference import SINGLES, dqn_policy
from mri_sr.offline import OfflineRoutes
from mri_sr.policies import q_network
from mri_sr.route_cache import load_pool
from mri_sr.route_dqn_refit import observations, predict
from mri_sr.routes import ROUTES, DEPTH_OFFSETS
from mri_sr.test_final import create_predictors, diffusion_patches, participant_data


def history_policy(saved, net):
    # Reuse the 15 deployment features, then append the 3 previous action slots.
    history = None

    def choose(depth, context, location, cost, progress, divergence):
        nonlocal history
        if depth == 0:
            history = context.new_zeros(len(context), 12)
        def action(x):
            return net(torch.cat([x, history], dim=1))
        result = dqn_policy(saved, action)(depth, context, location, cost, progress, divergence)
        if depth < 3:
            history[:, depth*4:depth*4+4] = torch.nn.functional.one_hot(result, 4).float()
        return result
    return choose


def replay(cache, states, net, choose, device):
    ix = np.arange(len(cache.mse))
    prefix = np.zeros(len(ix), int)
    for depth, offset in enumerate(DEPTH_OFFSETS):
        node = prefix + offset
        raw = cache.observations(ix, node)
        loc = np.where(depth == 0, 4, prefix % 4)
        def tensor(x):
            return torch.as_tensor(x, device=device)
        a = choose(depth, tensor(cache.features), tensor(loc), tensor(raw[:, 12]*4.75),
                   tensor(cache.obs[ix, node].astype(np.float32)), None)
        prefix = prefix*4 + a.cpu().numpy()
    expected = predict(net, states, tensor(ix)).cpu().numpy()
    assert np.array_equal(prefix, expected), int((prefix != expected).sum())
    return prefix


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    device = torch.device('cuda')
    routes = root/'logs/routes'
    train = OfflineRoutes(np.load(routes/'rl_train.npz'), .25)
    val = OfflineRoutes(np.load(routes/'rl_validation.npz'), .25, train)
    assert train.mse.shape == (1280, 256) and val.mse.shape == (768, 256)
    fixed = int(train.mse.mean(0).argmin())
    protocol = json.loads(Path('results/frozen_protocol.json').read_text())['protocol']
    protocol['methods'] = {n:protocol['methods'][n] for n in
                           ['lq','A','B','C','D','fixed','dqn','regression','large']}
    protocol['methods']['fixed']['order'] = ROUTES[fixed].tolist()
    protocol['models']['regression'] = str(root.parent/'raw-target/regression/best.pt')
    assert protocol['price'] == .25 and protocol['seed'] == 2026
    predictors = create_predictors(protocol, root, device)
    pool,schedule = load_pool(root/'checkpoints', device)
    states = observations(val, device)
    subject = val.keys[:,0]
    base = val.mse[:,fixed]
    summary = {'fixed': ''.join('ABCD'[i] for i in ROUTES[fixed]),
               'oracle_vs_fixed':compare(base,val.mse.min(1),subject)}
    errors, matched, audit = [], [], []
    for seed in range(2026,2031):
        saved = torch.load(routes/f'refit/refit-0.25-{seed}.pt',map_location=device,weights_only=True)
        row = saved['validation']
        assert row['update']==50000 and row['seed']==seed
        saved['price'] = .25
        net = q_network(27).to(device).eval()
        net.load_state_dict(saved['model'])
        choose = history_policy(saved,net)
        decisions = replay(val,states,net,choose,device)
        error,cost = val.outcomes(decisions)
        assert abs(float(cost.mean())-row['validation_cost']) < 1e-7
        assert abs(float(error.mean())-row['mse']) < 1e-8
        def idx(s):
            return int(''.join(str('ABCD'.index(a)) for a in s),4)
        w = row['matched_high_weight']
        matched.append((1-w)*val.mse[:,idx(row['matched_fixed_low'])]+w*val.mse[:,idx(row['matched_fixed_high'])])
        errors.append(error)
        audit.append(row)
        predictors[f'refit_{seed}'] = partial(diffusion_patches,pool,schedule,SINGLES,choose,
                                                np.ones(4),0,.25,2026,device)
    summary['refit_vs_matched'] = compare(np.mean(matched,0),np.mean(errors,0),subject)
    summary['refit_vs_fixed'] = compare(base,np.mean(errors,0),subject)
    summary['seeds'] = audit
    print(summary['refit_vs_matched'], flush=True)
    rows, all_errors = [], []
    for meta,vol in participant_data(root/'data','rl_validation'):
        assert meta['k']==1 and vol.shape==(2,96,240,240)
        batches = []
        for start in range(0,96,8):
            ids = np.arange(start,start+8)
            hq,lq = np.array(vol[:,ids])
            y = torch.as_tensor(hq,device=device)[:,None]
            batch, single_errors = [], []
            for name,fn in predictors.items():
                img,cost,packed = fn(lq,meta['subject'],ids)
                x = torch.as_tensor(img,device=device)[:,None].clamp(0,1)
                batch.append(scores(x,y))
                if name in ('A','B','C','D'):
                    from mri_sr.patches import extract_patches
                    blocks,active = packed
                    err = np.clip(blocks[active],0,1)-extract_patches(hq)[active]
                    single_errors.append(np.square(err).mean((1,2)))
            batches.append(torch.stack(batch).cpu().numpy())
            all_errors.append(np.stack(single_errors,axis=1))
        rows.append(np.concatenate(batches,axis=1).mean(axis=1,dtype=np.float64))
        print(len(rows),'subjects',rows[-1][:,0],flush=True)
    rows = np.array(rows)
    assert len(rows)==12 and np.isfinite(rows).all()
    singles = np.concatenate(all_errors)
    worst = singles>=np.quantile(singles,.9,axis=0)
    summary['rollout'] = dict(n=len(singles),common=int(worst.all(1).sum()),
        counts=worst.sum(0).tolist(),difficulty=np.corrcoef(singles.T).tolist())
    names = list(predictors)
    indices = np.random.default_rng(2026).integers(12,size=(10000,12))
    delta = rows[:,-5:,0].mean(1)-rows[:,names.index('fixed'),0]
    summary['refit_minus_fixed_db_ci'] = np.quantile(delta[indices].mean(1),[.025,.975]).tolist()
    np.save(root/'subjects.npy',rows)
    (root/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    with (root/'whole.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method','psnr_db','mse','ssim'])
        for n,v in zip(names,rows.mean(0)):
            writer.writerow([n,*v])
        writer.writerow(['refit_mean',*rows[:,-5:].mean(axis=(0,1))])


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
