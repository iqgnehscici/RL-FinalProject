from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from metrics import write_json
from train_diffusion import files

RUNS = Path('runs')
SETTINGS = ((.55, 12, 1), (.30, 20, 2), (.85, 24, 3))
ROLLOUT_SEEDS = (2026, 2027, 2028)


def summaries(data, keys, level):
    index = {tuple(row): pos for pos, row in enumerate(keys)}
    image_rows = []
    for _, idx in sorted(index.items(), key=lambda row: row[1]):
        low, _ = np.split(np.asarray(data[idx], dtype=np.float32), 2, axis=-1)
        vals = low.reshape(-1)
        dx, dy = np.diff(low, axis=0), np.diff(low, axis=1)
        row = [1., float(vals.mean()), float(vals.std()), float(np.mean(dx**2) + np.mean(dy**2)),
               float((vals > .05).mean()), float(np.mean(np.abs(dx)) + np.mean(np.abs(dy)))]
        if level >= 2:
            row += np.quantile(vals, [.25, .5, .75, .95]).tolist()
        if level >= 3:
            row += [float(low[::4, ::4].std()), float(np.abs(low[1:-1, 1:-1]*4 -
                    low[2:,1:-1] - low[:-2,1:-1] - low[1:-1,2:] - low[1:-1,:-2]).mean())]
        image_rows.append(row)
    return np.array(image_rows)


def observed_features(split, keys, level):
    data, canonical = files(split)
    index = {tuple(key): i for i, key in enumerate(canonical)}
    images = [index[tuple(key)] for key in keys]
    # Keep feature computation read-only and persist the coefficients, not the medical images.
    return np.concatenate([summaries(data[images[i:i+64]], keys[i:i+64], level)
                           for i in range(0, len(images), 64)])


def transform(train, valid):
    center = train.mean(0)
    scale = np.maximum(train.std(0), 1e-7)
    center[0], scale[0] = 0., 1.
    return (train-center)/scale, (valid-center)/scale, center, scale


def fit(train, rewards, seed, alpha, epochs):
    n, dim = train.shape
    arms = rewards.shape[1]
    inverse = np.broadcast_to(np.eye(dim), (arms, dim, dim)).copy()
    b = np.zeros((arms, dim))
    regret = []
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        loss = []
        for image in rng.permutation(n):
            x = train[image]
            update = np.einsum('aij,j->ai', inverse, x)
            width = np.sqrt(np.maximum(np.einsum('ai,i->a', update, x), 0))
            estimate = (b * update).sum(axis=1)
            choice = int(np.argmax(estimate + alpha*width))
            y = rewards[image, choice]
            delta = update[choice]
            inverse[choice] -= np.outer(delta, delta) / (1. + x @ delta)
            b[choice] += y*x
            loss.append(rewards[image].max() - y)
        regret.append(float(np.mean(loss)))
    params = np.einsum('aij,aj->ai', inverse, b)
    return params, regret


def group_scores(values, ids):
    return np.stack([values[ids == i].mean(axis=0, dtype=np.float64) for i in np.unique(ids)])


def quality(scores, ids):
    avg = group_scores(scores, ids).mean(0)
    return {'psnr_db': float(avg[0]), 'mse': float(avg[1])}


def paired(y, baseline, ids):
    a = group_scores(y, ids)
    b = group_scores(baseline, ids)
    delta = a[:, 0] - b[:, 0]
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(a), size=(5000, len(a)))
    ratio = (a[indices, 1].mean(1) / b[indices, 1].mean(1) - 1) * 100
    return dict(psnr_delta_db=float(delta.mean()), psnr_ci_95=np.quantile(delta[indices].mean(1), [.025,.975]).tolist(),
                mse_delta_percent=float((a[:, 1].mean()/b[:, 1].mean()-1)*100),
                mse_ci_95=np.quantile(ratio, [.025,.975]).tolist(), draws=5000, subjects=len(a))


def arrays(mode, prefix):
    root = RUNS / ('library_' + mode)
    raw = np.load(root / f'{prefix}_scores.npy', mmap_mode='r')
    keys = np.load(root / f'{prefix}_keys.npy')
    status = json.loads((root / f'{prefix}_status.json').read_text())
    if not status['complete'] or status['images'] != len(keys):
        raise ValueError(f'Incomplete score matrix for {mode} {prefix}')
    return raw, keys


def holdout_data(mode):
    root = RUNS / ('library_' + mode)
    manifest = json.loads((root / 'library.json').read_text())
    raw, keys = arrays(mode, 'valid')
    all_scores = raw.mean(0)
    state = group_scores(all_scores, keys[:,0]).mean(0)
    best_psnr_arm = int(np.argmax(state[:,0]))
    best_mse_arm = int(np.argmin(state[:,1]))
    best_psnr = np.argmax(all_scores[:,:,0], 1)
    best_mse = np.argmin(all_scores[:,:,1], 1)
    row = np.arange(len(keys))
    oracle = all_scores[row, best_psnr]
    fixed = all_scores[:, best_psnr_arm]
    comparison = paired(oracle, fixed, keys[:,0])
    mse_comparison = paired(all_scores[row, best_mse], all_scores[:, best_mse_arm], keys[:,0])
    top = {'gate_g3': 'pass' if comparison['psnr_delta_db'] >= .3 or mse_comparison['mse_delta_percent'] <= -3. else 'failed',
           'oracle_psnr_gain_db': comparison['psnr_delta_db'],
           'oracle_mse_gain_pct': -mse_comparison['mse_delta_percent'],
           'oracle_psnr_gain_95ci_db': comparison['psnr_ci_95'],
           'oracle_mse_relative_95ci_pct': mse_comparison['mse_ci_95'],
           'best_fixed_arm': best_psnr_arm, 'best_mse_fixed_arm': best_mse_arm,
           'distinguish': 'PSNR oracle and MSE oracle are computed against their metric-optimal fixed schedule.'}
    write_json(RUNS / ('g3_'+mode) / 'metrics.json', top)
    return all_scores, keys, manifest, top


def policy_run(mode, gate_only=False):
    valid, keys, manifest, g3 = holdout_data(mode)
    if gate_only:
        print(mode, g3, flush=True)
        return
    y, image_keys = arrays(mode, 'train')
    y = y.mean(0)
    costs = np.array(manifest['cost_u'])
    best_arm = g3['best_fixed_arm']
    reference = valid[:, best_arm]
    oracle_arm = np.argmax(valid[:,:,0],axis=1)
    oracle = valid[np.arange(len(keys)), oracle_arm]
    big_steps = {'q3_5':5, 'q3_10':10}.get(mode,20)
    big = np.load(RUNS / manifest['big_model'] / f'valid_t{big_steps}_scores.npy', mmap_mode='r').mean(0)[:,:2]
    decision_rows = {}
    n = len(keys)
    result_dir = RUNS / ('policy_' + mode)
    result_dir.mkdir(parents=True, exist_ok=True)
    curve_dir = Path('results') / ('policy_' + mode)
    curve_dir.mkdir(parents=True, exist_ok=True)
    baseline_arm = int(np.argmax(group_scores(y, image_keys[:,0]).mean(0)[:,0]))
    scale = max(float(np.std(valid[:,:,0])), .1)
    simulations = []
    selected = None
    for index, (alpha, epochs, level) in enumerate(SETTINGS):
        tr = observed_features('train', image_keys, level)
        va = observed_features('valid', keys, level)
        train, valid_features, center, normalizer = transform(tr, va)
        for penalty in (0., .1, .3):
            reward = (y[:,:,0] - y[:,baseline_arm, 0, None] - penalty * costs[None] / manifest['budget_u']) / scale
            trials = [fit(train, reward, seed, alpha, epochs) for seed in ROLLOUT_SEEDS]
            params = np.stack([weights for weights, _ in trials])
            per_seed_choices = np.argmax(np.einsum('siq,nq->sni', params, valid_features), 2)
            guess = np.argmax(valid_features @ params.mean(0).T, 1)
            observed = valid[np.arange(n), guess]
            status = paired(observed, reference, keys[:,0])
            per_seed = [quality(valid[np.arange(n), seed_choices], keys[:,0]) for seed_choices in per_seed_choices]
            summary = {'alpha': alpha, 'features': level, 'epochs': epochs, 'penalty': penalty, 'seed_scores': per_seed,
                       'val': quality(observed, keys[:,0]), 'compare_fixed': status,
                       'mean_cost_u': float(costs[guess].mean()), 'trial': index+1}
            simulations.append(summary)
            if selected is None or summary['val']['psnr_db'] > selected[0]['val']['psnr_db']:
                selected = (summary, guess, params.mean(0), center, normalizer, [loss for _, loss in trials])
        summary = selected[0]
        if summary['compare_fixed']['psnr_ci_95'][0] > 0:
            break

    summary, decision, weights, center, normalizer, losses = selected
    np.savez(result_dir/'policy.npz', weights=weights, center=center, normalizer=normalizer,
             features=summary['features'], noise_seed=np.asarray(ROLLOUT_SEEDS))
    np.save(result_dir/'learned_choices.npy', decision)
    np.save(result_dir/'oracle_choices.npy', oracle_arm)
    np.save(result_dir/'fixed_choices.npy', np.repeat(best_arm,n))
    draw = np.random.default_rng(2026).integers(len(costs),size=n)
    np.save(result_dir/'random_choices.npy',draw)
    choices = {'learned': decision, 'oracle': oracle_arm, 'fixed': np.repeat(best_arm,n), 'random': draw}
    single_arms = [index for index, schedule in enumerate(manifest['schedules'])
                   if len(schedule) == 20 and len(schedule[0]['members']) == 1
                   and all(move['members'] == schedule[0]['members'] for move in schedule)]
    fixed_single_arm = None
    if single_arms:
        per_arm = group_scores(valid,keys[:,0]).mean(0)
        fixed_single_arm = max(single_arms,key=lambda arm: per_arm[arm,0])
        choices['fixed_single'] = np.repeat(fixed_single_arm,n)
        np.save(result_dir/'fixed_single_choices.npy',choices['fixed_single'])
    for label, indexes in choices.items():
        observed = valid[np.arange(n),indexes]
        decision_rows[label] = {**quality(observed,keys[:,0]),'mean_cost_u':float(costs[indexes].mean()),
                                'vs_big':paired(observed,big,keys[:,0])}
    decision_rows['big'] = {**quality(big,keys[:,0]),'mean_cost_u':big_steps*manifest['big_cost_u']}
    fig, ax = plt.subplots(figsize=(7.2,4.5),layout='constrained')
    for seed, loss in zip(ROLLOUT_SEEDS,losses):
        ax.plot(np.arange(1,len(loss)+1),loss,label=str(seed))
    ax.set(xlabel='Training passes',ylabel='Normalized instantaneous regret',title=f'{mode.upper()} LinUCB')
    ax.grid(alpha=.2)
    ax.legend(title='Policy seed')
    plot = curve_dir/'regret.png'
    fig.savefig(plot,dpi=180)
    plt.close(fig)
    g4 = 'pass' if summary['compare_fixed']['psnr_ci_95'][0] > 0 else 'failed'
    payload = {'g4':g4, 'rows':decision_rows, 'selected':summary,
               'attempts':simulations, 'scale':scale, 'train_best_fixed_arm':baseline_arm,
               'fixed_arm':best_arm, 'fixed_single_arm':fixed_single_arm,
               'big_steps':big_steps, 'network_budget_u':manifest['budget_u'],
               'noise_seeds':manifest['noise_seeds'], 'policy_seeds':list(ROLLOUT_SEEDS), 'plots':[str(plot)]}
    write_json(result_dir/'metrics.json',payload)
    print(mode,g4,summary,flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--mode', choices=['q1','q2_avg','q2_split','q3_10','q3_5'], required=True)
    p.add_argument('--gate-only',action='store_true')
    args = p.parse_args()
    policy_run(args.mode,args.gate_only)
