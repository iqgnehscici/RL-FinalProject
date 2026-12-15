"""Augment cached patch observations with statistics of the entire LQ scan."""
import argparse
import json
from pathlib import Path

import numpy as np


NAMES = ('foreground_fraction', 'mean', 'std', 'p10', 'median', 'p90', 'p99',
         'slice_mean_sd', 'inplane_rms', 'through_plane_rms')


def scan_features(lq):
    """Compute one vector per scan. The input contains only low-quality slices."""
    x = np.asarray(lq, dtype=np.float32)
    if x.ndim != 3 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite LQ volume')
    mask = x > .05
    fg = x[mask]
    if fg.size == 0:
        raise ValueError('Empty foreground')
    means = (x * mask).sum((1, 2), dtype=np.float64) / np.maximum(mask.sum((1, 2)), 1)
    gradients = [np.mean(np.diff(x, axis=i)**2, dtype=np.float64) for i in range(3)]
    return np.array([mask.mean(), fg.mean(dtype=np.float64), fg.std(dtype=np.float64),
                     *np.quantile(fg, [.1, .5, .9, .99]), means.std(),
                     np.sqrt(gradients[1]+gradients[2]), np.sqrt(gradients[0])], dtype=np.float32)


def augment(root, output):
    data = root / 'data'
    splits = json.loads((data/'splits.json').read_text())
    records = {r['subject']: r for r in json.loads((data/'participants.json').read_text())}
    assert set(splits['rl_train']).isdisjoint(splits['rl_validation'])
    output.mkdir(parents=True, exist_ok=True)
    for split, n in [('rl_train', 20), ('rl_validation', 12)]:
        with np.load(root/'logs/routes'/f'{split}.npz') as src:
            rows = {k: src[k] for k in ('keys','features','mse','lq_mse','obs')}
        ids = rows['keys'][:, 0]
        assert len(ids) == n*64 and set(ids) == set(splits[split])
        extra = np.empty((len(ids), len(NAMES)), np.float32)
        for subject in np.unique(ids):
            row = records[subject]
            assert row['k'] == 1 and (ids == subject).sum() == 64
            pair = np.load(data/row['path'], mmap_mode='r')
            assert pair.shape == (2,96,240,240)
            extra[ids == subject] = scan_features(pair[1])
        rows['features'] = np.column_stack((rows['features'], extra))
        assert np.isfinite(rows['features']).all()
        np.savez_compressed(output/f'{split}.npz', **rows)
        print(split, rows['features'].shape, flush=True)
    (output/'columns.json').write_text(json.dumps(NAMES))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    augment(args.root, args.output)
