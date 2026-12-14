from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import gzip
import random
import re

import nibabel as nib
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from metrics import aggregate, as_bchw, image_scores, write_json

SOURCE = Path('/home_data/home/zhongach2024/IXISR')
CACHE = Path('.runtime/tensors')
RUN = Path('runs/e0_audit')
PATTERNS = {
    'HQ': re.compile(r'HR_PD_(\d+)_(\d+)\.nii\.gz'),
    'LQ': re.compile(r'LR_PD_B_2X_(\d+)_(\d+)\.nii\.gz'),
}


def index(split, quality):
    result = {}
    for path in sorted((SOURCE / split / quality).iterdir()):
        match = PATTERNS[quality].fullmatch(path.name)
        if match is None or not path.is_file():
            raise ValueError(f'Unexpected data entry {path}')
        key = tuple(map(int, match.groups()))
        if key in result:
            raise ValueError(f'Duplicate key {key} at {path}')
        result[key] = path
    if not result:
        raise ValueError(f'Empty split {split}/{quality}')
    return result


def read_image(path):
    raw = path.read_bytes()
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    array = np.array(img.dataobj, dtype='<f8', order='C')
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3 or array.shape[2] not in (1, 3) or not np.isfinite(array).all():
        raise ValueError(f'Unexpected NIfTI array {path} {array.shape}')
    return (array, img.affine, str(img.get_data_dtype()), sha256(raw).digest(),
            sha256(array).digest())


def read_pair(paths):
    hq, lq = (read_image(path) for path in paths)
    target, low = hq[0], lq[0]
    if low.shape == target.shape:
        if not np.allclose(hq[1], lq[1], rtol=0, atol=1e-5):
            raise ValueError(f'Affines differ on the shared grid: {paths}')
    elif (low.shape[0] * 2, low.shape[1] * 2, low.shape[2]) != target.shape:
        raise ValueError(f'LQ does not have same-size or half-size spatial shape: {paths}')
    return hq, lq


def upsample(low, shape):
    if low.shape == shape:
        return low
    tensor = torch.from_numpy(low).permute(2, 0, 1)[None]
    return F.interpolate(tensor, size=shape[:2], mode='bicubic', align_corners=False)[0].permute(1, 2, 0).numpy()


def baseline_and_diagnosis():
    pairs = np.load(CACHE / 'valid.npy', mmap_mode='r')
    ids = np.load(CACHE / 'valid_ids.npy')[:, 0]
    channels = pairs.shape[-1] // 2
    results = []
    for start in range(0, len(ids), 16):
        array = as_bchw(pairs[start:start + 16], 'cuda')
        results.append(image_scores(array[:, :channels], array[:, channels:]).cpu().numpy())
    baseline = aggregate(np.concatenate(results), ids)
    comparison = {}
    sample = random.Random(2026).sample(range(len(pairs)), min(50, len(pairs)))
    grid = pairs.shape[1:3]
    for factor in (2, 4):
        alternatives = {'torch': [], 'pillow': []}
        for i in sample:
            hq = pairs[i, ..., channels:]
            observed = pairs[i, ..., :channels]
            tensor = torch.from_numpy(np.array(hq, copy=True)).permute(2, 0, 1)[None]
            smaller = tuple(max(1, side // factor) for side in grid)
            shrunk = F.interpolate(tensor, size=smaller, mode='bicubic', align_corners=False, antialias=True)
            up = F.interpolate(shrunk, size=grid, mode='bicubic', align_corners=False)[0].permute(1, 2, 0).numpy()
            pilot = np.stack([
                np.asarray(Image.fromarray(channel).resize(smaller[::-1], Image.Resampling.BICUBIC)
                           .resize(grid[::-1], Image.Resampling.BICUBIC))
                for channel in hq.transpose(2, 0, 1)
            ], -1)
            for name, result in [('torch', up), ('pillow', pilot)]:
                alternatives[name].append({
                    'vs_lq': -10 * np.log10(max(float(np.mean((result - observed)**2)), 1e-12)),
                    'vs_hq': -10 * np.log10(max(float(np.mean((result - hq)**2)), 1e-12)),
                })
        for name, scores in alternatives.items():
            comparison[f'{name}_{factor}x'] = {key: float(np.mean([score[key] for score in scores])) for key in scores[0]}
    return baseline, comparison


def audit():
    CACHE.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    split_ids = {}
    report = {'splits': {}, 'overlaps': {}}
    grid = None
    for split in ('train', 'valid', 'test'):
        hq, lq = (index(split, quality) for quality in ('HQ', 'LQ'))
        if hq.keys() != lq.keys():
            raise ValueError(f'Missing counterpart in {split}: HQ only={sorted(hq.keys() - lq.keys())[:5]}, LQ only={sorted(lq.keys() - hq.keys())[:5]}')
        keys = sorted(hq)
        subjects = {key[0] for key in keys}
        split_ids[split] = keys, subjects
        names, file_hash, pixel_hash = set(), set(), set()
        ranges = [dict(lo=np.inf, hi=-np.inf, dtype=Counter(), shape=Counter()) for _ in range(2)]
        temporary = CACHE / f'{split}.tmp'
        storage = None
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, pair in enumerate(pool.map(read_pair, ((hq[key], lq[key]) for key in keys))):
                target, low = pair[0][0], pair[1][0]
                grid = target.shape if grid is None else grid
                if target.shape != grid:
                    raise ValueError(f'Inconsistent target resolution {target.shape} at {hq[keys[i]]}')
                names.update((hq[keys[i]].name, lq[keys[i]].name))
                for item, stats in zip(pair, ranges):
                    image, _, dtype, raw_hash, voxel_hash = item
                    file_hash.add(raw_hash)
                    pixel_hash.add(voxel_hash)
                    stats['dtype'][dtype] += 1
                    stats['shape']['x'.join(map(str, image.shape))] += 1
                    if split != 'test':
                        stats['lo'] = min(stats['lo'], float(image.min()))
                        stats['hi'] = max(stats['hi'], float(image.max()))
                if split != 'test':
                    if storage is None:
                        storage = np.lib.format.open_memmap(temporary, mode='w+', dtype='float32',
                                                            shape=(len(keys), *grid[:2], 2 * grid[2]))
                    storage[i, ..., :grid[2]] = upsample(low, grid)
                    storage[i, ..., grid[2]:] = target
                if (i + 1) % 1024 == 0 or i + 1 == len(keys):
                    print(f'{split}: {i+1}/{len(keys)} complete', flush=True)
        if storage is not None:
            storage.flush()
            del storage
            temporary.replace(CACHE / f'{split}.npy')
            np.save(CACHE / f'{split}_ids.npy', np.asarray(keys, dtype=np.int64))
        fingerprints[split] = names, file_hash, pixel_hash
        if split == 'test':
            for stats in ranges:
                stats['lo'] = stats['hi'] = None
        report['splits'][split] = {'pairs': len(keys), 'subjects': len(subjects), 'HQ': ranges[0], 'LQ': ranges[1]}
    report['shape'] = list(grid)
    for left, right in combinations(split_ids, 2):
        a, b = split_ids[left]
        c, d = split_ids[right]
        label = f'{left}/{right}'
        report['overlaps'][label] = dict(zip(
            ('filename', 'file_sha256', 'pixel_sha256', 'pair_key', 'subject'),
            [len(x & y) for x, y in zip(fingerprints[left], fingerprints[right])] +
            [len(set(a) & set(c)), len(b & d)],
        ))
    if any(value for row in report['overlaps'].values() for value in row.values()):
        report['gate'] = 'fail_leakage'
    else:
        for split in ('train', 'valid'):
            assert report['splits'][split]['HQ']['lo'] >= -1e-6 and report['splits'][split]['HQ']['hi'] <= 1 + 1e-6
        report['gate'] = 'pass'
        report['baseline'], report['degradation_diagnostic_db'] = baseline_and_diagnosis()
    write_json(RUN / 'metrics.json', report)

    lines = ['# V2 数据体检', '', '按文件名末尾的受试者和切片编号配对。使用 NIfTI 文件与统一精度像素各自的 SHA-256 检查全量泄漏。',
             '', '| 划分 | 配对 | 受试者 | HQ 尺寸 / 类型 | LQ 尺寸 / 类型 |', '| --- | ---: | ---: | --- | --- |']
    for split, row in report['splits'].items():
        def desc(key):
            return ', '.join(row[key]['shape']) + ' / ' + ', '.join(row[key]['dtype'])
        lines.append(f"| {split} | {row['pairs']:,} | {row['subjects']} | {desc('HQ')} | {desc('LQ')} |")
    for split in ('train', 'valid'):
        row = report['splits'][split]
        lines.extend(['', f"{split} HQ 范围 [{row['HQ']['lo']:.9g}, {row['HQ']['hi']:.9g}]，"
                          f"LQ 范围 [{row['LQ']['lo']:.9g}, {row['LQ']['hi']:.9g}]。"])
    lines.extend(['', '| 划分交叉 | 文件名 | 文件哈希 | 像素哈希 | 配对键 | 受试者 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for name, row in report['overlaps'].items():
        lines.append(f"| {name} | " + ' | '.join(map(str, row.values())) + ' |')
    if report['gate'] == 'pass':
        b = report['baseline']
        lines.extend(['', f"按受试者等权的 LQ 地板线为 **{b['psnr_db']:.4f} dB**，SSIM 为 **{b['ssim']:.6f}**。",
                      '现有 LQ 若与 HQ 同网格便直接使用，若为原始半分辨率便先双三次放大。SSIM 使用 11 像素窗、σ=1.5、HQ data_range=1。',
                      '', '| 双三次往返实现 | 对真实 LQ PSNR | 对 HQ PSNR |', '| --- | ---: | ---: |'])
        for name, score in report['degradation_diagnostic_db'].items():
            lines.append(f"| {name} | {score['vs_lq']:.4f} | {score['vs_hq']:.4f} |")
        lines.extend(['', '文件标注 2X。诊断只比较双三次近似，不能识别数据制备的精确核和归一化流程。'])
    lines.extend(['', f"G0 {report['gate']}。test 仅做配对、网格及哈希完整性检查。", '证据在 runs/e0_audit/metrics.json。'])
    Path('DATA_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if report['gate'] != 'pass':
        raise SystemExit(3)
    (CACHE / 'ready').write_text('train/valid only\n')
    print(report['baseline'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    audit()
