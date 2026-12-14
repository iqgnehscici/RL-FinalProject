import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def image_scores(prediction, target, include_ssim=True):
    error = (prediction.float() - target.float()).square().mean((1, 2, 3))
    values = [-10 * torch.log10(error.clamp_min(1e-12)), error]
    if include_ssim:
        channels = target.shape[1]
        coordinates = torch.arange(-5, 6, device=target.device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (coordinates / 1.5).square())
        kernel /= kernel.sum()
        fields = torch.cat([prediction, target, prediction.square(), target.square(), prediction * target], 1).float()
        fields = F.conv2d(fields, kernel.view(1, 1, 11, 1).expand(5 * channels, 1, 11, 1).contiguous(), groups=5 * channels)
        fields = F.conv2d(fields, kernel.view(1, 1, 1, 11).expand(5 * channels, 1, 1, 11).contiguous(), groups=5 * channels)
        mu, tv, xx, yy, xy = fields.chunk(5, 1)
        cov = xy - mu * tv
        var_x = (xx - mu.square()).clamp_min(0)
        var_y = (yy - tv.square()).clamp_min(0)
        ssim = ((2 * mu * tv + 0.0001) * (2 * cov + 0.0009)) / ((mu.square() + tv.square() + 0.0001) * (var_x + var_y + 0.0009))
        values.append(ssim.mean((1, 2, 3)))
    return torch.stack(values, 1)


def aggregate(scores, subjects):
    values = np.stack([scores[subjects == subject].mean(axis=0, dtype=np.float64) for subject in np.unique(subjects)])
    return dict(zip(('psnr_db', 'mse', 'ssim'), values.mean(axis=0).tolist()))


def as_bchw(array, device):
    return torch.from_numpy(np.array(array, copy=True)).to(device).permute(0, 3, 1, 2)
