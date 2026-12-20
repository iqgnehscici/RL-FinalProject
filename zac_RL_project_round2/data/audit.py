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
CACHE = Path('/public_bme2/bme-wangqian2/zhongach2024/zac_RL_project_round1/.runtime/tensors')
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


