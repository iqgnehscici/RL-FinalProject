"""Shared geometry and foreground rule for model inputs and reconstruction."""

import numpy as np


IMAGE_SIZE = 240
PATCH_SIZE = 64
STARTS = (0, 44, 88, 132, 176)
POSITIONS = tuple((y, x) for y in STARTS for x in STARTS)
window = np.hanning(PATCH_SIZE + 2)[1:-1]
WEIGHT = np.outer(window, window)


def extract_patches(image):
    if image.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected {IMAGE_SIZE}x{IMAGE_SIZE}, got {image.shape}")
    return np.stack(
        [image[..., y:y + PATCH_SIZE, x:x + PATCH_SIZE] for y, x in POSITIONS],
        axis=-3,
    )


def foreground(lq_patches):
    return np.mean(lq_patches > 0.05, axis=(-2, -1)) >= 0.10


def stitch(patches):
    if patches.shape[-3:] != (len(POSITIONS), PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"Unexpected patch shape: {patches.shape}")
    image = np.zeros(patches.shape[:-3] + (IMAGE_SIZE, IMAGE_SIZE), np.float64)
    weight = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float64)
    for index, (y, x) in enumerate(POSITIONS):
        ys, xs = slice(y, y + PATCH_SIZE), slice(x, x + PATCH_SIZE)
        image[..., ys, xs] += WEIGHT * patches[..., index, :, :]
        weight[ys, xs] += WEIGHT
    return (image / weight).astype(patches.dtype, copy=False)
