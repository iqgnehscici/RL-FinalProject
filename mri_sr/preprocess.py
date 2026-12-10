"""Validate read-only IXI NIfTIs and pack each participant as one float32 array."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import nibabel as nib
import numpy as np
from skimage.registration import phase_cross_correlation

from mri_sr.patches import IMAGE_SIZE, extract_patches, foreground, stitch


SOURCE_IDS = {
    "train": set(range(101)),
    "valid": set(range(533, 558)) | set(range(569, 576)),
    "test": set(range(190, 200)) | set(range(500, 533)),
}
PATTERNS = {
    "HQ": re.compile(r"HR_PD_(\d+)_(\d+)\.nii\.gz"),
    "LQ": re.compile(r"LR_PD_B_2X_(\d+)_(\d+)\.nii\.gz"),
}
SLICES = 96
SEED = 2026
BASELINES = {"train": 32.44, "valid": 33.05, "test": 33.41}


def source_index(root, split, kind):
    index = {}
    for path in (root / split / kind).glob("*.nii.gz"):
        match = PATTERNS[kind].fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected file name: {path}")
        key = tuple(map(int, match.groups()))
        if key in index:
            raise ValueError(f"Duplicate {split}/{kind} key: {key}")
        index[key] = path
    return index


def work_items(root, output):
    for split, subjects in SOURCE_IDS.items():
        hq, lq = (source_index(root, split, kind) for kind in PATTERNS)
        expected = {(subject, index) for subject in subjects for index in range(SLICES)}
        for kind, index in (("HQ", hq), ("LQ", lq)):
            if index.keys() != expected:
                missing = sorted(expected - index.keys())[:10]
                extra = sorted(index.keys() - expected)[:10]
                raise ValueError(f"{split}/{kind}: missing={missing} extra={extra}")
        for subject in sorted(subjects):
            yield (
                split, subject, output, root,
                tuple(hq[subject, index] for index in range(SLICES)),
                tuple(lq[subject, index] for index in range(SLICES)),
            )


def load_slice(path):
    compressed = path.read_bytes()
    content = gzip.decompress(compressed)
    image_class = nib.Nifti2Image if content[4:8] == b"n+2\x00" else nib.Nifti1Image
    image = image_class.from_bytes(content)
    array = image.get_fdata(dtype=np.float32, caching="unchanged")
    # The repository contains 2-D slices, occasionally with trailing singleton axes.
    while array.ndim > 2 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE) or not np.isfinite(array).all():
        raise ValueError(f"Invalid shape or non-finite values in {path}: {array.shape}")
    return array, sha256(compressed).hexdigest(), str(image.get_data_dtype())


def psnr(measured, reference):
    mse = np.mean((measured.astype(np.float64) - reference) ** 2, axis=(-2, -1))
    return -10 * np.log10(np.maximum(mse, np.finfo(np.float64).tiny))


def pack(item):
    split, subject, output, root, hq_paths, lq_paths = item
    volume = np.empty((2, SLICES, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    checksums, dtypes = [], [set(), set()]
    for channel, paths in enumerate((hq_paths, lq_paths)):
        for index, path in enumerate(paths):
            volume[channel, index], digest, dtype = load_slice(path)
            checksums.append(f"{digest}  {path.relative_to(root).as_posix()}\n")
            dtypes[channel].add(dtype)
    hq, lq = volume
    x = lq.ravel().astype(np.float64)
    y = hq.ravel().astype(np.float64)
    denominator = x @ x
    if denominator <= 0:
        raise ValueError(f"{split}/{subject}: LQ volume is empty")
    scale = float((x @ y) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{split}/{subject}: invalid k={scale}")

    sampled = np.linspace(0, SLICES - 1, 16, dtype=int)
    reconstructed = stitch(extract_patches(lq[sampled]))
    max_error = float(np.max(np.abs(reconstructed - lq[sampled])))
    if max_error > 1e-6:
        raise ValueError(f"{split}/{subject}: patch stitching error {max_error}")
    shift, _, _ = phase_cross_correlation(hq[48], lq[48], normalization=None)
    if np.any(shift):
        raise ValueError(f"{split}/{subject}: middle slice has pixel shift {shift}")

    path = output / "volumes" / split / f"{subject:03d}.npy"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, volume, allow_pickle=False)
    temporary.replace(path)
    stats = {
        "source_split": split,
        "subject": subject,
        "paired_slices": SLICES,
        "path": path.relative_to(output).as_posix(),
        "k": scale,
        "lq_psnr_db": float(psnr(lq[sampled], hq[sampled]).mean()),
        "calibrated_lq_psnr_db": float(psnr(lq[sampled] * scale, hq[sampled]).mean()),
        "background_fraction": float(1 - foreground(extract_patches(lq[sampled])).mean()),
        "stitch_max_error": max_error,
        "hq_dtypes": sorted(dtypes[0]),
        "lq_dtypes": sorted(dtypes[1]),
        "middle_hq_sha256": sha256(hq[48].tobytes()).hexdigest(),
        "middle_lq_sha256": sha256(lq[48].tobytes()).hexdigest(),
    }
    return stats, checksums


def allocate_subjects():
    rng = np.random.default_rng(SEED)
    train = rng.permutation(sorted(SOURCE_IDS["train"])).tolist()
    valid = rng.permutation(sorted(SOURCE_IDS["valid"])).tolist()
    return {
        "seed": SEED,
        "denoiser_train": sorted(train[:85]),
        "denoiser_validation": sorted(train[85:]),
        "rl_train": sorted(valid[:20]),
        "rl_validation": sorted(valid[20:]),
        "test": sorted(SOURCE_IDS["test"]),
    }


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def summarize(participants):
    summary = {}
    for split, reference in BASELINES.items():
        rows = [row for row in participants if row["source_split"] == split]
        calibrated = float(np.mean([row["calibrated_lq_psnr_db"] for row in rows]))
        summary[split] = {
            "subjects": len(rows),
            "slices": sum(row["paired_slices"] for row in rows),
            "lq_psnr_db": float(np.mean([row["lq_psnr_db"] for row in rows])),
            "calibrated_lq_psnr_db": calibrated,
            "delta_from_plan_db": calibrated - reference,
            "background_fraction": float(np.mean([row["background_fraction"] for row in rows])),
        }
    return summary


def review_sheet(output, participants):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rng = np.random.default_rng(SEED)
    eligible = [row for row in participants if row["source_split"] in ("train", "valid")]
    rows = rng.choice(eligible, size=20, replace=False)
    fig, axes = plt.subplots(5, 8, figsize=(15, 10), layout="constrained")
    for pair, row in enumerate(rows):
        index = rng.integers(0, SLICES)
        hq, lq = np.load(output / row["path"], mmap_mode="r")[:, index]
        pair_id = f"{row['source_split']} {row['subject']}:{index}"
        images = (hq, lq * row["k"])
        for offset, (image, label) in enumerate(zip(images, ("HQ", "k × LQ"))):
            ax = axes.flat[2 * pair + offset]
            ax.imshow(image.T, cmap="gray", vmin=0, vmax=1, origin="lower")
            ax.set_title(f"{pair_id} {label}", fontsize=7)
            ax.set_axis_off()
    fig.savefig(output / "preprocess_review.png", dpi=150)
    plt.close(fig)


def run(root, output, workers):
    root, output = root.resolve(), output.resolve()
    if root == output or root in output.parents:
        raise ValueError("Output must be outside the source dataset.")
    items = list(work_items(root, output))
    for split in SOURCE_IDS:
        (output / "volumes" / split).mkdir(parents=True, exist_ok=True)
    participants = []
    manifest = output / "sources.sha256.tmp"
    with manifest.open("w", encoding="utf-8") as stream, ProcessPoolExecutor(workers) as pool:
        for row, checksums in pool.map(pack, items):
            participants.append(row)
            stream.writelines(checksums)
            print(f"Packed {row['source_split']}/{row['subject']:03d} k={row['k']:.5f}", flush=True)

    for kind in ("hq", "lq"):
        seen = {}
        for row in participants:
            digest = row[f"middle_{kind}_sha256"]
            prior = seen.setdefault(digest, row["source_split"])
            if prior != row["source_split"]:
                raise ValueError(f"Identical middle {kind.upper()} images across splits")
    summary = summarize(participants)
    review_sheet(output, participants)
    write_json(output / "splits.json", allocate_subjects())
    write_json(output / "participants.json", participants)
    manifest.replace(output / "sources.sha256")
    write_json(output / "preprocess_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if any(abs(row["delta_from_plan_db"]) > 0.5 for row in summary.values()):
        raise ValueError("Calibrated baseline differs from plan by over 0.5 dB; inspect summary.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.source, args.output, args.workers)


if __name__ == "__main__":
    main()
