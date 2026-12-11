"""Stateless sampling from memory-mapped participant arrays."""

import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from mri_sr.patches import PATCH_SIZE, POSITIONS, foreground


class ParticipantPatches(Dataset):
    def __init__(self, root, split, length, seed, offset=0, patches_per_subject=None):
        root = Path(root)
        participants = json.loads((root / "participants.json").read_text(encoding="utf-8"))
        ids = json.loads((root / "splits.json").read_text(encoding="utf-8"))[split]
        self.rows = {row["subject"]: row for row in participants}
        self.root, self.ids = root, ids
        self.length, self.seed, self.offset = length, seed, offset
        self.patches_per_subject = patches_per_subject
        self.volumes = {}

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, self.offset + index])
        selection = (
            rng.integers(len(self.ids))
            if self.patches_per_subject is None
            else index // self.patches_per_subject
        )
        subject = self.ids[selection]
        row = self.rows[subject]
        if subject not in self.volumes:
            self.volumes[subject] = np.load(self.root / row["path"], mmap_mode="r")
        volume = self.volumes[subject]
        for _ in range(256):
            s = rng.integers(volume.shape[1])
            y, x = POSITIONS[rng.integers(len(POSITIONS))]
            hq, lq = volume[:, s, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            if foreground(lq):
                k = np.float32(row["k"])
                return lq[None].copy(), (hq / k)[None], k, subject
        raise ValueError(f"Unable to find a foreground patch for participant {subject}")


def routing_patches(root, split, per_subject, seed):
    root = Path(root)
    rows = json.loads((root / "participants.json").read_text(encoding="utf-8"))
    ids = json.loads((root / "splits.json").read_text(encoding="utf-8"))[split]
    index = {row["subject"]: row for row in rows}
    for subject in ids:
        row = index[subject]
        volume = np.load(root / row["path"], mmap_mode="r")
        rng = np.random.default_rng([seed, subject])
        positions = rng.permutation(volume.shape[1] * len(POSITIONS))
        count = 0
        for coordinate in positions:
            index_slice, index_patch = divmod(int(coordinate), len(POSITIONS))
            y, x = POSITIONS[index_patch]
            hq, lq = volume[:, index_slice, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            if foreground(lq):
                k = np.float32(row["k"])
                yield lq[None].copy(), (hq / k)[None], k, (subject, index_slice, index_patch)
                count += 1
                if count == per_subject:
                    break
        if count < per_subject:
            raise ValueError(f"Only {count} foreground patches available for {subject}")


def routing_slice_patches(root, split, slices_per_subject, seed):
    root = Path(root)
    rows = json.loads((root / "participants.json").read_text(encoding="utf-8"))
    ids = json.loads((root / "splits.json").read_text(encoding="utf-8"))[split]
    index = {row["subject"]: row for row in rows}
    for subject in ids:
        row = index[subject]
        volume = np.load(root / row["path"], mmap_mode="r")
        rng = np.random.default_rng([seed, subject])
        selected = []
        for slice_id in rng.permutation(volume.shape[1]):
            active = []
            for patch_id, (y, x) in enumerate(POSITIONS):
                hq, lq = volume[:, slice_id, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
                if foreground(lq):
                    k = np.float32(row["k"])
                    active.append((lq[None].copy(), (hq / k)[None], k, (subject, slice_id, patch_id)))
            if active:
                selected.append(active)
            if len(selected) == slices_per_subject:
                break
        if len(selected) != slices_per_subject:
            raise ValueError(f"Only {len(selected)} nonempty slices for participant {subject}")
        for patches in sorted(selected, key=lambda group: group[0][3][1]):
            yield from patches
