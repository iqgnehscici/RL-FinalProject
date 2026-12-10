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
