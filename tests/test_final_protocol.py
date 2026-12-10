import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from mri_sr.fallback import deploy
from mri_sr.freeze import freeze, load
from mri_sr.fusion_oracle import costs


class DirectModel:
    def __init__(self, value):
        self.value = value

    def __call__(self, noisy, lq, step):
        return torch.full_like(lq, self.value)


class FinalProtocolTests(unittest.TestCase):
    def test_fallback_average_and_cost(self):
        models = [DirectModel(x) for x in (0.1, 0.2, 0.3, 0.4)]
        lq = torch.zeros((2, 1, 4, 4))
        result, count, messages, mask = deploy(models, lq, None, 0.25, fixed_mask=9)
        torch.testing.assert_close(result, torch.full_like(lq, 0.25))
        torch.testing.assert_close(count, torch.full((2,), 2))
        torch.testing.assert_close(messages, torch.full((2,), 1))
        torch.testing.assert_close(mask, torch.full((2,), 9))

    def test_fusion_oracle_charges_match_reference(self):
        charges = costs(0.25)
        self.assertEqual(len(charges), 10000)
        self.assertEqual(charges[0], 4)
        self.assertEqual(charges[int("4444", 10)], 10)

    def test_fingerprints_reject_changed_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.pt").write_bytes(b"first")
            specification = {
                "mode": "fallback", "models": {"A": "model.pt"}, "policies": {},
                "methods": {}, "primary_comparisons": [], "seed": 2026,
                "price": 0.25, "small_mac": 123,
            }
            source = root / "protocol.json"
            frozen = root / "frozen.json"
            source.write_text(json.dumps(specification), encoding="utf-8")
            freeze(source, root, frozen)
            self.assertEqual(load(frozen, root), specification)
            (root / "model.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load(frozen, root)


if __name__ == "__main__":
    unittest.main()
