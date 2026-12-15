import unittest
import numpy as np

from mri_sr.subject_features import NAMES, scan_features


class SubjectFeaturesTest(unittest.TestCase):
    def test_brightness_and_slice_variation(self):
        lq = np.stack([np.full((4,4),v) for v in (.25,.5,.75)])
        feats = dict(zip(NAMES, scan_features(lq)))
        self.assertEqual(len(feats),10)
        self.assertEqual(feats['mean'],.5)
        self.assertAlmostEqual(feats['slice_mean_sd'],np.std([.25,.5,.75]))
        self.assertEqual(feats['inplane_rms'],0.)
        self.assertEqual(feats['through_plane_rms'],.25)

    def test_dark_background_does_not_set_median(self):
        lq = np.zeros((3,6,6),np.float32)
        lq[:,2:4,2:4] = .5
        feats = dict(zip(NAMES, scan_features(lq)))
        self.assertAlmostEqual(feats['foreground_fraction'],1/9)
        self.assertEqual(feats['median'],.5)
        self.assertGreater(feats['inplane_rms'],0)

    def test_reject_paired_input(self):
        with self.assertRaises(ValueError):
            scan_features(np.ones((2,3,4,4)))


if __name__ == '__main__':
    unittest.main()
