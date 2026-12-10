import unittest

import numpy as np
import torch

from mri_sr.diffusion import SCHEDULES
from mri_sr.inference import FUSION_ACTIONS, action_tables, fixed_policy, run_pool
from mri_sr.routes import enumerate_routes


class Constant:
    def __init__(self, index):
        self.index = index

    def __call__(self, state, lq, step):
        return 0.5 * lq + 0.25 * state + self.index / 20


class InferenceTests(unittest.TestCase):
    def test_pair_cost_and_anchor(self):
        calls, messages, anchor = action_tables(FUSION_ACTIONS)
        pair = FUSION_ACTIONS.index((1, 3))
        self.assertEqual(calls[pair], 2)
        np.testing.assert_array_equal(messages[:, pair], [3, 2, 3, 2, 2])
        np.testing.assert_array_equal(anchor[:, pair], [1, 1, 1, 3, 1])

    def test_live_route_matches_cached(self):
        from mri_sr.routes import route_noise

        models = [Constant(i) for i in range(4)]
        lq = torch.full((2, 1, 4, 4), 0.4)
        k = torch.ones(2)
        keys = [[1, 3, 5], [2, 6, 11]]
        schedule = SCHEDULES["reference"]
        order = (0, 2, 1, 3)
        expected_index = int("0213", 4)
        output, calls, messages, _ = run_pool(models, schedule, lq, keys, fixed_policy(order))
        expected, *_ = enumerate_routes(models, schedule, lq, lq, k, route_noise(keys, lq.shape[1:], lq.device))
        torch.testing.assert_close((output - lq).square().mean(dim=(1, 2, 3)), expected[:, expected_index])
        torch.testing.assert_close(calls, torch.full((2,), 4))
        torch.testing.assert_close(messages, torch.full((2,), 3))


if __name__ == "__main__":
    unittest.main()
