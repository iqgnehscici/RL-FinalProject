import unittest

import numpy as np

from mri_sr.offline import DEPTH_OFFSETS, OfflineRoutes, ROUTES, order_cost
from mri_sr.policies import CascadeQ


def fixture():
    ideal = np.all(ROUTES == 2, axis=1)
    return {
        "keys": np.zeros((8, 3)),
        "features": np.zeros((8, 4)),
        "obs": np.zeros((8, 85, 2)),
        "mse": np.repeat((1.0 - 0.9 * ideal)[None], 8, axis=0),
        "lq_mse": np.ones(8),
    }


class OfflineTests(unittest.TestCase):
    def test_cost_matches_sum_of_step_costs(self):
        cache = OfflineRoutes(fixture(), 0.25)
        for route in ROUTES:
            prefix, cost = 0, 0.0
            for offset, action in zip(DEPTH_OFFSETS, route):
                cost += cache.charge(offset + prefix, action)
                prefix = prefix * 4 + action
            self.assertEqual(cost, order_cost(route, 0.25))

    def test_tabular_policy_learns_known_optimal_route(self):
        cache = OfflineRoutes(fixture(), 0.1)
        policy = CascadeQ(4.5, 2026).fit(cache, 6000)
        np.testing.assert_allclose(cache.mse[np.arange(8), policy.predict(cache)], [0.1] * 8)


if __name__ == "__main__":
    unittest.main()
