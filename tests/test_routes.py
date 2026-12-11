import unittest

import numpy as np
import torch

from mri_sr.checkpoint_gate import compare, evaluate
from mri_sr.diffusion import SCHEDULES, sample
from mri_sr.routes import ROUTES, enumerate_routes, route_noise


class ToyModel:
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, state, lq, time):
        return lq + self.scale * (state - lq) + 0.01 * time[:, None, None, None]


class RouteTests(unittest.TestCase):
    def test_prefix_tree_matches_independent_routes(self):
        lq = torch.linspace(0, 1, 32).reshape(2, 1, 4, 4)
        target = lq * 1.05
        k = torch.tensor([0.7, 0.9])
        noise = route_noise([[1, 5, 10], [2, 4, 14]], lq.shape[1:], lq.device)
        models = [ToyModel(scale) for scale in (0.3, 0.4, 0.5, 0.6)]
        schedule = SCHEDULES["reference"]
        scores, obs, _, _ = enumerate_routes(models, schedule, lq, target, k, noise)
        self.assertEqual(scores.shape, (2, 256))
        self.assertEqual(obs.shape, (2, 85, 2))
        for index in (0, 15, 28, 84, 255):
            def route(state, condition, steps):
                action = ROUTES[index, 4 - int(steps[0])]
                return models[action](state, condition, steps)

            output = sample(route, lq, schedule, noise)
            expected = (output - target).square().mean(dim=(1, 2, 3)) * k.square()
            torch.testing.assert_close(scores[:, index], expected)

    def test_observations_are_invariant_to_truth(self):
        lq = torch.full((2, 1, 4, 4), 0.4)
        noise = route_noise([[1, 4, 0], [2, 3, 0]], lq.shape[1:], lq.device)
        models = [ToyModel(scale) for scale in (0.3, 0.4, 0.5, 0.6)]
        schedule = SCHEDULES["reference"]
        one = enumerate_routes(models, schedule, lq, lq, torch.ones(2), noise)
        two = enumerate_routes(models, schedule, lq, 2 * lq, torch.full((2,), 0.8), noise)
        self.assertFalse(torch.equal(one[0], two[0]))
        torch.testing.assert_close(one[1], two[1])
        torch.testing.assert_close(one[2], two[2])

    def test_subjects_are_equally_weighted(self):
        difference = compare(np.array([1, 1, 1, 3]), np.zeros(4), np.array([0, 0, 0, 1]))
        self.assertEqual(difference["mse_reduction"], 2)

    def test_perfect_baseline_has_undefined_relative_improvement(self):
        result = compare(np.zeros(2), np.zeros(2), np.arange(2))
        self.assertEqual(result["mse_reduction"], 0)
        self.assertIsNone(result["relative_reduction"])
        self.assertIsNone(result["relative_reduction_ci95"])

    def test_fixed_order_is_selected_from_training_subjects(self):
        rng = np.random.default_rng(2026)
        training = np.ones((48, 256))
        validation = np.ones((24, 256))
        training[:, 0] = 0.5
        validation[:, -1] = 0.1
        train = {"mse": training, "features": rng.normal(size=(48, 4))}
        valid = {
            "mse": validation, "features": rng.normal(size=(24, 4)),
            "keys": np.arange(24).reshape(24, 1),
        }
        self.assertEqual(evaluate(train, valid)["best_fixed"], "AAAA")


if __name__ == "__main__":
    unittest.main()
