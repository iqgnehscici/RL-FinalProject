from itertools import product
import unittest

import numpy as np

from mri_sr.slice_budget import slice_allocations


class SliceBudgetTests(unittest.TestCase):
    def test_exact_actions_match_exhaustive_search(self):
        costs = np.array([1, 10.204, 4.649, 5.524])
        rng = np.random.default_rng(2031)
        losses = rng.normal(size=(5, len(costs)))
        budgets = (1, 1.5, 3, 5, 9.5)
        choices = slice_allocations(losses, costs, budgets)
        patches = np.arange(len(losses))
        candidates = np.array(list(product(range(len(costs)), repeat=len(losses))))
        candidate_costs = costs[candidates].mean(axis=1)
        candidate_losses = losses[patches, candidates].mean(axis=1)
        for budget, chosen in zip(budgets, choices):
            self.assertLessEqual(costs[chosen].mean(), budget + 1e-8)
            self.assertAlmostEqual(losses[patches, chosen].mean(),
                                   candidate_losses[candidate_costs <= budget].min())

    def test_tied_actions_use_cheapest_allocation(self):
        costs = np.array([1, 5, 3, 4])
        chosen = slice_allocations(np.zeros((5, 4)), costs, (1, 4, 5))
        np.testing.assert_array_equal(chosen, np.zeros((3, 5), dtype=int))
