import unittest

from schedules import Move, assert_budget, legal, library, restore, serialise


class BudgetTests(unittest.TestCase):
    def test_all_candidates_fit(self):
        costs = [1.0, .94251, 1.03757, 1.02243]
        for mode in ('q1','q2_avg','q2_split','q3_10','q3_5'):
            pool, cap = library(costs, 6.20924, mode)
            self.assertGreaterEqual(len(pool), 200)
            for candidate in pool:
                self.assertLessEqual(assert_budget(candidate, costs, cap), cap + 1e-9)
                self.assertEqual(candidate[-1].target, 20)
                self.assertLessEqual(len(candidate), 20)
                self.assertEqual(restore(serialise(candidate)), candidate)

    def test_over_and_health(self):
        self.assertFalse(legal(2.1, 3, 1))
        self.assertTrue(legal(2, 3, 1))
        path = tuple(Move(slot, (0,)) for slot in range(1, 21))
        with self.assertRaises(ValueError):
            assert_budget(path, [1., 1.], 19)
        with self.assertRaises(ValueError):
            assert_budget((Move(21, (0,)),), [1.], 20)
        self.assertEqual(assert_budget(path, [1.], 20), 20)


if __name__ == '__main__':
    unittest.main()
