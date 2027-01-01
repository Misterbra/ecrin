"""Expert residency must be causal and preserve the original top four."""

import unittest

from residency import policies, measure, trace, score


class Placement(unittest.TestCase):
    def test_decay(self):
        self.assertAlmostEqual(score(1.0, 1.0, 0), 7.0)
        self.assertAlmostEqual(score(1.0, 0.0, 100), 0.5)
        self.assertAlmostEqual(score(0.0, 1.0, 3), 3.0)

    def test_cold_then_reuse_and_disjoint(self):
        a, b = (0, 1, 2, 3), (4, 5, 6, 7)
        for policy in policies:
            x = measure([a, a, b], 4, policy)
            self.assertEqual((x["hits"], x["misses"]), (4, 8))
            self.assertEqual(x["selections"], 12)
            self.assertLessEqual(x["peak_resident"], 4)
            self.assertEqual(x["miss_weight_bytes"], 8 * 13236480)
            self.assertEqual(measure([a, b, a, b], 8, policy)["hits"], 8)
            self.assertEqual(measure([a, b], 4, policy)["misses"], 8)

    def test_keep_experts_required_by_same_group(self):
        for policy in policies:
            m = measure([(0, 1, 2, 3), (4, 1, 2, 3), (3, 2, 1, 4)], 4, policy)
            self.assertGreaterEqual(m["hits"], 6)

    def test_bad_trace(self):
        for slots in (0, 3, 129, 4.0):
            with self.assertRaises(ValueError):
                measure([(0, 1, 2, 3)], slots, "lru")
        for rows in ([], [(0, 1, 2, 128)], [(-1, 1, 2, 3)], [(0, 1, 1, 3)], [(0, 1)]):
            with self.assertRaises(ValueError):
                measure(rows, 4, "heat")
        with self.assertRaises(ValueError):
            measure([(0, 1, 2, 3)], 4, "unknown")

    def test_actual_router(self):
        for kind in ("random", "clustered", "shift"):
            rows = trace(kind, 32)
            self.assertEqual(rows, trace(kind, 32))
            for policy in policies:
                result = measure(rows, 16, policy)
                self.assertEqual(result["hits"] + result["misses"], 128)
                self.assertFalse(result["device_measured"])
                self.assertLessEqual(result["admissions"], result["misses"])
                self.assertNotIn("tokens_per_second", result)
