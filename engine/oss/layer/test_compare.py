"""Comparaison des deux projections MXFP4 sur les mêmes données et le même cœur C."""

import ctypes as c
import numpy as np
import unittest

from harness import avx2_available, neon_available, library
from compare import compare, traffic


class Projection(unittest.TestCase):
    @unittest.skipUnless(avx2_available() or neon_available(), "AVX2 or NEON required")
    def test_prefetch_does_not_change_bits(self):
        variant = "avx2" if avx2_available() else "neon"
        result = compare(repeats=3, variant=variant, prefetch=True)
        self.assertTrue(result["bit_exact"])
        self.assertEqual(result["max_abs_between"], 0.0)
        self.assertEqual(result["reference"], variant)
        self.assertEqual(result["candidate"], variant + "_pf")
        self.assertEqual(len(result[variant + "_pf"]["samples"]), 6)
        self.assertNotIn("scalar", result)

    def test_comptage_octets_par_passe(self):
        info = traffic()
        self.assertEqual(info["active_expert_bytes"], 52945920)
        self.assertEqual(info["prediction_head_bytes"], 1158266880)
        self.assertEqual(info["request_reply_bytes"], 23108)
        self.assertEqual(info["expert_bytes_per_token"], 36 * 52945920)

    def test_selecteur_invalide(self):
        with self.assertRaises(ValueError):
            library("inexistant")

    @unittest.skipUnless(avx2_available(), "AVX2 indisponible")
    def test_comparaison_alternee(self):
        result = compare(repeats=3)
        self.assertEqual(result["routes"], [[9, 79, 59, 75], [28, 63, 37, 77]])
        self.assertEqual(result["repetitions"], 3)
        for key in ["scalar", "avx2"]:
            self.assertEqual(len(result[key]["samples"]), 6)
            self.assertGreater(result[key]["median"], 0.0)
        self.assertLess(result["max_abs_between"], 1e-5)
        self.assertLess(result["max_l2_between"], 3e-6)
        self.assertGreater(result["speedup"], 0.0)
        self.assertNotIn("tokens_per_second", result)

    @unittest.skipUnless(avx2_available(), "AVX2 indisponible")
    def test_nibbles_scales_and_nonfinite(self):
        fast = library("avx2")
        dot = fast.oss_test_dot
        dot.argtypes = [c.c_void_p] * 3 + [c.c_uint32, c.c_float]
        dot.restype = c.c_float
        packed = np.arange(16, dtype=np.uint8)
        packed |= (15 - packed) << 4
        scales = np.array([127], dtype=np.uint8)
        x = np.zeros(32, dtype="<f4")
        bits = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype="<f4")
        both = np.concatenate((bits, -bits))

        def actual():
            return dot(packed.ctypes.data, scales.ctypes.data, x.ctypes.data, 32, 0.0)

        for i in range(32):
            x.fill(0)
            x[i] = 1.0
            self.assertEqual(actual(), both[15 - i // 2 if i % 2 else i // 2])
        x.fill(0)
        x[4] = 1.0
        for exponent in range(255):
            scales[0] = exponent
            self.assertEqual(actual(), 2.0 ** (exponent - 127))
        x.fill(0)
        scales[0] = 255
        self.assertTrue(np.isnan(actual()))


if __name__ == "__main__":
    unittest.main()
