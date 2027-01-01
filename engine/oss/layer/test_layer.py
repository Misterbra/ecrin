"""Vérification x64 de la sortie d'oss_experts sur une couche au format 120B."""

import ctypes as c
import sys
import unittest

import numpy as np

from harness import Blob, Request, FIELDS, LAYER, PROFILE_120B, PTR, SLOTS, library
from layer_reference import activation, project, synthetic_layer

IDS = (0, 63, 64, 127)


class Reference(unittest.TestCase):
    def test_nibbles_scales_and_bf16(self):
        x = np.zeros((1, 2880), dtype=np.float64)
        x[0, [0, 1, 31, 32, -1]] = 1, 2, 3, 4, 5
        w = np.zeros((1, 90, 16), dtype=np.uint8)
        w[0, 0, 0], w[0, 0, -1], w[0, 1, 0], w[0, -1, -1] = 0x92, 0x70, 0xD, 0x60
        scales = np.full((1, 90), 127, dtype=np.uint8)
        scales[0, 1], scales[0, -1] = 126, 128
        bias = np.array([0xBFC0], dtype="<u2")
        # 1 - 1 + 18 - 6 + 40 - 1,5
        np.testing.assert_array_equal(project(x, w, scales, bias), [[50.5]])

    def test_gate_is_only_clipped_above(self):
        z = np.array([[8.0, 10.0, -9.0, -10.0, 0.0, 1.0]])
        expected = [[56 / (1 + np.exp(-1.702 * 7)), 54 / (1 + np.exp(1.702 * 9)), 0.0]]
        np.testing.assert_allclose(activation(z), expected, rtol=1e-14)

    def test_large_negative_gate_without_overflow(self):
        with np.errstate(over="raise"):
            result = activation(np.array([[-500.0, 2.0]]))
        np.testing.assert_array_equal(result, [[0.0]])


@unittest.skipUnless(sys.byteorder == "little" and c.sizeof(PTR) == 8, "64-bit little-endian")
class FullLayer(unittest.TestCase):
    def test_last_scale_of_last_expert(self):
        lib = library()
        request = Request(PROFILE_120B, LAYER, 0, 2880, 128, 4, IDS, (0.25,) * 4)
        x = np.zeros(2880, dtype="<f4")
        y = np.empty_like(x)
        scratch = c.create_string_buffer(23040)
        with synthetic_layer(FIELDS, IDS) as (fields, experts, _):
            parts = (Blob * 6)(*(Blob(*field) for field in fields))
            args = (c.byref(request), parts, 6, x.ctypes.data, y.ctypes.data, scratch, len(scratch))
            parts[4].size -= 1
            self.assertEqual(lib.oss_experts(*args), -2)
            parts[4].size += 1
            # Corruption volontaire avant l'appel, à l'ultime bloc de MLP2.
            weights = experts[127][3:]
            scales = weights[1]
            scales.flags.writeable = True
            scales[-1, -1] = 255
            scales.flags.writeable = False
            self.assertEqual(lib.oss_experts(*args), -3)
            with self.assertRaises(ValueError):
                project(x[None, :], *weights)

    def test_mixture(self):
        lib = library()
        self.assertEqual(c.sizeof(Request), 56)
        sizes = tuple(lib.oss_size(PROFILE_120B, i) for i in SLOTS)
        self.assertEqual(sizes, (1061683200, 66355200, 1474560, 530841600, 33177600, 737280))
        scratch_size = lib.oss_expert_memory(PROFILE_120B)
        self.assertEqual(scratch_size, 23040)
        scratch = c.create_string_buffer(scratch_size)
        cases = [
            ("biais", 0, IDS, (0.25, 0.25, 0.25, 0.25)),
            ("frontières", 1, (127, 0, 64, 63), (0.55, 0.25, 0.15, 0.05)),
            ("dense", 4095, (64, 63, 0, 127), (0.4, 0.3, 0.2, 0.1)),
            ("saturation", 131071, (63, 127, 0, 64), (0.48, 0.26, 0.19, 0.07)),
        ]
        x = np.zeros((len(cases), 2880), dtype="<f4")
        x[1, [0, 1, 30, 31, 32, 33, -2, -1]] = 1, 3, 5, 7, -2, -4, -6, -8
        x[2:] = np.random.default_rng(42).standard_normal((2, 2880))
        x[3] *= 3
        requests = [
            Request(PROFILE_120B, LAYER, pos, 2880, 128, 4, ids, p) for _, pos, ids, p in cases
        ]
        with synthetic_layer(FIELDS, IDS) as (fields, experts, committed):
            self.assertEqual(tuple(size for _, size in fields), sizes)
            import mmap

            if mmap.PAGESIZE == 4096:
                self.assertEqual(committed, 52985856)
            self.assertGreaterEqual(committed, 52945920)
            parts = (Blob * 6)(*(Blob(*field) for field in fields))
            oracle = np.zeros_like(x, dtype=np.float64)
            saturated = []
            for expert in IDS:
                weights = experts[expert]
                z = project(x.astype(np.float64), *weights[:3])
                saturated.append(z[-1])
                contribution = project(activation(z), *weights[3:])
                coeff = [p[ids.index(expert)] for _, _, ids, p in cases]
                oracle += contribution * np.array(coeff, dtype="<f4")[:, None]
            gate, up = np.concatenate(saturated).reshape(-1, 2).T
            for branch in (gate, up):
                self.assertGreater(branch.max(), 7)
                self.assertLess(branch.min(), -7)
            self.assertTrue(np.all(np.max(np.abs(oracle), axis=1) > 0.01))
            for (name, *_), request, source, expected in zip(cases, requests, x, oracle):
                with self.subTest(case=name):
                    output = np.full_like(source, np.nan)
                    rc = lib.oss_experts(
                        c.byref(request),
                        parts,
                        6,
                        source.ctypes.data,
                        output.ctypes.data,
                        scratch,
                        scratch_size,
                    )
                    self.assertEqual(rc, 0)
                    self.assertTrue(np.isfinite(output).all())
                    error = output - expected
                    maximum = np.max(np.abs(error))
                    relative = np.linalg.norm(error) / np.linalg.norm(expected)
                    print(f"{name:12s}  max abs {maximum:.6g}  L2 relatif {relative:.6g}")
                    self.assertLess(maximum, 5e-6)
                    self.assertLess(relative, 1e-6)


if __name__ == "__main__":
    unittest.main()
