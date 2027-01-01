"""Routage BF16 réel de la couche, oracle FP64 indépendant et erreurs d’interface."""

import ctypes as c
import sys
import unittest

import numpy as np

from harness import Request, FULL, LAYER, PROFILE_120B, PTR, bf16, blobs, inputs, library, oracle
from split_native import MINI, TINY


@unittest.skipUnless(sys.byteorder == "little" and c.sizeof(PTR) == 8, "64-bit little-endian")
class Routing(unittest.TestCase):
    def compare(self, profile, shape, layer, weights, x):
        call = library().oss_route
        normalized, choice, probs = oracle(weights, x, shape.selected)
        descriptor = blobs(weights)
        result = []
        for i, vector in enumerate(x):
            job = Request()
            c.memset(c.addressof(job), 0xAA, c.sizeof(job))
            out = np.full_like(vector, np.nan)
            pos = (0, 131071 if profile == PROFILE_120B else 127)[i]
            rc = call(
                profile,
                layer,
                pos,
                descriptor,
                3,
                vector.ctypes.data,
                len(vector),
                out.ctypes.data,
                c.byref(job),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                (job.profile, job.layer, job.position, job.width, job.experts, job.selected),
                (profile, layer, pos, shape.width, shape.experts, shape.selected),
            )
            self.assertEqual(list(job.ids), list(choice[i]) + [0] * (4 - shape.selected))
            self.assertEqual(job.probability[shape.selected :], [0.0] * (4 - shape.selected))
            np.testing.assert_allclose(out, normalized[i], rtol=2e-7, atol=1e-7)
            np.testing.assert_allclose(
                job.probability[: shape.selected], probs[i], rtol=0, atol=2e-6
            )
            result.append(tuple(job.ids))
        return result

    def test_selection_recalculee_sur_les_deux_profils(self):
        for profile, shape in ((MINI, TINY), (PROFILE_120B, FULL)):
            for layer in (0, shape.layers - 1):
                with self.subTest(profile=profile, layer=layer):
                    a, b = self.compare(profile, shape, layer, *inputs(shape, 7050 + layer))
                    self.assertNotEqual(a, b)

    def test_ex_aequo_et_ecarts_extremes(self):
        weights, x = inputs(FULL, 2)
        weights[1].fill(0)
        weights[2].fill(0)
        self.assertEqual(self.compare(PROFILE_120B, FULL, LAYER, weights, x), [(0, 1, 2, 3)] * 2)
        weights[2][127] = bf16(150.0)
        self.assertEqual(self.compare(PROFILE_120B, FULL, LAYER, weights, x), [(127, 0, 1, 2)] * 2)

    def test_arguments_invalides_et_sorties_superposees(self):
        route = library().oss_route
        weights, vectors = inputs(FULL, 1)
        table, x = blobs(weights), vectors[0]
        dest, job = np.full_like(x, 8), Request()
        args = [
            PROFILE_120B,
            LAYER,
            0,
            table,
            3,
            x.ctypes.data,
            x.size,
            dest.ctypes.data,
            c.byref(job),
        ]
        for idx, bad, code in (
            (0, 3, -1),
            (1, 36, -1),
            (2, 131072, -1),
            (3, None, -1),
            (4, 2, -2),
            (5, None, -1),
            (6, 2879, -2),
            (7, None, -1),
            (8, None, -1),
            (3, c.addressof(table) + 1, -1),
            (5, x.ctypes.data + 1, -1),
            (7, x.ctypes.data, -1),
            (7, c.addressof(table), -1),
            (8, dest.ctypes.data + 4, -1),
            (8, weights[2].ctypes.data, -1),
            (8, c.addressof(job) + 1, -1),
            (8, c.addressof(table), -1),
        ):
            with self.subTest(idx=idx, value=bad):
                call = args.copy()
                call[idx] = bad
                self.assertEqual(route(*call), code)
        for i, weight in enumerate(weights):
            table[i].size -= 1
            self.assertEqual(route(*args), -2)
            table[i].size += 1
            table[i].data = None
            self.assertEqual(route(*args), -2)
            table[i].data = weight.ctypes.data
        self.assertTrue(np.all(dest == 8))
        self.assertEqual(bytes(job), bytes(56))

    def test_valeurs_non_finies_meme_hors_des_quatre_premiers(self):
        route = library().oss_route
        weights, vectors = inputs(FULL, 9)
        x = vectors[0]
        table = blobs(weights)
        out, job = np.empty_like(x), Request()
        for data in (*weights, x):
            before = data.flat[-1]
            data.flat[-1] = 0x7FC0 if data.dtype.kind == "u" else np.inf
            self.assertEqual(
                route(
                    PROFILE_120B,
                    LAYER,
                    0,
                    table,
                    3,
                    x.ctypes.data,
                    x.size,
                    out.ctypes.data,
                    c.byref(job),
                ),
                -3,
            )
            self.assertEqual(bytes(job), bytes(56))
            data.flat[-1] = before


if __name__ == "__main__":
    unittest.main()
