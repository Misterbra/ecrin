"""Banc mono-couche sans téléchargement. Rejets avant toute lecture de poids."""

import ctypes as c
import sys
import unittest

import numpy as np

from harness import (
    avx2_available,
    neon_available,
    FULL,
    LAYER,
    PROFILE_120B,
    Request,
    inputs,
    oracle,
)
from bench_layer import available, evaluate, read_reply, read_request, REQUEST_BYTES, RESPONSE_BYTES


class Wire(unittest.TestCase):
    def setUp(self):
        weights, x = inputs(FULL, 7050 + LAYER)
        t, ids, prob = oracle(weights, x, FULL.selected)
        self.ids = tuple(map(int, ids[0]))
        self.job = Request(
            PROFILE_120B,
            LAYER,
            0,
            FULL.width,
            FULL.experts,
            FULL.selected,
            self.ids,
            tuple(prob[0]),
        )
        self.vector = t[0].astype("<f4")
        self.allowed = available(ids)

    def test_exact_lengths_and_payload(self):
        buf = bytes(self.job) + self.vector.tobytes()
        self.assertEqual(len(buf), REQUEST_BYTES)
        self.assertEqual(REQUEST_BYTES, 11576)
        self.assertEqual(RESPONSE_BYTES, 11532)
        job, vector = read_request(buf, 0, self.allowed)
        self.assertEqual(bytes(job), bytes(self.job))
        np.testing.assert_array_equal(vector, self.vector)
        for bad in (buf[:-1], buf + b"x", b""):
            with self.assertRaises(ValueError):
                read_request(bad, 0, self.allowed)
        with self.assertRaises(ValueError):
            read_request(buf, 1, self.allowed)
        with self.assertRaises(ValueError):
            read_request(buf, 0, self.allowed - {self.ids[1]})

    def test_bad_ids_probability_and_nonfinite(self):
        for kind in ("id", "probability", "nan", "wrong_profile", "wrong_layer"):
            with self.subTest(kind=kind):
                job = Request.from_buffer_copy(self.job)
                x = self.vector.copy()
                if kind == "id":
                    job.ids[2] = job.ids[1]
                elif kind == "probability":
                    job.probability[1] = -1.0
                elif kind == "wrong_profile":
                    job.profile = 1
                elif kind == "wrong_layer":
                    job.layer = 26
                else:
                    x[-1] = np.nan
                with self.assertRaises(ValueError):
                    read_request(bytes(job) + x.tobytes(), 0, self.allowed)

    def test_wrong_reply(self):
        from pipe_link import REPLY

        def reply(pos=0, layer=LAYER, status=0):
            return REPLY.pack(pos, layer, status) + self.vector.tobytes()

        np.testing.assert_array_equal(read_reply(reply(), 0), self.vector)
        for bad in (reply(1), reply(layer=0), reply(status=-1), reply()[:-1], reply() + b"x"):
            with self.assertRaises(ValueError):
                read_reply(bad, 0)
        self.vector[0] = np.inf
        with self.assertRaises(ValueError):
            read_reply(reply(), 0)


@unittest.skipUnless(
    sys.byteorder == "little" and c.sizeof(c.c_void_p) == 8, "64-bit little-endian"
)
class FullRoute(unittest.TestCase):
    @unittest.skipUnless(avx2_available(), "AVX2 indisponible")
    def test_avx2_reference_et_calcul_distant(self):
        report = evaluate(repeats=1, variant="avx2")
        self.assertEqual(report["variant"], "avx2")
        self.assertTrue(report["local_remote_equal"])
        self.assertLess(report["max_abs"], 1e-5)
        self.assertLess(report["max_l2_relative"], 3e-6)

    @unittest.skipUnless(neon_available(), "AArch64 required")
    def test_neon_against_reference(self):
        report = evaluate(repeats=1, variant="neon")
        self.assertTrue(report["local_remote_equal"])
        self.assertLess(report["max_abs"], 1e-5)
        self.assertLess(report["max_l2_relative"], 3e-6)

    def test_independent_worker_and_reference(self):
        report = evaluate(repeats=3)
        self.assertTrue(report["local_remote_equal"])
        self.assertFalse(report["learned_weights"])
        self.assertEqual(report["outputs_checked"], 5760)
        self.assertEqual(report["wire_bytes"], 46216)
        self.assertEqual(len(set(sum(report["routes"], []))), 8)
        self.assertLess(report["max_abs"], 1e-5)
        self.assertLess(report["max_l2_relative"], 3e-6)
        self.assertGreater(report["expert_ms"]["median"], 0.0)
        self.assertNotIn("tokens_per_second", report)


if __name__ == "__main__":
    unittest.main()
