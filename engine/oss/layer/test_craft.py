"""Checks the three input tensors and one output tensor without a device SDK."""

import ctypes as c
import sys
import unittest

import numpy as np

from harness import FULL, LAYER, PROFILE_120B, PTR, Request, blobs, inputs, library


WIDTH = 2880
INPUT = 6032
OUTPUT = 5760


@unittest.skipUnless(sys.byteorder == "little" and c.sizeof(PTR) == 8, "64-bit little-endian")
class Contract(unittest.TestCase):
    def setUp(self):
        self.lib = library()
        self.pack = self.lib.oss_craft_pack
        self.unpack = self.lib.oss_craft_unpack
        self.x = np.zeros(WIDTH, dtype="<f4")
        self.job = Request(
            PROFILE_120B, LAYER, 0, WIDTH, 128, 4, (127, 0, 64, 63), (0.55, 0.25, 0.15, 0.05)
        )
        self.raw = c.create_string_buffer(INPUT + 2)
        self.ptr = c.addressof(self.raw) + 1

    def packed(self):
        rc = self.pack(c.byref(self.job), self.x.ctypes.data, WIDTH, self.ptr, INPUT)
        self.assertEqual(rc, 0)
        self.assertEqual(self.raw.raw[0], 0)
        self.assertEqual(self.raw.raw[-1], 0)
        return self.raw.raw[1:-1]

    def test_graph_inputs_after_actual_router(self):
        weights, cases = inputs(FULL, 7050 + LAYER)
        for pos, x in enumerate(cases):
            rc = self.lib.oss_route(
                PROFILE_120B,
                LAYER,
                pos,
                blobs(weights),
                3,
                x.ctypes.data,
                WIDTH,
                self.x.ctypes.data,
                c.byref(self.job),
            )
            self.assertEqual(rc, 0)
            raw = self.packed()
            expected = np.zeros(128, dtype="<f2")
            expected[self.job.ids[:]] = self.job.probability[:]
            self.assertEqual(raw[:OUTPUT], self.x.astype("<f2").tobytes())
            self.assertEqual(
                raw[OUTPUT : OUTPUT + 16], np.array(self.job.ids, dtype="<i4").tobytes()
            )
            self.assertEqual(raw[OUTPUT + 16 :], expected.tobytes())

    def test_rounding_ties_gradual_underflow_and_extremes(self):
        rng = np.random.default_rng(42)
        self.x[:] = np.ldexp(rng.uniform(-1, 1, WIDTH), rng.integers(-30, 16, WIDTH))
        special = [
            0.0,
            -0.0,
            2.0**-25,
            -(2.0**-25),
            2.0**-24,
            2.0**-14 - 2.0**-25,
            2.0**-14,
            1.0 + 2.0**-11,
            1.0 + 3.0 * 2.0**-11,
            65504.0,
            -65504.0,
        ]
        self.x[: len(special)] = special
        self.assertEqual(self.packed()[:OUTPUT], self.x.astype("<f2").tobytes())

    def test_all_finite_half_values_survive_both_directions(self):
        bits = np.arange(65536, dtype="<u2")
        finite = bits[(bits & 0x7C00) != 0x7C00]
        self.assertEqual(len(finite), 63488)
        for start in range(0, len(finite), WIDTH):
            values = np.resize(finite[start : start + WIDTH], WIDTH).view("<f2")
            rc = self.unpack(values.ctypes.data, OUTPUT, self.x.ctypes.data, WIDTH)
            self.assertEqual(rc, 0)
            self.assertEqual(self.x.tobytes(), values.astype("<f4").tobytes())
            self.assertEqual(self.packed()[:OUTPUT], values.tobytes())

    def test_reject_invalid_routes_values_and_overlaps(self):
        args = [c.byref(self.job), self.x.ctypes.data, WIDTH, self.ptr, INPUT]
        for i, bad, code in (
            (0, None, -1),
            (1, None, -1),
            (2, 32, -2),
            (3, None, -1),
            (3, self.x.ctypes.data, -1),
            (4, INPUT - 1, -2),
            (4, INPUT + 1, -2),
        ):
            call = args.copy()
            call[i] = bad
            self.assertEqual(self.pack(*call), code)
        for field in ("profile", "ids", "position", "probability"):
            job = Request.from_buffer_copy(self.job)
            if field == "profile":
                job.profile = 1
            if field == "ids":
                job.ids[2] = job.ids[0]
            if field == "position":
                job.position = 131072
            if field == "probability":
                job.probability[1] = 0.35
            self.assertEqual(self.pack(c.byref(job), *args[1:]), -1)
        for value in (np.nan, np.inf, -np.inf, 65505.0, -65505.0):
            self.x[-1] = value
            self.assertEqual(self.pack(*args), -3)
        self.assertEqual(self.raw.raw, bytes(INPUT + 2))

    def test_output_validated_before_writing(self):
        data = np.zeros(WIDTH, dtype="<u2")
        self.x.fill(42.0)
        for value in (0x7C00, 0xFC00, 0x7FFF, 0xFC01):
            data[-1] = value
            self.assertEqual(self.unpack(data.ctypes.data, OUTPUT, self.x.ctypes.data, WIDTH), -3)
        self.assertTrue(np.all(self.x == 42.0))
        for size in (0, OUTPUT - 1, OUTPUT + 1):
            self.assertEqual(self.unpack(data.ctypes.data, size, self.x.ctypes.data, WIDTH), -2)
        self.assertEqual(self.unpack(self.x.ctypes.data, OUTPUT, self.x.ctypes.data, WIDTH), -1)
        self.assertEqual(self.unpack(data.ctypes.data, OUTPUT, None, WIDTH), -1)


if __name__ == "__main__":
    unittest.main()
