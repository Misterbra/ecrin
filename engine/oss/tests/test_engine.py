"""Tests de contrat sur la vraie bibliothèque hôte et les poids calculés ici."""

import ctypes as c
from pathlib import Path
import math
import sys
import unittest
import numpy as np
from oracle import assess, sample, shapes, FULL, TINY

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dylib import BUILD, native

PTR = c.c_void_p
U32 = c.c_uint32
U64 = c.c_uint64


class Blob(c.Structure):
    _fields_ = [("data", PTR), ("size", U64)]


def library():
    lib = c.CDLL(str(BUILD / native("ecrin_oss")))
    for name, args, rest in [
        ("oss_count", [U32], U32),
        ("oss_size", [U32, U32], U64),
        ("oss_weights", [U32], U64),
        ("oss_memory", [U32, U32], U64),
        ("oss_kv", [U32, U32], U64),
        ("oss_open", [PTR, U64, U32, U32, PTR, U32], c.c_int),
        ("oss_reset", [PTR], c.c_int),
        ("oss_step", [PTR, U32], c.c_int),
        ("oss_logits", [PTR], c.POINTER(c.c_float)),
        ("oss_routes", [PTR], c.POINTER(U32)),
        ("oss_position", [PTR], U32),
        ("oss_decode4", [U32, U32], c.c_float),
    ]:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, rest
    return lib


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = library()

    def setUp(self):
        self.items = sample()
        self.cap = 24
        self.n = self.dll.oss_memory(1, self.cap)
        self.arena = c.create_string_buffer(self.n)
        self.blobs = (Blob * len(self.items))()
        self.bind()

    def bind(self):
        for i, t in enumerate(self.items.values()):
            self.blobs[i] = Blob(t.ctypes.data, t.nbytes)

    def start(self):
        return self.dll.oss_open(self.arena, self.n, 1, self.cap, self.blobs, len(self.items))

    def test_refused_reopen_keeps_valid_session_and_logits(self):
        self.assertEqual(self.start(), 0)
        self.assertGreaterEqual(self.dll.oss_step(self.arena, 1), 0)
        original = self.arena.raw
        for reason in ["count", "short", "cap", "invalid"]:
            if reason == "invalid":
                self.blobs[-1].size -= 1
            r = self.dll.oss_open(
                self.arena,
                self.n - int(reason == "short"),
                1,
                0 if reason == "cap" else self.cap,
                self.blobs,
                len(self.items) - int(reason == "count"),
            )
            self.assertLess(r, 0)
            self.assertEqual(self.arena.raw, original, reason)
            self.assertEqual(self.dll.oss_position(self.arena), 1)
            self.assertTrue(self.dll.oss_logits(self.arena))
            self.bind()
        self.assertGreaterEqual(self.dll.oss_step(self.arena, 2), 0)
        self.assertEqual(self.start(), 0)
        self.assertFalse(self.dll.oss_logits(self.arena))

    def test_inventory_and_boundaries(self):
        for profile, spec in [(1, TINY), (2, FULL)]:
            sizes = [
                math.prod(dims) * {"BF16": 2, "F32": 4, "U8": 1}[ty] for _, ty, dims in shapes(spec)
            ]
            self.assertEqual(self.dll.oss_count(profile), len(sizes))
            self.assertEqual(self.dll.oss_weights(profile), sum(sizes))
            for ix, n in enumerate(sizes):
                self.assertEqual(self.dll.oss_size(profile, ix), n, ix)
            self.assertEqual(self.dll.oss_size(profile, len(sizes)), 0)
            each = 2 * 4 * spec.groups * spec.head
            for ctx in (1, 9, spec.capacity):
                length = spec.layers // 2 * (ctx + min(ctx, spec.window))
                self.assertEqual(self.dll.oss_kv(profile, ctx), each * length)
                self.assertGreater(self.dll.oss_memory(profile, ctx), each * length)
            for ctx in (0, spec.capacity + 1, 2**32 - 1):
                self.assertEqual(self.dll.oss_memory(profile, ctx), 0)
        self.assertEqual(self.dll.oss_count(99), 0)
        self.assertEqual(self.dll.oss_weights(0), 0)

    def test_mxfp(self):
        values = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        for exp in [0, 1, 104, 121, 127, 129, 247]:
            for code in range(16):
                value = math.ldexp(values[code % 8], exp - 127) * (-1 if code > 7 else 1)
                self.assertEqual(self.dll.oss_decode4(code, exp), value)
        for code, scale in ((0, 255), (7, 254), (16, 100)):
            self.assertFalse(math.isfinite(self.dll.oss_decode4(code, scale)))

    def test_compare_oracle_and_window_wrap(self):
        tokens = [1, 2, 3, 255, 1, 0, 9, 21, 18, 19, 90, 201, 170, 7, 5, 4, 3, 2, 1, 7, 7, 7, 7, 7]
        for seed in [966, 21, 591]:
            self.items = sample(seed)
            self.bind()
            self.assertEqual(self.start(), 0)
            expected, chosen = assess(self.items, tokens)
            for i, token in enumerate(tokens):
                self.assertEqual(self.dll.oss_step(self.arena, token), expected[i].argmax())
                got = np.ctypeslib.as_array(self.dll.oss_logits(self.arena), shape=(256,))
                np.testing.assert_allclose(got, expected[i], rtol=2e-5, atol=5e-5)
                ids = np.ctypeslib.as_array(self.dll.oss_routes(self.arena), shape=(4, 2))
                np.testing.assert_array_equal(ids, chosen[i])
                self.assertEqual(self.dll.oss_position(self.arena), i + 1)
            self.assertLess(self.dll.oss_step(self.arena, 2), 0)
            self.assertEqual(self.dll.oss_reset(self.arena), 0)
            self.assertEqual(self.dll.oss_position(self.arena), 0)
            self.assertEqual(self.dll.oss_step(self.arena, 1), expected[0].argmax())

    def test_reject_bad_descriptors(self):
        for bad in [0, 2, 62, 18]:
            self.bind()
            self.blobs[bad].size -= 1
            self.assertLess(self.start(), 0)
            self.bind()
            self.blobs[bad].data = None
            self.assertLess(self.start(), 0)
        self.bind()
        for addr, n, ct in [
            (None, self.n, 63),
            (self.arena, self.n - 1, 63),
            (c.addressof(self.arena) + 1, self.n, 63),
            (self.arena, self.n, 61),
        ]:
            self.assertLess(self.dll.oss_open(addr, n, 1, 24, self.blobs, ct), 0)
        self.assertLess(self.dll.oss_step(None, 1), 0)
        self.assertEqual(self.start(), 0)
        self.assertLess(self.dll.oss_step(self.arena, 256), 0)
        self.assertEqual(self.dll.oss_position(self.arena), 0)

    def test_nonfinite_and_bad_scale_poison_session(self):
        for key in ["embedding.weight", "block.0.mlp.mlp1_weight.scales", "norm.scale"]:
            self.items = sample()
            self.bind()
            t = self.items[key]
            t.fill(255 if t.dtype == np.uint8 else (0x7FC0 if t.dtype == np.uint16 else np.nan))
            self.assertEqual(self.start(), 0)
            self.assertLess(self.dll.oss_step(self.arena, 1), 0)
            self.assertLess(self.dll.oss_step(self.arena, 2), 0)
            self.assertFalse(self.dll.oss_logits(self.arena))

    def test_ties_go_to_first_two(self):
        for key, value in self.items.items():
            if ".mlp.gate." in key:
                value.fill(0)
        self.assertEqual(self.start(), 0)
        self.assertGreaterEqual(self.dll.oss_step(self.arena, 8), 0)
        ids = np.ctypeslib.as_array(self.dll.oss_routes(self.arena), shape=(4, 2))
        np.testing.assert_array_equal(ids, [[0, 1]] * 4)


if __name__ == "__main__":
    unittest.main()
