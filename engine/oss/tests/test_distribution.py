"""Une couche transférée n'a plus de projections d'experts dans l'arène hôte."""

import ctypes as c
import unittest
import numpy as np
from test_engine import Blob, PTR, U32, U64, library
from oracle import sample, assess


class Request(c.Structure):
    _fields_ = [
        (s, U32) for s in ("profile", "layer", "position", "width", "experts", "selected")
    ] + [("ids", U32 * 4), ("probability", c.c_float * 4)]


Execute = c.CFUNCTYPE(c.c_int, PTR, c.POINTER(Request), PTR, PTR)


class Link(c.Structure):
    _fields_ = [("layers", U64), ("user", PTR), ("execute", Execute)]


def engine():
    lib = library()
    for symbol, args, ret in (
        ("open_split", [PTR, U64, U32, U32, PTR, U32, U64], c.c_int),
        ("step_split", [PTR, U32, PTR], c.c_int),
        ("expert_memory", [U32], U64),
        ("experts", [PTR, PTR, U32, PTR, PTR, PTR, U64], c.c_int),
    ):
        fn = getattr(lib, "oss_" + symbol)
        fn.argtypes = args
        fn.restype = ret
    return lib


def tables(items, mask):
    table = (Blob * len(items))()
    for i, arr in enumerate(items.values()):
        layer, field = divmod(i - 3, 15)
        if i >= 3 and (mask >> layer) & 1 and field >= 9:
            continue
        table[i] = Blob(arr.ctypes.data, arr.nbytes)
    return table


class Distribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = engine()

    def setUp(self):
        self.items = sample()
        self.local = tables(self.items, 0)
        self.n = self.lib.oss_memory(1, 24)
        self.arena = c.create_string_buffer(self.n)
        self.scratch = c.create_string_buffer(self.lib.oss_expert_memory(1))

    def start(self, mask, data=None):
        data = tables(self.items, mask) if data is None else data
        return self.lib.oss_open_split(self.arena, self.n, 1, 24, data, 63, mask)

    def test_refuse_arena_overlaps_atomically_and_allow_touching_edges(self):
        for mode in ("table", "first", "last", "overrun"):
            with self.subTest(mode=mode):
                memory = c.create_string_buffer(self.n + 65536)
                base = c.addressof(memory) + 32768
                table = tables(self.items, 0)
                c.memset(base, 0x55, self.n)
                if mode == "table":
                    c.memmove(base + 8, table, c.sizeof(table))
                    table = base + 8
                else:
                    table[0].data = {
                        "first": base + 16,
                        "last": base + self.n - 1,
                        "overrun": base - table[0].size + 1,
                    }[mode]
                original = memory.raw
                rc = self.lib.oss_open_split(base, self.n, 1, 24, table, 63, 0)
                self.assertEqual(rc, -1)
                self.assertEqual(memory.raw, original)
        table = tables(self.items, 0)
        table[0].data = base - table[0].size
        table[2].data = base + self.n
        self.assertEqual(self.lib.oss_open_split(base, self.n, 1, 24, table, 63, 0), 0)

    def test_extreme_finite_gate_has_zero_limit(self):
        x = (c.c_float * 32)()
        y = (c.c_float * 32)()
        start = c.byref(self.local, 12 * c.sizeof(Blob))
        good = Request(1, 0, 0, 32, 4, 2, (0, 1, 0, 0), (0.75, 0.25, 0, 0))
        bias = self.items["block.0.mlp.mlp1_bias"].view("<u2")
        bias[:, ::2] = 0xFF7F
        self.assertEqual(self.lib.oss_experts(c.byref(good), start, 6, x, y, self.scratch, 512), 0)
        reference = list(y)
        bias[:, ::2] = 0
        self.assertEqual(self.lib.oss_experts(c.byref(good), start, 6, x, y, self.scratch, 512), 0)
        self.assertEqual(list(y), reference)

    def test_probability_tolerance_matches_pipe(self):
        x = (c.c_float * 32)()
        y = (c.c_float * 32)()
        start = c.byref(self.local, 12 * c.sizeof(Blob))
        for p, expected in ((0.25000203, -1), (0.24999797, -1), (0.2499981, 0), (0.2500019, 0)):
            job = Request(1, 0, 0, 32, 4, 2, (0, 1, 0, 0), (0.75, p, 0, 0))
            self.assertEqual(
                self.lib.oss_experts(c.byref(job), start, 6, x, y, self.scratch, 512), expected
            )

    def test_sizes_and_abi(self):
        self.assertEqual(c.sizeof(Request), 56)
        self.assertEqual(self.lib.oss_expert_memory(0), 0)
        self.assertEqual(self.lib.oss_expert_memory(1), 512)
        self.assertEqual(self.lib.oss_expert_memory(2), 23040)
        self.assertEqual(self.lib.oss_memory(2, 4096), 312336280)
        self.assertEqual(self.lib.oss_memory(2, 131072), 9674530712)

    def test_exact_results_without_remote_arrays(self):
        seq = [1, 2, 3, 8, 7, 0, 9, 10, 19, 128, 255, 1, 3, 3, 31, 31, 99, 13]
        expected, routes = assess(self.items, seq)
        reference = []
        for mask in (0, 1, 10, 7, 15):
            self.assertEqual(self.start(mask), 0)
            calls = []

            @Execute
            def invoke(user, p, source, result):
                item = p.contents
                calls.append((item.position, item.layer, list(item.ids)[:2], user))
                p0 = c.byref(self.local, c.sizeof(Blob) * (12 + item.layer * 15))
                return self.lib.oss_experts(
                    p, p0, 6, source, result, self.scratch, len(self.scratch)
                )

            link = Link(mask, 13, invoke)
            for i, token in enumerate(seq):
                best = (
                    self.lib.oss_step_split(self.arena, token, c.byref(link))
                    if mask
                    else self.lib.oss_step(self.arena, token)
                )
                self.assertEqual(best, expected[i].argmax())
                logits = np.ctypeslib.as_array(self.lib.oss_logits(self.arena), shape=(256,))
                np.testing.assert_allclose(logits, expected[i], rtol=2e-5, atol=5e-5)
                ids = np.ctypeslib.as_array(self.lib.oss_routes(self.arena), shape=(4, 2))
                np.testing.assert_array_equal(ids, routes[i])
                if not mask:
                    reference.append(logits.tobytes())
                else:
                    self.assertEqual(logits.tobytes(), reference[i])
            self.assertEqual(
                calls,
                [
                    (i, layer, routes[i, layer].tolist(), 13)
                    for i in range(len(seq))
                    for layer in range(4)
                    if mask & (1 << layer)
                ],
            )

    def test_no_silent_fallback_or_poison_before_dispatch(self):
        self.assertEqual(self.start(1), 0)
        initial = self.arena.raw
        for wrong in (
            None,
            Link(1, None, Execute()),
            Link(0, None, Execute()),
            Link(17, None, Execute()),
        ):
            self.assertEqual(
                self.lib.oss_step_split(self.arena, 1, None if wrong is None else c.byref(wrong)),
                -1,
            )
            self.assertEqual(initial, self.arena.raw)
        self.assertEqual(self.lib.oss_step(self.arena, 1), -1)
        for mask in (16, 2**63, 1):
            self.assertNotEqual(self.start(mask, self.local), 0)
            self.assertEqual(initial, self.arena.raw)
        for i in (0, 2, 11, 12, 17, 18, 62):
            tab = tables(self.items, 1)
            tab[i] = Blob(0, 8) if not tab[i].data else Blob()
            self.assertNotEqual(self.start(1, tab), 0)
            self.assertEqual(initial, self.arena.raw)

    def test_remote_errors_poison_history_including_partial_success(self):
        for kind in ("status", "short", "nan"):
            self.assertEqual(self.start(2), 0)

            @Execute
            def fail(_, p, x, y):
                if not p.contents.position:
                    return self.lib.oss_experts(
                        p,
                        c.byref(self.local, 27 * c.sizeof(Blob)),
                        6,
                        x,
                        y,
                        self.scratch,
                        len(self.scratch),
                    )
                if kind == "status":
                    return 1
                c.memset(y, 0, 124 if kind == "short" else 128)
                if kind == "nan":
                    c.c_float.from_address(y).value = float("nan")
                return 0

            link = Link(2, None, fail)
            self.assertEqual(self.lib.oss_step_split(self.arena, 1, c.byref(link)), 127)
            self.assertEqual(self.lib.oss_step_split(self.arena, 2, c.byref(link)), -5)
            self.assertFalse(self.lib.oss_logits(self.arena))
            self.assertFalse(self.lib.oss_routes(self.arena))
            self.assertEqual(self.lib.oss_position(self.arena), 0)
            self.assertLess(self.lib.oss_reset(self.arena), 0)

    def test_worker_checks_shape_scores_order_and_history(self):
        x = (c.c_float * 32)(*([0.5] * 32))
        y = (c.c_float * 32)()
        start = c.byref(self.local, 12 * c.sizeof(Blob))
        good = Request(1, 0, 0, 32, 4, 2, (0, 1, 0, 0), (0.75, 0.25, 0, 0))

        def evaluate(job, parts=start, count=6, source=x, dest=y, scratch=None, size=512):
            return self.lib.oss_experts(
                c.byref(job),
                parts,
                count,
                source,
                dest,
                self.scratch if scratch is None else scratch,
                size,
            )

        self.assertEqual(evaluate(good), 0)
        for key, bad in [
            ("profile", 0),
            ("width", 30),
            ("layer", 4),
            ("experts", 8),
            ("position", 128),
            ("selected", 0),
            ("selected", 4),
        ]:
            job = Request.from_buffer_copy(good)
            setattr(job, key, bad)
            self.assertLess(evaluate(job), 0)
        for ids, weights in [
            ((0, 0, 0, 0), (0.5, 0.5, 0, 0)),
            ((0, 4, 0, 0), (0.65, 0.35, 0, 0)),
            ((1, 2, 0, 1), (0.75, 0.25, 0, 0)),
            ((0, 2, 0, 0), (1.5, -0.5, 0, 0)),
            ((0, 1, 0, 0), (0.1, 0.9, 0, 0)),
            ((0, 1, 0, 0), (0.8, 0.3, 0, 0)),
            ((0, 1, 0, 0), (float("nan"), 0.5, 0, 0)),
            ((1, 2, 0, 0), (0.9, 0.1, 0, 0.1)),
        ]:
            job = Request(1, 0, 0, 32, 4, 2, ids, weights)
            self.assertLess(evaluate(job), 0)
        for bad in (
            dict(parts=None),
            dict(count=5),
            dict(size=511),
            dict(source=None),
            dict(dest=None),
            dict(scratch=c.addressof(self.scratch) + 1),
            dict(dest=x),
        ):
            self.assertLess(evaluate(good, **bad), 0)
        self.local[12].size -= 1
        self.assertLess(evaluate(good), 0)
        self.local[12].size += 1
        x[0] = float("inf")
        self.assertLess(evaluate(good), 0)


if __name__ == "__main__":
    unittest.main()
