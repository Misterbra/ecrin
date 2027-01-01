"""Verify disjoint native slices against the original C decoder."""

import ctypes as c
import unittest

import numpy as np

from test_dense import (
    fixture,
    inputs,
    available_variants,
    load_library,
    PROFILES,
    DenseSession,
)
from runtime.partition import Plan, Slice, bind_slices


def subset(parts, plan, worker):
    return {key: part for key, part in parts.items() if plan.remote(key) == worker}


class Partition(unittest.TestCase):
    def setUp(self):
        self.spec = PROFILES[4]
        self.raw, _ = fixture(self.spec)
        self.parts = inputs(self.raw)
        self.lib = bind_slices(load_library())

    def test_exact_logits_and_disjoint_ownership(self):
        tokens = [12, 15, 74, 128, 255, 36, 21, 22, 12, 16, 5, 109]
        for variant in available_variants():
            lib = bind_slices(load_library(variant=variant))
            for profile in (3, 4):
                spec = PROFILES[profile]
                raw, _ = fixture(spec)
                parts = inputs(raw)
                for mode in ("ffn", "block"):
                    for start, count in ((0, 1), (1, 1), (0, 2)):
                        with self.subTest(
                            variant=variant,
                            profile=profile,
                            mode=mode,
                            start=start,
                            count=count,
                        ):
                            plan = Plan(mode, start, count)
                            local = subset(parts, plan, False)
                            remote = subset(parts, plan, True)
                            self.assertEqual(set(local) | set(remote), set(parts))
                            self.assertFalse(set(local) & set(remote))
                            base = DenseSession(lib, spec, parts, 16, 1.1)
                            peer = Slice(lib, spec, remote, 16, plan, worker=True)
                            calls = []

                            def call(*args):
                                calls.append(args[:3])
                                return peer.run(*args)

                            host = Slice(
                                lib, spec, local, 16, plan, penalty=1.1, exchange=call
                            )
                            for sizes in ([5, 3, 4], [12], [1] * 12):
                                base.reset()
                                host.reset()
                                peer.reset()
                                calls.clear()
                                pos = 0
                                for length in sizes:
                                    ids = tokens[pos : pos + length]
                                    self.assertEqual(
                                        host.evaluate(ids), base.evaluate(ids)
                                    )
                                    self.assertEqual(
                                        host.scores().tobytes(), base.scores().tobytes()
                                    )
                                    pos += length
                                    self.assertEqual(peer.position, pos)
                                    self.assertEqual(host.position, pos)
                                self.assertEqual(
                                    len(calls),
                                    sum((n + 3) // 4 for n in sizes)
                                    * (count if mode == "ffn" else 1),
                                )
                                self.assertEqual(
                                    sum(r[2] for r in calls),
                                    pos * (count if mode == "ffn" else 1),
                                )
                                with self.assertRaises(ArithmeticError):
                                    peer.scores()

    def test_reject_bad_routes_and_inputs(self):
        for args in (
            ("x", 0, 1),
            ("block", -1, 1),
            ("ffn", 0, 0),
            ("block", True, 1),
            ("ffn", 1, 2),
            ("ffn", 1, 2**32 + 1),
        ):
            with self.assertRaises(ValueError):
                Plan(*args).validate(self.spec)
        plan = Plan("ffn", 0, 2)
        remote = subset(self.parts, plan, True)
        with self.assertRaises(ValueError):
            Slice(self.lib, self.spec, self.parts, 16, plan, worker=True)
        for args in ((1, 0, 1), (0, 1, 1), (0, 0, 0), (0, 0, 5)):
            peer = Slice(self.lib, self.spec, remote, 16, plan, worker=True)
            with self.assertRaises((ValueError, ArithmeticError)):
                peer.run(*args, bytes(4 * 128 * args[2]))
        peer = Slice(self.lib, self.spec, remote, 16, plan, worker=True)
        peer.run(0, 0, 2, bytes(4 * 128 * 2))
        with self.assertRaises(ArithmeticError):
            peer.run(0, 1, 1, bytes(4 * 128))

    def test_missing_corrupt_or_unexpected_output_invalidates_host(self):
        plan = Plan("block", 1, 1)
        local = subset(self.parts, plan, False)

        def failure(*args):
            raise EOFError("test")

        for broken in (
            failure,
            lambda *args: b"x",
            lambda *args: bytes([255]) * len(args[-1]),
        ):
            host = Slice(self.lib, self.spec, local, 16, plan, exchange=broken)
            with self.assertRaises(ArithmeticError):
                host.evaluate([1])
            with self.assertRaises(ArithmeticError):
                host.reset()
            with self.assertRaises(ArithmeticError):
                host.scores()

    def test_worker_must_reject_nonfinite_activation(self):
        plan = Plan("block", 0, 1)
        peer = Slice(
            self.lib, self.spec, subset(self.parts, plan, True), 16, plan, worker=True
        )
        vector = np.zeros(128, dtype=np.float32)
        vector[-1] = np.nan
        with self.assertRaises(ArithmeticError):
            peer.run(0, 0, 1, vector.tobytes())

    def test_host_cannot_run_without_callback(self):
        plan = Plan("block", 0, 1)
        host = Slice(
            self.lib,
            self.spec,
            subset(self.parts, plan, False),
            16,
            plan,
            exchange=lambda *args: args[-1],
        )
        ids = (c.c_uint32 * 1)(1)
        self.assertLess(self.lib.oss_dense_eval(host.space, ids, 1), 0)
        self.assertEqual(host.position, 0)


if __name__ == "__main__":
    unittest.main()
