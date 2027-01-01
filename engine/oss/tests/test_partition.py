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

    def test_long_prompt_and_tail_match_one_position_at_a_time(self):
        tokens = [(13 * i + 19) % 61 for i in range(35)]
        for variant in available_variants():
            lib = bind_slices(load_library(variant=variant))
            for profile in (3, 4):
                spec = PROFILES[profile]
                raw, _ = fixture(spec)
                parts = inputs(raw)
                base = DenseSession(lib, spec, parts, 36, 1.1)
                for token in tokens:
                    next_id = base.evaluate([token])
                first = base.scores().tobytes()
                last_id = base.evaluate([next_id])
                last = base.scores().tobytes()
                for mode in ("ffn", "block"):
                    for size in (4, 8, 16):
                        plan = Plan(mode, 0, 2, prompt_batch=size)
                        peer = Slice(
                            lib, spec, subset(parts, plan, True), 36, plan, worker=True
                        )
                        calls = []

                        def exchange(pos, layer, batch, data):
                            calls.append((pos, layer, batch))
                            return peer.run(pos, layer, batch, data)

                        host = Slice(
                            lib,
                            spec,
                            subset(parts, plan, False),
                            36,
                            plan,
                            penalty=1.1,
                            exchange=exchange,
                        )
                        for _ in range(2):
                            host.reset()
                            peer.reset()
                            calls.clear()
                            self.assertEqual(host.evaluate(tokens), next_id)
                            self.assertEqual(host.scores().tobytes(), first)
                            self.assertEqual(host.evaluate([next_id]), last_id)
                            self.assertEqual(host.scores().tobytes(), last)
                            self.assertEqual((host.position, peer.position), (36, 36))
                            expected = [
                                (pos, layer, min(size, 35 - pos))
                                for pos in range(0, 35, size)
                                for layer in range(plan.calls_per_tile)
                            ]
                            expected.extend(
                                (35, layer, 1) for layer in range(plan.calls_per_tile)
                            )
                            self.assertEqual(calls, expected)
                            with self.assertRaises(ValueError):
                                host.evaluate([next_id])

    def test_batch_memory_matches_native_limits_and_previous_api(self):
        from runtime.partition import arena_bytes

        for value in (0, 1, 5, 15, 17, -8, 2**32 + 8, True, 8.0, "8", None):
            with self.assertRaises(ValueError):
                Plan("block", 0, 2, prompt_batch=value).validate(self.spec)
        self.assertEqual(Plan("block", 0, 2).prompt_batch, 4)
        for spec in PROFILES.values():
            stride = (4 * spec.width + 2 * spec.hidden) * c.sizeof(c.c_float)
            for worker in (False, True):
                args = (spec.code, 2048, 2, 0, 2, worker)
                default = self.lib.oss_dense_slice_memory(*args)
                self.assertGreater(default, 0)
                for size in (4, 8, 16):
                    plan = Plan("block", 0, 2, prompt_batch=size)
                    actual = arena_bytes(self.lib, spec, 2048, plan, worker)
                    self.assertEqual(actual, default + (size - 4) * stride)
                    self.assertEqual(
                        self.lib.oss_dense_slice_memory_batched(*args, size), actual
                    )
                for size in (0, 1, 7, 9, 17, 0xFFFFFFFF):
                    self.assertEqual(
                        self.lib.oss_dense_slice_memory_batched(*args, size), 0
                    )

    def test_worker_size_checked_before_writing(self):
        from runtime.dense import Blob

        plan = Plan("block", 0, 2, prompt_batch=8)
        parts = subset(self.parts, plan, True)
        unit = Slice(self.lib, self.spec, parts, 32, plan, worker=True)
        table = (Blob * len(self.parts))(
            *(parts.get(k, Blob()) for k in self.spec.shapes())
        )
        saved = bytes(unit.space)
        args = (4, 32, table, len(table), 1.0, plan.code, 0, 2, 1)
        for size, limit, error in (
            (8, len(saved) - 1, -2),
            (16, len(saved), -2),
            (32, len(saved), -1),
        ):
            self.assertEqual(
                self.lib.oss_dense_slice_open_batched(unit.space, limit, *args, size),
                error,
            )
            self.assertEqual(bytes(unit.space), saved)
        count = self.spec.width * 9
        src, dst = (c.c_float * count)(), (c.c_float * count)()
        self.assertEqual(
            self.lib.oss_dense_slice_run(unit.space, 0, 0, 9, count, src, dst), -2
        )
        self.assertEqual(bytes(unit.space), saved)
        unit.run(0, 0, 8, bytes(8 * self.spec.width * 4))
        self.assertEqual(unit.position, 8)

    def test_old_library_keeps_default_and_rejects_wider_requests(self):
        from types import SimpleNamespace
        from runtime.partition import arena_bytes

        legacy = SimpleNamespace(oss_dense_slice_memory=self.lib.oss_dense_slice_memory)
        plan = Plan("block", 1, 1)
        self.assertEqual(
            arena_bytes(legacy, self.spec, 12, plan, False),
            arena_bytes(self.lib, self.spec, 12, plan, False),
        )
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            arena_bytes(legacy, self.spec, 12, Plan("block", 1, 1, 8), False)

    def test_every_last_chunk_size_with_nonzero_offset(self):
        # A partial final group can contain several SIMD tiles and a remainder.
        for mode in ("ffn", "block"):
            plan = Plan(mode, 1, 1, prompt_batch=16)
            base = DenseSession(self.lib, self.spec, self.parts, 32)
            worker = Slice(
                self.lib,
                self.spec,
                subset(self.parts, plan, True),
                32,
                plan,
                worker=True,
            )
            host = Slice(
                self.lib,
                self.spec,
                subset(self.parts, plan, False),
                32,
                plan,
                exchange=worker.run,
            )
            for tail in range(1, 17):
                seq = list(range(16 + tail))
                for session in (host, worker, base):
                    session.reset()
                self.assertEqual(base.evaluate(seq), host.evaluate(seq))
                self.assertEqual(base.scores().tobytes(), host.scores().tobytes())
                self.assertEqual(worker.position, len(seq))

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
