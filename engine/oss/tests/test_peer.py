"""Protocol tests with local synthetic checkpoints and fault injection."""

import io
import os
from pathlib import Path
import sys
import unittest

from test_dense import fixture, inputs, load_library, PROFILES, DenseSession
from runtime.partition import Plan, Slice, bind_slices
from runtime.peer import (
    HEADER,
    HELLO,
    Channel,
    receive,
    send,
    read_parts,
    stamp,
    run_worker,
    guarded_process,
    greeting,
)


def run_fixture(mode):
    # This process recreates the deterministic tiny fixture independently.
    spec = PROFILES[4]
    lib = bind_slices(load_library())
    plan = Plan(mode, 0, 2)
    raw, _ = fixture(spec)
    remote = {k: v for k, v in inputs(raw).items() if plan.remote(k)}
    unit = Slice(lib, spec, remote, 16, plan, worker=True)
    total = sum(x.size for x in remote.values())
    stream = sys.stdout.buffer
    send(stream, greeting(unit, total, bytes(32)))
    run_worker(unit, sys.stdin.buffer, stream)


class Wire(unittest.TestCase):
    def test_invalid_assignment_rejected_before_baseline(self):
        import compare_split
        from unittest.mock import patch

        def reject(folder, plan=None, variant=None):
            self.assertIsNotNone(plan)
            plan.validate(PROFILES[4])

        with patch.object(compare_split, "run", reject), self.assertRaises(ValueError):
            compare_split.compare("local", 0, PROFILES[4].layers + 1)

    def test_measurements_count_each_direction_once(self):
        from compare_split import count_bytes, Trial

        # Five input tokens and three predictions need seven evaluated
        # positions, four tiles and two calls per tile for FFN mode.
        trial = Trial([1] * 5, [1, 2, 3], [b"a", b"b", b"c"])
        plan = Plan("ffn", 0, 2)
        vectors = 7 * 128 * 4 * 2 * 2
        data = vectors + 8 * HEADER.size * 2
        control = HELLO.size + 2 * HEADER.size
        observed = dict(
            calls=8,
            resets=1,
            vector_bytes=vectors,
            data_bytes=data,
            control_bytes=control,
            wire_bytes=data + control,
        )
        self.assertEqual(count_bytes([trial], plan, 128, observed), observed)
        for key in observed:
            with self.assertRaises(AssertionError):
                count_bytes([trial], plan, 128, observed | {key: observed[key] + 1})

    def test_measurements_reject_changed_scores_or_answers(self):
        from compare_split import check_equal, Trial

        first = Trial([5, 2], [4], [b"a"])
        check_equal([first], [first])
        for bad in (
            [],
            [Trial([5], [4], [b"a"])],
            [Trial([5, 2], [4], [b"b"])],
            [Trial([5, 2], [8], [b"a"])],
            [first, first],
        ):
            with self.assertRaises(AssertionError):
                check_equal([first], bad)

    def test_exact_payload_and_resets_in_two_processes(self):
        spec = PROFILES[4]
        lib = bind_slices(load_library())
        raw, _ = fixture(spec)
        weights = inputs(raw)
        for mode in ("ffn", "block"):
            plan = Plan(mode, 0, 2)
            remote_size = sum(v.size for k, v in weights.items() if plan.remote(k))
            host = {k: v for k, v in weights.items() if not plan.remote(k)}
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), mode]
            with guarded_process(cmd, timeout=12) as guard:
                channel = Channel(guard, lib, spec, 16, plan, remote_size, bytes(32))
                left = Slice(lib, spec, host, 16, plan, exchange=channel.exchange)
                local = DenseSession(lib, spec, weights, 16)
                for seq in ([1, 2, 3, 4, 5, 6], [1, 3]):
                    local.reset()
                    channel.reset()
                    left.reset()
                    self.assertEqual(local.evaluate(seq), left.evaluate(seq))
                    self.assertEqual(local.scores().tobytes(), left.scores().tobytes())
                stats = channel.counts()
                calls = 3 * plan.calls_per_tile
                self.assertEqual(stats["calls"], calls)
                self.assertEqual(
                    stats["vector_bytes"], 8 * 2 * 128 * 4 * plan.calls_per_tile
                )
                self.assertEqual(
                    stats["wire_bytes"],
                    stats["vector_bytes"] + (calls + 2) * 2 * HEADER.size + HELLO.size,
                )
                self.assertNotEqual(guard.process.pid, os.getpid())
            self.assertEqual(guard.process.returncode, 0)

    def test_bounded_frames(self):
        self.assertIsNone(receive(io.BytesIO(), 8, allow_eof=True))
        with self.assertRaises((OSError, EOFError)):
            receive(io.BytesIO(b"short"), 8, allow_eof=True)
        for batch, length in ((5, 2560), (1, 512 * 2), (1, 0xFFFFFFFF)):
            spec = PROFILES[3]
            lib = bind_slices(load_library())
            raw, _ = fixture(spec)
            plan = Plan("block", 0, 1)
            parts = {k: v for k, v in inputs(raw).items() if plan.remote(k)}
            unit = Slice(lib, spec, parts, 16, plan, worker=True)
            data = HEADER.pack(b"DATA", 0, 0, 0, batch, length)
            with self.assertRaises(ValueError):
                run_worker(unit, io.BytesIO(data), io.BytesIO())

    def test_wrong_greeting_dead_peer_and_timeout(self):
        spec = PROFILES[4]
        lib = bind_slices(load_library())
        plan = Plan("block", 0, 2)
        failures = [
            [sys.executable, "-B", str(Path(__file__).resolve()), "ffn"],
            [sys.executable, "-c", "pass"],
            [sys.executable, "-c", "import sys; sys.stdin.buffer.read(1)"],
        ]
        for n, cmd in enumerate(failures):
            with (
                self.subTest(n=n),
                self.assertRaises((ValueError, RuntimeError, EOFError, OSError)),
            ):
                with guarded_process(cmd, timeout=0.5 if n == 2 else 10) as guard:
                    Channel(guard, lib, spec, 16, plan, 1, bytes(32))
            self.assertIsNotNone(guard.process.poll())

    def test_identity_and_disjoint_reads(self):
        from engine.oss.host.checkpoint import Part
        import tempfile

        plan = Plan("ffn", 0, 1)
        parts = [
            Part("model.embed_tokens.weight", 0, 0, 4),
            Part("model.layers.0.mlp.up_proj.weight", 0, 4, 6),
        ]

        class Counting(io.BytesIO):
            def readinto(self, b):
                self.read_bytes = getattr(self, "read_bytes", 0) + len(b)
                return super().readinto(b)

        for worker in (False, True):
            f = Counting(b"abcdefghij")
            backing, tables = read_parts(f, parts, plan, worker)
            self.assertEqual(f.read_bytes, 6 if worker else 4)
            self.assertEqual(len(tables), 1)
            self.assertEqual(len(backing), f.read_bytes)
        with self.assertRaises((EOFError, ValueError)):
            read_parts(io.BytesIO(b"abcdef"), parts, plan, True)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / i for i in ("a", "b"))
            for file in (a, b):
                file.write_bytes(b"identical lengths")
            with a.open("rb") as f, b.open("rb") as g:
                self.assertNotEqual(stamp(f), stamp(g))
                self.assertEqual(stamp(f), stamp(f))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in ("ffn", "block"):
        run_fixture(sys.argv[1])
    else:
        unittest.main()
