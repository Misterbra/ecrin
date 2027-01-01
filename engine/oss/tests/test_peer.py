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


def run_fixture(mode, prompt_batch=4):
    # This process recreates the deterministic tiny fixture independently.
    spec = PROFILES[4]
    lib = bind_slices(load_library())
    plan = Plan(mode, 0, 2, prompt_batch=prompt_batch)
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

    def test_batch_size_and_sequence_across_processes(self):
        spec = PROFILES[4]
        lib = bind_slices(load_library())
        raw, _ = fixture(spec)
        weights = inputs(raw)
        local = DenseSession(lib, spec, weights, 16)
        for size in (8, 16):
            plan = Plan("block", 0, 2, prompt_batch=size)
            remote_size = sum(v.size for k, v in weights.items() if plan.remote(k))
            host = {k: v for k, v in weights.items() if not plan.remote(k)}
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "block",
                str(size),
            ]
            with guarded_process(cmd, timeout=12) as guard:
                channel = Channel(guard, lib, spec, 16, plan, remote_size, bytes(32))
                left = Slice(lib, spec, host, 16, plan, exchange=channel.exchange)
                with self.assertRaises(ValueError):
                    channel.exchange(0, 0, size + 1, bytes(128 * 4 * (size + 1)))
                for seq in (list(range(16)), [9] * 13):
                    local.reset()
                    channel.reset()
                    left.reset()
                    self.assertEqual(local.evaluate(seq), left.evaluate(seq))
                    self.assertEqual(local.scores().tobytes(), left.scores().tobytes())
                self.assertEqual(channel.counts()["calls"], 4 if size == 8 else 2)
                self.assertEqual(channel.counts()["vector_bytes"], 29 * 128 * 8)
            with self.assertRaises(ValueError):
                with guarded_process(cmd, timeout=12) as guard:
                    wrong = Plan("block", 0, 2)
                    Channel(guard, lib, spec, 16, wrong, remote_size, bytes(32))

    def test_counts_only_batch_the_input(self):
        from compare_split import count_bytes, Trial

        trial = Trial([1] * 17, [2] * 4, [b"x"] * 4)
        control = HELLO.size + 2 * HEADER.size
        vectors = 20 * 128 * 4 * 2
        for size, calls in ((4, 8), (8, 6), (16, 5)):
            plan = Plan("block", 0, 2, prompt_batch=size)
            data = vectors + calls * HEADER.size * 2
            observed = dict(
                calls=calls,
                resets=1,
                vector_bytes=vectors,
                data_bytes=data,
                control_bytes=control,
                wire_bytes=data + control,
            )
            self.assertEqual(count_bytes([trial], plan, 128, observed), observed)

    def test_sweep_checks_scores_and_balances_order(self):
        import compare_split
        from itertools import permutations
        from unittest.mock import patch

        observed = []
        reference = [compare_split.Trial([2], [3], [b"abcd"])] * 4

        def fake(folder, plan=None, variant=None, *, first_ms=None):
            if plan is None:
                return reference, {"weight_bytes": 64, "profile": 4}
            observed.append(plan.prompt_batch)
            first_ms.extend([1, 2, 3, 8])
            return reference, {
                "host_weights": 25,
                "worker_weights": 39,
                "vector_bytes": 512,
                "calls": 4,
                "wire_bytes": 1000,
                "host_arena": 32,
                "worker_arena": 64,
            }

        with patch.object(compare_split, "run", fake):
            result = compare_split.sweep("local", 0, 2, "scalar")
        self.assertEqual(
            observed, [b for order in permutations((4, 8, 16)) for b in order]
        )
        for item in result["batches"]:
            self.assertEqual(item["median_first_ms"], 2.5)
            self.assertEqual(item["median_by_question_ms"], [1, 2, 3, 8])
            self.assertEqual(len(item["first_ms"]), 6)

        def changed(*args, **kwargs):
            trials, report = fake(*args, **kwargs)
            if kwargs.get("first_ms") is not None:
                trials = [compare_split.Trial([2], [3], [b"abce"])] * 4
            return trials, report

        with (
            patch.object(compare_split, "run", changed),
            self.assertRaises(AssertionError),
        ):
            compare_split.sweep("local", 0, 2, "scalar")

    def test_warmup_excluded_from_timing_and_transfer_counts(self):
        import compare_split
        from types import SimpleNamespace
        from unittest.mock import patch

        events = []

        def evaluate(ids):
            events.append("step")
            return 7 if ids == [6] else 8

        session = SimpleNamespace(
            reset=lambda: events.append("reset"),
            evaluate=evaluate,
            scores=lambda: memoryview(b"abcd"),
        )
        model = SimpleNamespace(
            session=session,
            prompt=lambda q: events.append("prompt") or [6],
            stop_ids={8},
        )
        times = []

        def clock():
            events.append("clock")
            return 1_000_000 * len(events)

        with patch.object(compare_split, "perf_counter_ns", clock):
            compare_split.trace(model, "q", times)
        self.assertEqual(times, [4.0])
        self.assertEqual(events, ["clock", "prompt", "reset", "step", "clock", "step"])
        start = dict(
            calls=5,
            resets=1,
            vector_bytes=300,
            data_bytes=540,
            control_bytes=HELLO.size + 48,
            wire_bytes=HELLO.size + 588,
        )
        end = {key: value * 2 for key, value in start.items()}
        for name in ("wire_bytes", "control_bytes"):
            end[name] -= HELLO.size
        self.assertEqual(compare_split.measured_counts(end, start), start)
        self.assertEqual(compare_split.measured_counts(start, None), start)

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
    if len(sys.argv) in (2, 3) and sys.argv[1] in ("ffn", "block"):
        run_fixture(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 4)
    else:
        unittest.main()
