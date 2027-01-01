"""Contrat du lecteur sur deux fichiers fabriqués sans poids appris."""

import json
from contextlib import ExitStack
from dataclasses import replace
import io
import math
import mmap
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from engine.oss.host.fixture import HERE, WORK, make_fixture, packed
from engine.oss.host.checkpoint import PROFILES, INDEX, checkpoint, local_root, read_header
from engine.oss.tests.oracle import FULL, TINY, assess, shapes
from engine.oss.host import reader
from engine.oss.host.reader import inspect


class ReaderTest(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=WORK)
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.tensors = make_fixture(self.path)

    def cli(self, command, *args, valid=True, stdin=b""):
        directory = [] if command == "budget" else [self.path]
        res = subprocess.run(
            [sys.executable, "-B", HERE / "reader.py", command, *directory, *map(str, args)],
            input=stdin,
            capture_output=True,
            timeout=15,
        )
        if valid:
            self.assertEqual(res.returncode, 0, res.stderr)
            return json.loads(res.stdout)
        self.assertEqual(res.returncode, 2, res)
        self.assertNotIn(b"Traceback", res.stderr)
        self.assertFalse(res.stdout)
        return res.stderr

    def test_inspect_two_parts(self):
        result = self.cli("inspect", "--profile", "mini")
        self.assertEqual(result["profile"], "mini")
        self.assertEqual(result["tensors"], 63)
        self.assertEqual(result["shards"], 2)
        self.assertEqual(result["payload_bytes"], 142208)
        self.assertEqual(result["engine_bytes"], 142784)
        self.assertEqual(result["promoted_bytes"], 1152)
        self.assertEqual(result["checked"], "metadata")
        self.cli("inspect", valid=False)
        self.cli("inspect", "--profile", "20b", valid=False)

    def test_inventory(self):
        for label, geometry in [("mini", TINY), ("120b", FULL)]:
            expected = [(n, dims) for n, _, dims in shapes(geometry)]
            self.assertEqual(list(PROFILES[label].shapes()), expected)
        for label, tensors, size in [("120b", 543, 65248815744), ("20b", 363, 13761264768)]:
            layout = list(PROFILES[label].shapes())
            self.assertEqual(len(layout), tensors)
            self.assertEqual(
                sum(
                    math.prod(d) * (1 if n.endswith((".blocks", ".scales")) else 2)
                    for n, d in layout
                ),
                size,
            )

    def test_virtual_full_headers(self):
        # Seuls les en-têtes sont construits. Les étendues de données sont virtuelles.
        dll = reader.library()
        for label, geometry, counts in [
            ("120b", FULL, [99, 90, 90, 90, 90, 81, 3]),
            ("20b", replace(FULL, layers=24, experts=32), [363]),
        ]:
            expected = dict(PROFILES[label].shapes())
            tensors = sorted(shapes(geometry))
            found = {}
            for shard, count in enumerate(counts):
                group, header, size = {}, {}, 0
                for name, ty, dims in tensors[:count]:
                    dtype = "U8" if ty == "U8" else "BF16"
                    end = size + math.prod(dims) * (1 if dtype == "U8" else 2)
                    header[name] = dict(dtype=dtype, shape=dims, data_offsets=[size, end])
                    size = end
                    group[name] = expected[name]
                tensors = tensors[count:]
                encoded = packed(json.dumps(header).encode(), b"")
                stream = io.BytesIO(encoded)
                stream.name = PROFILES[label].filenames()[shard]
                for p in read_header(stream, shard, group, len(encoded) + size):
                    found[p.name] = p
            self.assertEqual(found.keys(), expected.keys())
            self.assertGreater(max(p.offset for p in found.values()), 2**32)
            if label == "120b":
                self.assertEqual(sum(p.size for p in found.values()), 65248815744)
                self.assertEqual(sum(p.size for p in found.values() if p.promote), 420480)
                self.assertEqual(len(found), dll.oss_count(2))
                for i, name in enumerate(expected):
                    p = found[name]
                    self.assertEqual(p.size * (2 if p.promote else 1), dll.oss_size(2, i))

    def test_direct_pointers(self):
        with checkpoint(self.path, "mini") as model, ExitStack() as stack:
            maps = [
                stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
                for f in model.files
            ]
            bases = [np.frombuffer(m, dtype="u1", count=1).ctypes.data for m in maps]
            keep = []
            blobs = reader.bind(reader.library(), 1, model, maps, keep)
            self.assertEqual(sum(a.nbytes for a in keep), 1152)
            for blob, p in zip(blobs, model.parts, strict=True):
                if p.promote:
                    self.assertIn(blob.data, [v.ctypes.data for v in keep])
                else:
                    self.assertEqual(blob.data, bases[p.shard] + p.offset)
                    self.assertEqual(blob.size, p.size)
        self.assertTrue(all(m.closed for m in maps))

    def test_probe_does_not_compute(self):
        result = self.cli("probe", "--profile", "mini")
        self.assertEqual(result["checked"], "oss_open")
        self.assertEqual(result["steps"], 0)
        self.assertEqual(result["arena_bytes"], reader.library().oss_memory(1, 1))
        sizes = sum(p.stat().st_size for p in self.path.glob("*.safetensors"))
        self.assertEqual(result["mapped_bytes"], sizes)
        self.cli("probe", "--profile", "20b", valid=False)

    def test_budget_without_files_or_reservation(self):
        dll = reader.library()
        for n in (1, 1680, 1681, 4096, 65536, 131072):
            with self.subTest(context=n):
                plan = self.cli("budget", "--context", n)
                self.assertEqual(plan["context"], n)
                self.assertEqual(plan["kv_bytes"], 36 * 8 * 64 * 4 * (n + min(n, 128)))
                self.assertEqual(plan["arena_bytes"], dll.oss_memory(2, n))
                self.assertEqual(plan["arena_mib"], math.ceil(plan["arena_bytes"] / 2**20))
                self.assertEqual(plan["engine_bytes"], 65249236224)
                self.assertEqual(plan["requires_opt_in"], plan["arena_bytes"] > 128 * 2**20)
                if n in (1680, 1681):
                    self.assertEqual(plan["requires_opt_in"], n == 1681)
        self.cli("budget", "--context", 131073, valid=False)
        self.cli("budget", "--context", 2**32 + 1, valid=False)
        self.cli("budget", "--context", 129, "--profile", "mini", valid=False)

    def test_large_memory_is_explicit(self):
        for n in (4096, 65536, 131072):
            need = math.ceil(reader.library().oss_memory(2, n) / 2**20)
            for cap in (None, need - 1):
                options = [] if cap is None else ["--max-arena-mib", cap]
                message = self.cli("probe", "--context", n, *options, valid=False)
                self.assertIn(f"--max-arena-mib {need}".encode(), message)
            # La configuration est autorisée, la session reste fermée.
            reader.Session(self.path, n, allow_120b=True, max_arena_mib=need)
        for invalid in (False, 1.5, 0, -1):
            with self.assertRaises(ValueError):
                reader.Session(self.path, 10, "mini", max_arena_mib=invalid)
        with self.assertRaisesRegex(ValueError, "allow_120b"):
            reader.Session(self.path, 131072, max_arena_mib=10000)
        with self.assertRaisesRegex(ValueError, "131072"):
            reader.Session(self.path, 131073, allow_120b=True, max_arena_mib=10000)

    def test_generation_is_distinct_from_context(self):
        result = self.cli("probe", "--profile", "mini", "--context", 128, "--max-arena-mib", 1)
        self.assertEqual(result["context"], 128)
        self.assertEqual(result["steps"], 0)
        args = ["--profile", "mini", "--generate", 4, "--tokens-stdin"]
        result = self.cli("run", *args, "--context", 128, stdin=b"1 2\r\n3")
        self.assertEqual(result["steps"], 6)
        self.assertEqual(result["generated"], [13, 156, 140, 125])
        self.cli("run", *args, "--context", 5, stdin=b"1 2 3", valid=False)
        self.cli("run", *args, "--context", 0, stdin=b"1 2 3", valid=False)
        for raw in (b"", b"1 2 x", b"2 256", b"1 " * 129, b"1" + b" " * (2**21)):
            self.cli("run", *args, stdin=raw, valid=False)
        message = self.cli(
            "run",
            "--allow-120b",
            "--tokens-stdin",
            "--generate",
            1,
            stdin=b"201087 " * 131072,
            valid=False,
        )
        self.assertIn(b"--max-arena-mib", message)
        message = self.cli(
            "run",
            "--allow-120b",
            "--tokens",
            1,
            "--generate",
            1025,
            "--context",
            131072,
            valid=False,
        )
        self.assertIn(b"--generate", message)

    def test_reject_remote_names_and_invalid_profiles(self):
        for root in ("//server/share", "https://example.invalid", "file:///test"):
            with self.assertRaises(ValueError):
                local_root(root)
        with self.assertRaises(ValueError):
            inspect(self.path, "unknown")

    def corrupt(self, name, variants):
        path = self.path / name
        original = path.read_bytes()
        try:
            for label, value in variants.items():
                with self.subTest(case=label):
                    path.write_bytes(
                        value if isinstance(value, bytes) else json.dumps(value).encode()
                    )
                    with self.assertRaises(ValueError):
                        inspect(self.path, "mini")
        finally:
            path.write_bytes(original)

    def test_metadata_json(self):
        config = json.loads((self.path / "config.json").read_bytes())
        self.corrupt(
            "config.json",
            {
                "duplicate key": b'{"num_experts":4,' + json.dumps(config).encode()[1:],
                "bool": dict(config, rope_ntk_alpha=True),
                "float": dict(config, num_experts=4.0),
                "different RoPE": dict(config, rope_theta=10000),
                "extended": dict(config, extra=True),
                "depth": b'{"x":' + b"[" * 2000 + b"]" * 2000 + b"}",
                "length": b" " * (1 << 20) + json.dumps(config).encode(),
            },
        )
        types = json.loads((self.path / "dtypes.json").read_bytes())
        types["block.0.mlp.mlp1_weight.blocks"] = "U8"
        self.corrupt("dtypes.json", {"logical dtype": types})

    def test_index(self):
        source = json.loads((self.path / INDEX).read_bytes())
        table = source["weight_map"]
        missing = dict(table)
        missing.pop("norm.scale")
        total = source["metadata"]["total_size"]
        variants = {
            "bad total": dict(source, metadata=dict(total_size=total - 2)),
            "decimal": dict(source, metadata=dict(total_size=float(total))),
            "missing": dict(source, weight_map=missing),
            "unnamed": dict(source, weight_map=dict(table, fake="model.safetensors")),
            "duplicate": b'{"metadata":{},' + json.dumps(source).encode()[1:],
            "nan": b'{"x":NaN}',
        }
        wrong = next(v for v in table.values() if v != table["norm.scale"])
        for changed in [wrong, "../" + wrong, "D:/" + wrong, "//host/share", "x:stream", 1]:
            variants[changed] = dict(source, weight_map={**table, "norm.scale": changed})
        self.corrupt(INDEX, variants)
        (self.path / INDEX).unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            inspect(self.path, "mini")

    def test_header_and_extents(self):
        path = self.path / PROFILES["mini"].filenames()[0]
        original = path.read_bytes()
        base = 8 + int.from_bytes(original[:8], "little")
        header = json.loads(original[8:base])
        payload = original[base:]
        name, spec = next((k, v) for k, v in header.items() if k.endswith(".blocks"))
        start, end = spec["data_offsets"]
        shape = spec["shape"]

        def altered(key, value):
            desc = dict(spec)
            desc[key] = value
            return packed(json.dumps({**header, name: desc}).encode(), payload)

        self.corrupt(
            path.name,
            {
                "empty": b"",
                "truncated": original[:-1],
                "tail": original + b"x",
                "prefix": b"\xff" * 8,
                "leading space": packed(b" " + original[8:base], payload),
                "metadata": packed(
                    json.dumps(dict(header, __metadata__={"x": 1})).encode(), payload
                ),
                "duplicate": packed(b'{"__metadata__":{},' + original[9:base], payload),
                "same volume": altered("shape", shape[::-1]),
                "float dim": altered("shape", [float(shape[0]), *shape[1:]]),
                "wrong dtype": altered("dtype", "I8"),
                "extra field": altered("extra", "x"),
                "negative": altered("data_offsets", [-1, end]),
                "short": altered("data_offsets", [start, end - 1]),
                "overlap": altered("data_offsets", [start + 1, end + 1]),
                "out": altered("data_offsets", [2**63, 2**63 + end - start]),
                "decimal offset": altered("data_offsets", [float(start), end]),
            },
        )

    def test_extra_weights(self):
        (self.path / "model.safetensors").write_bytes(b"")
        with self.assertRaises(ValueError):
            inspect(self.path, "mini")

    def test_native_matches_entire_oracle(self):
        tokens = [1, 2, 3, 255, 0, 7, 37, 45, 37, 45, 37, 45, 100, 5]
        expected, experts = assess(self.tensors, tokens)
        with reader.Session(self.path, context=len(tokens), profile="mini") as session:
            for i, t in enumerate(tokens):
                self.assertEqual(session.step(t), expected[i].argmax())
                np.testing.assert_allclose(session.logits(), expected[i], rtol=2e-5, atol=5e-5)
                np.testing.assert_array_equal(session.routes(), experts[i])
            with self.assertRaises(ValueError):
                session.step(3)
            saved = session.logits()
        np.testing.assert_allclose(saved, expected[-1], rtol=2e-5, atol=5e-5)
        for action in (lambda: session.step(1), session.logits, session.routes):
            with self.assertRaises(RuntimeError):
                action()

    def test_native_errors(self):
        for ctx in (True, 1.0, -1, 0, 129, 2**32 + 1):
            with self.subTest(context=ctx), self.assertRaises(ValueError):
                with reader.Session(self.path, context=ctx, profile="mini"):
                    self.fail("Contexte invalide accepté")
        with reader.Session(self.path, context=1, profile="mini") as session:
            with self.assertRaises(RuntimeError):
                session.logits()
            for bad in (-1, 256, 2**32 + 1, 1.0, True):
                with self.assertRaises(ValueError):
                    session.step(bad)
            self.assertGreaterEqual(session.step(255), 0)
        with self.assertRaisesRegex(ValueError, "allow_120b"):
            with reader.Session(self.path, context=1):
                self.fail("120B sans accord explicite")
        with self.assertRaisesRegex(ValueError, "20b"):
            with reader.Session(self.path, context=1, profile="20b"):
                self.fail("20B sans profil natif")

    def test_nonfinite_data_do_not_poison_next_open(self):
        with checkpoint(self.path, "mini") as model:
            embedding = model.parts[0]
            path = Path(model.files[embedding.shard].name)
        original = path.read_bytes()
        try:
            data = bytearray(original)
            start = embedding.offset
            data[start : start + 2] = bytes.fromhex("c07f")
            path.write_bytes(data)
            with reader.Session(self.path, 2, "mini") as session:
                with self.assertRaisesRegex(RuntimeError, r"oss_step .*?-3"):
                    session.step(0)
                with self.assertRaises(RuntimeError):
                    session.step(1)
                with self.assertRaises(RuntimeError):
                    session.routes()
        finally:
            path.write_bytes(original)
        with reader.Session(self.path, 1, "mini") as session:
            self.assertGreaterEqual(session.step(0), 0)

    def test_generate_and_stop(self):
        prompt = [1, 2, 3]
        predicted = []
        for _ in range(4):
            logits, _ = assess(self.tensors, prompt + predicted)
            predicted.append(int(logits[-1].argmax()))
        command = ["--profile", "mini", "--tokens", *prompt, "--generate", 4]
        result = self.cli("run", *command)
        self.assertEqual(result["generated"], predicted)
        self.assertEqual(result["steps"], 6)
        result = self.cli("run", *command, "--stop", predicted[0])
        self.assertEqual(result["generated"], predicted[:1])
        self.assertEqual(result["steps"], 3)

    def test_cli_guards(self):
        self.assertIn(b"--allow-120b", self.cli("run", "--tokens", 1, valid=False))
        for args in [
            (1, 256),
            (-1,),
            (1, "--generate", 129),
            (1, "--generate", 0),
            (1, "--stop", 256),
            (2**32 + 1,),
            (),
        ]:
            self.cli("run", "--profile", "mini", "--tokens", *args, valid=False)


if __name__ == "__main__":
    unittest.main()
