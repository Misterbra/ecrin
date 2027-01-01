"""Le lot de validation se rejoue sans la DLL Windows ni le kit de l'accélérateur."""

import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from export_vectors import build
from fixture import compare, read_case, verify


@unittest.skipUnless(
    sys.byteorder == "little" and c.sizeof(c.c_void_p) == 8, "64-bit little-endian"
)
class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.archive = cls.root / "vectors.zip"
        build(cls.archive)
        with ZipFile(cls.archive) as source:
            source.extractall(cls.root)

    def test_self_contained_replay_in_new_process(self):
        p = subprocess.run(
            [sys.executable, "-B", "fixture.py", "--replay"],
            cwd=self.root,
            capture_output=True,
            check=True,
            timeout=90,
        )
        result = json.loads(p.stdout)
        self.assertEqual(result["replayed"], 5760)
        self.assertEqual(result["experts"], 8)
        self.assertFalse(result["device_measured"])

    def test_inputs_and_outputs(self):
        meta = verify(self.root)
        self.assertEqual(len(meta["weight_sha256"]), 48)
        for i, ids in enumerate(([9, 79, 59, 75], [28, 63, 37, 77])):
            x, route, p = read_case(self.root, i)
            self.assertEqual(route.tolist(), ids)
            self.assertEqual(x.shape, (2880,))
            self.assertEqual(p.shape, (128,))
            self.assertEqual(np.count_nonzero(p), 4)
            self.assertAlmostEqual(float(p.astype(float).sum()), 1.0, delta=5e-4)
            self.assertLess(meta["cases"][i]["c_vs_fp64_max_abs"], 1e-5)
        self.assertFalse(meta["learned_weights"])

    def test_compare_catches_wrong_output_invalid_length_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            for i in range(2):
                data = (self.root / f"{i}.expected.f16").read_bytes()
                (path / f"{i}.out.f16").write_bytes(data)
            self.assertTrue(compare(self.root, path, 0.0, 0.0)["within_limits"])
            first = path / "0.out.f16"
            first.write_bytes(data)
            self.assertFalse(compare(self.root, path, 0.001, 0.001)["within_limits"])
            for bad in (b"", data[:-1], data + b"x", bytes((0, 124)) + data[2:]):
                first.write_bytes(bad)
                with self.assertRaises(ValueError):
                    compare(self.root, path, 0.01, 0.01)
            for a, b in ((np.nan, 0.0), (0.0, np.inf), (-1.0, 0.0)):
                with self.assertRaises(ValueError):
                    compare(self.root, path, a, b)

    def test_detect_changed_vector(self):
        path = self.root / "0.hidden.f16"
        original = path.read_bytes()
        try:
            path.write_bytes(bytes(len(original)))
            with self.assertRaisesRegex(ValueError, "SHA"):
                verify(self.root)
        finally:
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
