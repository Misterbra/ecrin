"""Vérification du livrable Linux sans émulateur ni écriture sur périphérique."""

import ctypes as c
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from toolchain import OUT, clang, find, run, compile_to, linker  # noqa: E402

DEST = OUT / "oss/linux-arm64"
ARCHIVE = ROOT / "output/Ecrin-Poche-Linux-ARM64.tar.gz"
NAMES = ("ecrin-autotest", "libecrin_oss.so", "libecrin_text.so", "NOTICE", "LICENSE", "LIRE.md")
PREDICTIONS = (127, 127, 13, 156, 140, 125, 156, 125, 125, 156, 38, 20, 53, 247)


def llvm(name, *args):
    exe = find(
        "ECRIN_" + name.upper(), ["llvm-" + name], [clang().with_name("llvm-" + name + ".exe")]
    )
    return subprocess.check_output([exe, *args], text=True)


class Linux(unittest.TestCase):
    def test_delivery_matches_binaries_without_host_paths(self):
        with tarfile.open(ARCHIVE, "r:gz") as ar:
            self.assertEqual(ar.getnames(), list(NAMES))
            for info in ar:
                self.assertTrue(info.isfile())
                self.assertEqual(info.mode, 0o755 if info.name == NAMES[0] else 0o644)
                data = ar.extractfile(info).read()
                if info.name in NAMES[:3]:
                    expected = DEST / info.name
                elif info.name == "LIRE.md":
                    expected = HERE / "LIRE.md"
                else:
                    expected = HERE.parent / "arm" / info.name
                self.assertEqual(data, expected.read_bytes())
                for path in (str(ROOT), ROOT.as_posix(), str(Path.home())):
                    self.assertNotIn(path.encode().lower(), data.lower())

    def test_elf_user_space(self):
        for index, name in enumerate(NAMES[:3]):
            with self.subTest(name=name):
                exe = DEST / name
                raw = exe.read_bytes()
                self.assertEqual(raw[:7], b"\x7fELF\x02\x01\x01")
                typ, arch, version, entry, at = struct.unpack_from("<HHIQQ", raw, 16)
                self.assertEqual((typ, arch, version), (2 if not index else 3, 183, 1))
                size, count = struct.unpack_from("<HH", raw, 54)
                self.assertEqual(size, 56)
                headers = [
                    struct.unpack_from("<IIQQQQQQ", raw, at + i * size) for i in range(count)
                ]
                self.assertFalse(any(h[0] == 3 for h in headers), "interpréteur ELF")
                self.assertTrue(any(h[0] == 0x6474E551 and not h[1] & 1 for h in headers))
                for kind, flags, off, va, _, filesz, memsz, align in headers:
                    if kind == 1:
                        self.assertNotEqual(flags & 3, 3)
                        self.assertLessEqual(off + filesz, len(raw))
                        self.assertLessEqual(filesz, memsz)
                        self.assertGreaterEqual(align, 65536)
                self.assertNotIn("NEEDED", llvm("readelf", "-d", exe))
                self.assertIn("AArch64", llvm("readelf", "-h", exe))
                self.assertEqual(llvm("nm", "-u", exe).strip(), "")
                if not index:
                    self.assertTrue(
                        any(h[0] == 1 and h[1] & 1 and h[3] <= entry < h[3] + h[5] for h in headers)
                    )
                    asm = llvm("objdump", "-d", exe)
                    for op in ("svc", "tbl", "ld2", "scvtf", "faddp"):
                        self.assertRegex(asm, rf"\b{op}\s+")
                else:
                    exported = llvm("nm", "-D", "--defined-only", exe)
                    for fn in (
                        (
                            "oss_step_split",
                            "oss_route",
                            "oss_craft_pack",
                            "oss_craft_unpack",
                            "oss_experts",
                            "oss_open",
                            "oss_logits",
                        )
                        if index == 1
                        else ("bpe_open", "bpe_piece", "bpe_decode")
                    ):
                        self.assertIn(" " + fn + "\n", exported)
                    self.assertNotIn("witness_", exported)

    def test_vector_path_on_host(self):
        # Exercer la même fonction C à travers la simulation x64 des intrinsics.
        test = DEST / "test"
        test.mkdir(exist_ok=True, parents=True)
        for src in ("oss", "host", "witness"):
            compile_to(
                HERE.parent / (src + ".c"),
                test / (src + ".obj"),
                "x64",
                "-I" + str(OUT / "oss"),
                "-I" + str(HERE.parent / "arm/tests/x64"),
                "-DECRIN_TEST_ARM",
                "-DECR_ARM_MXFP4",
            )
        lib = test / "simulated.dll"
        run(
            [
                *linker("link"),
                "/machine:X64",
                "/dll",
                "/noentry",
                "/nodefaultlib",
                "/timestamp:0",
                "/out:" + str(lib),
                *("/export:witness_" + fn for fn in ("open", "next", "count", "check")),
                *(test / (src + ".obj") for src in ("oss", "host", "witness")),
            ]
        )
        api = c.CDLL(str(lib))
        self.assertEqual(api.witness_open(), 0)
        seen = []
        for i, expected in enumerate(PREDICTIONS):
            got = api.witness_next(i + 1 if i < 3 else seen[-1])
            self.assertEqual(got, expected)
            seen.append(got)
        self.assertEqual(api.witness_count(), 14)
        self.assertEqual(api.witness_check(), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
