"""Teste le produit sur x64 et inspecte les objets ARM64, sans les exécuter."""

import ctypes
import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from toolchain import OUT, clang, compile_to, find, linker, run  # noqa: E402

DEST = OUT / "oss" / "arm"
PROBE = HERE / "tests" / "probe.c"
INC = "-I" + str(HERE)


def oracle(packed, scales, x, bias):
    """Reconstitue E2M1 par l'exposant et la mantisse, sans table, en F64."""
    if np.any(scales == 255):
        return math.nan
    code = np.column_stack((packed % 16, packed // 16)).ravel()
    exponent = (code.astype(int) // 2) % 4
    mantissa = (code % 2) * 0.5
    magnitude = np.where(exponent == 0, mantissa, np.ldexp(1 + mantissa, exponent - 1))
    weights = np.ldexp(
        np.where(code < 8, magnitude, -magnitude), np.repeat(scales.astype(int) - 127, 32)
    )
    return float(bias) + float(np.sum(weights * x, dtype=np.float64))


def llvm(name, *args):
    exe = find(
        "ECRIN_" + name.upper(), ["llvm-" + name], [clang().with_name("llvm-" + name + ".exe")]
    )
    return subprocess.check_output([exe, *args], text=True)


class ArmObject(unittest.TestCase):
    def test_native_instructions(self):
        self.assertTrue((HERE / "mxfp4.h").is_file(), "Calcul ARM64 absent")
        DEST.mkdir(exist_ok=True, parents=True)
        for arch in ("arm64", "arm-elf"):
            with self.subTest(target=arch):
                obj = DEST / (arch + ".o")
                compile_to(PROBE, obj, arch, INC)
                asm = llvm("objdump", "-d", obj)
                obj.with_suffix(".asm").write_text(asm, encoding="utf-8")
                self.assertIn("coff-arm64" if arch == "arm64" else "elf64-littleaarch64", asm)
                self.assertIn("<probe>:", asm)
                for op in ("tbl", "ld2", "scvtf", "fmul", "faddp"):
                    self.assertRegex(asm, rf"\b{op}\s+")
                self.assertNotRegex(asm, r"\bblr?\s+")
                self.assertEqual(llvm("nm", "-u", obj).strip(), "")


class Product(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (HERE / "mxfp4.h").is_file():
            raise AssertionError("Le produit ecr_arm_mxfp4 manque dans arm/mxfp4.h")
        DEST.mkdir(exist_ok=True, parents=True)
        obj, dll = DEST / "host.obj", DEST / "host.dll"
        compile_to(PROBE, obj, "x64", INC, "-DECRIN_TEST_ARM", "-I" + str(HERE / "tests/x64"))
        run(
            [
                *linker("link"),
                "/machine:X64",
                "/dll",
                "/noentry",
                "/nodefaultlib",
                "/timestamp:0",
                "/export:probe",
                "/out:" + str(dll),
                obj,
            ]
        )
        cls.dot = ctypes.CDLL(str(dll)).probe
        byte = np.ctypeslib.ndpointer(np.uint8, 1, flags="C_CONTIGUOUS")
        vec = np.ctypeslib.ndpointer(np.float32, 1, flags="C_CONTIGUOUS")
        cls.dot.argtypes = [byte, byte, vec, ctypes.c_uint32, ctypes.c_float]
        cls.dot.restype = ctypes.c_float

    def check(self, packed, scales, x, bias=0, random=False):
        self.assertEqual((packed.size * 2, scales.size * 32), (x.size, x.size))
        before = tuple(a.tobytes() for a in (packed, scales, x))
        expected = oracle(packed, scales, x, np.float32(bias))
        got = self.dot(packed, scales, x, x.size, bias)
        self.assertEqual(before, tuple(a.tobytes() for a in (packed, scales, x)))
        if math.isnan(expected):
            self.assertTrue(math.isnan(got))
        elif random:
            self.assertLessEqual(abs(got - expected), 3e-5 + 2e-6 * abs(expected))
            return abs(got - expected)
        else:
            with np.errstate(over="ignore"):
                self.assertEqual(got, float(np.float32(expected)))

    def test_order_and_bias(self):
        self.check(np.empty(0, "u1"), np.empty(0, "u1"), np.empty(0, "f4"), -1.75)
        packed = np.arange(16, dtype="u1")
        packed |= (15 - packed) << 4
        for x in np.eye(32, dtype="f4"):
            self.check(packed, np.array([127], "u1"), x, 1.25)
        self.check(
            np.tile(packed, 3), np.array([121, 127, 130], "u1"), np.arange(96, dtype="f4"), -2.5
        )

    def test_codes_and_scales(self):
        for lane in (0, 31):
            x = np.zeros(32, "f4")
            x[lane] = 1
            for code in range(16):
                packed = np.full(16, code << (4 * (lane % 2)), "u1")
                for exponent in range(256):
                    self.check(packed, np.array([exponent], "u1"), x)

    def test_scales_across_full_rows(self):
        # Chaque bloc vaut exactement 0,5 grâce à l'entrée inverse de l'échelle.
        index = np.arange(90)
        x = np.zeros((90, 32), "f4")
        packed = np.full(1440, 0x11, "u1")
        for start in (0, 90, 165):
            scales = (start + index).astype("u1")
            x[index, index % 32] = np.ldexp(1.0, 127 - scales.astype(int))
            self.check(packed, scales, x.ravel(), -44.75)

    def test_invalid_scale(self):
        for index in (0, 1, 45, 89):
            scales = np.full(90, 127, "u1")
            scales[index] = 255
            self.check(np.zeros(1440, "u1"), scales, np.ones(2880, "f4"), 7)

    def test_extremes(self):
        x = np.zeros(32, "f4")
        packed = np.zeros(16, "u1")
        for value, code, exponent in (
            (np.finfo("f4").max, 2, 0),
            (-np.finfo("f4").max, 1, 1),
            (np.finfo("f4").smallest_subnormal, 2, 254),
            (0, 7, 254),
            (0.25, 15, 254),
            (1, 7, 254),
            (math.nan, 2, 127),
        ):
            x[0], packed[0] = value, code
            self.check(packed, np.array([exponent], "u1"), x)

    def test_random(self):
        rng = np.random.default_rng(20270101)
        for n in (32, 64, 96, 2880):
            errors = []
            for _ in range(256):
                # Adresses non alignées sur 16 octets.
                packed = rng.integers(0, 256, n // 2 + 1, dtype="u1")[1:]
                scales = rng.integers(120, 128, n // 32 + 1, dtype="u1")[1:]
                x = rng.uniform(-0.5, 0.5, n + 1).astype("f4")[1:]
                errors.append(self.check(packed, scales, x, rng.normal(), random=True))
            print(f"{n} colonnes, {len(errors)} lignes, écart absolu max {max(errors):.9g}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
