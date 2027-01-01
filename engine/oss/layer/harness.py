"""Banc de couche isolée. Les matrices de projection sont synthétiques."""

import ctypes as c
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "split"))
from split_native import (
    BUILD,
    FULL,
    native,
    PROFILE_120B as PROFILE_120B,
    PTR,
    U32,
    U64,
    Blob,
    Request,
    expert_slots,
    shapes,
)


LAYER = 35
SLOTS = expert_slots(LAYER)
TABLE = tuple(shapes(FULL))
FIELDS = tuple((dtype, shape) for _, dtype, shape in (TABLE[i] for i in SLOTS))


def avx2_available():
    import platform

    if c.sizeof(PTR) != 8 or platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    if sys.platform == "win32":
        return bool(c.windll.kernel32.IsProcessorFeaturePresent(40))
    if sys.platform.startswith("linux"):
        try:
            flags = [
                set(line.split(":", 1)[1].split())
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("flags") and ":" in line
            ]
        except OSError:
            return False
        return bool(flags) and all({"avx", "avx2", "xsave"} <= f for f in flags)
    return False


def neon_available():
    import platform

    return sys.platform != "win32" and platform.machine().lower() in ("arm64", "aarch64")


def library(variant="scalar"):
    if variant not in ("scalar", "avx2", "neon", "avx2_pf", "neon_pf"):
        raise ValueError("Calcul inconnu")
    if variant.startswith("avx2") and not avx2_available():
        raise RuntimeError("Ce PC ne signale pas la disponibilité d’AVX2")
    if variant.startswith("neon") and not neon_available():
        raise RuntimeError("NEON requires native AArch64")
    # La DLL principale reste disponible pour la reconstruction.
    path = BUILD / "layer" / native("ecrin_oss" + ("" if variant == "scalar" else "_" + variant))
    data = (BUILD / path.name).read_bytes()
    path.parent.mkdir(exist_ok=True)
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)
    lib = c.CDLL(str(path))
    lib.oss_size.argtypes, lib.oss_size.restype = [U32, U32], U64
    lib.oss_expert_memory.argtypes, lib.oss_expert_memory.restype = [U32], U64
    lib.oss_experts.argtypes = [c.POINTER(Request), c.POINTER(Blob), U32, PTR, PTR, PTR, U64]
    lib.oss_experts.restype = c.c_int
    lib.oss_route.argtypes = [U32, U32, U32, PTR, U32, PTR, U32, PTR, PTR]
    lib.oss_route.restype = c.c_int
    lib.oss_craft_pack.argtypes = [PTR, PTR, U32, PTR, U64]
    lib.oss_craft_pack.restype = c.c_int
    lib.oss_craft_unpack.argtypes = [PTR, U64, PTR, U32]
    lib.oss_craft_unpack.restype = c.c_int
    return lib


def bf16(x):
    return (np.asarray(x, dtype="<f4").view("<u4") >> 16).astype("<u2")


def unpack(x):
    return (x.astype("<u4") << 16).view("<f4").astype(np.float64)


def inputs(shape, seed):
    rng = np.random.default_rng(seed)
    norm = rng.uniform(0.7, 1.3, shape.width).astype("<f4")
    w = bf16(rng.normal(0, 1 / np.sqrt(shape.width), (shape.experts, shape.width)))
    b = bf16(rng.uniform(-0.25, 0.25, shape.experts))
    x = rng.standard_normal((2, shape.width)).astype("<f4")
    return (norm, w, b), x


def oracle(weights, x, selected):
    scale, w, b = weights
    x = x.astype(np.float64)
    t = x * scale / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)
    scores = np.einsum("nd,ed->ne", t, unpack(w)) + unpack(b)
    ids = np.argsort(-scores, kind="stable")[:, :selected]
    logits = np.take_along_axis(scores, ids, axis=1)
    prob = np.exp(logits - logits[:, :1])
    return t, ids, prob / prob.sum(axis=1, keepdims=True)


def blobs(weights):
    return (Blob * 3)(*(Blob(w.ctypes.data, w.nbytes) for w in weights))
