"""Liaison locale au moteur Écrin et génération indépendante des parts MINI."""

import ctypes as c
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dylib import BUILD, native  # noqa: E402

sys.path.insert(0, str(HERE.parent / "tests"))
from oracle import TINY, FULL as FULL, shapes  # noqa: E402

MINI, PROFILE_120B = 1, 2
TABLE = tuple(shapes(TINY))
PTR, U32, U64 = c.c_void_p, c.c_uint32, c.c_uint64
Vector = c.c_float * TINY.width


class Request(c.Structure):
    _fields_ = [
        (name, U32) for name in ("profile", "layer", "position", "width", "experts", "selected")
    ]
    _fields_ += [("ids", U32 * 4), ("probability", c.c_float * 4)]


class Blob(c.Structure):
    _fields_ = [("data", PTR), ("size", U64)]


Callback = c.CFUNCTYPE(c.c_int, PTR, c.POINTER(Request), PTR, PTR)


class Link(c.Structure):
    _fields_ = [("layers", U64), ("user", PTR), ("execute", Callback)]


def library(*, stage=False):
    """Le parent copie la DLL de développement avant tout chargement."""
    if sys.byteorder != "little" or c.sizeof(PTR) != 8 or c.sizeof(Request) != 56:
        raise RuntimeError("Le banc attend l’ABI 64 bits little-endian")
    path = BUILD / "split" / native("ecrin_oss")
    if stage:
        data = (BUILD / path.name).read_bytes()
        path.parent.mkdir(exist_ok=True)
        if not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)
    dll = c.CDLL(str(path))
    opening = [PTR, U64, U32, U32, c.POINTER(Blob), U32]
    for name, args, rest in (
        ("oss_size", [U32, U32], U64),
        ("oss_weights", [U32], U64),
        ("oss_memory", [U32, U32], U64),
        ("oss_expert_memory", [U32], U64),
        ("oss_open", opening, c.c_int),
        ("oss_open_split", opening + [U64], c.c_int),
        ("oss_step", [PTR, U32], c.c_int),
        ("oss_step_split", [PTR, U32, c.POINTER(Link)], c.c_int),
        ("oss_experts", [c.POINTER(Request), c.POINTER(Blob), U32, PTR, PTR, PTR, U64], c.c_int),
        ("oss_position", [PTR], U32),
        ("oss_reset", [PTR], c.c_int),
        ("oss_logits", [PTR], PTR),
        ("oss_routes", [PTR], PTR),
    ):
        func = getattr(dll, name)
        func.argtypes, func.restype = args, rest
    return dll


def layers(mask):
    if not 0 < mask < 1 << TINY.layers:
        raise ValueError("Le banc demande au moins une des quatre couches MINI")
    return tuple(i for i in range(TINY.layers) if mask & (1 << i))


def expert_slots(layer):
    start = 3 + 15 * layer + 9
    return range(start, start + 6)


def tensors(seed, mask, worker):
    """Retrouve la suite de oracle.sample sans construire le complément."""
    remote = {slot for layer in layers(mask) for slot in expert_slots(layer)}
    rng = np.random.Generator(np.random.PCG64(seed))
    result = {}
    for slot, (name, dtype, shape) in enumerate(TABLE):
        if (slot in remote) != worker:
            # Un uniforme f64 consomme un mot. Les entiers U8 du témoin ont
            # 4 ou 256 valeurs et occupent exactement huit tirages par mot.
            n = math.prod(shape)
            if dtype == "U8":
                if n % 8:
                    raise ValueError("La suite MINI devrait être alignée sur 8 tirages")
                n //= 8
            rng.bit_generator.advance(n)
            continue
        if dtype == "F32":
            data = rng.uniform(0.9, 1.1, shape).astype("<f4")
        elif dtype == "U8":
            lo, hi = (120, 124) if name.endswith("scales") else (0, 256)
            data = rng.integers(lo, hi, shape, dtype=np.uint8)
        else:
            width = 0.35 if name.endswith(("weight", "sinks")) else 0.12
            bits = rng.uniform(-width, width, shape).astype("<f4").view("<u4")
            data = (bits >> 16).astype("<u2")
        data.flags.writeable = False
        result[name] = data
    return result


def descriptors(weights, slots=range(len(TABLE))):
    """Le dictionnaire de l'appelant garde les tableaux vivants."""
    blobs = (Blob * len(slots))()
    for i, slot in enumerate(slots):
        tensor = weights.get(TABLE[slot][0])
        if tensor is not None:
            blobs[i] = Blob(tensor.ctypes.data, tensor.nbytes)
    return blobs


def inventory(weights):
    # Les 63 emplacements MINI tiennent dans un seul masque de 64 bits.
    slots = sum(1 << i for i, (name, _, _) in enumerate(TABLE) if name in weights)
    return slots, sum(t.nbytes for t in weights.values())
