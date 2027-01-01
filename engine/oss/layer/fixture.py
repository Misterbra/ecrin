"""Portable offline check for Ecrin expert fixtures. Requires Python 3.11 and NumPy."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from layer_reference import activation, fill_tensor, project

ACTIVE = (9, 28, 37, 59, 63, 75, 77, 79)
FILES = ("hidden.f16", "ids.i32", "prob.f16", "expected.f16")
WEIGHT_FIELDS = (
    ("gate_up.blocks", "u1", (5760, 90, 16)),
    ("gate_up.scales", "u1", (5760, 90)),
    ("gate_up.bias", "<u2", (5760,)),
    ("down.blocks", "u1", (2880, 90, 16)),
    ("down.scales", "u1", (2880, 90)),
    ("down.bias", "<u2", (2880,)),
)


def generate_weights():
    """Generate only the eight experts used in these two cases, in ~106 MB of RAM."""
    rng = np.random.Generator(np.random.PCG64(20270101))
    experts = {e: [] for e in ACTIVE}
    for _, dtype, shape in WEIGHT_FIELDS:
        for values in experts.values():
            values.append(fill_tensor(np.empty(shape, dtype=dtype), rng))
    return experts


def hashes(experts):
    return {
        f"{e}.{field}": sha256(x).hexdigest()
        for e in ACTIVE
        for (field, _, _), x in zip(WEIGHT_FIELDS, experts[e], strict=True)
    }


def reference(experts, x, ids, prob):
    """No post-processing or renormalization. prob is indexed by global expert ID."""
    result = np.zeros(2880, dtype=np.float64)
    for expert in ids:
        weights = experts[int(expert)]
        gate_up = project(x.astype(np.float64)[None, :], *weights[:3])
        result += float(prob[expert]) * project(activation(gate_up), *weights[3:])[0]
    return result


def read(path, dtype, n):
    size = np.dtype(dtype).itemsize * n
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) != size:
        raise ValueError(f"Bad byte count for {path.name}")
    value = np.frombuffer(raw, dtype)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"Nonfinite {path.name}")
    return value


def read_case(root, i):
    x = read(root / f"{i}.hidden.f16", "<f2", 2880)
    ids = read(root / f"{i}.ids.i32", "<i4", 4)
    prob = read(root / f"{i}.prob.f16", "<f2", 128)
    if (
        len(set(ids)) != 4
        or not set(ids).issubset(ACTIVE)
        or set(np.flatnonzero(prob)) != set(ids)
        or np.any(prob < 0.0)
        or abs(float(prob.sum(dtype=np.float64)) - 1.0) > 0.0005
    ):
        raise ValueError("Invalid fixture route")
    return x, ids, prob


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != "ecrin-fixture-1" or manifest["learned_weights"] is not False:
        raise ValueError("Unknown fixture")
    for i in range(2):
        for suffix, size in zip(FILES, (5760, 16, 256, 5760), strict=True):
            name = f"{i}.{suffix}"
            with (root / name).open("rb") as f:
                raw = f.read(size + 1)
            if len(raw) != size or sha256(raw).hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Size or SHA-256 mismatch for {name}")
        read_case(root, i)
    return manifest


def replay(root):
    manifest = verify(root)
    experts = generate_weights()
    if hashes(experts) != manifest["weight_sha256"]:
        raise ValueError("Weight SHA-256 mismatch. Use the recorded NumPy version.")
    for i in range(2):
        value = reference(experts, *read_case(root, i)).astype("<f2")
        if value.tobytes() != (root / f"{i}.expected.f16").read_bytes():
            raise ValueError(f"Different FP16 reference for case {i}")
    return {"experts": len(experts), "replayed": 5760, "device_measured": False}


def compare(root, outputs, max_abs, max_l2):
    if not all(math.isfinite(t) and t >= 0.0 for t in (max_abs, max_l2)):
        raise ValueError("Specify finite, nonnegative error limits")
    verify(root)
    cases = []
    for i in range(2):
        ref = read(root / f"{i}.expected.f16", "<f2", 2880).astype(np.float64)
        out = read(outputs / f"{i}.out.f16", "<f2", 2880).astype(np.float64)
        diff = out - ref
        a = float(np.max(np.abs(diff)))
        b = float(np.linalg.norm(diff) / np.linalg.norm(ref))
        cases.append(
            {
                "case": i,
                "max_abs": a,
                "l2_relative": b,
                "within_limits": a <= max_abs and b <= max_l2,
            }
        )
    return {
        "cases": cases,
        "max_abs": max_abs,
        "max_l2": max_l2,
        "within_limits": all(item["within_limits"] for item in cases),
        "device_provenance": "not established by the comparison",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--outputs", type=Path)
    parser.add_argument("--max-abs", type=float)
    parser.add_argument("--max-l2", type=float)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    if args.replay:
        report = replay(base)
    else:
        if args.max_abs is None or args.max_l2 is None:
            parser.error("--outputs requires --max-abs and --max-l2")
        report = compare(base, args.outputs, args.max_abs, args.max_l2)
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(0 if args.replay or report["within_limits"] else 1)
