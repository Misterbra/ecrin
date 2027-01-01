"""Replay C router choices with two expert cache policies, without a device.

The dual-timescale score and admission margin are adapted from Strata's
expert_heat.hpp. See LICENSES/strata.txt. This study uses exact top-4 routes,
one layer, no speculative positions, and full victim scans. Every miss is
charged as a weight read, including misses that bypass the cache.
"""

import argparse
import ctypes as c
import json

import numpy as np

from harness import FULL, LAYER, PROFILE_120B, Request, blobs, inputs, library

policies = ("lru", "heat")
EXPERT_BYTES = 13236480


def score(slow, fast, age):
    return slow * 2.0 ** (-age / 100.0) + 6.0 * fast * 2.0 ** (-age / 3.0)


def measure(rows, slots, policy):
    if type(slots) is not int or not 4 <= slots <= 128 or policy not in policies:
        raise ValueError("Choose lru or heat and 4 to 128 slots")
    last = [0] * 128
    slow, fast = [0.0] * 128, [0.0] * 128
    resident = set()
    hits = count = admitted = 0
    for step, row in enumerate(rows, 1):
        ids = tuple(row)
        if (
            len(ids) != 4
            or len(set(ids)) != 4
            or any(type(i) is not int or not 0 <= i < 128 for i in ids)
        ):
            raise ValueError("Each row needs four distinct expert IDs")
        # Score the whole request before any state change. Never evict readers
        # of the active group or count an admission as an immediate hit.
        count += len(ids)
        readers = set(ids)
        hits += len(readers & resident)
        for expert in ids:
            age = step - last[expert]
            slow[expert] = 1.0 + slow[expert] * 2.0 ** (-age / 100.0)
            fast[expert] = 1.0 + fast[expert] * 2.0 ** (-age / 3.0)
            last[expert] = step

        def rank(i):
            return last[i] if policy == "lru" else score(slow[i], fast[i], step - last[i])

        for expert in ids:
            if expert in resident:
                continue
            if len(resident) == slots:
                victim = min(resident - readers, key=lambda i: (rank(i), i))
                if policy == "heat" and rank(expert) <= 1.25 * rank(victim):
                    continue
                resident.remove(victim)
            resident.add(expert)
            admitted += 1
    if not count:
        raise ValueError("Empty route trace")
    return dict(
        policy=policy,
        slots=slots,
        selections=count,
        hits=hits,
        misses=count - hits,
        admissions=admitted,
        peak_resident=len(resident),
        hit_rate=hits / count,
        miss_weight_bytes=(count - hits) * EXPERT_BYTES,
        device_measured=False,
    )


def trace(kind, steps):
    """Call the production-shaped C route function with synthetic clusters."""
    if (
        kind not in ("random", "clustered", "shift")
        or type(steps) is not int
        or not 1 <= steps <= 8192
    ):
        raise ValueError("Unknown trace or length outside 1..8192")
    lib = library()
    weights, _ = inputs(FULL, 7050 + LAYER)
    table = blobs(weights)
    rng = np.random.default_rng(42)
    centers = rng.standard_normal((8, FULL.width))
    job = Request()
    out = np.empty(FULL.width, dtype="<f4")
    rows = []
    for pos in range(steps):
        x = rng.standard_normal(FULL.width)
        if kind != "random":
            cluster = rng.integers(0, 4)
            if kind == "shift" and pos >= steps // 2:
                cluster += 4
            x = centers[cluster] + 0.25 * x
        x = x.astype("<f4")
        rc = lib.oss_route(
            PROFILE_120B,
            LAYER,
            pos,
            table,
            len(table),
            x.ctypes.data,
            x.size,
            out.ctypes.data,
            c.byref(job),
        )
        if rc:
            raise RuntimeError(f"Router failed with status {rc}")
        rows.append(tuple(job.ids))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--slots", type=int, default=16)
    args = parser.parse_args()
    output = {"learned_weights": False, "device_measured": False}
    for kind in ("random", "clustered", "shift"):
        routes = trace(kind, args.steps)
        output[kind] = [measure(routes, args.slots, p) for p in policies]
    print(json.dumps(output, indent=2, allow_nan=False))
