"""Chronomètre deux chemins MXFP4 du moteur C sur les mêmes experts synthétiques."""

import argparse
import ctypes as c
import json
import platform
import sys
import time

import numpy as np

from harness import FIELDS, FULL, LAYER, PROFILE_120B, Request, blobs, inputs, library, oracle
from layer_reference import synthetic_layer
from bench_layer import (
    RESIDENT,
    REQUEST_BYTES,
    RESPONSE_BYTES,
    SEED,
    available,
    bind_compute,
    summary,
)


def traffic():
    """Compte des octets de tenseurs, sans prédire les accès DRAM ni le débit."""
    lib = library()
    slots = [lib.oss_size(PROFILE_120B, 3 + i) for i in range(15)]
    experts = sum(slots[9:]) * FULL.selected // FULL.experts
    return dict(
        active_expert_bytes=experts,
        expert_bytes_per_token=experts * FULL.layers,
        dense_layer_bytes=sum(slots[:9]),
        prediction_head_bytes=lib.oss_size(PROFILE_120B, 2),
        request_reply_bytes=REQUEST_BYTES + RESPONSE_BYTES,
    )


def compare(repeats=12, variant="avx2", prefetch=False):
    if variant not in ("avx2", "neon"):
        raise ValueError("Select avx2 or neon")
    if type(repeats) is not int or not 1 <= repeats <= 100:
        raise ValueError("Nombre de répétitions hors limites")
    first, second = (variant, variant + "_pf") if prefetch else ("scalar", variant)
    libs = {kind: library(kind) for kind in (first, second)}
    router = library("scalar")
    weights, x = inputs(FULL, SEED)
    parts = blobs(weights)
    norm, ids, prob = oracle(weights, x, FULL.selected)
    if available(ids) != RESIDENT:
        raise ValueError("Les données synthétiques ont changé")
    jobs = [Request() for _ in x]
    normalized = np.empty_like(x)
    for i, vector in enumerate(x):
        rc = router.oss_route(
            PROFILE_120B,
            LAYER,
            i,
            parts,
            len(parts),
            vector.ctypes.data,
            FULL.width,
            normalized[i].ctypes.data,
            c.byref(jobs[i]),
        )
        if rc:
            raise RuntimeError(f"Routage refusé {rc}")
    np.testing.assert_array_equal([job.ids[:] for job in jobs], ids)
    np.testing.assert_allclose([job.probability[:] for job in jobs], prob, rtol=0, atol=2e-6)
    np.testing.assert_allclose(normalized, norm, rtol=2e-7, atol=1e-7)

    results = {kind: np.empty_like(x) for kind in libs}
    saved = {key: np.empty_like(x) for key in libs}
    samples = {kind: [] for kind in libs}
    with synthetic_layer(FIELDS, RESIDENT) as (fields, _, _):
        operations = {key: bind_compute(dll, fields) for key, dll in libs.items()}
        # Deux tours de chauffe. Inverser le passage à chaque répétition donne
        # à chaque voie les deux positions, sur les mêmes pages de mémoire.
        for rep in range(-2, repeats):
            for i, job in enumerate(jobs):
                keys = (first, second) if (rep + i) % 2 == 0 else (second, first)
                for key in keys:
                    call, value, out = operations[key], normalized[i], results[key][i]
                    start = time.perf_counter_ns()
                    call(job, value, out)
                    elapsed = time.perf_counter_ns() - start
                    if rep >= 0:
                        samples[key].append(elapsed / 1e6)
                if rep == -2:
                    for key in keys:
                        saved[key][i] = results[key][i]
                else:
                    for key in keys:
                        if results[key][i].tobytes() != saved[key][i].tobytes():
                            raise AssertionError("Résultat non reproductible")
    bit_exact = results[first].tobytes() == results[second].tobytes()
    if prefetch and not bit_exact:
        raise AssertionError("A memory hint changed the output bits")
    baseline = results[first].astype(np.float64)
    error = baseline - results[second]
    maximum = float(np.max(np.abs(error)))
    relative = float(np.max(np.linalg.norm(error, axis=1) / np.linalg.norm(baseline, axis=1)))
    if not maximum < 1e-5 or not relative < 3e-6:
        raise AssertionError(f"Écart entre variantes {maximum} / {relative}")
    report = {key: summary(seq) for key, seq in samples.items()}
    processor = platform.machine()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as cpukey:
            processor = winreg.QueryValueEx(cpukey, "ProcessorNameString")[0].strip()
    report.update(
        processor=processor,
        system=platform.system(),
        repetitions=repeats,
        seed=SEED,
        warmup_rounds=2,
        routes=ids.tolist(),
        max_abs_between=maximum,
        max_l2_between=relative,
        reference=first,
        candidate=second,
        bit_exact=bit_exact,
        speedup=report[first]["median"] / report[second]["median"],
        units="ms per expert group",
        learned_weights=False,
        scope="one MoE layer, no routing or I/O",
        traffic=traffic(),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--variant", choices=("avx2", "neon"), default="avx2")
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="Compare the same SIMD kernel with and without row prefetch.",
    )
    opts = parser.parse_args()
    print(json.dumps(compare(opts.repeats, opts.variant, opts.prefetch), allow_nan=False, indent=2))
