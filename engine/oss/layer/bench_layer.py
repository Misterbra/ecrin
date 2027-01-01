"""Banc d’une couche MoE de taille 120B. Données artificielles, aucune connexion réseau."""

import argparse
import ctypes as c
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from harness import Blob, FIELDS, FULL, LAYER, PROFILE_120B, Request, blobs, inputs, library, oracle
from layer_reference import activation, project, synthetic_layer
from pipe_link import HEADER, REPLY, check_request

SEED = 7050 + LAYER
VECTOR = FULL.width * 4
REQUEST_BYTES = HEADER + VECTOR
RESPONSE_BYTES = REPLY.size + VECTOR
# Jeu fixe de deux entrées. Le calculateur n'instancie que les pages correspondantes.
RESIDENT = frozenset((9, 28, 37, 59, 63, 75, 77, 79))


def available(ids):
    return frozenset(map(int, np.asarray(ids).ravel()))


def read_vector(frame, offset):
    if len(frame) != offset + VECTOR:
        raise ValueError("Taille de trame incorrecte")
    v = np.frombuffer(frame, "<f4", offset=offset).copy()
    if not np.all(np.isfinite(v)):
        raise ValueError("Vecteur non fini")
    return v


def read_request(frame, pos, resident):
    vector = read_vector(frame, HEADER)
    job = Request.from_buffer_copy(frame)
    check_request(job, pos, LAYER, profile=PROFILE_120B)
    if not resident.issuperset(job.ids):
        raise ValueError("Expert non résident dans le banc")
    return job, vector


def read_reply(frame, pos):
    vector = read_vector(frame, REPLY.size)
    if REPLY.unpack_from(frame) != (pos, LAYER, 0):
        raise ValueError("Calcul refusé ou réponse hors séquence")
    return vector


def bind_compute(lib, fields):
    parts = (Blob * 6)(*(Blob(*field) for field in fields))
    scratch = c.create_string_buffer(lib.oss_expert_memory(PROFILE_120B))

    def compute(job, vector, result):
        # Protection supplémentaire avant l'accès aux tableaux virtuels clairsemés.
        if not RESIDENT.issuperset(job.ids):
            raise ValueError("Expert de test absent")
        code = lib.oss_experts(
            c.byref(job),
            parts,
            len(parts),
            vector.ctypes.data,
            result.ctypes.data,
            scratch,
            len(scratch),
        )
        if code:
            raise RuntimeError(f"Erreur de calcul {code}")

    return compute


def worker(variant):
    # Deux trames fixes, fin du tube exigée. Ni table de routage ni poids dans le flux.
    payload = sys.stdin.buffer.read(2 * REQUEST_BYTES + 1)
    if len(payload) != 2 * REQUEST_BYTES:
        raise ValueError("Nombre de trames incorrect")
    frames = [
        read_request(payload[p * REQUEST_BYTES : (p + 1) * REQUEST_BYTES], p, RESIDENT)
        for p in range(2)
    ]
    lib = library(variant)
    with synthetic_layer(FIELDS, RESIDENT) as (fields, _, _):
        compute = bind_compute(lib, fields)
        for pos, (job, vector) in enumerate(frames):
            result = np.empty_like(vector)
            compute(job, vector, result)
            sys.stdout.buffer.write(REPLY.pack(pos, LAYER, 0) + result.tobytes())


def exchange(jobs, vectors, variant):
    payload = b"".join(bytes(job) + v.tobytes() for job, v in zip(jobs, vectors, strict=True))
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).resolve()),
            "--worker",
            "--variant",
            variant,
        ],
        input=payload,
        stdout=subprocess.PIPE,
        timeout=120,
        check=True,
    )
    data = proc.stdout
    if len(data) != len(jobs) * RESPONSE_BYTES:
        raise ValueError("Réponse incomplète")
    results = [
        read_reply(data[p * RESPONSE_BYTES : (p + 1) * RESPONSE_BYTES], p) for p in range(len(jobs))
    ]
    return np.stack(results), len(payload) + len(data)


def summary(timings):
    return {
        "median": statistics.median(timings),
        "min": min(timings),
        "max": max(timings),
        "samples": timings,
    }


def evaluate(repeats=5, variant="scalar"):
    if type(repeats) is not int or not 1 <= repeats <= 100:
        raise ValueError("1 à 100 répétitions attendues")
    lib = library(variant)
    weights, x = inputs(FULL, SEED)
    norm64, ids, prob = oracle(weights, x, FULL.selected)
    table = blobs(weights)
    jobs = [Request() for _ in x]
    normalized = np.empty_like(x)

    def route(i):
        code = lib.oss_route(
            PROFILE_120B,
            LAYER,
            i,
            table,
            len(table),
            x[i].ctypes.data,
            FULL.width,
            normalized[i].ctypes.data,
            c.byref(jobs[i]),
        )
        if code:
            raise RuntimeError(f"Erreur de routage {code}")

    for i in range(len(jobs)):
        route(i)
    np.testing.assert_array_equal([job.ids[:] for job in jobs], ids)
    np.testing.assert_allclose([job.probability[:] for job in jobs], prob, rtol=0, atol=2e-6)
    np.testing.assert_allclose(normalized, norm64, rtol=2e-7, atol=1e-7)
    if available(ids) != RESIDENT:
        raise ValueError("Les données synthétiques ont changé")

    # Recevoir le résultat distant AVANT de matérialiser les experts locaux.
    remote, wire = exchange(jobs, normalized, variant)
    timings, router_times = [], []
    expected = np.zeros_like(norm64)
    with synthetic_layer(FIELDS, RESIDENT) as (fields, experts, committed):
        compute = bind_compute(lib, fields)
        output = np.empty_like(normalized)
        for rep in range(repeats + 1):
            for i, job in enumerate(jobs):
                t0 = time.perf_counter_ns()
                route(i)
                t1 = time.perf_counter_ns()
                compute(job, normalized[i], output[i])
                t2 = time.perf_counter_ns()
                if rep:
                    router_times.append((t1 - t0) / 1e6)
                    timings.append((t2 - t1) / 1e6)
                if output[i].tobytes() != remote[i].tobytes():
                    raise AssertionError("Écart binaire entre les deux processus")
        # Calcul FP64 depuis l'entrée brute, en dehors du chronométrage.
        for i, selected in enumerate(ids):
            for expert, coefficient in zip(selected, prob[i], strict=True):
                arrays = experts[int(expert)]
                z = project(norm64[i : i + 1], *arrays[:3])
                expected[i] += coefficient * project(activation(z), *arrays[3:])[0]
    diff = output - expected
    maximum = float(np.max(np.abs(diff)))
    relative = float(np.max(np.linalg.norm(diff, axis=1) / np.linalg.norm(expected, axis=1)))
    if not maximum < 1e-5 or not relative < 3e-6:
        raise AssertionError(f"Écart FP64 au-dessus du seuil {maximum} / {relative}")
    return dict(
        profile="OSS_120B",
        variant=variant,
        layer=LAYER,
        width=FULL.width,
        candidates=FULL.experts,
        routes=ids.tolist(),
        outputs_checked=int(output.size),
        learned_weights=False,
        local_remote_equal=True,
        max_abs=maximum,
        max_l2_relative=relative,
        committed_bytes=committed,
        wire_bytes=wire,
        expert_ms=summary(timings),
        router_ms=summary(router_times),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("scalar", "avx2", "neon"), default="scalar")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.worker:
        worker(args.variant)
    else:
        print(json.dumps(evaluate(args.repeats, args.variant), allow_nan=False, indent=2))
