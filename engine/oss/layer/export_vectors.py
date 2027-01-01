"""Construit un essai d'experts portable et sans poids appris depuis le moteur C."""

import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np

from bench_layer import RESIDENT, SEED, bind_compute
from fixture import ACTIVE, FILES, hashes, reference
from harness import FIELDS, FULL, LAYER, PROFILE_120B, Request, blobs, inputs, library, oracle
from layer_reference import synthetic_layer

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "output" / "Ecrin-experts-v1.zip"


def case(lib, job, x, ids, experts, compute):
    buffer = c.create_string_buffer(6032)
    if lib.oss_craft_pack(c.byref(job), x.ctypes.data, x.size, buffer, len(buffer)):
        raise ValueError("Échec du conditionnement des entrées")
    data = buffer.raw
    probs = np.zeros(128, dtype="<f4")
    probs[ids] = job.probability[:]
    packed = (x.astype("<f2"), ids.astype("<i4"), probs.astype("<f2"))
    if data != b"".join(v.tobytes() for v in packed):
        raise ValueError("Entrées différentes de NumPy")
    # Le moteur C reçoit la requête validée en F32. L'oracle de la carte
    # commence après la conversion. Il ne corrige pas la somme des poids FP16.
    result = np.empty_like(x)
    compute(job, x, result)
    base, rounded = reference(experts, x, ids, probs), reference(experts, *packed)
    expected = rounded.astype("<f2")
    result32 = np.empty_like(x)
    if lib.oss_craft_unpack(expected.ctypes.data, expected.nbytes, result32.ctypes.data, x.size):
        raise ValueError("Sortie hors plage")
    np.testing.assert_array_equal(result32, expected.astype("<f4"))
    delta = result32 - base
    stats = dict(
        ids=ids.tolist(),
        c_vs_fp64_max_abs=float(np.max(np.abs(result - base))),
        io_rounding_max_abs=float(np.max(np.abs(delta))),
        io_rounding_l2_relative=float(np.linalg.norm(delta) / np.linalg.norm(base)),
        probability_sum_fp16=float(packed[2].sum(dtype=np.float64)),
    )
    if not stats["c_vs_fp64_max_abs"] < 1e-5:
        raise ValueError("Écart excessif entre le calcul C et l’oracle")
    return stats, (data[:5760], data[5760:5776], data[5776:], expected.tobytes())


def build(path=DEST):
    lib = library()
    weights, x = inputs(FULL, SEED)
    parts = blobs(weights)
    norm, ids, prob = oracle(weights, x, FULL.selected)
    if frozenset(ids.ravel()) != RESIDENT or set(ACTIVE) != RESIDENT:
        raise ValueError("Experts synthétiques incohérents")
    files = {}
    manifest = dict(
        version="ecrin-fixture-1",
        layer=LAYER,
        width=FULL.width,
        candidates=128,
        selected=4,
        learned_weights=False,
        device_measured=False,
        routing_seed=SEED,
        weight_seed=20270101,
        numpy=np.__version__,
        byte_order="little",
        cases=[],
    )
    with synthetic_layer(FIELDS, RESIDENT) as (fields, experts, _):
        compute = bind_compute(lib, fields)
        manifest["weight_sha256"] = hashes(experts)
        for i, vector in enumerate(x):
            job, out = Request(), np.empty_like(vector)
            if lib.oss_route(
                PROFILE_120B,
                LAYER,
                i,
                parts,
                len(parts),
                vector.ctypes.data,
                FULL.width,
                out.ctypes.data,
                c.byref(job),
            ):
                raise ValueError("Routage refusé")
            np.testing.assert_array_equal(ids[i], job.ids[:])
            np.testing.assert_allclose(out, norm[i], rtol=2e-7, atol=1e-7)
            np.testing.assert_allclose(job.probability[:], prob[i], rtol=0, atol=2e-6)
            stats, data = case(lib, job, out, ids[i], experts, compute)
            manifest["cases"].append(stats)
            files.update({f"{i}.{key}": val for key, val in zip(FILES, data, strict=True)})
    manifest["sha256"] = {name: sha256(value).hexdigest() for name, value in files.items()}
    files["manifest.json"] = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    for source in (
        HERE / "fixture.py",
        HERE / "layer_reference.py",
        HERE.parent / "craft" / "PROTOCOL.md",
    ):
        files[source.name] = source.read_text(encoding="utf-8").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for name, content in sorted(files.items()):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system, entry.external_attr = 3, 0o100644 << 16
            archive.writestr(entry, content)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build()["cases"], allow_nan=False, indent=2))
