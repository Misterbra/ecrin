"""Banc local MINI à deux processus, puis arbitrage sans processus de calcul."""

import argparse
import ctypes as c
import json
import os

import numpy as np

import pipe_link
from split_native import (
    Callback,
    FULL,
    Link,
    MINI,
    PROFILE_120B,
    TABLE,
    TINY,
    descriptors,
    expert_slots,
    inventory,
    library,
    tensors,
)
from oracle import assess, sample

PROMPT = (1, 2, 3)
STEPS = 14


class LinkFailure(RuntimeError):
    def __init__(self, rc, invalidated, detail):
        super().__init__(f"Pas refusé ({rc}), session invalidée={invalidated}, {detail}")
        self.rc, self.invalidated = rc, invalidated


def snapshot(dll, arena, position):
    logits, routes = dll.oss_logits(arena), dll.oss_routes(arena)
    if dll.oss_position(arena) != position + 1 or not logits or not routes:
        raise AssertionError(f"État illisible après le pas {position}")
    return (
        c.string_at(logits, 4 * TINY.vocab),
        c.string_at(routes, 4 * TINY.layers * TINY.selected),
    )


def decode(dll, mask, seed, peer):
    """Seuls les nombres et les copies des résultats quittent cette fonction."""
    weights = tensors(seed, mask, False)
    slots, size = inventory(weights)
    if (
        peer.slots & slots
        or (peer.slots | slots) != (1 << len(TABLE)) - 1
        or peer.weights + size != dll.oss_weights(MINI)
    ):
        raise ValueError("Répartition incomplète ou dupliquée")
    parts = descriptors(weights)
    arena = c.create_string_buffer(dll.oss_memory(MINI, STEPS))
    rc = dll.oss_open_split(arena, len(arena), MINI, STEPS, parts, len(parts), mask)
    if rc:
        raise RuntimeError(f"Ouverture répartie refusée ({rc})")
    link = Link(mask, None, Callback(peer.exchange))
    scores, tokens, inputs = [], [], []
    for pos in range(STEPS):
        token = PROMPT[pos] if pos < len(PROMPT) else tokens[-1]
        inputs.append(token)
        best = dll.oss_step_split(arena, token, c.byref(link))
        if best < 0:
            poisoned = (
                not dll.oss_logits(arena)
                and not dll.oss_routes(arena)
                and dll.oss_position(arena) == 0
                and dll.oss_reset(arena) < 0
                and dll.oss_step_split(arena, token, c.byref(link)) < 0
            )
            raise LinkFailure(best, poisoned, peer.error)
        if peer.calls != (pos + 1) * mask.bit_count():
            raise AssertionError("Nombre de groupes d’experts incorrect")
        scores.append(snapshot(dll, arena, pos))
        tokens.append(best)
    sent = peer.request_bytes - peer.calls * pipe_link.HEADER
    received = peer.response_bytes - peer.calls * pipe_link.REPLY.size
    exchanged = peer.request_bytes + peer.response_bytes
    report = dict(
        mask=mask,
        inputs=inputs,
        tokens=tokens,
        host_pid=os.getpid(),
        worker_pid=peer.process.pid,
        host_slots=slots.bit_count(),
        worker_slots=peer.slots.bit_count(),
        host_weights=size,
        worker_weights=peer.weights,
        host_arena=len(arena),
        worker_scratch=dll.oss_expert_memory(MINI),
        calls=peer.calls,
        request_vector_bytes=sent,
        response_vector_bytes=received,
        vector_bytes=sent + received,
        exchange_bytes=exchanged,
        request_bytes=peer.request_bytes,
        response_bytes=peer.response_bytes,
        startup_bytes=pipe_link.HELLO.size,
        wire_bytes=exchanged + pipe_link.HELLO.size,
    )
    return report, scores


def verify(dll, mask=7, seed=966):
    with pipe_link.connect(mask, seed) as peer:
        report, scores = decode(dll, mask, seed, peer)

    # Le fils est terminé et les tableaux de decode libérés. Seulement ici,
    # construire l’intégralité du témoin pour deux références différentes.
    weights = sample(seed)
    parts = descriptors(weights)
    arena = c.create_string_buffer(dll.oss_memory(MINI, STEPS))
    if dll.oss_open(arena, len(arena), MINI, STEPS, parts, len(parts)):
        raise RuntimeError("Ouverture de l’arbitre refusée")
    for pos, token in enumerate(report["inputs"]):
        best = dll.oss_step(arena, token)
        if best != report["tokens"][pos] or snapshot(dll, arena, pos) != scores[pos]:
            raise AssertionError(f"Écart binaire avec oss_step à la position {pos}")

    reference, routes = assess(weights, report["inputs"])
    got = np.frombuffer(b"".join(row[0] for row in scores), "<f4").reshape(reference.shape)
    ids = np.frombuffer(b"".join(row[1] for row in scores), "<u4").reshape(routes.shape)
    np.testing.assert_array_equal(report["tokens"], reference.argmax(axis=-1))
    np.testing.assert_array_equal(ids, routes)
    np.testing.assert_allclose(got, reference, rtol=2e-5, atol=5e-5, equal_nan=False)
    report.update(
        tokens_checked=len(scores),
        logits_checked=got.size,
        routes_checked=ids.size,
        max_abs_fp64=float(np.max(np.abs(got - reference))),
    )
    return report


def projection(dll):
    """Extrapolation statique. Aucune allocation de modèle ni de cache 120B."""
    remote, context = 27, 4096
    weights = sum(
        dll.oss_size(PROFILE_120B, slot) for layer in range(remote) for slot in expert_slots(layer)
    )
    vector = FULL.width * 4
    outgoing = remote * (vector + pipe_link.HEADER)
    incoming = remote * (vector + pipe_link.REPLY.size)
    return dict(
        host_weights=dll.oss_weights(PROFILE_120B) - weights,
        worker_weights=weights,
        host_context=context,
        host_arena=dll.oss_memory(PROFILE_120B, context),
        worker_scratch=dll.oss_expert_memory(PROFILE_120B),
        calls_per_token=remote,
        vector_bytes_per_token=remote * 2 * vector,
        request_bytes_per_token=outgoing,
        response_bytes_per_token=incoming,
        wire_bytes_per_token=outgoing + incoming,
    )


def sweep(dll):
    seeds = (966, 21, 591)
    masks = range(1, 1 << TINY.layers)
    rows = [verify(dll, mask, seed) for seed in seeds for mask in masks]
    totals = {
        name: sum(row[name] for row in rows)
        for name in ("tokens_checked", "routes_checked", "logits_checked", "calls", "wire_bytes")
    }
    return dict(
        seeds=seeds,
        masks_per_seed=len(masks),
        runs=len(rows),
        **totals,
        max_abs_fp64=max(row["max_abs_fp64"] for row in rows),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--mask",
        type=lambda s: int(s, 0),
        choices=range(1, 16),
        default=7,
        help="couches MINI déléguées, bit 0 pour la première couche",
    )
    mode.add_argument("--all", action="store_true", help="essayer les 15 masques avec 3 graines")
    args = cli.parse_args()
    dll = library(stage=True)
    print(
        json.dumps(
            {
                "mini_verifie": sweep(dll) if args.all else verify(dll, args.mask),
                "projection_120b_non_executee": projection(dll),
            },
            indent=2,
        )
    )
