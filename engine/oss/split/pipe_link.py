"""Deux tubes anonymes, une seule requête en vol, taille fixe MINI."""

from contextlib import contextmanager
import ctypes as c
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading

from split_native import (
    FULL,
    MINI,
    PROFILE_120B,
    Request,
    TINY,
    Vector,
    descriptors,
    expert_slots,
    inventory,
    layers,
    library,
    tensors,
)

HELLO = struct.Struct("<4sIQQQ")  # version MINI, PID, graine, inventaire et taille
REPLY = struct.Struct("<IIi")  # position, couche, code de retour
HEADER = c.sizeof(Request)
VECTOR = c.sizeof(Vector)
FAULTS = ("ok", "stop", "partial", "status", "echo", "nan", "stall")


def read_exact(stream, n, *, allow_end=False):
    data = bytearray()
    while len(data) < n:
        part = stream.read(n - len(data))
        if not part:
            if allow_end and not data:
                return None
            raise EOFError(f"Trame incomplète ({len(data)}/{n})")
        data.extend(part)
    return bytes(data)


def check_request(req, position, layer, *, profile=MINI):
    if profile not in (MINI, PROFILE_120B):
        raise ValueError("Profil inconnu")
    shape = TINY if profile == MINI else FULL
    if (req.profile, req.position, req.layer, req.width, req.experts, req.selected) != (
        profile,
        position,
        layer,
        shape.width,
        shape.experts,
        shape.selected,
    ):
        raise ValueError("Géométrie ou ordre de requête incorrect")
    ids = req.ids[: shape.selected]
    prob = req.probability[: shape.selected]
    if (
        len(set(ids)) != shape.selected
        or max(ids) >= shape.experts
        or any(req.ids[shape.selected :])
        or any(req.probability[shape.selected :])
        or not all(0 <= p <= 1 for p in prob)
        or abs(sum(prob) - 1) > 2e-6
        or any(a < b for a, b in zip(prob, prob[1:]))
    ):
        raise ValueError("Sélection d’experts invalide")


def worker(mask, seed, fault):
    """Le fils n’ouvre aucune session. Il ne dispose que des six tableaux par groupe."""
    if fault not in FAULTS:
        return 2
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    dll = library()
    weights = tensors(seed, mask, True)
    tables = {i: descriptors(weights, expert_slots(i)) for i in layers(mask)}
    scratch = c.create_string_buffer(dll.oss_expert_memory(MINI))
    outgoing.write(HELLO.pack(b"EM02", os.getpid(), seed, *inventory(weights)))
    outgoing.flush()
    for pos in range(TINY.capacity):
        for layer, parts in tables.items():
            body = read_exact(incoming, HEADER + VECTOR, allow_end=True)
            if body is None:
                return 0
            req = Request.from_buffer_copy(body)
            check_request(req, pos, layer)
            x, y = Vector.from_buffer_copy(body, HEADER), Vector()
            # Les tests de panne laissent réussir toute la première position.
            action = fault if pos == 1 else "ok"
            if action == "stop":
                return 0
            if action == "stall":
                incoming.read(1)  # La limite de temps de l’hôte doit intervenir.
                return 0
            count = 5 if action == "status" else len(parts)
            rc = dll.oss_experts(c.byref(req), parts, count, x, y, scratch, len(scratch))
            if action == "nan":
                y[0] = math.nan
            echo = REPLY.pack(pos, layer ^ (action == "echo"), rc)
            outgoing.write(echo if action == "partial" else echo + bytes(y))
            outgoing.flush()
            if action != "ok" or rc:
                return 0
    return 0


class Peer:
    """Fonction de rappel synchrone passée au moteur par l’hôte."""

    def __init__(self, process, mask, seed):
        self.process = process
        self.layers = layers(mask)
        self.calls = self.request_bytes = self.response_bytes = 0
        self.error = None
        hello = read_exact(process.stdout, HELLO.size)
        tag, pid, remote_seed, self.slots, self.weights = HELLO.unpack(hello)
        if tag != b"EM02" or remote_seed != seed or pid != process.pid or pid == os.getpid():
            raise ValueError("Calculateur non reconnu")

    def exchange(self, user, request, src, dst):
        try:
            if self.error:
                return 1
            if not request or not src or not dst:
                raise ValueError("Pointeur de requête ou de vecteur absent")
            pos, order = divmod(self.calls, len(self.layers))
            layer = self.layers[order]
            check_request(request.contents, pos, layer)
            data = c.string_at(request, HEADER) + c.string_at(src, VECTOR)
            sent = self.process.stdin.write(data)
            self.process.stdin.flush()
            if sent != len(data):
                raise OSError("Écriture incomplète")
            self.request_bytes += sent
            reply = read_exact(self.process.stdout, REPLY.size + VECTOR)
            self.response_bytes += len(reply)
            got_pos, got_layer, rc = REPLY.unpack_from(reply)
            if (got_pos, got_layer) != (pos, layer) or rc:
                raise ValueError(f"Réponse invalide ({got_pos}, {got_layer}, {rc})")
            vec = Vector.from_buffer_copy(reply, REPLY.size)
            if not all(map(math.isfinite, vec)):
                raise ValueError("Valeur non finie")
            c.memmove(dst, vec, VECTOR)
            self.calls += 1
            return 0
        except BaseException as exc:
            # Une exception ne doit jamais traverser la frontière ctypes.
            self.error = f"{type(exc).__name__} {exc}"
            return 1


@contextmanager
def connect(mask, seed, *, fault="ok"):
    layers(mask)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Identifiant MINI hors limites")
    if fault not in FAULTS:
        raise ValueError("Mode de test inconnu")
    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        str(mask),
        str(seed),
        fault,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        # Borne également les lectures bloquantes des tubes Windows. La fin du
        # fils ferme son extrémité et réveille la lecture même en pleine trame.
        deadline = threading.Timer(15, proc.kill)
        deadline.start()
        try:
            peer = Peer(proc, mask, seed)
            if fault == "stall":
                deadline.cancel()
                deadline.join()
                deadline = threading.Timer(1, proc.kill)
                deadline.start()
            yield peer
            proc.stdin.close()  # EOF ordinaire, sans trame de poids ni de fin.
            if proc.wait(timeout=2) and not peer.error:
                raise RuntimeError("Échec du processus de calcul")
        finally:
            deadline.cancel()
            deadline.join()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)


if __name__ == "__main__":
    raise SystemExit(worker(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]))
