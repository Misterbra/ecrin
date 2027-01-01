"""Passerelle pour les morceaux d'octets déjà séparés. Aucune entrée-sortie réseau."""

import ctypes as c
from itertools import accumulate, islice
from ..dylib import BUILD, native

DLL = BUILD / "text" / native("ecrin_text")
MAX_BYTES = 2 * 1024 * 1024
MAX_IDS = 131072


def freeze_ids(ids):
    """Copie bornée avant validation. Un élément de plus permet de refuser un dépassement."""
    return ids if type(ids) is tuple else tuple(islice(ids, MAX_IDS + 1))


def _library():
    if not DLL.is_file():
        raise RuntimeError("Compiler le BPE avec python -B engine/oss/text/compile_text.py")
    lib = c.CDLL(str(DLL))
    u32, ptr = c.c_uint32, c.c_void_p
    for name, args, result in (
        ("bpe_memory", [u32], u32),
        ("bpe_scratch", [u32], u32),
        ("bpe_open", [ptr, u32, ptr, u32, ptr, u32], c.c_int),
        ("bpe_piece", [ptr, ptr, u32, ptr, u32, ptr, u32], c.c_int),
        ("bpe_decode", [ptr, ptr, u32, ptr, u32], c.c_int),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


class BPE:
    def __init__(self, ranks):
        self.lib = _library()
        self.count = len(ranks)
        if not 256 <= self.count <= 199998 or any(type(r) is not bytes for r in ranks):
            raise ValueError("Table de rangs invalide")
        # Conserver les deux zones empruntées par le C avec l'index.
        self.data = b"".join(ranks)
        if len(self.data) > 8 * 1024 * 1024:
            raise ValueError("Table de rangs trop grande")
        self.offset = (c.c_uint32 * (self.count + 1))(0, *accumulate(map(len, ranks)))
        self.index = c.create_string_buffer(self.lib.bpe_memory(self.count))
        if self.lib.bpe_open(
            self.index, len(self.index), self.data, len(self.data), self.offset, self.count
        ):
            raise ValueError("Octet absent, rang vide ou doublon dans la table BPE")

    def encode(self, pieces):
        ids = []
        scratch = out = ()
        for raw in pieces:
            if type(raw) is not bytes or not 1 <= len(raw) <= MAX_BYTES:
                raise ValueError("Morceau BPE invalide")
            need = self.lib.bpe_scratch(len(raw))
            if len(scratch) < need:
                scratch = c.create_string_buffer(need)
                out = (c.c_uint32 * min(len(raw), MAX_IDS))()
            n = self.lib.bpe_piece(
                self.index,
                raw,
                len(raw),
                scratch,
                len(scratch),
                out,
                min(len(out), MAX_IDS - len(ids)),
            )
            if n < 0:
                raise ValueError("Encodage BPE impossible ou contexte dépassé")
            ids.extend(out[:n])
        return ids

    def decode(self, ids):
        ids = freeze_ids(ids)
        count = len(ids)
        if count > MAX_IDS or any(type(i) is not int or not 0 <= i < self.count for i in ids):
            raise ValueError("Identifiants ordinaires attendus")
        tokens = (c.c_uint32 * count)(*ids)
        size = self.lib.bpe_decode(self.index, tokens, count, None, 0)
        if size < 0:
            raise ValueError("Décodage BPE impossible")
        out = c.create_string_buffer(size)
        if self.lib.bpe_decode(self.index, tokens, count, out, size) != size:
            raise ValueError("Taille BPE incohérente")
        return out.raw
