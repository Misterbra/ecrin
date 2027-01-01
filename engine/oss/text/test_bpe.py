"""Vocabulaire de test uniquement, sans lien avec les poids du modèle."""

import ctypes as c
import random
from types import SimpleNamespace
import unittest

from engine.oss.text.native import BPE


def ranks():
    # L'identifiant de chaque octet est volontairement distinct de sa valeur.
    return [bytes([255 - i]) for i in range(256)] + [
        b"bc",
        b"ab",
        b"aa",
        b"aaab",
        b"abca",
        b" a",
        b"abcd",
    ]


def reference(data, tokens):
    """Oracle lent, fusion après fusion, sans table de voisinage."""
    if data in tokens:
        return [tokens[data]]
    parts = [bytes([b]) for b in data]
    while True:
        pairs = ((tokens.get(a + b, -1), i) for i, (a, b) in enumerate(zip(parts, parts[1:])))
        best = min((pair for pair in pairs if pair[0] >= 0), default=None)
        if best is None:
            return [tokens[p] for p in parts]
        i = best[1]
        parts[i : i + 2] = [parts[i] + parts[i + 1]]


class BpeTests(unittest.TestCase):
    def setUp(self):
        self.codec = BPE(ranks())

    def test_priority_tie_and_whole_piece(self):
        self.assertEqual(self.codec.encode([b"abc"]), [158, 256])
        self.assertEqual(self.codec.encode([b"aaa"]), [258, 158])
        self.assertEqual(self.codec.encode([b"abcd"]), [262])
        self.assertEqual(self.codec.encode([b"ab", b"c"]), [257, 156])
        self.assertEqual(self.codec.encode([]), [])

    def test_binary_and_utf8_decoding(self):
        data = bytes(range(256)) + "Écrin 🧩".encode()
        self.assertEqual(self.codec.decode(self.codec.encode([data])), data)
        self.assertEqual(self.codec.decode([]), b"")
        for token in (-1, 263, 200008, 1 << 32, True, 2.0):
            with self.assertRaises(ValueError):
                self.codec.decode([0, token])

    def test_decode_uses_one_snapshot_for_both_calls(self):
        ids = [158]
        calls = []

        def fake_decode(index, tokens, count, out, capacity):
            # Aucun accès par pointeur, y compris si le compte transmis est erroné.
            calls.append((len(tokens), count))
            if out is None:
                ids.append(159)
            else:
                out.raw = b"a"
            return 1

        self.codec.lib = SimpleNamespace(bpe_decode=fake_decode)
        self.assertEqual(self.codec.decode(ids), b"a")
        self.assertEqual(calls, [(1, 1), (1, 1)])

    def test_small_random_merges_against_slow_reference(self):
        rng = random.Random(543)
        table = ranks() + [b"abc", b"abcb", b"aba", b"bcaa", b"aabc", b"aaaa", b"aaaaaa"]
        codec = BPE(table)
        index = {piece: rank for rank, piece in enumerate(table)}
        for _ in range(250):
            raw = bytes(rng.choices(b"aabc ", k=rng.randrange(1, 64)))
            self.assertEqual(codec.encode([raw]), reference(raw, index))

    def test_long_uniform_piece(self):
        self.assertEqual(self.codec.encode([b"a" * 200001]), [258] * 100000 + [158])
        with self.assertRaises(ValueError):
            self.codec.encode([b"z" * 131073])

    def test_reject_bad_tables(self):
        for bad in (ranks()[1:], ranks()[:255], ranks() + [b""], ranks() + [b"bc"]):
            with self.assertRaises(ValueError):
                BPE(bad)

    def test_native_buffer_contracts(self):
        bpe = self.codec
        lib = bpe.lib
        self.assertEqual(lib.bpe_memory(199999), 0)
        self.assertEqual(lib.bpe_scratch(2**32 - 1), 0)
        # La lecture du dictionnaire doit rester bornée malgré des offsets corrompus.
        index = c.create_string_buffer(lib.bpe_memory(256))
        offsets = (c.c_uint32 * 257)(*range(257))
        offsets[4] = 257
        self.assertLess(lib.bpe_open(index, len(index), bytes(range(256)), 256, offsets, 256), 0)
        offsets[4] = 4
        self.assertLess(
            lib.bpe_open(index, len(index) - 1, bytes(range(256)), 256, offsets, 256), 0
        )
        ids = (c.c_uint32 * 2)(0, 256)
        out = c.create_string_buffer(b"XXX", 3)
        self.assertLess(lib.bpe_decode(bpe.index, ids, 2, out, 2), 0)
        self.assertEqual(out.raw, b"XXX")
        ids[1] = 200002
        self.assertLess(lib.bpe_decode(bpe.index, ids, 2, out, 3), 0)
        self.assertEqual(out.raw, b"XXX")
        scratch = c.create_string_buffer(lib.bpe_scratch(3))
        self.assertLess(lib.bpe_piece(bpe.index, b"abc", 3, scratch, len(scratch) - 1, ids, 2), 0)
        self.assertLess(lib.bpe_piece(bpe.index, b"abc", 3, scratch, len(scratch), ids, 1), 0)


if __name__ == "__main__":
    unittest.main()
