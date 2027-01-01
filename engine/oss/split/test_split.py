"""Contrat du banc à deux processus, hors ligne et sur coefficients MINI."""

import ctypes as c
import os
import unittest


class Partage(unittest.TestCase):
    def test_poids_regeneres_independamment(self):
        import split_native as native
        from oracle import sample

        for seed in (966, 21, 591):
            expected = sample(seed)
            for mask in range(1, 16):
                host = native.tensors(seed, mask, False)
                worker = native.tensors(seed, mask, True)
                owned = {
                    name
                    for name in expected
                    if name.startswith("block.")
                    and mask & (1 << int(name.split(".")[1]))
                    and ".mlp.mlp" in name
                }
                self.assertEqual(worker.keys(), owned)
                self.assertEqual(host.keys(), expected.keys() - owned)
                for name, value in (host | worker).items():
                    self.assertEqual(value.dtype, expected[name].dtype)
                    self.assertEqual(value.shape, expected[name].shape)
                    self.assertEqual(value.tobytes(), expected[name].tobytes(), name)

    def test_paquets_de_taille_fixe_et_lectures_incompletes(self):
        import io
        import split_native as native
        import pipe_link

        self.assertEqual(c.sizeof(native.Request), 56)
        self.assertEqual(pipe_link.REPLY.size, 12)
        self.assertEqual(pipe_link.HELLO.size, 32)

        class Fragmented(io.BytesIO):
            def read(self, n):
                return super().read(min(n, 3))

        stream = Fragmented(bytes(range(184)))
        self.assertEqual(pipe_link.read_exact(stream, 184), bytes(range(184)))
        with self.assertRaises(EOFError):
            pipe_link.read_exact(Fragmented(bytes(183)), 184)

    def test_pointeurs_empruntes_et_trous_cote_hote(self):
        import split_native as native

        mask = 10
        local = native.tensors(966, mask, False)
        remote = native.tensors(966, mask, True)
        parts = native.descriptors(local)
        self.assertEqual(len(parts), 63)
        for i, (name, _, _) in enumerate(native.TABLE):
            if name in remote:
                self.assertEqual((parts[i].data, parts[i].size), (None, 0))
            else:
                self.assertEqual(
                    (parts[i].data, parts[i].size), (local[name].ctypes.data, local[name].nbytes)
                )
        for layer in (1, 3):
            slots = native.expert_slots(layer)
            six = native.descriptors(remote, slots)
            self.assertEqual(len(six), 6)
            for blob, slot in zip(six, slots):
                owner = remote[native.TABLE[slot][0]]
                self.assertEqual((blob.data, blob.size), (owner.ctypes.data, owner.nbytes))

    def test_identite_de_jeu_mini_confirmee_avant_toute_requete(self):
        import pipe_link
        from io import BytesIO
        from types import SimpleNamespace

        pid = os.getpid() + 1
        for tag, seed in ((b"EM02", 21), (b"EM01", 966)):
            hello = pipe_link.HELLO.pack(tag, pid, seed, 0, 0)
            proc = SimpleNamespace(pid=pid, stdin=BytesIO(), stdout=BytesIO(hello))
            with self.assertRaises(ValueError):
                pipe_link.Peer(proc, 1, 966)
            self.assertEqual(proc.stdin.getvalue(), b"")
        for bad in (-1, 2**64, 3.2, True):
            with self.assertRaises(ValueError):
                with pipe_link.connect(1, bad):
                    self.fail("Identifiant invalide accepté")

    def test_vecteur_manquant_rejete_avant_envoi(self):
        from io import BytesIO
        from types import SimpleNamespace
        import pipe_link
        import split_native as native

        req = native.Request(1, 0, 0, 32, 4, 2, (1, 2, 0, 0), (0.75, 0.25, 0, 0))
        pid = os.getpid() + 1
        hello = pipe_link.HELLO.pack(b"EM02", pid, 966, 0, 0)
        proc = SimpleNamespace(pid=pid, stdin=BytesIO(), stdout=BytesIO(hello))
        peer = pipe_link.Peer(proc, 1, 966)
        self.assertNotEqual(peer.exchange(None, c.pointer(req), native.Vector(), None), 0)
        self.assertEqual(proc.stdin.getvalue(), b"")
        self.assertIn("ValueError", peer.error)

    def test_requete_invalide_rejetee_avant_envoi(self):
        from io import BytesIO
        from types import SimpleNamespace
        import pipe_link
        import split_native as native

        pid = os.getpid() + 1
        hello = pipe_link.HELLO.pack(b"EM02", pid, 966, 0, 0)
        for field, value in (
            ("position", 1),
            ("width", 2880),
            ("profile", 2),
            ("layer", 3),
            ("selected", 3),
            ("experts", 128),
            ("ids", (1, 1, 0, 0)),
            ("ids", (1, 2, 0, 1)),
            ("probability", (float("nan"), 0.25, 0, 0)),
            ("probability", (0.25, 0.75, 0, 0)),
            ("probability", (0.25, 0.25, 0, 0)),
        ):
            with self.subTest(field=field, value=value):
                req = native.Request(1, 0, 0, 32, 4, 2, (1, 2, 0, 0), (0.75, 0.25, 0, 0))
                attr = getattr(req, field)
                if isinstance(attr, c.Array):
                    attr[:] = value
                else:
                    setattr(req, field, value)
                proc = SimpleNamespace(pid=pid, stdin=BytesIO(), stdout=BytesIO(hello))
                peer = pipe_link.Peer(proc, 1, 966)
                x, y = native.Vector(), native.Vector(42)
                self.assertNotEqual(peer.exchange(None, c.pointer(req), x, y), 0)
                self.assertEqual(proc.stdin.getvalue(), b"")
                self.assertEqual(y[0], 42)
                self.assertIn("ValueError", peer.error)

    def test_masques_hors_profil(self):
        import split_native as native

        for invalid in (-1, 0, 16, 2**64):
            with self.assertRaises(ValueError):
                native.tensors(966, invalid, False)


class Moteur(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import split_native as native

        cls.dll = native.library(stage=True)

    def test_trois_couches_et_fenetre_circulaire(self):
        import bench

        log = bench.verify(self.dll, mask=7)
        self.assertEqual(
            log["tokens"], [127, 127, 13, 156, 140, 125, 156, 125, 125, 156, 38, 20, 53, 247]
        )
        self.assertEqual(log["host_pid"], os.getpid())
        self.assertNotEqual(log["host_pid"], log["worker_pid"])
        self.assertEqual((log["host_weights"], log["worker_weights"]), (99776, 43008))
        self.assertEqual((log["host_slots"], log["worker_slots"]), (45, 18))
        self.assertEqual(log["calls"], 42)
        self.assertEqual(log["request_vector_bytes"], 42 * 128)
        self.assertEqual(log["response_vector_bytes"], 42 * 128)
        self.assertEqual(log["vector_bytes"], 42 * 256)
        self.assertEqual(log["exchange_bytes"], 42 * 324)
        self.assertEqual(log["request_bytes"], 42 * 184)
        self.assertEqual(log["response_bytes"], 42 * 140)
        self.assertEqual(log["wire_bytes"], 42 * 324 + 32)
        self.assertEqual(log["tokens_checked"], 14)
        self.assertEqual(log["logits_checked"], 14 * 256)
        self.assertEqual(log["routes_checked"], 14 * 4 * 2)
        self.assertLess(log["max_abs_fp64"], 1e-4)

    def test_masques_alternes_et_extremes(self):
        import bench

        for mask, seed in ((1, 966), (8, 21), (5, 591), (10, 966), (15, 966)):
            with self.subTest(mask=mask, seed=seed):
                log = bench.verify(self.dll, mask=mask, seed=seed)
                self.assertEqual(log["calls"], 14 * mask.bit_count())
                self.assertEqual(log["worker_weights"], 14336 * mask.bit_count())
                self.assertEqual(log["host_weights"] + log["worker_weights"], 142784)
                self.assertEqual(log["host_slots"] + log["worker_slots"], 63)

    def test_pannes_sur_la_deuxieme_position(self):
        import bench
        import pipe_link

        for fault in ("stop", "partial", "status", "echo", "nan", "stall"):
            with self.subTest(fault=fault):
                with pipe_link.connect(5, 966, fault=fault) as peer:
                    with self.assertRaises(bench.LinkFailure) as failure:
                        bench.decode(self.dll, 5, 966, peer)
                    self.assertEqual(failure.exception.rc, -5)
                    self.assertTrue(failure.exception.invalidated)
                    self.assertEqual(peer.calls, 2)
                    self.assertTrue(peer.error)
                self.assertIsNotNone(peer.process.returncode)

    def test_projection_sans_allouer_de_poids_120b(self):
        import bench

        plan = bench.projection(self.dll)
        self.assertEqual(plan["host_weights"], 19503961344)
        self.assertEqual(plan["worker_weights"], 45745274880)
        self.assertEqual(plan["worker_scratch"], 23040)
        self.assertEqual(plan["calls_per_token"], 27)
        self.assertEqual(plan["vector_bytes_per_token"], 622080)
        self.assertEqual(plan["request_bytes_per_token"], 27 * (11520 + 56))
        self.assertEqual(plan["response_bytes_per_token"], 27 * (11520 + 12))
        self.assertEqual(plan["wire_bytes_per_token"], 623916)


if __name__ == "__main__":
    unittest.main()
