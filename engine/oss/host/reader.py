"""Outillage local de la bibliothèque Écrin pour poids OpenAI originaux."""

import argparse
from contextlib import ExitStack
import ctypes as c
import json
import mmap
from pathlib import Path
import sys
from threading import Lock

if __package__:
    from .checkpoint import PROFILES, checkpoint
else:
    from checkpoint import PROFILES, checkpoint


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dylib import BUILD, native

DLL = BUILD / native("ecrin_oss")
MIB = 1024 * 1024
DEFAULT_ARENA_MIB = 128
MAX_CONTEXT = 131072
MAX_GENERATE = 1024
MAX_INPUT_BYTES = 2 * MIB


class Blob(c.Structure):
    _fields_ = [("data", c.c_void_p), ("size", c.c_uint64)]


def library():
    if c.sizeof(c.c_void_p) != 8 or sys.byteorder != "little":
        raise RuntimeError("Python 64 bits little-endian requis")
    if not DLL.is_file():
        raise RuntimeError("Construire la DLL avec python -B engine/oss/build.py")
    lib = c.CDLL(str(DLL))
    u32, u64, ptr = c.c_uint32, c.c_uint64, c.c_void_p
    for symbol, args, result in [
        ("oss_count", [u32], u32),
        ("oss_size", [u32, u32], u64),
        ("oss_weights", [u32], u64),
        ("oss_kv", [u32, u32], u64),
        ("oss_memory", [u32, u32], u64),
        ("oss_open", [ptr, u64, u32, u32, c.POINTER(Blob), u32], c.c_int),
        ("oss_step", [ptr, u32], c.c_int),
        ("oss_logits", [ptr], c.POINTER(c.c_float)),
        ("oss_routes", [ptr], c.POINTER(u32)),
    ]:
        fn = getattr(lib, symbol)
        fn.argtypes, fn.restype = args, result
    return lib


def bind(lib, native, model, maps, keep):
    """Les adresses restent valides tant que maps et keep existent."""
    import numpy as np

    if len(model.parts) != lib.oss_count(native):
        raise RuntimeError("Inventaire incompatible avec la DLL")
    blobs = (Blob * len(model.parts))()
    bases = [np.frombuffer(m, dtype="u1", count=1).ctypes.data for m in maps]
    for i, p in enumerate(model.parts):
        size = p.size * (2 if p.promote else 1)
        if size != lib.oss_size(native, i) or p.offset + p.size > len(maps[p.shard]):
            raise RuntimeError(f"Taille incompatible pour {p.name}")
        if p.promote:
            # La partie haute du F32 contient exactement le mot BF16.
            words = np.frombuffer(maps[p.shard], dtype="<u2", count=p.size // 2, offset=p.offset)
            expanded = words.astype("<u4")
            del words
            expanded <<= 16
            expanded.flags.writeable = False
            keep.append(expanded)
            blobs[i] = Blob(expanded.ctypes.data, size)
        else:
            blobs[i] = Blob(bases[p.shard] + p.offset, size)
    return blobs


def check_token(token, vocab):
    if type(token) is not int or not 0 <= token < vocab:
        raise ValueError(f"Identifiant de token attendu entre 0 et {vocab - 1}")


def budget(context, profile="120b", *, lib=None):
    """Interroge les tailles de la DLL sans ouvrir de poids ni réserver d’arène."""
    if profile not in PROFILES:
        raise ValueError("Profil inconnu")
    native = PROFILES[profile].native
    if native is None:
        raise ValueError(f"Profil {profile} réservé à l’inspection, absent de la DLL")
    limit = 128 if profile == "mini" else MAX_CONTEXT
    if type(context) is not int or not 1 <= context <= limit:
        raise ValueError(f"Contexte limité à 1…{limit} pas")
    if lib is None:
        lib = library()
    arena = lib.oss_memory(native, context)
    kv = lib.oss_kv(native, context)
    if not 0 < kv < arena:
        raise RuntimeError("Tailles de la DLL incohérentes")
    return dict(
        profile=profile,
        context=context,
        kv_bytes=kv,
        arena_bytes=arena,
        arena_mib=(arena + MIB - 1) // MIB,
        engine_bytes=lib.oss_weights(native),
        requires_opt_in=arena > DEFAULT_ARENA_MIB * MIB,
    )


class Session:
    """Une suite de tokens. Le bloc with garde tous les fichiers mappés en vie."""

    def __init__(
        self,
        directory,
        context,
        profile="120b",
        *,
        allow_120b=False,
        max_arena_mib=DEFAULT_ARENA_MIB,
    ):
        if profile == "120b" and allow_120b is not True:
            raise ValueError("Le calcul 120B exige --allow-120b ou allow_120b=True")
        if type(max_arena_mib) is not int or max_arena_mib < 1:
            raise ValueError("--max-arena-mib doit être un nombre entier positif")
        self._lib = library()
        self._plan = budget(context, profile, lib=self._lib)
        if self._plan["arena_mib"] > max_arena_mib:
            raise ValueError(
                f"Arène de {self._plan['arena_bytes']} octets refusée. "
                f"Vérifier la mémoire disponible avant d’utiliser "
                f"--max-arena-mib {self._plan['arena_mib']}"
            )
        self._spec = PROFILES[profile]
        self._directory, self._profile, self._context = directory, profile, context
        self._lock = Lock()
        self._arena = None

    def __enter__(self):
        with self._lock, ExitStack() as stack:
            if self._arena is not None:
                raise RuntimeError("Session déjà ouverte")
            model = stack.enter_context(checkpoint(self._directory, self._profile))
            lib = self._lib
            native = self._spec.native
            needed = self._plan["arena_bytes"]
            maps = [
                stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
                for f in model.files
            ]
            keep = []
            blobs = bind(lib, native, model, maps, keep)
            # Mappage anonyme privé à la session. Pas de remplissage Python de plusieurs Gio.
            storage = stack.enter_context(mmap.mmap(-1, needed, access=mmap.ACCESS_WRITE))
            arena = c.addressof(c.c_ubyte.from_buffer(storage))
            code = lib.oss_open(arena, needed, native, self._context, blobs, len(blobs))
            if code:
                raise RuntimeError(f"Échec de oss_open ({code})")
            self._report = dict(
                model.summary() | self._plan, checked="oss_open", mapped_bytes=sum(map(len, maps))
            )
            self._arena, self._keep = arena, keep
            self._resources = stack.pop_all()
            self._position = 0
            return self

    def __exit__(self, *exc):
        with self._lock:
            self._arena = self._keep = None
            self._resources.close()

    def _active(self):
        if self._arena is None:
            raise RuntimeError("Session fermée")

    def report(self):
        with self._lock:
            self._active()
            return dict(self._report, steps=self._position)

    def step(self, token):
        with self._lock:
            self._active()
            check_token(token, self._spec.vocab)
            if self._position >= self._context:
                raise ValueError("Contexte épuisé")
            result = self._lib.oss_step(self._arena, token)
            if not 0 <= result < self._spec.vocab:
                raise RuntimeError(f"Échec de oss_step ({result}) au pas {self._position + 1}")
            self._position += 1
            return result

    def _copy(self, symbol, shape):
        import numpy as np

        with self._lock:
            self._active()
            data = getattr(self._lib, symbol)(self._arena)
            if not data:
                raise RuntimeError("Aucun résultat disponible")
            return np.ctypeslib.as_array(data, shape=shape).copy()

    def logits(self):
        return self._copy("oss_logits", (self._spec.vocab,))

    def routes(self):
        return self._copy("oss_routes", (self._spec.layers, self._spec.top))


def inspect(directory, profile="120b"):
    with checkpoint(directory, profile) as model:
        return model.summary()


def probe(directory, profile="120b", *, context=1, max_arena_mib=DEFAULT_ARENA_MIB):
    with Session(
        directory, context, profile, allow_120b=True, max_arena_mib=max_arena_mib
    ) as session:
        return session.report()


def stdin_tokens():
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("Entrée de plus de 2 Mio")
    values = raw.split(maxsplit=MAX_CONTEXT)
    if not 1 <= len(values) <= MAX_CONTEXT or any(len(v) > 6 or not v.isdigit() for v in values):
        raise ValueError(
            "Identifiants décimaux séparés par des espaces ou retours à la ligne attendus"
        )
    return list(map(int, values))


def generate(args):
    if not 1 <= args.generate <= MAX_GENERATE:
        raise ValueError(f"--generate doit être compris entre 1 et {MAX_GENERATE}")
    tokens = stdin_tokens() if args.tokens_stdin else args.tokens
    steps = len(tokens) + args.generate - 1
    context = steps if args.context is None else args.context
    if context < steps:
        raise ValueError(f"--context doit couvrir les {steps} pas demandés")
    for token in tokens + args.stop:
        check_token(token, PROFILES[args.profile].vocab)
    with Session(
        args.directory,
        context,
        args.profile,
        allow_120b=args.allow_120b,
        max_arena_mib=args.max_arena_mib,
    ) as session:
        for token in tokens:
            prediction = session.step(token)
        generated = [prediction]
        while len(generated) < args.generate and generated[-1] not in args.stop:
            generated.append(session.step(generated[-1]))
    return dict(profile=args.profile, generated=generated, steps=len(tokens) + len(generated) - 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    estimate = commands.add_parser(
        "budget", allow_abbrev=False, help="Calculer les tailles sans réservation"
    )
    check = commands.add_parser("inspect", allow_abbrev=False, help="Contrôler les métadonnées")
    attach = commands.add_parser(
        "probe", allow_abbrev=False, help="Ouvrir la session sans calculer"
    )
    run = commands.add_parser("run", allow_abbrev=False, help="Prédire des identifiants par argmax")
    for cmd in (check, attach, run, estimate):
        if cmd is not estimate:
            cmd.add_argument("directory", help="Dossier local original")
        cmd.add_argument("--profile", default="120b", choices=PROFILES)
    estimate.add_argument("--context", type=int, required=True, help="Capacité à chiffrer en pas")
    for cmd in (attach, run):
        cmd.add_argument(
            "--context",
            type=int,
            default=1 if cmd is attach else None,
            help="Capacité en pas, jusqu’à 131072 pour le 120B",
        )
        cmd.add_argument(
            "--max-arena-mib",
            type=int,
            default=DEFAULT_ARENA_MIB,
            help="Plafond d’arène autorisé en Mio (128 par défaut)",
        )
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--tokens", nargs="+", type=int, help="Identifiants d’entrée")
    inputs.add_argument(
        "--tokens-stdin", action="store_true", help="Lire les identifiants sur stdin"
    )
    run.add_argument("--generate", type=int, default=1, help="Nombre de prédictions, de 1 à 1024")
    run.add_argument("--stop", nargs="+", type=int, default=[], help="Identifiants d’arrêt inclus")
    run.add_argument("--allow-120b", action="store_true", help="Autoriser le calcul lourd du 120B")
    args = parser.parse_args(argv)
    try:
        if args.command == "budget":
            result = budget(args.context, args.profile)
        elif args.command == "inspect":
            result = inspect(args.directory, args.profile)
        elif args.command == "probe":
            result = probe(
                args.directory, args.profile, context=args.context, max_arena_mib=args.max_arena_mib
            )
        else:
            result = generate(args)
    except (ValueError, OSError, RuntimeError, MemoryError, ImportError) as exc:
        print(f"Écrin – {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
