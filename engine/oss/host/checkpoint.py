"""Disposition des poids originaux OpenAI et lecture bornée des métadonnées."""

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import stat
from typing import BinaryIO


@dataclass(frozen=True)
class Profile:
    native: int | None
    shards: int
    layers: int
    experts: int
    top: int = 4
    vocab: int = 201088
    width: int = 2880
    inner: int = 2880
    head: int = 64
    heads: int = 64
    groups: int = 8
    window: int = 128

    def config(self):
        return dict(
            num_hidden_layers=self.layers,
            num_experts=self.experts,
            experts_per_token=self.top,
            vocab_size=self.vocab,
            hidden_size=self.width,
            intermediate_size=self.inner,
            swiglu_limit=7.0,
            head_dim=self.head,
            num_attention_heads=self.heads,
            num_key_value_heads=self.groups,
            sliding_window=self.window,
            initial_context_length=4096,
            rope_theta=150000,
            rope_scaling_factor=32.0,
            rope_ntk_alpha=1,
            rope_ntk_beta=32,
        )

    def filenames(self):
        if self.shards == 1:
            return ["model.safetensors"]
        return [
            f"model--{i:05d}-of-{self.shards:05d}.safetensors" for i in range(1, self.shards + 1)
        ]

    def shapes(self):
        """L'ordre des noms correspond exactement aux emplacements de oss_size."""
        d, q, k = self.width, self.heads * self.head, self.groups * self.head
        e, h = self.experts, self.inner
        yield "embedding.weight", (self.vocab, d)
        yield "norm.scale", (d,)
        yield "unembedding.weight", (self.vocab, d)
        for layer in range(self.layers):
            p = f"block.{layer}."
            yield p + "attn.norm.scale", (d,)
            yield p + "attn.sinks", (self.heads,)
            yield p + "attn.qkv.weight", (q + 2 * k, d)
            yield p + "attn.qkv.bias", (q + 2 * k,)
            yield p + "attn.out.weight", (d, q)
            yield p + "attn.out.bias", (d,)
            yield p + "mlp.norm.scale", (d,)
            yield p + "mlp.gate.weight", (e, d)
            yield p + "mlp.gate.bias", (e,)
            for n, rows, cols in [(1, 2 * h, d), (2, d, h)]:
                w = p + f"mlp.mlp{n}"
                yield w + "_weight.blocks", (e, rows, cols // 32, 16)
                yield w + "_weight.scales", (e, rows, cols // 32)
                yield w + "_bias", (e, rows)


PROFILES = {
    "mini": Profile(1, 2, 4, 4, 2, 256, 32, 64, 16, 4, 2, 8),
    "120b": Profile(2, 7, 36, 128),
    "20b": Profile(None, 1, 24, 32),
}
INDEX = "model.safetensors.index.json"
JSON_LIMIT = 1024 * 1024


def logical_type(name):
    if name.endswith(".blocks"):
        return "FP4"
    if name.endswith(".scales"):
        return "UE8"
    return "BF16"


@dataclass(frozen=True)
class Part:
    name: str
    shard: int
    offset: int
    size: int

    @property
    def promote(self):
        return self.name.endswith("norm.scale")


@dataclass
class Checkpoint:
    profile: str
    files: list[BinaryIO]
    parts: list[Part]

    def summary(self):
        payload = sum(p.size for p in self.parts)
        promoted = sum(p.size for p in self.parts if p.promote)
        native = PROFILES[self.profile].native is not None
        return dict(
            profile=self.profile,
            tensors=len(self.parts),
            shards=len(self.files),
            payload_bytes=payload,
            engine_bytes=payload + promoted if native else None,
            promoted_bytes=2 * promoted if native else None,
            checked="metadata",
        )


def _unique(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise ValueError(f"Clé JSON dupliquée {k!r}")
        obj[k] = v
    return obj


def _bad_number(token):
    raise ValueError(f"Nombre JSON interdit {token}")


def decode(raw, source):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_bad_number)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"JSON invalide dans {source} ({exc})") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Objet JSON attendu dans {source}")
    return obj


def _regular(path):
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Lien ou point de réanalyse interdit {path}")
    return info


def local_root(directory):
    raw = os.fspath(directory)
    if raw.replace("\\", "/").startswith("//") or "://" in raw:
        raise ValueError("Un répertoire local est requis")
    root = Path(directory).absolute()
    if os.name == "nt":
        from ctypes import windll

        if len(root.drive) != 2 or windll.kernel32.GetDriveTypeW(root.anchor) not in (2, 3, 5, 6):
            raise ValueError("Le lecteur doit être local")
    for path in [*reversed(root.parents), root]:
        if not stat.S_ISDIR(_regular(path).st_mode):
            raise ValueError(f"Répertoire attendu {path}")
    return root


@contextmanager
def local_file(path):
    info = _regular(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Fichier ordinaire requis {path}")
    with path.open("rb") as f:
        if not os.path.samestat(info, os.fstat(f.fileno())):
            raise ValueError(f"Fichier changé à l’ouverture {path}")
        yield f


def read_json(path):
    with local_file(path) as f:
        raw = f.read(JSON_LIMIT + 1)
    if len(raw) > JSON_LIMIT:
        raise ValueError(f"{path.name} trop volumineux")
    return decode(raw, path.name)


def read_index(root, names, shapes):
    # Les chemins issus du JSON ne sont jamais ouverts.
    if len(names) == 1:
        return {key: names[0] for key in shapes}, None
    data = read_json(root / INDEX)
    table, metadata = data.get("weight_map"), data.get("metadata")
    if (
        set(data) != {"metadata", "weight_map"}
        or not isinstance(metadata, dict)
        or type(metadata.get("total_size")) is not int
        or not isinstance(table, dict)
        or table.keys() != shapes.keys()
        or not all(isinstance(v, str) for v in table.values())
        or set(table.values()) != set(names)
    ):
        raise ValueError("Index des parties invalide")
    return table, metadata["total_size"]


def read_header(f, shard, expected, length):
    prefix = f.read(8)
    n = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < n <= JSON_LIMIT or n + 8 >= length:
        raise ValueError(f"Longueur d’en-tête incorrecte dans {f.name}")
    raw = f.read(n)
    if len(raw) != n or not raw.startswith(b"{"):
        raise ValueError(f"En-tête incorrect dans {f.name}")
    header = decode(raw, f.name)
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"Métadonnées incorrectes dans {f.name}")
    if header.keys() != expected.keys():
        raise ValueError(f"Tenseurs manquants, déplacés ou inattendus dans {f.name}")
    parts = []
    for name, spec in header.items():
        if not isinstance(spec, dict) or set(spec) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"Descripteur incorrect pour {name}")
        dtype = "BF16" if logical_type(name) == "BF16" else "U8"
        dims = expected[name]
        if (
            spec["dtype"] != dtype
            or spec["shape"] != list(dims)
            or not all(type(v) is int for v in spec["shape"])
        ):
            raise ValueError(f"Type ou forme incorrects pour {name}, attendu {dtype} {dims}")
        size = math.prod(dims) * (2 if dtype == "BF16" else 1)
        offsets = spec["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(v) is int for v in offsets)
        ):
            raise ValueError(f"Bornes invalides pour {name}")
        begin, end = spec["data_offsets"]
        if not 0 <= begin < end <= length - 8 - n or end - begin != size:
            raise ValueError(f"Taille ou position invalide pour {name}")
        parts.append(Part(name, shard, 8 + n + begin, size))
    cursor = 8 + n
    for p in sorted(parts, key=lambda p: p.offset):
        if p.offset != cursor:
            raise ValueError(f"Trou ou chevauchement à {p.name}")
        cursor += p.size
    if cursor != length:
        raise ValueError(f"Données en trop dans {f.name}")
    return parts


@contextmanager
def checkpoint(directory, profile="120b"):
    if profile not in PROFILES:
        raise ValueError("Profil inconnu")
    root = local_root(directory)
    spec = PROFILES[profile]
    shapes = dict(spec.shapes())
    config = read_json(root / "config.json")
    expected = spec.config()
    if config != expected or any(type(config[k]) is not type(v) for k, v in expected.items()):
        raise ValueError(f"config.json incompatible avec le profil {profile}")
    if read_json(root / "dtypes.json") != {k: logical_type(k) for k in shapes}:
        raise ValueError("dtypes.json incompatible")
    names = spec.filenames()
    for path in root.iterdir():
        if path.name.lower().endswith((".safetensors", ".safetensors.index.json")):
            if path.name not in names and not (len(names) > 1 and path.name == INDEX):
                raise ValueError(f"Fichier de poids inattendu {path.name}")
    table, total = read_index(root, names, shapes)
    with ExitStack() as stack:
        files, parts = [], {}
        for shard, filename in enumerate(names):
            f = stack.enter_context(local_file(root / filename))
            files.append(f)
            group = {k: dims for k, dims in shapes.items() if table[k] == filename}
            for part in read_header(f, shard, group, os.fstat(f.fileno()).st_size):
                parts[part.name] = part
        if total is not None and total != sum(p.size for p in parts.values()):
            raise ValueError("Taille totale incohérente avec l’index")
        yield Checkpoint(profile, files, [parts[k] for k in shapes])
