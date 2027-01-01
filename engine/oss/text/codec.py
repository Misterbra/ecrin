"""Pré-découpage o200k et sous-ensemble strict du protocole Harmony."""

from base64 import b64decode
from datetime import date
from hashlib import sha256
import os
from pathlib import Path

from ..host.checkpoint import local_file, local_root
from .native import BPE, MAX_BYTES, MAX_IDS, freeze_ids

SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
ORDINARY = 199998
RETURN, CHANNEL, START, END, MESSAGE = 200002, 200005, 200006, 200007, 200008
STOP_IDS = (RETURN, 199999, 200012)

# Classes et ordre des alternatives de o200k_base, communs à o200k_harmony.
# https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py
_PREFIX = r"[^\r\n\p{L}\p{N}]?"
_UPPER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
_LOWER = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_SUFFIX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
PATTERN = "|".join(
    (
        _PREFIX + _UPPER + "*" + _LOWER + "+" + _SUFFIX,
        _PREFIX + _UPPER + "+" + _LOWER + "*" + _SUFFIX,
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    )
)


def _pattern():
    try:
        import regex
    except ImportError:
        raise RuntimeError("Module regex requis pour le pré-découpage Unicode o200k") from None
    return regex.compile(PATTERN, regex.VERSION0)


def _parse(raw, expected):
    rows = raw.splitlines()
    if len(rows) != expected:
        raise ValueError("Nombre de rangs o200k incorrect")
    ranks = [None] * expected
    for row in rows:
        data, number = row.split()
        rank = int(number)
        if not 0 <= rank < expected or ranks[rank] is not None:
            raise ValueError("Rang o200k invalide ou dupliqué")
        ranks[rank] = b64decode(data, validate=True)
    return ranks


def _load(path):
    raw_path = os.fspath(path)
    if (
        not isinstance(raw_path, str)
        or raw_path.replace("\\", "/").startswith("//")
        or "://" in raw_path
    ):
        raise ValueError("Fichier local o200k_base.tiktoken requis")
    path = Path(raw_path)
    root = local_root(path.parent)
    with local_file(root / path.name) as f:
        raw = f.read(8 * 1024 * 1024 + 1)
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("SHA-256 différent de celui du fichier officiel o200k_base.tiktoken")
    return _parse(raw, ORDINARY)


class _Codec:
    def __init__(self, ranks):
        self._split = _pattern()
        self._bpe = BPE(ranks)

    def _pieces(self, text):
        end = 0
        for match in self._split.finditer(text):
            if match.start() != end:
                raise ValueError("Pré-découpage o200k incomplet")
            yield match.group().encode("utf-8")
            end = match.end()
        if end != len(text):
            raise ValueError("Pré-découpage o200k incomplet")

    def encode(self, text):
        """Texte ordinaire uniquement. Aucun marqueur écrit ne devient un ID spécial."""
        if type(text) is not str or len(text) > MAX_BYTES or len(text.encode("utf-8")) > MAX_BYTES:
            raise ValueError("Chaîne UTF-8 de 2 Mio au maximum attendue")
        return self._bpe.encode(self._pieces(text))

    def decode(self, ids):
        """Identifiants ordinaires uniquement. Les octets sont réunis avant le décodage."""
        try:
            return self._bpe.decode(ids).decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Séquence UTF-8 invalide ou tronquée") from None

    def prompt(self, user, *, effort="medium", today=None):
        """Un message système, une question puis l'amorce du rôle assistant."""
        if type(effort) is not str or effort not in ("low", "medium", "high"):
            raise ValueError("Effort low, medium ou high attendu")
        if today is None:
            today = date.today().isoformat()
        if type(today) is not str or date.fromisoformat(today).isoformat() != today:
            raise ValueError("Date AAAA-MM-JJ attendue")
        system = (
            "You are ChatGPT, a large language model trained by OpenAI.\n"
            f"Knowledge cutoff: 2024-06\nCurrent date: {today}\n\nReasoning: {effort}\n\n"
            "# Valid channels: analysis, commentary, final. Channel must be included for every message."
        )
        ids = [
            START,
            *self.encode("system"),
            MESSAGE,
            *self.encode(system),
            END,
            START,
            *self.encode("user"),
            MESSAGE,
            *self.encode(user),
            END,
            START,
            *self.encode("assistant"),
        ]
        if len(ids) > MAX_IDS:
            raise ValueError("Contexte dépassé après mise en forme Harmony")
        return ids

    def final(self, generated):
        """Lire uniquement une réponse finale complète. Aucun repli sur le texte brut."""
        error = "Réponse Harmony incomplète ou non prise en charge"
        if not isinstance(generated, (list, tuple)):
            raise ValueError(error)
        generated = freeze_ids(generated)
        count = len(generated)
        if not 1 <= count <= MAX_IDS or any(
            type(i) is not int or not 0 <= i < 201088 for i in generated
        ):
            raise ValueError(error)
        pos = 0

        def expect(token):
            nonlocal pos
            if pos == count or generated[pos] != token:
                raise ValueError(error)
            pos += 1

        def ordinary_end():
            nonlocal pos
            while pos < count and generated[pos] < self._bpe.count:
                pos += 1
            return pos

        while True:
            expect(CHANNEL)
            start = pos
            channel = self._bpe.decode(generated[start : ordinary_end()])
            expect(MESSAGE)
            start = pos
            end = ordinary_end()
            if channel == b"final":
                expect(RETURN)
                if pos != count or end == start:
                    raise ValueError(error)
                return self.decode(generated[start:end])
            if channel not in (b"analysis", b"commentary"):
                raise ValueError(error)
            # Ne jamais décoder les corps des canaux privés, même pour les erreurs.
            expect(END)
            expect(START)
            start = pos
            if self._bpe.decode(generated[start : ordinary_end()]) != b"assistant":
                raise ValueError(error)


class Tokenizer(_Codec):
    """Seul point d'entrée public. Authentification obligatoire du fichier local."""

    def __init__(self, path):
        super().__init__(_load(path))
