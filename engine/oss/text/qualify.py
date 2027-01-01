"""Vérification locale du fichier officiel avec les vecteurs o200k du Cookbook."""

import argparse
import sys

from . import Tokenizer

VECTORS = (
    ("antidisestablishmentarianism", [493, 129901, 376, 160388, 21203, 2367]),
    ("2 + 2 = 4", [17, 659, 220, 17, 314, 220, 19]),
    ("お誕生日おめでとう", [8930, 9697, 243, 128225, 8930, 17693, 4344, 48669]),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("vocabulary", help="Chemin local vers o200k_base.tiktoken")
    args = parser.parse_args(argv)
    try:
        codec = Tokenizer(args.vocabulary)
        for n, (text, ids) in enumerate(VECTORS, 1):
            if codec.encode(text) != ids or codec.decode(ids) != text:
                raise ValueError(f"Écart sur le vecteur o200k numéro {n}")
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"Écrin – {exc}", file=sys.stderr)
        return 2
    print("Empreinte o200k vérifiée. Trois vecteurs OpenAI conformes à l'aller et au retour.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
