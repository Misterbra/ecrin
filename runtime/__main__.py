"""List available local models or ask one question read from standard input."""

import argparse
import json
import sys

from .cpu import LocalCPU
from .local import Engine, EngineError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--port", type=int, help="Local chat server port")
    source.add_argument(
        "--cpu",
        nargs=2,
        metavar=("ID", "FOLDER"),
        action="append",
        help="Register a trusted small Transformers checkpoint for local CPU execution",
    )
    parser.add_argument(
        "--loaded", action="store_true", help="Require a loaded status from the server"
    )
    parser.add_argument(
        "--ask", metavar="ID", help="Read one question from stdin for this model"
    )
    args = parser.parse_args()
    if args.cpu and args.loaded:
        parser.error("--loaded requires --port")
    try:
        if args.cpu:
            models = dict(args.cpu)
            if len(models) != len(args.cpu):
                parser.error("Choose a different ID for each folder")
            engine = LocalCPU(models)
        else:
            engine = Engine(args.port, require_loaded=args.loaded)
    except ValueError:
        parser.error("Check the port or local model files")
    try:
        if args.ask is None:
            result = {"models": engine.models()}
        else:
            result = engine.ask(args.ask, sys.stdin.read(8193))
    except EngineError as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
