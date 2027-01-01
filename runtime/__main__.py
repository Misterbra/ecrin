"""List local models, ask a question or check a round trip between two IDs."""

import argparse
import json
import sys

from .cpu import LocalCPU, LocalCheckpoints
from .local import Engine, EngineError, TransformersServer


def check_switch(engine, first, second):
    """Test A, B and A in a single process without returning any model text."""
    step = "inventory"
    cpu = isinstance(engine, LocalCheckpoints)
    try:
        available = engine.models()
        if first not in available or second not in available:
            raise EngineError("unavailable")
        if cpu:
            a = engine.paths[first] / "model.safetensors"
            b = engine.paths[second] / "model.safetensors"
            try:
                if a.samefile(b):
                    raise EngineError("same_file")
            except OSError:
                raise EngineError("unavailable") from None
        replies = []
        for step, name in (("A1", first), ("B", second), ("A2", first)):
            reply = engine.ask(name, "What is the capital of France?")
            if reply["model"] != name:
                raise EngineError("invalid")
            if reply.get("model_confirmed") is False:
                raise EngineError("unconfirmed")
            replies.append(reply)
    except EngineError as exc:
        return {"error": str(exc), "step": step}
    return {
        "sequence": ["A", "B", "A"],
        "identity": "separate_files" if cpu else "server_reported",
        "truncated": [reply["truncated"] for reply in replies],
        "repeat_equal": replies[0]["answer"] == replies[2]["answer"],
    }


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
    source.add_argument(
        "--native",
        nargs=2,
        metavar=("ID", "FOLDER"),
        action="append",
        help="Run the native C decoder on a supported local BF16 checkpoint",
    )
    parser.add_argument(
        "--partition",
        nargs=3,
        metavar=("MODE", "FIRST", "LAYERS"),
        help="Split native CPU inference across two processes (block or ffn)",
    )
    parser.add_argument(
        "--prompt-batch",
        type=int,
        choices=(4, 8, 16),
        help="Maximum input positions per transfer with --partition (default 4)",
    )
    server = parser.add_mutually_exclusive_group()
    server.add_argument(
        "--loaded", action="store_true", help="Require a loaded status from the server"
    )
    server.add_argument(
        "--transformers-server",
        action="store_true",
        help="Use explicit revisions for a local Transformers Serve endpoint",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--ask", metavar="ID", help="Read one question from stdin for this model"
    )
    action.add_argument(
        "--check-switch",
        nargs=2,
        metavar=("A", "B"),
        help="Send the same public test question to A, B and A again",
    )
    args = parser.parse_args()
    if args.check_switch and args.check_switch[0] == args.check_switch[1]:
        parser.error("Choose two distinct model IDs")
    plan = None
    if args.prompt_batch is not None and not args.partition:
        parser.error("--prompt-batch requires --partition")
    if args.partition:
        if not args.native:
            parser.error("--partition requires --native")
        from .partition import Plan

        try:
            mode, first, layers = args.partition
            plan = Plan(
                mode, int(first), int(layers), prompt_batch=args.prompt_batch or 4
            )
        except ValueError:
            parser.error("Use a zero-based first layer and an integer layer count")
        if mode not in ("ffn", "block") or plan.first < 0 or plan.layers < 1:
            parser.error("Use block or ffn, a first layer and a positive layer count")
    folders = args.cpu or args.native
    if folders and (args.loaded or args.transformers_server):
        parser.error("Server options require --port")
    try:
        if folders:
            models = dict(folders)
            if len(models) != len(folders):
                parser.error("Choose a different ID for each folder")
            if args.native:
                from .dense import DenseCPU

                engine = DenseCPU(models, plan=plan)
            else:
                engine = LocalCPU(models)
        elif args.transformers_server:
            engine = TransformersServer(args.port)
        else:
            engine = Engine(args.port, require_loaded=args.loaded)
    except (ValueError, OSError, RuntimeError, ImportError, AttributeError):
        parser.error("Check the port, local files, partition or native build")
    try:
        if args.check_switch:
            result = check_switch(engine, *args.check_switch)
        elif args.ask is None:
            result = {"models": engine.models()}
        else:
            result = engine.ask(args.ask, sys.stdin.read(8193))
    except EngineError as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    finally:
        if args.native:
            engine.close()
    print(json.dumps(result, ensure_ascii=False))
    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
