"""Compare exact scores, assigned memory and IPC traffic on a trained CPU model."""

import argparse
import ctypes as c
from dataclasses import dataclass
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

if __package__:
    from .check_trained import QUESTIONS, LIMIT
else:
    from check_trained import QUESTIONS, LIMIT

from runtime.dense import DenseCPU, available_variants
from runtime.local import EngineError
from runtime.partition import PROMPT_BATCHES, Plan
from runtime.peer import HEADER, HELLO


@dataclass
class Trial:
    prompt: list
    generated: list
    scores: list


def check_equal(reference, trials):
    if not reference or trials != reference:
        raise AssertionError("Prompt, token or raw score mismatch")


def count_bytes(trials, plan, width, observed):
    positions = sum(len(t.prompt) + len(t.generated) - 1 for t in trials)
    batch = plan.prompt_batch
    tiles = sum(
        (len(t.prompt) + batch - 1) // batch + len(t.generated) - 1 for t in trials
    )
    calls = tiles * plan.calls_per_tile
    vectors = positions * width * 4 * 2 * plan.calls_per_tile
    data = vectors + calls * HEADER.size * 2
    control = HELLO.size + len(trials) * HEADER.size * 2
    if observed != dict(
        calls=calls,
        resets=len(trials),
        vector_bytes=vectors,
        data_bytes=data,
        control_bytes=control,
        wire_bytes=data + control,
    ):
        raise AssertionError("Traffic counters differ from the actual token sequence")
    return observed


def measured_counts(end, start):
    """Exclude the warm-up requests, retaining one greeting per measured session."""
    if start is None:
        return end
    counts = {key: value - start[key] for key, value in end.items()}
    for key in ("control_bytes", "wire_bytes"):
        counts[key] += HELLO.size
    return counts


def trace(model, question, first_ms=None):
    if first_ms is not None:
        start = perf_counter_ns()
    prompt = model.prompt(question)
    ids = prompt
    tokens = []
    scores = []
    model.session.reset()
    for _ in range(LIMIT):
        token = model.session.evaluate(ids)
        if not tokens and first_ms is not None:
            first_ms.append((perf_counter_ns() - start) / 1e6)
        scores.append(model.session.scores().tobytes())
        tokens.append(token)
        if token in model.stop_ids:
            break
        ids = [token]
    return Trial(prompt, tokens, scores)


def run(folder, plan=None, variant=None, *, first_ms=None):
    engine = DenseCPU({"check": folder}, plan=plan, variant=variant)
    try:
        model = engine._activate("check")
        before = None
        if first_ms is not None:
            trace(model, QUESTIONS[0])
            if plan is not None:
                before = model.session.channel.counts()
        seq = [trace(model, question, first_ms) for question in QUESTIONS]
        session = model.session
        if plan is None:
            weights = sum(_size(shape) for shape in model.spec.shapes().values())
            report = {
                "profile": model.spec.code,
                "width": model.spec.width,
                "model_layers": model.spec.layers,
                "weight_bytes": weights,
                "context": session.capacity,
                "arena_bytes": c.sizeof(session.space),
            }
        else:
            channel = session.channel
            counts = count_bytes(
                seq, plan, model.spec.width, measured_counts(channel.counts(), before)
            )
            report = {
                "host_weights": session.host_weights,
                "worker_weights": channel.worker_weights,
                "host_arena": session.host_arena,
                "worker_arena": channel.worker_arena,
                **counts,
            }
    finally:
        engine.close()
    return seq, report


def _size(shape):
    size = 2
    for axis in shape:
        size *= axis
    return size


def compare(folder, first, layers, variant=None, prompt_batch=4):
    # A bad assignment must fail before generating any baseline answers.
    first_trial, first_stats = run(
        folder, Plan("ffn", first, layers, prompt_batch), variant
    )
    reference, base = run(folder, variant=variant)
    check_equal(reference, first_trial)
    del first_trial
    second_trial, second_stats = run(
        folder, Plan("block", first, layers, prompt_batch), variant
    )
    check_equal(reference, second_trial)
    reports = {"ffn": first_stats, "block": second_stats}
    for stats in reports.values():
        if stats["host_weights"] + stats["worker_weights"] != base["weight_bytes"]:
            raise AssertionError("Weight assignments do not cover the model")
    if {"torch", "transformers"} & sys.modules.keys():
        raise AssertionError("Unexpected framework import")
    ffn, block = reports["ffn"], reports["block"]
    generated = sum(len(item.generated) for item in reference)

    def cost(side):
        return side["worker_weights"] + side["worker_arena"]

    return {
        "scope": "two local CPU processes",
        "accelerator_tested": False,
        "first_layer": first,
        "offloaded_layers": layers,
        "prompt_batch": prompt_batch,
        "baseline": base,
        "questions": len(reference),
        "generated_ids": generated,
        "scores_checked_per_mode": sum(
            len(b) // 4 for item in reference for b in item.scores
        ),
        "exact_scores_and_ids": True,
        "modes": reports,
        "activation_ratio": ffn["vector_bytes"] / block["vector_bytes"],
        "additional_worker_bytes": cost(block) - cost(ffn),
        "extra_worker_weight_bytes": block["worker_weights"] - ffn["worker_weights"],
        "extra_worker_arena_bytes": block["worker_arena"] - ffn["worker_arena"],
    }


def sweep(folder, first, layers, variant=None):
    """Time six balanced orders. Keep one split model in memory at a time."""
    variant = variant or available_variants()[-1]
    orders = list(permutations(PROMPT_BATCHES))
    timings = {size: [] for size in PROMPT_BATCHES}
    stats = {}
    reference = None
    for order in orders:
        for size in order:
            times = []
            seq, report = run(
                folder, Plan("block", first, layers, size), variant, first_ms=times
            )
            if reference is None:
                reference, base = run(folder, variant=variant)
            check_equal(reference, seq)
            if len(times) != len(reference):
                raise AssertionError("Missing first-token measurement")
            if (
                report["host_weights"] + report["worker_weights"]
                != base["weight_bytes"]
            ):
                raise AssertionError("Weight assignments do not cover the model")
            if stats.setdefault(size, report) != report:
                raise AssertionError("Memory or traffic changed between repetitions")
            timings[size].append(times)
    if {"torch", "transformers"} & sys.modules.keys():
        raise AssertionError("Unexpected framework import")
    for field in ("vector_bytes", "worker_weights", "host_weights"):
        if len({s[field] for s in stats.values()}) != 1:
            raise AssertionError("Batching changed the model or activation volume")

    return {
        "scope": "two local CPU processes",
        "accelerator_tested": False,
        "mode": "block",
        "variant": variant,
        "first_layer": first,
        "offloaded_layers": layers,
        "baseline": base,
        "orders": orders,
        "questions": len(reference),
        "prompt_lengths": [len(item.prompt) for item in reference],
        "generated_lengths": [len(item.generated) for item in reference],
        "scores_checked_per_run": sum(
            len(b) // 4 for item in reference for b in item.scores
        ),
        "exact_scores_and_ids": True,
        "timing": "One untimed question per load. Tokenization and reset through first ID.",
        "batches": [
            {
                "prompt_batch": size,
                **stats[size],
                "median_first_ms": median(t for row in rows for t in row),
                "median_by_question_ms": [
                    median(col) for col in zip(*rows, strict=True)
                ],
                "first_ms": rows,
            }
            for size, rows in timings.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Local directory with a supported BF16 model"
    )
    parser.add_argument(
        "--first", type=int, default=0, help="First layer, counting from zero"
    )
    parser.add_argument("--layers", type=int, default=12, help="Contiguous layer count")
    parser.add_argument("--variant", choices=("scalar", "avx2"))
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--prompt-batch", type=int, choices=PROMPT_BATCHES, default=4)
    options.add_argument(
        "--sweep",
        action="store_true",
        help="Compare block transfers of 4, 8 and 16 in all six orders with warm timings",
    )
    args = parser.parse_args()
    try:
        if args.sweep:
            result = sweep(args.folder, args.first, args.layers, args.variant)
        else:
            result = compare(
                args.folder, args.first, args.layers, args.variant, args.prompt_batch
            )
    except (
        ValueError,
        TypeError,
        ImportError,
        ArithmeticError,
        AssertionError,
        RuntimeError,
        EngineError,
        EOFError,
        OSError,
    ) as exc:
        print(
            f"Check failed ({type(exc).__name__}). Check the files, split and native build.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
