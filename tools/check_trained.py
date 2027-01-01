"""Optional offline check of real checkpoints against a separate Transformers process."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUESTIONS = (
    "What is the capital of France?",
    "Quelle est la capitale de la France ?",
    "What is the capital of Italy?",
    "What is 2 + 3? Answer with just the number.",
)
LIMIT = 40


def matches(actual, expected):
    return bool(actual) and actual == expected


def native(folder, variant):
    from runtime.dense import DenseCPU

    engine = DenseCPU({"check": folder}, variant=variant)
    try:
        model = engine._activate("check")
        rows = []
        for question in QUESTIONS:
            ids = model.prompt(question)
            generated = model.generate(question, LIMIT)
            answer = model.tokenizer.decode(generated, skip_special_tokens=True)
            rows.append(dict(prompt=ids, generated=generated, answer=answer))
        if {"torch", "transformers"} & sys.modules.keys():
            raise RuntimeError("Framework loaded in the native process")
        return rows
    finally:
        engine.close()


def reference(folder):
    from runtime.cpu import LocalCPU

    tokenizer, model = LocalCPU({"check": folder})._activate("check")
    import torch

    rows = []
    with torch.inference_mode():
        for question in QUESTIONS:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            ids = inputs["input_ids"][0].tolist()
            output = model.generate(
                **inputs,
                max_new_tokens=LIMIT,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated = output[0, len(ids) :].tolist()
            answer = tokenizer.decode(generated, skip_special_tokens=True)
            rows.append(dict(prompt=ids, generated=generated, answer=answer))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local trusted BF16 checkpoint")
    parser.add_argument("--variant", choices=("scalar", "avx2"))
    parser.add_argument("--reference", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        # Send reference values only to the local parent process.
        print(json.dumps(reference(args.folder)))
        return 0
    actual = native(args.folder, args.variant)
    reference_run = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).resolve()),
            "--reference",
            str(args.folder),
        ],
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "-1",
            "OMP_NUM_THREADS": "3",
            "MKL_NUM_THREADS": "3",
        },
        timeout=360,
        capture_output=True,
        encoding="utf-8",
    )
    if reference_run.returncode:
        raise RuntimeError(
            "Reference check failed. Verify the local files, PyTorch and Transformers."
        )
    expected = json.loads(reference_run.stdout)
    equal = matches(actual, expected)
    result = {
        "cases": len(QUESTIONS),
        "exact": sum(a == b for a, b in zip(actual, expected)),
        "generated_ids": sum(len(r["generated"]) for r in actual),
        "equal": equal,
        "accelerator_tested": False,
    }
    print(json.dumps(result))
    return 0 if equal else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ImportError,
        OSError,
        ArithmeticError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            f"Check failed ({type(exc).__name__}). Verify the build, files and dependencies.",
            file=sys.stderr,
        )
        raise SystemExit(2)
