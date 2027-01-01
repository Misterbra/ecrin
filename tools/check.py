"""Build from source, then check synthetic inputs locally without a model download."""

import argparse
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys


HERE = Path(__file__).resolve().parents[1]


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=HERE, check=True)


def python(*args):
    run(sys.executable, "-B", "-X", "utf8", "-W", "error", *args)


def suite(group, pattern="test*.py"):
    python("-m", "unittest", "discover", "-s", "engine/oss/" + group, "-p", pattern)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the full native suite, including full-width synthetic experts.",
    )
    parser.add_argument(
        "--cross",
        action="store_true",
        help="Also build and check WebAssembly and Linux ARM64 from Windows x64.",
    )
    args = parser.parse_args()
    win = sys.platform == "win32"
    machine = platform.machine().lower()
    if sys.version_info < (3, 11) or sys.byteorder != "little" or sys.maxsize < 2**32:
        parser.error("Use little-endian 64-bit Python 3.11 or newer.")
    if win and machine not in ("amd64", "x86_64"):
        parser.error("The Windows build currently requires x86-64.")
    if args.cross and not win:
        parser.error("The cross checks run on Windows x64.")
    for dependency in ["numpy"] + (["regex"] if args.full else []):
        if importlib.util.find_spec(dependency) is None:
            parser.error(f"{dependency} missing. See requirements.txt.")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    python("engine/oss/build.py", *([] if args.cross else ["--native"]))
    python("-m", "unittest", "discover", "-s", "runtime")
    suite("tests")
    suite("layer", "test_craft.py")
    suite("layer", "test_route.py")
    if args.full:
        python("engine/oss/text/compile_text.py")
        for group in ("host", "text", "split", "layer"):
            suite(group)
    if args.cross:
        run("node", "--test", "engine/oss/tests/wasm.test.mjs")
        suite("arm")
        python("engine/oss/linux/build_arm64.py")
        suite("linux")
    print("PASS | synthetic inputs only | no trained model or external accelerator tested")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
