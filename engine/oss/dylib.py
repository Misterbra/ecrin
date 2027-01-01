"""Find only the local libraries produced by this checkout."""

from pathlib import Path
import sys


BUILD = Path(__file__).resolve().parents[2] / "target" / "oss"


def native(name):
    if sys.platform == "win32":
        return name + ".dll"
    return "lib" + name + (".dylib" if sys.platform == "darwin" else ".so")
