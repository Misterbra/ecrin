"""Local build tools. Use the environment or PATH, never download a compiler."""

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

TOP = Path(__file__).resolve().parents[1]
OUT = TOP / "target"
COMMON = [
    "-std=c11",
    "-O2",
    "-ffreestanding",
    "-fno-builtin",
    "-fno-math-errno",
    "-ffp-contract=off",
    "-fno-ident",
    "-fno-strict-aliasing",
    "-Wall",
    "-Wextra",
    "-Werror",
]
TARGET = {
    "arm64": "aarch64-pc-windows-msvc",
    "x64": "x86_64-pc-windows-msvc",
    "wasm": "wasm32-unknown-unknown",
    "arm-elf": "aarch64-none-elf",
    "linux-arm64": "aarch64-linux-gnu",
}


def find(variable, names, locations=()):
    if value := os.environ.get(variable):
        path = Path(value)
        if path.is_file():
            return path.resolve()
        raise RuntimeError(f"Check the executable path in {variable}")
    for item in names:
        if path := shutil.which(item):
            return Path(path).absolute()
    for path in locations:
        if path.is_file():
            return path.absolute()
    raise RuntimeError(f"Missing tool. Set {variable} or add {', '.join(names)} to PATH.")


def clang():
    return find("ECRIN_CLANG", ["clang"])


def linker(flavor):
    if os.environ.get("ECRIN_LLD"):
        return [find("ECRIN_LLD", []), "-flavor", flavor]
    frontend = {"link": "lld-link", "wasm": "wasm-ld", "gnu": "ld.lld"}[flavor]
    if path := shutil.which(frontend):
        return [path]
    companion = clang().with_name(frontend + (".exe" if os.name == "nt" else ""))
    if companion.is_file():
        return [companion]
    return [find("ECRIN_LLD", ["lld", "rust-lld"]), "-flavor", flavor]


def run(argv):
    subprocess.run([str(x) for x in argv], check=True, cwd=TOP)


def compile_to(source, obj, arch, *extras):
    flags = [] if arch not in {"x64", "arm64"} else ["-mno-red-zone", "-fshort-wchar"]
    run(
        [
            clang(),
            "--target=" + TARGET[arch],
            *COMMON,
            "-fno-stack-protector",
            "-fno-asynchronous-unwind-tables",
            *flags,
            *extras,
            "-c",
            source,
            "-o",
            obj,
        ]
    )


def shared(source, dest, *flags):
    kind = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    run([clang(), *COMMON, "-fPIC", kind, *flags, source, "-lm", "-o", dest])


def native_oss(root):
    sys.path.insert(0, str(root))
    from dylib import BUILD, native

    BUILD.mkdir(parents=True, exist_ok=True)
    shared(root / "oss.c", BUILD / native("ecrin_oss"), "-DECR_DENSE_BF16")
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64"):
        name, flags = "avx2", ["-mavx2", "-DECR_X64_MXFP4"]
    elif arch in ("aarch64", "arm64"):
        name, flags = "neon", ["-DECR_ARM_MXFP4"]
    else:
        return
    flags.append("-DECR_DENSE_BF16")
    shared(root / "oss.c", BUILD / native("ecrin_oss_" + name), *flags)
    shared(
        root / "oss.c", BUILD / native("ecrin_oss_" + name + "_pf"), *flags, "-DECR_ROW_PREFETCH"
    )
