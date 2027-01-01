"""Compile uniquement le BPE autonome, sans charger de vocabulaire."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from toolchain import OUT, compile_to, linker, run, shared  # noqa: E402


def build():
    dest = OUT / "oss/text"
    dest.mkdir(exist_ok=True, parents=True)
    if sys.platform != "win32":
        sys.path.insert(0, str(HERE.parent))
        from dylib import native

        shared(HERE / "bpe.c", dest / native("ecrin_text"))
        return
    compile_to(HERE / "bpe.c", dest / "bpe.obj", "x64")
    compile_to(HERE / "bpe.c", dest / "bpe-arm64.o", "arm-elf")
    run(
        [
            *linker("link"),
            "/machine:X64",
            "/dll",
            "/noentry",
            "/nodefaultlib",
            "/timestamp:0",
            "/out:" + str(dest / "ecrin_text.dll"),
            *(f"/export:bpe_{name}" for name in ("memory", "scratch", "open", "piece", "decode")),
            dest / "bpe.obj",
        ]
    )
    print("BPE x64 et objet ARM64 autonome construits.")


if __name__ == "__main__":
    build()
