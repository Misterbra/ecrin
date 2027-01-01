"""Construit le calcul hôte, la partie ARM64, puis le témoin WebAssembly."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from toolchain import OUT, compile_to, linker, run, native_oss  # noqa: E402
from frequencies import emit  # noqa: E402

DEST = OUT / "oss"
EXPORTS = (
    "count size weights memory kv open reset step logits routes position decode4 "
    "open_split step_split route craft_pack craft_unpack expert_memory experts "
    "dense_memory dense_open dense_reset dense_eval dense_position dense_logits "
    "dense_slice_memory dense_slice_open dense_slice_eval dense_slice_run "
    "dense_slice_memory_batched dense_slice_open_batched"
).split()


def build(native_only=False):
    if sys.platform != "win32":
        native_oss(HERE)
        return
    if (HERE / "frequencies.h").read_text(encoding="utf-8") != emit():
        raise ValueError("Les constantes YaRN ne correspondent pas au générateur")
    DEST.mkdir(exist_ok=True, parents=True)
    for name in ["oss", "host"]:
        compile_to(HERE / (name + ".c"), DEST / (name + ".obj"), "x64", "-DECR_DENSE_BF16")
    if not native_only:
        compile_to(HERE / "oss.c", DEST / "oss-arm64.obj", "arm64", "-DECR_DENSE_BF16")
    for suffix, options in [("_avx2", []), ("_avx2_pf", ["-DECR_ROW_PREFETCH"])]:
        compile_to(
            HERE / "oss.c",
            DEST / ("oss" + suffix + ".obj"),
            "x64",
            "-mavx2",
            "-DECR_X64_MXFP4",
            "-DECR_DENSE_BF16",
            *options,
        )
    for suffix in ("", "_avx2", "_avx2_pf"):
        names = EXPORTS + (["test_dot"] if suffix else [])
        run(
            [
                *linker("link"),
                "/machine:X64",
                "/dll",
                "/noentry",
                "/nodefaultlib",
                "/timestamp:0",
                "/out:" + str(DEST / ("ecrin_oss" + suffix + ".dll")),
                *(f"/export:oss_{n}" for n in names),
                DEST / ("oss" + suffix + ".obj"),
                DEST / "host.obj",
            ]
        )
    if native_only:
        return
    sys.path.insert(0, str(HERE / "tests"))
    from oracle import sample

    blob = b"".join(v.tobytes() for v in sample().values())
    if len(blob) != 142784:
        raise ValueError("taille du témoin")
    with (DEST / "mini_data.h").open("w", encoding="ascii", newline="\n") as handle:
        handle.write("static const unsigned char mini[]={\n")
        for i in range(0, len(blob), 48):
            handle.write(",".join(str(a) for a in blob[i : i + 48]) + ",\n")
        handle.write("};\n")
    for name in ("oss", "witness"):
        compile_to(HERE / (name + ".c"), DEST / (name + ".wasm.o"), "wasm", "-I" + str(DEST))
    run(
        [
            *linker("wasm"),
            "--no-entry",
            "--strip-all",
            "--initial-memory=393216",
            "--max-memory=393216",
            "--export=witness_open",
            "--export=witness_next",
            "--export=witness_count",
            "--export=witness_check",
            "-o",
            DEST / "witness.wasm",
            DEST / "oss.wasm.o",
            DEST / "witness.wasm.o",
        ]
    )
    print("Calcul x64, ARM64 et WebAssembly construit.")


if __name__ == "__main__":
    build(native_only="--native" in sys.argv)
