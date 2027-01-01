"""Construit un témoin Linux ARM64 statique et les deux bibliothèques utilisateur."""

from gzip import GzipFile
from io import BytesIO
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ENGINE), str(ENGINE / "tests")]
from toolchain import OUT, compile_to, clang, linker, run  # noqa: E402
from frequencies import emit  # noqa: E402
from oracle import sample  # noqa: E402

DEST = OUT / "oss/linux-arm64"
ARCHIVE = ROOT / "output/Ecrin-Poche-Linux-ARM64.tar.gz"


def package(files):
    # Modes Unix explicites, même lors d'une génération sous Windows.
    data = BytesIO()
    with GzipFile(filename="", fileobj=data, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for path in files:
                content = path.read_bytes()
                info = tarfile.TarInfo(path.name)
                info.size = len(content)
                info.mode = 0o755 if path.name == "ecrin-autotest" else 0o644
                tar.addfile(info, BytesIO(content))
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ARCHIVE.with_suffix(".tmp")
    tmp.write_bytes(data.getvalue())
    tmp.replace(ARCHIVE)


def build():
    if (ENGINE / "frequencies.h").read_text(encoding="utf-8") != emit():
        raise ValueError("Constantes YaRN obsolètes")
    DEST.mkdir(parents=True, exist_ok=True)
    raw = b"".join(v.tobytes() for v in sample().values())
    if len(raw) != 142784:
        raise ValueError("Le témoin synthétique a changé")
    text = "static const unsigned char mini[]={\n"
    text += "".join(",".join(map(str, raw[i : i + 48])) + ",\n" for i in range(0, len(raw), 48))
    (DEST / "mini_data.h").write_text(text + "};\n", encoding="ascii", newline="\n")
    for name, source, flags in (
        ("oss", ENGINE / "oss.c", ["-DECR_ARM_MXFP4"]),
        ("text", ENGINE / "text/bpe.c", []),
        ("witness", ENGINE / "witness.c", ["-I" + str(DEST)]),
    ):
        compile_to(source, DEST / (name + ".o"), "linux-arm64", "-fPIC", *flags)
    run([clang(), "--target=aarch64-linux-gnu", "-c", HERE / "start.S", "-o", DEST / "start.o"])
    ld = [
        *linker("gnu"),
        "-m",
        "aarch64linux",
        "--no-undefined",
        "-z",
        "noexecstack",
        "-z",
        "max-page-size=65536",
        "--build-id=none",
    ]
    exe = DEST / "ecrin-autotest"
    run(
        [
            *ld,
            "-static",
            "-e",
            "_start",
            "-o",
            exe,
            DEST / "start.o",
            DEST / "witness.o",
            DEST / "oss.o",
        ]
    )
    libraries = []
    for name in ("oss", "text"):
        lib = DEST / ("libecrin_" + name + ".so")
        run(
            [
                *ld,
                "-shared",
                "-z",
                "relro",
                "-z",
                "now",
                "-soname",
                lib.name,
                "-o",
                lib,
                DEST / (name + ".o"),
            ]
        )
        libraries.append(lib)
    package([exe, *libraries, ENGINE / "arm/NOTICE", ENGINE / "arm/LICENSE", HERE / "LIRE.md"])
    print(f"{ARCHIVE.name} · {ARCHIVE.stat().st_size} octets · exécution sur carte à faire")


if __name__ == "__main__":
    build()
