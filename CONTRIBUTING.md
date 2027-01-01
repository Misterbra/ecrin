# Contributing to Écrin

Issues and pull requests in English or French are welcome. A single reproducible result is a useful contribution.

The [roadmap](ROADMAP.md) lists the current priority, the evidence needed at each stage and three starting points. Check [open issues](https://github.com/Misterbra/ecrin/issues) for work in progress.

## First run

To help with model selection or local chat, run `python -m unittest discover -s runtime -v` with Python 3.11 or newer. See the [adapter guide](docs/models.md).

Use 64-bit CPython 3.11 or 3.12 and Clang with a native linker. The tested host is Windows x64 with Clang 19 and LLD. Linux x86-64, Linux ARM64 and Apple Silicon have native build paths that still need independent machine reports. For a minimal run, NumPy is enough. The text tests use `regex`. Optional tokenizer cross-checks use `tiktoken` if present.

```sh
python -m venv .venv
```

Activate the environment for your shell. Install the dependencies if needed, then run

```sh
python -m pip install -r requirements.txt
python tools/check.py
python tools/check.py --full
```

The Python scripts never install anything themselves. Put Clang and the appropriate LLD frontends on PATH or set `ECRIN_CLANG` and `ECRIN_LLD` to the compiler and generic LLD driver. On Windows, the quick build uses `lld-link`. The additional `--cross` option needs Node.js, Clang with WebAssembly and AArch64 targets, `wasm-ld`, `ld.lld`, `llvm-nm`, `llvm-readelf` and `llvm-objdump`. It builds Linux ARM64 artifacts and inspects them from Windows.

## Pick one change

1. Reproduce the baseline on the same host. Keep a note of the commit and compiler flags.
2. Change one kernel, input conversion or placement rule. Include a numerical test that would catch a wrong implementation.
3. Run the same command again. Share the raw samples, warmup count, model or synthetic profile, hardware model, operating system, precision and maximum errors. Label host-only and simulated results.
4. Describe any third-party source, revision, license and changes. Preserve required notices. Keep generated binaries and model files outside the patch.

Use `git diff --cached --stat` and review the diff before sending it. Remove personal directories, machine names, tokens, private data and unedited terminal logs. Only share weights or inputs you have permission to distribute.

## Useful first tasks

| Interest | Starting point | Useful result |
|---|---|---|
| Local engines | [Model interface](runtime/local.py) | A second working engine with a reproducible model selection test |
| C or SIMD | [Projection](engine/oss/layer/avx2.h) | Accuracy and timings for one alternative kernel |
| ARM | [NEON](engine/oss/arm/mxfp4.h) | Native ARM64 results, compiler version and CPU model |
| Memory scheduling | [Residency experiment](engine/oss/layer/residency.py) | A new policy evaluated against both existing policies on identical routes |
| Hardware integration | [Device interface](docs/hardware.md) | Output errors, transfers and measured execution on a physical device |

By submitting a contribution, you confirm that you have the right to submit it under the [project license](LICENSE).
