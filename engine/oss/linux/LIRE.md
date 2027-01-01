# Linux AArch64 self-test

Run `./ecrin-autotest` as a regular user on little-endian Linux AArch64 with NEON.
The static executable uses only synthetic tensors and writes to standard output.
No network, installation, firmware flash or model download is involved.

A successful run prints `Ecrin MINI | Linux ARM64 | NEON | 14/14 OK` and exits with
status 0. Status 1 means a prediction mismatch. Status 2 means the output could
not be written. Report the board model, Linux version, exit status and text.

The two shared libraries are optional for applications. The executable does not
load them. This test covers a miniature model and does not measure large-model
throughput or exercise an external accelerator. See LICENSE and NOTICE for
the ARM64 kernel attribution.
