# Écrin roadmap

[Home](README.md) · [Guide en français](docs/FR.md) · [Open issues](https://github.com/Misterbra/ecrin/issues) · [Contributing](CONTRIBUTING.md)

**Goal** — Run a large model offline on a computer small enough to carry in a bag. This repository covers the software people can test together. It includes local model selection, reference inference, memory placement, device interfaces and reproducible tests.

## Where we are

| Stage | What works | Evidence still needed |
|---|---|---|
| Local chat | SmolLM2 → Qwen2.5 → SmolLM2 worked on a PC CPU with Transformers, directly and through [its local server](docs/models.md#use-transformers-serve). | Reproduce switching across different servers and model families. |
| C inference | [Eight short checks](docs/models.md#verify-with-a-second-implementation) matched Transformers on two trained dense models. The full-width mixture of experts uses synthetic weights. | Repeat the checks on ARM64. Compare one trained mixture-of-experts layer against an independent implementation. |
| Split computation | [Two CPU processes](docs/hardware.md#compare-two-cpu-processes) reproduced the raw scores of SmolLM2 and Qwen2.5 with both partitions. [Prompt batches of 4, 8 and 16](docs/hardware.md#prompt-batch-size) preserve scores on both models. | Verify a trained expert layer on a physical accelerator. Measure memory, transfers and elapsed time. |
| Portable inference | We have a concept and a target of 70B or larger mixture-of-experts models. | Demonstrate a complete trained model running offline on the device. Measure memory, sustained speed and output quality. |

GPT-OSS-120B is one test case. A successful test of one layer does not establish that the full checkpoint fits, runs or meets a speed target.

## Work in order

1. **Now — reproduce model switching on other CPUs.** Run A, B and A again in one process with [the C decoder](docs/models.md#run-the-c-decoder-with-real-weights) or a local service. Confirm which model answered each time, including missing and unavailable models. [Try the check](docs/models.md#check-model-switching).
2. **Next — reduce memory traffic.** Replay identical expert selections under different memory limits. Compare bytes read and correctness, then verify the most useful cases on real ARM hardware.
3. **On an accelerator — reproduce the reference output.** Start with [two fixed inputs](docs/hardware.md#two-full-width-cases). Record memory, copies and synchronized execution time. Keep simulated results separate.
4. **End to end — run a trained large model.** Record the model revision, format, precision, context length, peak memory on each processor, answer quality and sustained tokens per second. Repeat with another compatible model.

## Pick a first task

| What you have | First action | A useful contribution |
|---|---|---|
| Python 3.11+ and a PC | [Run the local tests](#start-with-python). If you run a local chat server, try [switching two IDs](docs/models.md#check-model-switching). | A reproducible compatibility report or a small test for a new server response. |
| A CPU and a supported local BF16 model | [Time three input sizes](docs/hardware.md#prompt-batch-size) with `--sweep`. | Share the JSON, CPU, build and model revision. Compare latency, traffic and memory. |
| A Linux ARM64 computer | [Run the NEON comparison](docs/benchmarks.md) with the scalar reference. | CPU, compiler, flags, raw timings and numerical errors, including any failure. |
| Python, NumPy and Clang | After the [quick build](README.md#run-the-c-checks-without-a-model), run `python engine/oss/layer/residency.py --steps 512 --slots 16`. | Compare the existing policies on a changing workload. Suggest a test that would catch a bad eviction. |

## Start with Python

From the repository root, run

```sh
python -m unittest discover -s runtime -v
```

This first check uses only Python and loopback sockets. No model files or special hardware are needed. For a live run use your own trusted local service or local checkpoints.

Search [existing tasks](https://github.com/Misterbra/ecrin/issues) before opening a new one. Share the commit, OS, tool versions, command, expected result and observed result. Remove personal folders, private text, credentials and machine names. We welcome reports and pull requests in English or French.
