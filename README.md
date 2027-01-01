<p align="center">
  <img src="docs/ecrin.png" alt="Écrin enclosure concept in cobalt blue" width="370">
</p>

# Écrin

**Run local models through a common interface and work on how large models fit on small computers.** Our goal is a portable, offline AI device about the size of an external drive. The image shows a digital concept.

You can connect an existing local engine, try a small trained model on a CPU, or help split the work of a larger model between processors. The C engine provides a reference for the last task. GPT-OSS-120B is one test case. The interface lets you choose a different model.

[Roadmap](ROADMAP.md) · [First tasks](ROADMAP.md#pick-a-first-task) · [Guide français](docs/FR.md) · [Connect a model](docs/models.md) · [Run a benchmark](docs/benchmarks.md) · [Try an accelerator](docs/hardware.md) · [Contribute](CONTRIBUTING.md)

**Try it on a PC.** We switched from SmolLM2 to Qwen2.5 and back on a CPU, both directly and through [Transformers Serve](docs/models.md#use-transformers-serve). Transformers and PyTorch generated the answers. [Run the check](docs/models.md#check-model-switching) or [get started with Python alone](ROADMAP.md#start-with-python). A full 70B+ model running on a portable device is still a goal.

## Ask a model on your computer

If you already run a compatible chat server, replace 8000 with its local port. Choose a model ID from the first command for the second one.

```sh
python -m runtime --port 8000
echo "What is the capital of France?" | python -m runtime --port 8000 --ask my-model
```

This client needs only Python 3.11 or newer. You can also [use a small checkpoint directly](docs/models.md#run-a-small-local-checkpoint-directly) with PyTorch and Transformers. Model files stay outside this repository.

## Split one calculation

A useful first question is how much work can stay close to the weights. In one GPT-OSS-120B layer, a router picks four of 128 experts. Those four experts occupy **52,945,920 bytes** in the reference layout. The input and result of the experimental half-precision interface together occupy **11,792 bytes**. If the weights already fit on a device, only the small tensors need to cross the link for this operation. The tests let you measure the trade-offs.

## Run the C checks without a model

Use 64-bit CPython 3.11 or newer, NumPy and Clang. Windows x64 also needs LLD. If needed, use the [pinned Python dependencies](requirements.txt) in a virtual environment. From the repository root, run

```sh
python tools/check.py
```

This builds the native library and checks a miniature decoder, the full-width router and the device input format against independent results. It requires no network access, model weights, GPU or accelerator. A successful run ends with `PASS | synthetic inputs only` followed by a scope reminder.

To run the four selected experts and check the result against a separate NumPy calculation, use

```sh
python engine/oss/layer/bench_layer.py --repeats 5
```

Look for `outputs_checked` equal to 5760, `local_remote_equal` equal to true and the two error measurements. The second process runs on the same host. The benchmark reserves about 1.7 GB of virtual address space. Only the eight selected experts across two cases are populated.

## What works today

| Component | Available evidence |
|---|---|
| [Local model selection](docs/models.md) | [Two trained checkpoints](docs/models.md#check-model-switching) ran on a PC CPU. Server selection and error handling use loopback fixtures. |
| [Model reader](engine/oss/host/reader.py) and [tokenizer](engine/oss/text/codec.py) | Synthetic Safetensors files, BPE tables and Harmony message tests |
| [C11 decoder](engine/oss/oss.c) | Attention, KV cache, routing and next-token predictions on a miniature model |
| [Experts](engine/oss/layer) | GPT-OSS-120B tensor dimensions, synthetic MXFP4 weights and independent FP64 checks |
| [Split execution](engine/oss/split) | Identical predictions across local processes on the miniature model |
| [CPU kernels](docs/benchmarks.md) and [accelerator interface](engine/oss/oss.h) | Scalar and AVX2 tested on x86-64. ARM64 cross-build and fixture replay available |

End-to-end generation from the trained 120B checkpoint and sustained performance on a physical accelerator remain open. No model weights, compiled libraries or board firmware ship in this repository.

## Where a contribution helps

- **People with a local model** can try switching between two IDs and report which server and model formats worked. See the [adapter guide](docs/models.md#contribute-an-adapter).
- **ARM developers** can run the same projection with NEON and report accuracy and timings on real hardware.
- **Inference engineers** can try a different expert placement policy on the same router decisions.
- **Accelerator owners** can run two fixed inputs through a device backend and compare the results with the [reference protocol](engine/oss/craft/PROTOCOL.md).

Start with the [contribution guide](CONTRIBUTING.md). The reference architecture follows [OpenAI GPT-OSS](https://github.com/openai/gpt-oss).

## License

The code is available under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions and the [ARM notice](engine/oss/arm/NOTICE) for changes to the adapted kernel.
