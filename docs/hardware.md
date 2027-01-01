# Connect an expert backend

The [C API](../engine/oss/oss.h) uses an `OssLink` callback for expert computation. The caller owns the buffers and decides which layers are delegated. The host keeps attention, the route and the residual connection. The backend receives the normalized vector, the selected IDs and their probabilities. It returns one mixed vector before the residual.

Start with [the local two-process example](../engine/oss/split/pipe_link.py). Run `python engine/oss/split/bench.py --all` after the quick build. It checks all 15 nonempty layer masks on three synthetic miniature models. This example uses a local pipe and fixed input formats.

## Two full-width cases

```sh
python engine/oss/layer/export_vectors.py
```

Extract the generated `output/Ecrin-experts-v1.zip` into an empty working directory. From that directory run `python fixture.py --replay`. The test generates eight active experts and checks the floating-point outputs. The [protocol](../engine/oss/craft/PROTOCOL.md) describes the input layout and error comparison for a physical device.

The optional FP16 packing follows the logical inputs of [Tiiny's MoeBlockOss operator](https://github.com/Tiiny-AI/tiiny-export/blob/87604424064804890e0f8bc06208a9814e8784de/tiiny_export/vendor/tiiny_craft/tiiny_craft/ops/moe.py#L73-L122). It is a test format. Accelerator layouts, weight conversion, graph compilation and driver integration must be supplied by the backend.

| Stage | Required check |
|---|---|
| Load | Verify the declared tensor dimensions, numeric format, target and available memory. |
| Execute | Preserve the selected four IDs. Read each probability at its global expert index. |
| Return | Check shape and finiteness, then compare against the device fixture. Report any fallback. |
| Fail | Return an error if execution fails. Reset or reopen the session before continuing. |

Report bytes transferred, resident weight size, workspace, host and device time. A successful single-layer test establishes only that layer and input format.

## Compare two CPU processes

Use a [supported dense checkpoint](models.md#run-the-c-decoder-with-real-weights) on a local disk. Run these commands from the repository root after installing the dependencies listed there. The second command runs four short prompts through each layout. The third lets you ask your own question.

```sh
python engine/oss/build.py --native
python tools/compare_split.py ../qwen --first 0 --layers 12
echo "What is the capital of Italy?" | python -m runtime --native small ../qwen --partition block 0 12 --ask small
```

With no partition, the C decoder runs in one process. With a partition, both processes read the same local checkpoint and load disjoint sets of tensors. No weights cross the pipe. Each side reserves space for the attention cache of its own layers. The first layer is numbered zero.

* `ffn 0 12` gives the second process the feed-forward networks of layers 0 through 11. The host still runs attention in every layer. Each of the 12 networks requires one round trip per batch.
* `block 0 12` moves the same 12 layers in full, including attention and its cache. A batch crosses the boundary once in each direction.

The [comparison](../tools/compare_split.py) checks every generated token and every raw score at each prediction against the single-process run. It also checks the traffic counters against the token counts. By default a prompt travels in batches of up to four tokens. Decoding uses one token at a time. Both split modes matched all eight runs on the [two tested revisions](models.md#check-model-switching), with a 2,048-token context limit.

| Model, four prompts each | Data round trips, FFN → block | Total pipe bytes, FFN → block | Bytes moved from host to worker memory budget |
|---|---:|---:|---:|
| SmolLM2-135M | 888 → 74 | 10,604,432 → 883,952 | 59,010,048 |
| Qwen2.5-0.5B | 756 → 63 | 15,347,408 → 1,279,200 | 69,276,672 |

Pipe bytes include vectors and headers in both directions, one greeting and four resets. The memory column counts the change in assigned BF16 weights and C workspace. For Qwen this is 44,110,848 bytes of weights and 25,165,824 bytes of cache. The host releases the same amount. Python objects, operating system buffers and process overhead are outside this calculation.

These measurements cover local data transfer and exact output on two small dense models. They give no speed estimate for an accelerator or a large mixture of experts. A larger block can reduce traffic only if its weights and cache fit on the receiving device. The [expert test](#two-full-width-cases) exercises a separate interface.

### Prompt batch size

A question is available all at once. The two processes can exchange its intermediate values in groups of 4, 8 or 16 tokens. Generated tokens depend on the previous answer and still cross the boundary one at a time. For a block, a prompt of length `P` followed by `G` predictions needs `ceil(P / batch) + G - 1` data round trips. The final prediction needs no further evaluation.

```sh
python tools/compare_split.py ../qwen --prompt-batch 16
echo "What is the capital of Italy?" | python -m runtime --native small ../qwen --partition block 0 12 --prompt-batch 8 --ask small
python tools/compare_split.py ../qwen --sweep
```

The first command compares FFN and block at one size. The last measures the block layout in all six orders of 4, 8 and 16. Each load gets one untimed warm-up, followed by the same four questions. Time to first token includes tokenization, both resets and the first prediction. It excludes loading weights, score copies and text rendering. The JSON includes all 24 times per size and the median for each question. Run the same command with the other model folder. Use a single CPU variant throughout a comparison.

| Model, first 12 layers | Tokens per transfer | Data round trips | Total pipe bytes | Extra C workspace per process vs 4 |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 4 | 74 | 883,952 | 0 |
| SmolLM2-135M | 8 | 54 | 882,992 | 86,016 |
| SmolLM2-135M | 16 | 44 | 882,512 | 258,048 |
| Qwen2.5-0.5B | 4 | 63 | 1,279,200 | 0 |
| Qwen2.5-0.5B | 8 | 45 | 1,278,336 | 212,992 |
| Qwen2.5-0.5B | 16 | 36 | 1,277,904 | 638,976 |

Each row covers four questions with identical token IDs and bitwise-identical scores to the single-process reference on the same build. Increasing the batch removes 48 bytes of headers per avoided exchange. The activation payload stays constant. Workspace grows by `(batch - 4) × (4 × width + 2 × hidden) × 4` bytes per process. Four remains the default. Measure latency on your hardware before picking a larger setting.

The original C entry points keep their four-position limit. Pair `oss_dense_slice_memory_batched` with `oss_dense_slice_open_batched` for wider inputs. Both endpoints must use the same size. A short tail is allowed. The AVX2 code processes up to four positions at once inside each transfer.
