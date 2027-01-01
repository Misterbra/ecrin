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
