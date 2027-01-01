# Écrin • single expert block evaluation v1

This synthetic test targets one decoded position at a time, before the residual addition. Two independent cases use GPT-OSS-120B tensor dimensions. There are no learned weights, performance claims, hardware dependencies or vendor binaries in this fixture. This is a draft evaluation protocol. No hardware run is implied.

## Replay the reference

Extract to one directory. With Python 3.11 and NumPy (version recorded in manifest.json), run `python -B fixture.py --replay`. The program checks the eight input and result files, regenerates the 48 tensors for the eight active experts and verifies two FP16 results. No network or accelerator is used. SHA-256 here checks consistency with this copy of the manifest. Obtain the archive from a trusted source.

## Run on a device

For i = 0 and 1, use all three inputs below for one invocation. Files contain raw contiguous arrays in little-endian order.

| File | Tensor | Shape | Bytes |
|---|---|---|---:|
| i.hidden.f16 | Normalized hidden states, IEEE binary16 | [1,1,2880] | 5760 |
| i.ids.i32 | Selected expert IDs, signed int32 | [1,4] | 16 |
| i.prob.f16 | Expert probabilities, IEEE binary16 | [1,128] | 256 |
| i.expected.f16 | Expected expert mixture before residual, IEEE binary16 | [1,1,2880] | 5760 |

Weights in `fixture.generate_weights()` are indexed by global expert ID. Its mapping holds six arrays per expert in the order of `fixture.WEIGHT_FIELDS`. Only these eight IDs are used. If the graph needs all 128 slots, initialize unused block codes and biases to zero and scales to 127. Keep the 128 IDs and the external top four. Do not select or normalize a second time. The FP16 probability sum may differ slightly from one.

Each MXFP4 byte stores the even element in the low nibble. A shared E8M0 scale covers 32 values. Each projection has a BF16 bias stored as uint16 bits. Gate and up rows alternate starting with gate. Apply the clipped GPT-OSS activation in `layer_reference.activation`, project down, weight each output by its probability at the global expert index and sum. `fixture.reference` calculates in FP64 from the packed inputs and rounds the final value to FP16. This is the numerical target before any vendor-specific requantization. Report transformations, clipping and weight expansion. A cast of the MXFP4 bytes to a different four-bit format is invalid.

## Record and compare

Freeze separate maximum absolute and relative L2 error limits before the run. Record their justification. Save the two actual device outputs to a separate directory as `0.out.f16` and `1.out.f16`. Replace the placeholders in `python -B fixture.py --outputs RESULTS --max-abs ABS --max-l2 REL` with that directory and the two limits. The program fails on missing, nonfinite or malformed outputs or if either error exceeds its limit in either case. A passing comparison alone cannot establish that the outputs came from hardware.

Return device and host part numbers, memory sizes, software versions, exact graph and weight format, compilation log, operator placement and any CPU fallback, peak memory on each side, transfers, wall and device times, warmup count, raw timings and output files. Identify the hardware counter or trace used as evidence. Run one accelerator only. Separate cold initialization from at least 30 alternating warm executions of each case. This experiment does not validate attention, cache management, all 36 layers, a trained model or sustained text generation.
