# Comparing expert calculations

Run `python tools/check.py` first. Use one of the following commands for your host.

```sh
python engine/oss/layer/compare.py --variant avx2 --repeats 20
python engine/oss/layer/compare.py --variant neon --repeats 20
```

The scalar and SIMD builds use the same host, weights, vectors and expert IDs. Two warmup rounds precede alternating measurements. Each repetition includes two cases. The program checks repeated results and the maximum absolute and relative L2 errors. The ratio is the median reference time divided by the median candidate time.

**Scope** — one mixture of four experts in layer 35. Routing, attention, the output head, device transfers and file loading are outside this timer. No end-to-end throughput can be inferred from this number.

Run the scalar and vector variants through the independent NumPy reference with `bench_layer.py --variant scalar` and the corresponding `--variant avx2` or `--variant neon`. The reference dequantizes synthetic MXFP4 blocks in FP64, applies the clipped gated activation and combines the results before the residual.

## Two experiments adapted from Strata

- `python engine/oss/layer/compare.py --variant avx2 --prefetch --repeats 20` compares the same SIMD kernel with and without prefetch. The [Strata row prefetch technique](https://github.com/Niko1221/Strata/blob/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine/include/strata/kernels/cpu/row_prefetch.hpp) is adapted to two separate packed arrays, two rows ahead, bounded to the current expert. Both outputs must match bit for bit. Prefetch stays off by default. On ARM64 use `--variant neon`.
- `python engine/oss/layer/residency.py --steps 512 --slots 16` compares least-recently-used eviction with an adaptation of [Strata's dual-timescale score](https://github.com/Niko1221/Strata/blob/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine/include/strata/hy4flash_gguf/expert_heat.hpp). The latter discounts old hits using half-lives of 3 and 100 steps. It protects current readers and scans all eligible residents. No speculative tokens or near-miss bonuses are used. The C router makes the decisions on random inputs, clustered inputs and a change of cluster group halfway through the run.

Residency is a simulation. Each miss is charged the size of one complete expert, including a miss that bypasses the cache. Read counts are idealized. Real PCIe traffic, time and power must be measured independently. See the [Strata license](../LICENSES/strata.txt).

## Reporting results

Record the revision, compiler, host, CPU mode, command, repetitions, warmup count, all sample times and error statistics. Keep slow and inconclusive runs. For a full model, report the exact weights, prompt and generated lengths, time to first output, sustained generation speed, power and memory separately.
