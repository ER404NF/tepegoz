# SCALE-0 CPU Profiling and Memory Report

## Evidence identity

- Code commit: `f78b10a7141a94f379443d2d43c17a439bec6fd9`.
- Build: Release, MinGW GCC 13.1.0, one thread.
- CPU string: `AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD`.
- Warm-up/repeats: 2/9 for every steady-state row.
- Dispersion: p10 and p90 are order statistics from the nine samples.
- Setup: one separately timed allocation/initialization/first-forward/backward
  event; it is not a repeated steady-state measurement.
- Observed process peak working set: 41,459,712 bytes.

These are local CPU/reference measurements. They do not predict a particular
GPU, distributed topology, cloud service, or production corpus.

## Controlled shapes

| Case | Layers | Heads | d_model | d_ff | Batch | Context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 2 | 2 | 32 | 128 | 2 | 16 |
| small | 4 | 4 | 64 | 256 | 2 | 32 |
| medium | 6 | 8 | 128 | 512 | 1 | 64 |

## Median steady-state time

Milliseconds per operation:

| Stage | dev | small | medium |
| --- | ---: | ---: | ---: |
| Matrix multiplication microkernel | 0.0355 | 0.3004 | 4.2407 |
| Attention-score microkernel | 0.0045 | 0.0169 | 0.0640 |
| Causal mask plus softmax microkernel | 0.0074 | 0.0307 | 0.1217 |
| Layer normalization | 0.0043 | 0.0163 | 0.0310 |
| Feedforward ReLU activation | 0.0016 | 0.0065 | 0.0129 |
| Embedding lookup | 0.0068 | 0.0139 | 0.0273 |
| Output projection | 0.2995 | 2.2207 | 4.2894 |
| Complete forward | 1.8081 | 27.8220 | 197.5959 |
| Complete backward | 1.5217 | 23.7435 | 208.2899 |
| Flat gradient accumulation | 0.1378 | 0.7643 | 6.0821 |
| SGD update | 0.1269 | 0.6878 | 5.4126 |
| Adam update | 0.7026 | 3.8547 | 31.0785 |
| Autoregressive sampling plus KV cache | 2.1139 | 25.0356 | 467.7022 |

Important interpretation:

- Attention-score and mask/softmax rows are one-head operation-class
  microbenchmarks. Complete forward/backward rows are the authoritative model
  execution measurements and include every head/layer.
- The backward benchmark reuses one valid prepared forward activation cache;
  setup/forward is not charged to the backward row.
- The KV row resets/prefills one cache session, appends the configured context,
  applies top-k, softmax, and multinomial sampling. It therefore measures an
  autoregressive sequence operation, not one token.
- The medium forward p10/median/p90 was 193.6744/197.5959/286.6479 ms;
  backward was 205.6140/208.2899/219.1369 ms; KV sampling was
  454.0218/467.7022/509.0740 ms. The forward outlier is why median and
  dispersion are reported rather than a single arbitrary sample.

## Setup and I/O

| Stage | p10 ms | Median ms | p90 ms |
| --- | ---: | ---: | ---: |
| dev model setup | 4.6783 | 4.6783 | 4.6783 |
| small model setup | 56.5554 | 56.5554 | 56.5554 |
| medium model setup | 360.4685 | 360.4685 | 360.4685 |
| 64 KiB dataset load | 0.0899 | 0.1155 | 0.1216 |
| Three-record/24 KiB manifest verification | 0.1491 | 0.1754 | 0.1894 |
| Authenticated 8 KiB shard sample | 0.2507 | 0.2630 | 0.2701 |
| Dev Adam checkpoint serialize/publish | 15.1195 | 17.2565 | 19.3064 |

At these controlled sizes, model execution is the bottleneck. This does not
erase TR11's known O(source bytes) shard-sampling performance debt: the fixture
is only 8 KiB and a production corpus was not measured.

## Exact accounting results

Owned payload bytes exclude allocator metadata, stacks, executable code, driver
state, and future backend/framework workspaces. FP16/BF16 rows are estimates;
the current engine does not implement those storage modes.

| Envelope | Parameters | FP32 Adam peak | 16-bit-storage Adam peak | FP32 KV inference | TEZT v5 today |
| --- | ---: | ---: | ---: | ---: | --- |
| 1-layer/1-head oracle, C=64 | 31,328 | 1.80 MB | 1.34 MB | 0.14 MB | Supported |
| Development, 6x128, C=512, B=4 | 1,318,144 | 444.81 MB | 239.27 MB | 8.43 MB | Supported |
| Single-accelerator pilot, 12x768, C=2048 | 86,985,472 | 6.79 GB | 4.44 GB | 499.05 MB | Not supported |
| Multi-accelerator pilot, 24x2048, C=4096 | 1,217,843,456 | 77.83 GB | 53.53 GB | 6.48 GB | Not supported |
| Controlled candidate, 32x4096, C=8192 | 6,479,290,624 | 557.11 GB | 356.31 GB | 34.51 GB | Not supported |

The current TEZT limit is 20,000,000 parameters and 256 MiB. The calculated
larger checkpoint sizes (about 1.04 GB, 14.61 GB, and 77.75 GB respectively)
are migration requirements, not supported files.

Attention is the dominant naïve-training allocation: 1.41 GB, 13.96 GB, and
146.03 GB in the three 16-bit pilot/candidate rows. A scalable backend therefore
needs a memory-efficient attention algorithm rather than a direct device copy
of the reference score/probability layout.

The profiler's largest modeled live training payload was 25,579,648 bytes for
the medium case; observed process peak RSS was 41,459,712 bytes. The difference
is expected because the profiler deliberately holds extra microbenchmark
matrices and includes runtime/executable/allocator overhead. Peak RSS is a
process high-water mark, not a clean heap measurement, so this is an
order-of-magnitude cross-check only.

## Compute envelope formula

For one decoder forward token, the report estimates:

```text
L * (8*d_model^2 + 4*d_model*d_ff + 4*context*d_model)
  + 2*d_model*256 FLOPs
```

This counts multiply-add as two FLOPs and uses training = three forward passes
as a planning approximation for forward plus backward. It excludes optimizer,
communication, recomputation, padding, sparsity, kernel inefficiency, and data
I/O. It is an estimate, not measured accelerator throughput.

| Envelope | Assumed tokens | Estimated training FLOPs | PFLOP-days at sustained 1 PFLOP/s |
| --- | ---: | ---: | ---: |
| Development | 10 million | 1.20e14 | 0.0000014 |
| Single-accelerator pilot | 1 billion | 7.37e17 | 0.0085 |
| Multi-accelerator pilot | 20 billion | 1.93e20 | 2.24 |
| Controlled candidate | 100 billion | 5.15e21 | 59.66 |

Actual wall time must apply measured hardware throughput and utilization after
SC1; theoretical peak numbers are not acceptable evidence.

## Measurement limitations

- One Windows host, CPU, compiler, build, and thread were measured.
- No CPU affinity, frequency lock, thermal telemetry, or independent profiler
  counter capture was available.
- p10/p90 from nine samples is useful dispersion, not a confidence interval.
- The component microbenchmarks isolate operation classes; they are not a sum
  decomposition of complete forward/backward.
- No GPU, accelerator memory, PCIe, NVLink/Infinity Fabric, network, collective,
  distributed checkpoint, production corpus, or physical power-loss result was
  measured.
