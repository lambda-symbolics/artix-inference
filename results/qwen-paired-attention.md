# Replay paired attention on captured Qwen rows

I captured the compact rows used by Qwen4-35B-A3B on `b81a7a0` at 896/896, with Q8_0 K/V storage and lazy CPU placement of the per-layer embedding tensor. I used the mixed public llama.cpp prose and code corpus from the earlier overlap test. The capture covered positions 129,920 through 130,815 and matched `indexer_rows` to the input of `fattn_qsa_rows` on all ten compact layers. Vulkan reported 130,816 KV cells, capacity 2,051, staged F16 and one split. Each layer used two KV heads and a query-to-KV head ratio of eight.

I replayed the captured rows on the RX 7800 XT with synthetic Q/K/V and the fixture at llama.cpp `a64c923`. Each layer and arm contributed 22 measured samples after four warm-up rounds. The table gives the mean of the ten layer medians. Full times include the list merge for the paired arms and both K/V conversions for the F16 arms. Attention times exclude those steps.

| K/V format | Original attention | Duplicate attention | Union attention | Original full | Duplicate full | Union full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Q8_0 | 8.620 ms | 8.472 ms | 6.713 ms | 8.364 ms | 8.534 ms | 6.832 ms |
| Staged F16 | 7.503 ms | 7.330 ms | 5.766 ms | 8.154 ms | 8.329 ms | 6.822 ms |

The F16 union took 16.3% less full time than the original F16 route on average. It was faster on all ten layers, by 14.7% to 19.9%. Pairing without deduplication increased the full time. Direct Q8_0 and staged F16 had similar full times for the union, so I would test F16 first to isolate the effect of pairing from the effect of changing formats.

Across ten layers, the union reduced logical visits from 18,363,520 to 13,641,520 (25.7%). The original, duplicate and union arms traversed 293,440, 291,200 and 215,276 logical tiles, respectively. These counts do not measure memory traffic. The merge used 7,352,576 bytes of scratch, and the two F16 histories used 267,911,168 bytes at this depth.

All 60 CPU comparisons passed. The largest absolute error against the CPU was 0.000305, and the largest normalized mean squared error against the original Q8_0 control was 3.58 × 10⁻⁶ when rounded up. Capture sampled at least 1,219.7 MiB free VRAM and 13.614 GiB MemAvailable. I verified the original production service with Majorana loaded before running the standalone replay. The replay sampled at least 3,033.6 MiB free VRAM and 13.306 GiB MemAvailable.

This test measures the attention kernel on real row lists. It does not measure end-to-end prefill.

## Verify the paired route in Qwen

I tested the opt-in Vulkan backend from `5b7c8cc` against CPU attention with the graph test from `755e37e`. The generated-row case used the Qwen tensor layout at 16,384 KV cells and 896 queries. The largest absolute error was 0.002452 in both arms. With pairing on, Vulkan dispatched 448 pairs in one split after staging the K/V as F16. The 64-query case at 176,128 KV cells still passed on the original route.

I then ran a separate traced full-window replay on Qwen. Vulkan reported 2,420 paired dispatches, up to 170,496 KV cells. All used 896 queries, staged F16 and one split. The exact retrievals, count and ticket passed. Both cache returns processed 23 new tokens. Free VRAM and MemAvailable stayed above the resource floors. I excluded this traced run from the latency comparison.

## Measure full-window prefill without tracing

I ran four fresh Qwen workers on the RX 7800 XT in off/on/on/off order. All four used the same private Vulkan library, the other engine libraries from `b81a7a0`, and server cache `692c855`. The workers used one 176,128-token slot, batch and microbatch 896, six threads, Q8_0 K/V storage and a 768-token reasoning cap. Compact attention staged K/V as F16 in both arms. Only pairing changed.

| Arm | Pairing | Engine prefill at 172,016 tokens (s) | HTTP (s) | Minimum free VRAM (MiB) | Minimum MemAvailable (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Off | 92.781 | 93.040 | 1,353.719 | 4.760 |
| B1 | On | 90.148 | 90.381 | 1,353.934 | 4.784 |
| B2 | On | 90.703 | 90.954 | 1,395.641 | 4.703 |
| A2 | Off | 92.953 | 93.204 | 1,649.062 | 4.689 |

Both paired runs were faster than both controls. Mean engine prefill fell from 92.867 s to 90.426 s, a reduction of 2.441 s (2.63%). At 78,176 new tokens it fell from 39.046 s to 38.082 s (2.47%). The 16.3% kernel result above is separate. Neither paired run reached 90 s at 172,016 tokens.

Every arm passed the exact retrievals, count and ticket. Both cache returns in each arm processed 23 new tokens. I restored and independently checked the original service with Majorana loaded. I did not deploy the paired backend.

## Partition the list merge by rank

I compared the original union against llama.cpp `47e3a2f` in the same fixture run on the RX 7800 XT. I split the ordered merge into one range per lane. Each lane searches for the start of the range and merges the entries in order. The attention pipeline and F16 staging were identical. The table gives the mean of ten layer medians on the same captured rows used above.

| Stage | Original union | Rank-partitioned union |
| --- | ---: | ---: |
| Merge and barrier | 0.334 ms | 0.129 ms |
| Attention | 5.798 ms | 5.787 ms |
| Full | 6.803 ms | 6.590 ms |

The merge took 61.6% less time. The full fixture took 3.13% less time. The two F16 unions returned identical output on the edge cases and all ten captured layers. The fixture passed 42 edge and 70 captured-row CPU comparisons across all arms. The lowest samples were 3,033.703 MiB of free VRAM and 13.171 GiB of MemAvailable. These are fixture measurements. I did not deploy the new merge.

## Measure the rank merge in Qwen

I compared the original merge in `5b7c8cc` with the rank merge in `47e3a2f`. I kept pairing enabled in all four runs and changed only the merge shader. I used the same settings and gates as in the previous full-window comparison.

| Arm | Merge | Engine prefill at 172,016 tokens (s) | HTTP (s) | Minimum free VRAM (MiB) | Minimum MemAvailable (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Original | 90.309 | 90.570 | 1,483.395 | 4.752 |
| B1 | Rank | 91.360 | 91.618 | 1,399.121 | 4.809 |
| B2 | Rank | 90.029 | 90.291 | 1,336.121 | 4.736 |
| A2 | Original | 90.436 | 90.685 | 1,353.629 | 4.773 |

Mean engine prefill was 90.372 s with the original merge and 90.694 s with the rank merge. At 78,176 new tokens the means were 38.225 s and 38.024 s, respectively. The full-window timings do not establish an end-to-end gain from the rank merge.

In a separate traced run I measured 89.890 s of engine prefill and 90.146 s over HTTP. I counted 2,420 paired dispatches, up to 170,496 KV cells. I did not repeat the sub-90 s engine result in the untraced comparison. All five runs passed the exact retrievals, count and ticket. Both cache returns in every run processed 23 new tokens. I verified the restored production service with Majorana loaded. I did not deploy either merge.

## Keep paired queries in registers

I used [the register variant](https://github.com/lambda-symbolics/llama.cpp/commit/0383b01) in the [paired fixture](https://github.com/lambda-symbolics/llama.cpp/commit/b5a15cf). I kept the original union merge and F16 K/V staging. Both variants returned identical output on the edge cases and the same ten captured layers. The fixture passed 42 edge and 70 captured-row CPU comparisons across all arms.

The mean of ten layer medians rose from 5.813 to 8.433 ms for attention alone and from 6.799 to 9.313 ms with the merge and conversion included. The register variant was slower on every layer. The lowest samples were 3,033.418 MiB of free VRAM and 13.216 GiB of MemAvailable. I did not enable the register variant in the model backend.

## Reuse the paired cell indices

In [the reuse variant](https://github.com/lambda-symbolics/llama.cpp/commit/e698240), I fetch the selected cell indices before each dimension loop and reuse them as I read the keys and values. I kept the original union merge and F16 K/V staging. Both arms returned identical output on the edge cases and the same ten captured layers. The [fixture](https://github.com/lambda-symbolics/llama.cpp/commit/0443d2d) passed 42 edge and 70 captured-row CPU comparisons across all arms.

The mean of ten layer medians fell from 5.801 to 5.092 ms for attention alone, a reduction of 12.2%. With the merge and conversion included, it fell from 6.809 to 6.130 ms, a reduction of 10.0%. The lowest samples were 3,033.512 MiB of free VRAM and 13.188 GiB of MemAvailable. These are fixture measurements.

### Measure reuse in Qwen

I used the same private Vulkan library in all four untraced runs. I kept pairing enabled and set `GGML_VK_TRY_QSA_REUSE_PAIRED_ROWS=1` in B1 and B2. The [Vulkan integration](https://github.com/lambda-symbolics/llama.cpp/commit/cf13b52) passed eight comparisons against the CPU in each arm. The maximum absolute error was 0.002452 in both arms. In a separate traced run I verified 2,420 dispatches with reuse enabled, up to 170,496 KV cells. I excluded that run from the table.

| Arm | Reuse | Engine prefill at 172,016 uncached tokens (s) | HTTP (s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Off | 90.271 | 90.535 | 1,395.633 | 4.734 |
| B1 | On | 88.827 | 89.084 | 1,465.691 | 4.723 |
| B2 | On | 88.984 | 89.251 | 1,623.129 | 4.728 |
| A2 | Off | 90.344 | 90.594 | 1,528.957 | 4.700 |

Mean engine prefill fell from 90.308 s to 88.906 s (1.55%). Mean HTTP time fell from 90.564 s to 89.167 s (1.54%). Both candidate runs took less than 90 s by either measure. The exact retrievals, count and ticket passed in all runs. Each return processed 23 new tokens. After the trial, I restored and verified the production service with Majorana loaded.

## Deploy paired row reuse

I installed Vulkan `cf13b52` over the `b81a7a0` engine libraries and kept server cache `692c855`. I enabled `GGML_VK_TRY_PAIRED_QSA=1` and `GGML_VK_TRY_QSA_REUSE_PAIRED_ROWS=1`. The model preset was unchanged.

| Qwen request | New prompt tokens | Engine prefill (s) | HTTP (s) |
| --- | ---: | ---: | ---: |
| A1 | 172,016 | 88.832 | 89.096 |
| B1 | 78,176 | 37.575 | 39.501 |
| A2 | 23 | 0.298 | 2.086 |
| B2 | 23 | 0.272 | 2.265 |

A1 had no cached tokens. I verified the exact answers from all four requests, the count and the ticket round trip. Inkling and Majorana each passed a cold retrieval near 32k tokens and the ticket round trip. The lowest samples were 963.141 MiB of free VRAM and 4.658 GiB of MemAvailable. After the deployment, I verified the WireGuard listener, the worker settings and the mapped libraries again. Qwen was the only loaded alias and was idle.

This was one rollout replay. Use the matched trial above to estimate the effect of row reuse. To restore the compact `b81a7a0` profile, follow the [rollback instructions](../SETUP.md#deploy-paired-row-reuse).
