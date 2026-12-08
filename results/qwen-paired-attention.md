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

This test establishes a kernel gain on real row lists. It does not measure end-to-end prefill. The next comparison needs the same model, profile and full-window requests on a private build, with the paired route verified separately from timing.
