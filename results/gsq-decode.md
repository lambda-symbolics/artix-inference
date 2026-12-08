# Measure GSQ decode at 172,016 tokens

I used the GSQ-RCO IQ2_S weights on the RX 7800 XT, the stock `llama-bench` and core libraries, and the Vulkan library from `cda4d15`. I used six CPU threads, 896 for the batch and microbatch, and Q8_0 for both attention caches. The benchmark prefilled 172,016 synthetic token IDs before timing generation. This is a decoder benchmark, not a chat completion.

The untraced run measured **80.36 tokens/s** over 128 tokens in 1.593 s. The lowest samples were 876.6 MiB of free VRAM and 10.37 GiB of MemAvailable.

I profiled a separate run over 32 tokens. I counted 32 complete timing blocks after the generation marker. The trace confirmed `lightning_indexer_bt1_pooled_q8_0` at 43,008 pooled keys with a stride of 272 bytes.

| Vulkan operation group | GPU time over 32 tokens (ms) | Dispatches |
| --- | ---: | ---: |
| Pooled indexer and row gather | 42.43 | 320 |
| Q8_0 matvec, m=8192, k=256 | 26.80 | 2560 |
| Q8_0 matvec, m=260, k=8192 | 26.12 | 2528 |
| Flash attention, both cache-depth groups | 40.71 | 288 |

The profiler measures groups of operations. Use the group times for attribution, not as independent kernel costs. I verified that production returned to the original router after both runs.
