# Try compact attention for single-query decode

I tested [llama.cpp `7981a93`](https://github.com/lambda-symbolics/llama.cpp/commit/7981a93) on the RX 7800 XT. I rebuilt the Qwen model graph and used the Vulkan library from `b81a7a0`. I set `LLAMA_TRY_COMPACT_QSA_DECODE=1` for the one-query path and left `LLAMA_TRY_COMPACT_QSA=1` set for prefill.

The 11 attention fixtures passed on CPU and Vulkan. Vulkan differed from the CPU reference by at most 0.0013954 across all shapes and 0.0003522 across the single-query cases. All nine Vulkan membership fixtures matched the CPU mask, including the case with one query and 172,032 KV cells.

I traced 32 decode steps after 172,016 synthetic tokens. After the start of generation I counted 320 `TOP_K_ROWS` dispatches and 320 compact Q8 attention dispatches. Compact attention used 2,051 row slots, 33 splits and either 172,032 or 172,288 allocated KV cells. I also observed the pooled Q8_0 BT1 indexer at 43,008 pooled keys. The trace establishes the route. I did not use the trace for wall time comparisons.

## Decode timing

I used the same build and flags for all four arms except for `LLAMA_TRY_COMPACT_QSA_DECODE`. I used Q8_0 K and V, batch and microbatch 896, and six CPU threads. Each arm ran 128 decode steps after 172,016 untimed synthetic tokens. I disabled tracing for all four arms.

| Arm | Compact decode | Decode (s) | Tokens/s | Minimum free VRAM (MiB) | Minimum MemAvailable (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Off | 1.617986 | 79.111 | 863.457 | 10.418 |
| 2 | On | 1.468024 | 87.192 | 1,187.734 | 10.242 |
| 3 | On | 1.474753 | 86.794 | 915.957 | 10.255 |
| 4 | Off | 1.591582 | 80.423 | 1,045.457 | 10.376 |

I measured 79.76 tokens/s with compact decode off and 86.99 tokens/s with it on, using 256 tokens divided by the summed decode time for each setting. That is a 9.1% gain in this run. I verified the engine, Vulkan library and model mappings for all four arms. The sampled VRAM minima varied between repeats, so I did not infer a VRAM saving from them.

I verified that production was restored with compact prefill enabled and compact decode disabled. The benchmark measures decode execution rather than text correctness.

## Isolated router replay

I replayed the full window on a loopback router with compact prefill and compact decode enabled. I used the production presets and verified the mapped engine, Vulkan and cache libraries. The Qwen run passed both exact retrievals and their cache returns, the exact count, and the ticket round trip.

| Request | New tokens | Cached tokens | Generated tokens | Engine prefill (s) | Engine decode (s) | HTTP (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 172,016 | 0 | 12 | 92.287 | 0.184 | 92.514 |
| B1 | 78,176 | 13 | 12 | 39.197 | 0.173 | 41.709 |
| A2 | 23 | 172,027 | 20 | 0.348 | 0.300 | 2.216 |
| B2 | 23 | 78,200 | 18 | 0.236 | 0.246 | 2.038 |
| A-count | 34 | 172,069 | 328 | 0.313 | 3.954 | 5.268 |

I switched to Inkling and then Majorana. I verified exact retrieval at 32k and a ticket round trip on both models before switching back to Qwen. Across 1,236 samples, I measured at least 962.383 MiB of free VRAM and 4.796 GiB of MemAvailable.

I removed the loopback router and independently verified the restored production profile, mapped libraries, idle Qwen worker and disabled compact decode flag. I used this replay to check correctness and memory headroom. There was no matched service timing comparison and no rollout.
