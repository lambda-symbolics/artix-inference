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

I verified that production was restored with compact prefill enabled and compact decode disabled. The benchmark measures decode execution rather than text correctness. Before a rollout, run a separate exact full-window service replay that checks alternating cache returns and resource margins.
