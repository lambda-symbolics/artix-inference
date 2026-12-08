# Try compact attention for single-query decode

I tested [llama.cpp `7981a93`](https://github.com/lambda-symbolics/llama.cpp/commit/7981a93) on the RX 7800 XT. I rebuilt the Qwen model graph and used the Vulkan library from `b81a7a0`. I set `LLAMA_TRY_COMPACT_QSA_DECODE=1` for the one-query path and left `LLAMA_TRY_COMPACT_QSA=1` set for prefill.

The 11 attention fixtures passed on CPU and Vulkan. Vulkan differed from the CPU reference by at most 0.0013954 across all shapes and 0.0003522 across the single-query cases. All nine Vulkan membership fixtures matched the CPU mask, including the case with one query and 172,032 KV cells.

I traced 32 decode steps after 172,016 synthetic tokens. After the start of generation I counted 320 `TOP_K_ROWS` dispatches and 320 compact Q8 attention dispatches. Compact attention used 2,051 row slots, 33 splits and either 172,032 or 172,288 allocated KV cells. I also observed the pooled Q8_0 BT1 indexer at 43,008 pooled keys. The trace establishes the route. I did not use the trace for wall time comparisons.
