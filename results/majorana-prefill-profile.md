# Profile Majorana prefill at 172,063 tokens

I ran Majorana-1 Q2_K on the RX 7800 XT with Vulkan `b81a7a0` and server cache `692c855`. The worker used one 176,128-token slot, batch 512, microbatch 256, six threads, Q8_0 K and Q4_0 V. The ticket round trip and the exact retrieval passed. The retrieval processed 172,063 uncached tokens.

Engine prefill took 429.355 s with Vulkan timing enabled. The earlier uninstrumented run at the same width took 383.553 s. I used the instrumented run to attribute GPU work, not to compare latencies. The lowest resource samples were 3,274.227 MiB of free VRAM and 13.083 GiB of MemAvailable. I verified the original production alias, settings, libraries and listener after the run.

I summed 29 complete timing blocks from the worker. They include the ticket and retrieval decode. I assigned each timed group to the first operation in the group. The total of 359.597 GPU s is a sum of GPU timestamps, not elapsed time. The table counts the groups attributed to each first operation, including fused operations that follow it.

| First operation | GPU s | Share of total | Groups |
| --- | ---: | ---: | ---: |
| `FLASH_ATTN_EXT` | 171.644 | 47.7% | 44,064 |
| `MUL_MAT_ID` | 79.299 | 22.1% | 65,376 |
| `MUL_MAT` | 34.567 | 9.6% | 491,294 |
| All others | 74.086 | 20.6% | 2,634,385 |

| Attention shape | GPU s | Groups |
| --- | ---: | ---: |
| Multiple queries, more than 1,280 KV cells | 158.269 | 5,360 |
| Multiple queries, at most 1,280 KV cells | 11.925 | 27,328 |
| One query | 1.451 | 11,376 |

Of the 158.269 GPU s in the deep multiquery group, 67.089 s came from calls with at least 131,072 KV cells. The largest KV extent was 172,288 cells, including padding. This points to deep attention as the first kernel to test. The operation labels include tensor shapes but do not distinguish the CM1 shader variants or measure the time spent building relative-bias indices on the CPU.