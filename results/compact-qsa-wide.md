# Compare compact attention at wider Qwen batches

I tested the [wider compact build](https://github.com/lambda-symbolics/llama.cpp/commit/b81a7a0) with cache `692c855`. The trials used GSQ-RCO IQ2_S, one 176,128-token slot, Q8 K/V, six threads and a 768-token thinking budget. I set the batch and microbatch to the same width. I tested compact selection and attention against the CPU and Vulkan fixtures before running the model.

| Batch and microbatch | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| ---: | ---: | ---: | ---: | ---: |
| 896 | 92.525 s | 92.765 s | 1,350.164 MiB | 4.735 GiB |
| 960 | 93.537 s | 93.775 s | 1,526.766 MiB | 4.787 GiB |
| 1,024 | 92.915 s | 93.154 s | 1,429.328 MiB | 4.779 GiB |

I timed these runs without tracing. All three processed 172,016 uncached tokens and passed the exact retrievals, the count from 1 to 80 and the ticket round trip. Both cache returns processed 23 new tokens. In separate traced runs I counted ten compact attention dispatches at full batch width and at least 170,000 KV positions for each wider batch. I also verified the pooled radix selector and the dense, routed and hyper-connection up F16 routes at both widths. I kept 896 as the candidate for deployment because widening did not improve prefill in this comparison. The earlier same-build off/on test at 896 measured 608 MiB more free VRAM with compact attention.

## Try depth-one MTP at 896

I kept Q8 K/V in the target context and used Q4 K/V and a microbatch of 512 in the draft context. The combined planner estimated 15,052 MiB of allocations and 549 MiB free after the 767 MiB allowance. During the first cold request I sampled 444.777 MiB free VRAM, below the 512 MiB floor. The guard stopped the trial before the request finished. I did not establish draft acceptance or decode speed. I kept MTP disabled and verified the restored production router.
