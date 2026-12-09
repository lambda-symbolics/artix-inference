# Deploy compact prefill at 896 tokens

I deployed llama.cpp `b81a7a0` with cache `692c855` and enabled `LLAMA_TRY_COMPACT_QSA=1`. Qwen uses batch and microbatch 896, Q8 K/V, six threads and a 768-token thinking budget. Compact decode and MTP are off.

| Qwen request | New tokens | Cached tokens | Prefill (s) | HTTP (s) |
| --- | ---: | ---: | ---: | ---: |
| A1 | 172,016 | 0 | 92.362 | 92.580 |
| B1 | 78,176 | 13 | 38.881 | 40.710 |
| A2 | 23 | 172,027 | 0.296 | 2.108 |
| B2 | 23 | 78,200 | 0.235 | 2.114 |

I verified the exact retrievals, count and ticket round trip. Inkling and Majorana each passed the 32,825-token cold retrieval and the ticket round trip. I checked one 176,128-token slot per alias, the WireGuard listener and the loaded libraries. Qwen was the only loaded alias and was idle at the end.

Across the rollout I sampled at least 962.516 MiB of free VRAM and 4.762 GiB of MemAvailable. The earlier [same-build comparison](qwen-gsq-prefill.md) measured 608 MiB more free VRAM with compact prefill at 896. The rollout included model switches and is a separate measurement. The timings do not establish a speed gain.

The [paired row reuse rollout](qwen-paired-attention.md#deploy-paired-row-reuse) followed this one. If the compact profile is active, use `deploy-compact.sh rollback` with `LLAMA_URL` set to the WireGuard origin to restore `cda4d15` and keep all three aliases.
