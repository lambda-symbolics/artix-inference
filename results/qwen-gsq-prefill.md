# Cold prefill for 172,016 tokens on GSQ-RCO

The fixture starts with zero cached tokens. The worker uses one 176,128-token slot, Q8 KV, Vulkan `72017a5` and cache `692c855`.

| Batch / microbatch | Run | Thinking budget | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 768 / 768 | Earlier live baseline | 512 | 104.231 s | | | |
| 896 / 896 | Isolated | 768 | 98.465 s | 98.680 s | 1,065 MiB | 4.79 GiB |
| 896 / 896 | Live on WireGuard | 768 | 98.382 s | 98.604 s | 1,089 MiB | 4.72 GiB |

I skipped 1024 / 1024 before replay. The fit plan projected less than 512 MiB of free VRAM. I verified the live 768 / 768 worker after restoring it from the isolated trial.

I then deployed 896 / 896 and repeated the replay through the live router. All four alternating retrievals were exact in both 896 / 896 runs. Both returns needed 23 new prompt tokens. The count from 1 to 80 and the ticket round trip passed. I verified both model aliases and checked that the router only listened on WireGuard and loopback. I saved the previous GSQ-RCO preset as `before.ini` for rollback.

The prefill times measure prompt evaluation before generation. See the [earlier replay](qwen-thinking-budget.md#verify-the-live-default) and the [original rollout](qwen-gsq-rollout.json).

## Try a larger batch for the 90-second target

At 960 / 960, the fit plan estimated 15,341 MiB of VRAM. Adding the same 767 MiB allowance left 260 MiB on the 16,368 MiB board. I skipped the replay because the projected headroom was below 512 MiB. I verified the live 896 / 896 worker, including the 768-token thinking budget. The 960 / 960 arm has no measured prefill time.

## Check compact sparse attention

The [compact attention prototype](https://github.com/lambda-symbolics/llama.cpp/commit/8705da603a56e42dc0a898b6db4bf738b0a0e093) passes selected cache rows directly from pooled top-k to attention. This avoids writing and reading a dense mask for the sparse layers. The prototype retains the Q8 cache and selects the same rows.

The ordered rows matched the CPU reference for all 48 queries at four cache depths. The attention fixture matched the mask reference exactly on CPU. With the permuted Qwen KV layout, the worst Vulkan absolute error across five fixture shapes was 0.0013954. The error was 0.00048164 at 896 queries and 0.00024414 at 176,128 cache cells. Both cases used the F16 staging path from Q8.

The first full replay passed retrieval, count and the ticket round trip in 98.700 s of cold prefill. The server filtered Vulkan info messages at the default verbosity, so the log could not establish the dispatch route for that timing. After I sent the opt-in trace directly to stderr, a 13,526-token cold run showed 70 compact attention dispatches. Of those, 50 used 896 queries. The first dispatched at 9,216 cache cells, and all 70 used F16 staging.

The full replay with dispatch tracing took **98.432 s** of cold prefill for 172,016 uncached tokens and 98.640 s for the request. I counted 2,620 compact dispatches across the replay. Of those, 2,580 used 896 queries and 30 ran at depths of at least 170,000 cache cells. All used F16 staging. The A/B/A/B retrievals were exact, both returns needed 23 new tokens, and the count and ticket passed. Minimum free VRAM was 1,658 MiB and minimum MemAvailable was 4.76 GiB. This run used less VRAM than the isolated production build, which had 1,065 MiB free, but the measured cold times differed by 0.033 s. I restored production and did not deploy the prototype.
