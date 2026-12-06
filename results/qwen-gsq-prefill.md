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
