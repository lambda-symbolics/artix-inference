# Tuning the deployed Qwen backend

## Router and storage

The supervised router answered on its WireGuard address after the switch to the sparse backend. Qwen, Inkling and then Qwen each returned `maple`. The final Qwen process had the versioned Vulkan library mapped, the sparse option set, one slot and a 176,128-token window. The router passes its environment to both workers. The dispatch change applies only to matching RDNA3 sparse attention shapes.

With a fresh Qwen slot, the deployed router processed 172,016 uncached tokens in 127.27s. In the 172k/78k alternating run, each return processed 23 new tokens. HTTP times were 3.67s for A and 1.96s for B. These are service times, not the isolated worker times in [MEASUREMENTS.md](MEASUREMENTS.md). See the [live response timings](results/vulkan-live.json).

The NVMe read 57.49 MB during A, of which the Qwen worker accounted for 56.38 MB of storage reads. The PLE table is 11.52 GB. A cold prompt-cache miss did not require a disk read of the whole table in this trial. The filesystem page cache had not been dropped. The result says little about a newly booted machine or a prompt with a different token distribution.

## Upstream and host settings

The [45-commit upstream comparison](https://github.com/ggml-org/llama.cpp/compare/1579b02545274244eb159d204218d8dfab37baf0...986cb96a8dd01c2242f200d049fe7fd4445fd723) includes [RDNA3/4 tuning for the attention flip shader](https://github.com/ggml-org/llama.cpp/commit/c3e91d61a262592ee475a3f8fd4c48253a0e4432). The new workgroup ordering is explicitly for `!USE_SPARSE`. It is not the larger-batch sparse dispatch in this fork. Upstream also [corrected the hidden-state normalization](https://github.com/ggml-org/llama.cpp/commit/0a069810e605f3d5486bfea489164dba46647614) in Qwen's speculative draft graph. Speculation is off in production. A decode benchmark on the older pin cannot qualify that graph for deployment.

The HIP build already targeted `gfx1101` with HIP graphs enabled. The installed GPU reported a 236 W power cap and 244 W maximum, not a 15% power allowance. Trials used automatic GPU DPM and `amd-pstate-epp` with `balance_performance`. No firmware, clock, voltage or power-limit changes were made. See [HARDWARE.md](HARDWARE.md) for the PCIe link measurements and BAR aperture. The full 176,128-token window and Q8 KV precision are requirements for the Qwen service.

## Batch size and CPU threads

On identical 78,189-token cold prompts with the full 176,128-token slot, batch/microbatch 512/512 with six batch threads took 53.14s. Twelve batch threads took 53.16s. At 1024/768 with six batch threads it took 53.40s. All three returned `bluejay`. We kept 512/512 and six threads. These are single trials of each setting.

For 2048/1024 the memory planner reported 15,498 MiB. The deployed run used 611 MiB more board memory than its 512/512 estimate. Allowing 640 MiB for that difference leaves only 230 MiB of the 16,368 MiB board at 2048/1024. We did not load it with the desktop running. At 2048/2048 the estimate alone was 17,180 MiB. Neither configuration has a measured speed on this host.

## Shared prefix after twenty turns

We sent A twenty follow-ups, started B with the same system and tools header, then returned to both chats. All 24 replies in each arm had the correct private marker. The table shows reused tokens for B's first request and newly evaluated tokens for the two returns.

| Similarity | Checkpoints / spacing | RAM cache | B reused | A return new | B return new |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.90 | 32 / 8192 | 5120 MiB | 24,970 | 16 | 16 |
| 0.50 | 32 / 8192 | 5120 MiB | 24,970 | 24,942 | 7,754 |
| 0.50 | 64 / 2048 | 6144 MiB | 25,463 | 24,942 | 7,754 |

A's return prefill was 0.19s at 0.90 and 16.57s at 0.50. The similarity threshold selects the live slot. It is not a minimum overlap for restoring from the RAM cache. With one slot, [the scheduler](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-slot-sched.cpp#L399-L439) can skip saving an outgoing chat if the overlap looks high enough. Lowering the threshold made alternating chats worse here. The third arm changed three settings together; it does not isolate a checkpoint or RAM effect. Keep 0.90 for this workload. See the [complete token counts and timings](results/cache-and-batch.json) and [20-turn client](bench/checkpoint-chats.pl).
