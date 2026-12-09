# Qwen tuning trials

This page records earlier Qwen trials. See the [paired row reuse rollout](results/qwen-paired-attention.md#deploy-paired-row-reuse) for the deployed timings and [Setup](SETUP.md#deploy-paired-row-reuse) for the active profile.

## Router and storage

The supervised router answered on its WireGuard address after the switch to the sparse backend. Qwen, Inkling and then Qwen each returned `maple`. The final Qwen process had the versioned Vulkan library mapped, the sparse option set, one slot and a 176,128-token window. The router passes its environment to both workers. The dispatch change applies only to matching RDNA3 sparse attention shapes.

With a fresh Qwen slot, the deployed router processed 172,016 uncached tokens in 127.27s. In the 172k/78k alternating run, each return processed 23 new tokens. HTTP times were 3.67s for A and 1.96s for B. These are service times, not the isolated worker times in [MEASUREMENTS.md](MEASUREMENTS.md). See the [live response timings](results/vulkan-live.json).

The NVMe read 57.49 MB during A, of which the Qwen worker accounted for 56.38 MB of storage reads. The PLE table is 11.52 GB. A cold prompt-cache miss did not require a disk read of the whole table in this trial. The filesystem page cache had not been dropped. The result says little about a newly booted machine or a prompt with a different token distribution.

In a separate pooled `llama-bench` run at 172,016 tokens, I measured 9.72 GB of process storage reads and 44,298 major faults during the depth phase. That phase included the benchmark state snapshot. I did not drop the filesystem page cache. The counters cover the whole process, so they cannot attribute the reads to the PLE table or say how long the process waited for storage. See the [host audit](results/vulkan-pooled-host-audit.json).

With ReBAR enabled and the desktop on the iGPU, the same cold A prefill took 130.49s (1,318 tokens/s), compared with 127.27s before. Returns took 1.58s for A and 1.19s for B, again with 23 new tokens each. Counting from 1 through 80 on restored A took 6.22s over HTTP, including 383 completion tokens at 70.96 tokens/s. All five answers were correct. We saw no cold-prefill gain. Both hardware settings changed together, and each layout was timed once. See the [full-BAR control](results/full-bar-control.json). To repeat, generate A and B with `sh bench/long-chats.sh --prepare`, restart an idle reserved worker, then run `perl /path/to/bench/full-window.pl /path/to/A.json /path/to/B.json` from an empty private directory with `LLAMA_URL` set.

We compared two fresh full-window replays on the pooled Vulkan backend. We set `COUNT_BACKEND_SAMPLING=0` or `1` for the count turn alone. The 371-token count took 4.583s without the request flag and 4.468s with it (80.73 and 82.81 tokens/s). Both runs produced byte-identical count and reasoning text. All alternating retrievals and the ticket check passed. The logs did not establish which sampler ran, and we measured one run per setting. We kept production unchanged. See the [request comparison](results/full-window-backend-sampling.json).

## GSQ-RCO IQ2_S

I ran one replay per decoder at 176,128 context with Q8_0 KV and the same CPU Q4_0 n-gram shard. GSQ-RCO took 113.35s for 172,016 uncached tokens, compared with 111.05s for AtomicChat. The count at depth ran at 82.87 versus 80.67 tokens/s. GSQ-RCO also generated fewer tokens on the count (330 versus 371), so the shorter wall time did not all come from faster decoding.

Both builds returned the exact retrieval answers, and each alternating return evaluated 23 new tokens. Both passed the ticket round trip. The replay used low reasoning effort and greedy sampling. It does not establish broader answer quality or test repetition under the live sampling defaults. I restored AtomicChat after each arm. See the [replay results](results/qwen-gsq-rco.json).

## Upstream and host settings

The [45-commit upstream comparison](https://github.com/ggml-org/llama.cpp/compare/1579b02545274244eb159d204218d8dfab37baf0...986cb96a8dd01c2242f200d049fe7fd4445fd723) includes [RDNA3/4 tuning for the attention flip shader](https://github.com/ggml-org/llama.cpp/commit/c3e91d61a262592ee475a3f8fd4c48253a0e4432). The new workgroup ordering is explicitly for `!USE_SPARSE`. It is not the larger-batch sparse dispatch in this fork. Upstream also [corrected the hidden-state normalization](https://github.com/ggml-org/llama.cpp/commit/0a069810e605f3d5486bfea489164dba46647614) in Qwen's speculative draft graph. Speculation is off in production. A decode benchmark on the older pin cannot qualify that graph for deployment.

With the corrected draft graph, depth-one speculation reached 122.44 generated tokens/s versus 99.18 without it on a short counting task. On the full-BAR machine two 176,128-token trials stopped at the VRAM guard during prefill. See the [isolated comparison and memory breakdown](SPECULATION.md).

We also tested `ngram-mod` at about 172k tokens against `--spec-type none` on the same Vulkan build. The draft accepted 17 of 125 proposed tokens. Decode fell from 71.11 to 58.87 tokens/s for counting, from 71.72 to 59.75 for code, and from 71.45 to 59.96 for prose. The cold retrieval and count answers matched exactly. The code and prose answers differed, so their wall times cover different amounts of generated text. We kept speculation off. See the [request timings and token counts](results/vulkan-ngram-decode.json) and the [benchmark client](bench/ngram-long.pl). Run the client from a fresh private directory because it saves the full replies.

The HIP build already targeted `gfx1101` with HIP graphs enabled. The installed GPU reported a 236 W power cap and 244 W maximum, not a 15% power allowance. Trials used automatic GPU DPM and `amd-pstate-epp` with `balance_performance`. No firmware, clock, voltage or power-limit changes were made. See [HARDWARE.md](HARDWARE.md) for the PCIe link measurements and BAR aperture. The full 176,128-token window and Q8 KV precision are requirements for the Qwen service.

We also tried the driver's `COMPUTE` workload profile on the RX alone. With a fresh worker, 78,189 uncached tokens took 53.67s on `auto` / `BOOTUP_DEFAULT` and 53.58s on `manual` / `COMPUTE`. Both returned `bluejay`. The difference was 0.17% in one pair. Mean sampled board power was 209.5 and 212.7 W respectively, with the cap at 236 W in both arms. We restored the default profile and automatic DPM. These are [power-state heuristics](https://docs.kernel.org/gpu/amdgpu/thermal.html#pp-power-profile-mode), separate from the idle-suspend control. See the [measurement](results/power-profile.json). To repeat, run the prefill arm below at 512/512 with `POWER_PROFILE=default` and `POWER_PROFILE=compute`, one worker per arm.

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

## GPU profile at depth

We timed GPU operation groups during separate 32,768- and 131,072-token prefills on the deployed sparse backend. At 128k, `MUL_MAT` accounted for 30.16% of summed GPU times, routed expert `MUL_MAT_ID` 21.01%, `FLASH_ATTN_EXT` 17.13% and `LIGHTNING_INDEXER` 11.61%. At 32k the corresponding shares were 29.53%, 21.48%, 26.58% and 3.01%. The indexer selects attention positions; the sparse dispatch does not remove that work. These are shares of instrumented operation groups, not shares of server wall time. See the [32k](results/sparse-32k-gpu-us.tsv) and [128k](results/sparse-128k-gpu-us.tsv) logs in microseconds.

We repeated the 131,072-token profile with early QSA and BT32 (`d4e7672`). The shares were 34.10% for groups starting with `MUL_MAT`, 23.82% for `MUL_MAT_ID`, 14.87% for `FLASH_ATTN_EXT` and 4.97% for `LIGHTNING_INDEXER`. The largest single label was a pair of routed IQ2_XS gate/up projections at 13.39s of summed GPU time; the largest dense shape was Q6_K (12,288 × 512 × 2,048) at 7.68s. The total was 88.57s of GPU group time inside a 100.66s instrumented benchmark. See the [refreshed 128k profile](results/prefill-128k-gpu-us.tsv).

I profiled the deployed `2d4b4f7` build at the same prompt length. Dense matrix multiplication accounted for 27.95s of summed GPU time, routed expert multiplication for 19.70s, and attention for 13.18s. The largest dense projection still took 7.71s. The Q6_K (512 × 512 × 2,048) projection also appears in several groups with routed output projections. See [the group timings](results/vulkan-prefill-bt1-profile.json).

## Pooled Q8 indexer

At 172,016 tokens, I measured 76.93 tokens/s with staged FP32 keys and 81.45 tokens/s with direct Q8 keys. The timed count produced 371 tokens in both arms. The cold request took 111.08s and 111.37s respectively. Both alternating returns used 23 new tokens. All five answers and the sandboxed ticket matched in both arms. See the [service replay](results/vulkan-indexer-pooled-service.json) and the [offline decode comparison](results/vulkan-indexer-pooled-graph.json).

The `router-lru-indexer-pooled-176128` profile uses Vulkan `72017a5` and cache library `692c855`. When I first deployed it, I checked both one-slot aliases at 176,128 tokens, the sandboxed ticket and the WireGuard listener. Use that profile to roll back the [radix and F16 hyper-connection deployment](results/qwen-gsq-prefill.md#deploy-the-combined-build).

## Sparse Q8 decode splits

I tested two lower split counts for single-query sparse attention. Both passed CPU comparisons at 33,280 and 33,283 KV cells. At 172,032 cells, the 11-split and 17-split variants took 129.60 and 115.35 µs per graph. The default 33 splits took 109.85 µs. I kept the default. See the [isolated timings](results/vulkan-qsa-decode-splits.json).

## Decode profile at full depth

At 172,016 tokens, I profiled Vulkan operations separately. The BF16 512×1×2,048 projection took 0.092 ms per token. In the older concurrent profile, the group of the projection and three row operations took 1.35 ms per token. The two profiles used different builds and barriers. The isolated projection time does not support tuning it first. In the newer profile, scoring the pooled Q8 keys took 1.25 ms per token. See the [operation timings](results/vulkan-decode-pooled-profile.json).

## Reuse pooled keys across four query heads

The [four-head shader](https://github.com/lambda-symbolics/llama.cpp/commit/1e14e03) loads each staged key vector once for all four heads. The standalone median at 43,008 pooled keys fell from 154.54 to 95.38 µs. The scheduler fixture produced bitwise identical scores and top keys on the pooled and fallback paths.

After an untimed prefill of 172,016 tokens, the control averaged 79.80 tokens/s and the candidate averaged 79.41 tokens/s over 128 decode steps. Both control runs were faster than both candidate runs. I kept `72017a5` in service. See the [standalone and full-depth timings](results/vulkan-indexer-head-reuse.json).

## Reproduce a tuning arm

Use the root-owned scripts from this checkout on the Artix machine with the deployed sparse router already running. Reserve both users' slot for the full sequence. `bench/tune-sparse.sh` takes the nonblocking GPU lock, checks the model-scoped counters and restores the supervised service after each worker trial. The local profile script must be readable by `llama-svc`. For `prefill`, first generate the two ledgers with `sh bench/long-chats.sh --prepare` on the client and copy `B.json` to the host.

```sh
export LLAMA_URL=http://192.0.2.1:8080  # substitute the router's WireGuard origin
MODE=cache CLIENT="$PWD/bench/checkpoint-chats.pl" SIM=0.90 sh bench/tune-sparse.sh
MODE=prefill REQUEST=/absolute/path/to/B.json WORD=bluejay TOKENS=78189 \
  BATCH=1024 UB=768 TB=6 EXTRA_MIB=640 sh bench/tune-sparse.sh
MODE=plan BATCH=2048 UB=1024 sh bench/tune-sparse.sh
MODE=profile PROFILE="$PWD/bench/profile-vulkan-prefill.sh" N_PROMPT=131072 sh bench/tune-sparse.sh
VULKAN_LIB=/usr/local/lib/llama-rdna3-d4e7672 GGML_VK_TRY_EARLY_QSA=1 \
  GGML_VK_TRY_INDEXER_BT32=1 MODE=profile PROFILE="$PWD/bench/profile-vulkan-prefill.sh" \
  N_PROMPT=131072 sh bench/tune-sparse.sh
```

`EXTRA_MIB` is the allowance for board memory missing from the fit estimate. Measure it on your card. The planner ignores other graphics users. The timing runs used the desktop's normal clocks, without changing the power cap.

For the 172,016-token replay, use `MODE=full` with `bench/full-window.pl` and the two synthetic ledgers. Set `TOOL_CLIENT` to `bench/ticket-roundtrip.pl` and `TOOL_FIXTURE` to the ticket request. Run `perl bench/check-full-window.pl TRIAL_DIRECTORY` on the saved results. Check the memory samples and production restoration separately.
