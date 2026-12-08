# Compare contiguous pooled keys on Vulkan

I compared the strided and contiguous Q8_0 inputs to the BT1 scorer on the RX 7800 XT. I used [llama.cpp `bef1cec`](https://github.com/lambda-symbolics/llama.cpp/commit/bef1cec) and copied the quantized blocks in representative order. I kept the query, mask and scoring math fixed.

All six cases produced bitwise equal GPU scores and identical selected sets across gather, strided and contiguous inputs. The largest score NMSE against the FP32 CPU reference was 1.03e-7. The shuffled 43,009-key case differed from the CPU top-k set by one exchanged pair near the cutoff. The other five sets matched exactly.

| Layers | Pooled keys per layer | Strided (µs/layer) | Contiguous (µs/layer) | Time reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 43,008 | 154.720 | 137.480 | 11.1% |
| 16 | 43,008 | 90.692 | 78.010 | 14.0% |

I alternated the order of the layouts and took the median of 31 samples per layout. The 16 layers use separate buffer ranges, and the contiguous keys alone occupy 89.25 MiB. The measurement excludes packing and cache maintenance. It does not measure model decode throughput or VRAM savings.

I tested the direct Q8_0 backend path in [llama.cpp `e86b364`](https://github.com/lambda-symbolics/llama.cpp/commit/e86b364) on the RX 7800 XT. I compared 24 cases against the CPU reference with BT1 off and repeated them with BT1 on. Both runs passed. They covered F32 and Q8_0, 63 to 43,009 keys, and single, shared and per-stream masks. At 43,009 Q8_0 keys I verified a direct BT1 dispatch with the flag enabled and the BT8 fallback with the flag disabled. I did not stop production for these tests.

## Check the Qwen sidecar

I tested [llama.cpp `a25e99e`](https://github.com/lambda-symbolics/llama.cpp/commit/a25e99e) using [fixture `77f8ddc`](https://github.com/lambda-symbolics/llama.cpp/commit/77f8ddc). The fixture compared the visible Q8_0 blocks and the selected pool sets. All 12 comparisons matched in each of three pairs on the RX 7800 XT. The cases included partial pools, nonadjacent representatives after an interior removal, a valid restore, a truncated restore, whole-sequence removal and cache clear. The control had two gaps between representative cells. I sampled at least 3,436.641 MiB of free VRAM and 5.321 GiB of MemAvailable without stopping production for the fixture.

In a separate loopback trial I ran Qwen at batch and microbatch 896 with compact prefill on, compact decode off and MTP off. The trace showed Q8_0 BT32 at 896 queries and 32,768 pooled keys. It separately showed Q8_0 BT1 at 43,008 pooled keys during decode. The exact A/B retrievals, count and ticket passed. A1 processed 172,016 uncached tokens in 93.775 s of engine prefill. Both cache returns processed 23 new tokens. The lowest of 637 samples were 1,303.512 MiB of free VRAM and 4.724 GiB of MemAvailable.

The trial required an allocation log that was not emitted at the worker log level. I stopped before the Inkling and Majorana smoke tests and verified that production had restarted with the prior Majorana alias. The sidecar was not deployed. The archived replay establishes the Qwen routes and output checks, not a speedup or a saving in VRAM. A matched comparison must account for the added allocation and the extra writes.

## Verify allocation and alias isolation

The server maps libllama INFO messages to verbosity 4. At verbosity 3 the Qwen ticket passed, and I stopped before switching aliases because the required line was absent.

I repeated the short trial at verbosity 4 using the same libraries and model preset. I verified one 57.28 MiB Vulkan sidecar allocation for Qwen. The Qwen ticket passed. Inkling and Majorana each passed an exact retrieval at about 4,096 uncached tokens and a ticket round trip. I verified ordinary Vulkan KV and compute allocation messages for both models and no additional sidecar allocation. I measured at least 959.109 MiB of free VRAM and 13.157 GiB of MemAvailable in 264 samples.

I verified that production had restarted with the prior Majorana alias and the original libraries and profile. This test measures the allocation and checks alias isolation. It does not measure a speed change.

## Compare full-window timing with the sidecar off and on

I ran four fresh Qwen workers in off/on/on/off order. All four used the same `a25e99e` libraries and the same 896/896 preset. I kept compact prefill on, compact decode and MTP off, and Vulkan tracing off. I checked that both on arms allocated 57.28 MiB for the sidecar and that neither off arm allocated it.

| Arm | Sidecar | Engine prefill at 172,016 tokens (s) | Engine prefill at 78,176 new tokens (s) | Minimum free VRAM (MiB) | Minimum MemAvailable (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Off | 92.487 | 39.020 | 1,326.465 | 4.803 |
| B1 | On | 93.433 | 39.223 | 1,592.160 | 4.798 |
| B2 | On | 93.638 | 39.249 | 1,591.898 | 4.759 |
| A2 | Off | 92.647 | 39.060 | 1,437.961 | 4.721 |

Both on arms took longer for prefill than both off arms at both lengths. At 172,016 uncached tokens the mean rose from 92.567 s to 93.536 s (+1.05%). At 78,176 new tokens it rose from 39.040 s to 39.236 s (+0.50%). Both cache returns processed 23 new tokens in all four arms. The retrievals, count and ticket passed in all four arms.

The logged model and KV buffer sizes were identical. The logged compute buffer increased from 410.16 to 410.33 MiB, in addition to the 57.28 MiB sidecar. I sampled more free VRAM in the on arms despite those increases. These are whole-board minima across each replay. The logged allocations do not explain the difference. The count request was a correctness check, not a dedicated decode benchmark.

I verified that production had restarted with the prior Majorana alias and the original profile, libraries, flags and listener. I left the sidecar disabled because I measured no prefill benefit. I did not exercise graph failure, multi-sequence fallback, position shifts or position division in this comparison.