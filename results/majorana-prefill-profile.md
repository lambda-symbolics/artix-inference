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

## Fold five queries into one GQA tile

I compared the stock CM1 dispatch with [a five-query fold](https://github.com/lambda-symbolics/llama.cpp/commit/b4a00f7) at width 128, with 24 query heads, eight KV heads and 1,025 indexed bias bins. Both arms read mixed Q8_0 K and Q4_0 V directly and use F32 accumulation. The stock backend does not register the Q4_0 history conversion needed to stage both histories in F16. In the folded arm I built one mask summary per five queries instead of per 16.

The [fixture](https://github.com/lambda-symbolics/llama.cpp/blob/5c687e2/tests/test-majorana-attn.cpp) passed four CPU comparisons in each arm, including empty rows, sinks and partial tiles. The largest absolute error was 0.000338. The trace confirmed one token per tile in the control and five in the candidate at 2,048 and 4,096 KV cells.

| KV cells | Stock A1 (ms) | Folded B1 (ms) | Folded B2 (ms) | Stock A2 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2.587 | 4.710 | 4.712 | 4.373 |
| 65,536 | 22.583 | 23.364 | 23.278 | 21.294 |
| 131,072 | 42.768 | 46.524 | 46.457 | 42.624 |
| 172,288 | 55.536 | 60.332 | 60.180 | 55.657 |

Each entry is the median of seven untraced attention graph executions at 256 queries, after three warm-ups. The fold took 8.38% longer at the deepest extent, comparing the mean of the two medians in each arm. The lowest samples were 2,910.262 MiB of free VRAM and 12.376 GiB of MemAvailable. I verified the production worker after the fixture. I did not run the fold on a full model request or deploy it.

## Stage the mixed cache in F16

I tested [an opt-in conversion](https://github.com/lambda-symbolics/llama.cpp/commit/48cc74f) without the five-query fold. It converts the existing Q8_0 and Q4_0 cache to F16 scratch before attention. This lets CM1 use a tile with 64 query rows and 32 key columns. The stock path decodes the cache in the attention shader and uses 16 query rows and 64 key columns. Both arms use F32 accumulation.

| KV cells | Stock A1 (ms) | Staged B1 (ms) | Staged B2 (ms) | Stock A2 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2.595 | 2.754 | 2.760 | 4.452 |
| 65,536 | 22.614 | 13.778 | 13.761 | 21.552 |
| 131,072 | 42.334 | 27.594 | 27.792 | 42.820 |
| 172,288 | 55.692 | 33.471 | 31.292 | 55.721 |

Each entry is the median of seven graph executions at 256 queries, after three warm-ups. The timings include conversion. At 172,288 KV cells, the mean of the two medians fell from 55.706 ms to 32.381 ms, a reduction of 41.9%. All eight CPU comparisons passed, and the trace confirmed staged F16 at 2,048 and 4,096 KV cells in the candidate. The lowest samples were 2,237.242 MiB of free VRAM and 12.351 GiB of MemAvailable.

### Full-window staging comparison

I used the same private Vulkan library in all four untraced runs. I enabled `GGML_VK_TRY_MAJORANA_STAGE_Q4` in B1 and B2. The worker used batch 512 and microbatch 256. All four runs passed the ticket round trip and retrieved the exact answer after 172,063 uncached tokens.

| Run | Engine prefill (s) | HTTP (s) | Decode (tok/s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 408.347 | 412.071 | 39.869 | 3,274.332 | 12.909 |
| B1 | 349.154 | 352.871 | 39.935 | 1,994.891 | 12.937 |
| B2 | 349.147 | 352.865 | 39.928 | 1,944.867 | 13.005 |
| A2 | 411.640 | 415.361 | 39.916 | 3,273.832 | 13.006 |

Mean engine prefill fell from 409.993 s to 349.151 s (14.84%). Mean HTTP time fell from 413.716 s to 352.868 s (14.71%). All four runs generated 138 tokens. I used the controls in this trial for the comparison because the earlier uninstrumented run was not part of this test. After the trial I independently verified the production alias, settings, libraries and listener. I did not deploy F16 staging.

## Fill the relative-position indices from a contiguous prefix

I tested [a host-side fill](https://github.com/lambda-symbolics/llama.cpp/commit/ea4f2e4) for a single cache stream. If the occupied cells form a contiguous prefix, the fill computes distances within the relative-position extent and writes the far bin everywhere else. Fragmented layouts use the original loop. This does not change the indices or the number of bytes uploaded to the GPU.

At 172,288 cells and 256 queries, the median time to allocate and fill the index matrix on the development laptop fell from 41.402 ms to 20.057 ms. At 65,536 cells it fell from 16.001 ms to 7.904 ms. I compared the complete matrices after all timed fills. The registered regression test and the sanitizer run also passed. These CPU timings do not include the upload and do not measure prefill on Artix.

I ran the same fixture on the Artix CPU. The median fell from 93.538 ms to 61.381 ms at 172,288 cells and from 35.647 ms to 23.615 ms at 65,536 cells. The complete matrices matched again. The fixture measures allocation and fill without upload.

### Full-window prefix fill comparison

I used the same libraries in all four runs. F16 history staging was enabled throughout. I enabled `LLAMA_TRY_REL_POS_PREFIX_FILL` in B1 and B2. At batch 512 and microbatch 256, all four runs retrieved the exact answer after 172,063 uncached tokens and passed the ticket round trip. All four runs generated 138 tokens.

| Run | Engine prefill (s) | HTTP (s) | Decode (tok/s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 335.748 | 339.476 | 39.915 | 1,929.148 | 12.953 |
| B1 | 334.447 | 338.159 | 40.251 | 1,945.406 | 13.095 |
| B2 | 332.925 | 336.617 | 40.117 | 1,947.410 | 13.139 |
| A2 | 344.530 | 348.220 | 40.115 | 1,948.891 | 13.088 |

Mean engine prefill was 340.139 s in the control and 333.686 s in the candidate (1.90% lower). Mean HTTP time was 343.848 s and 337.388 s (1.88% lower). Both candidate runs were faster than both controls. The control runs differed by 8.782 s, so this trial does not give a precise estimate of the gain. I verified the restored production worker and did not deploy the change.

## Measure the stock Q2_K routed projection

I used the [routed fixture](../bench/routed-f16-check.cpp) with the stock `b81a7a0` Vulkan library. The fixture uses 2,304 inputs, 2,304 outputs, 128 experts, eight routes per token and 256 tokens. The activation is shared by all eight routes for a token. Vulkan reported `matmul_id_subgroup_quant_f32_f16acc_aligned_1` for both layouts.

| Routing | Median graph time (ms) | CPU samples | Relative RMS error |
| --- | ---: | ---: | ---: |
| Balanced | 2.382 | 3,256 | 0.005066 |
| Skewed | 2.331 | 3,872 | 0.005119 |

Each median is from 17 untraced executions after three warm-ups. I checked that all 4,718,592 outputs were finite for each layout. The lowest samples across the bias and routed fixtures were 3,233.590 MiB of free VRAM and 13.182 GiB of MemAvailable. I ran both fixtures without stopping production.

### Stage the routed activation in F16

I compared F32 and staged F16 input on the same Vulkan library from [the routed experiment](https://github.com/lambda-symbolics/llama.cpp/commit/d7d1258). Both paths used a 64 by 64 output tile and F16 accumulation. The reported CPU error was the same in both arms for each layout. The graph timings include the F16 conversion.

| Routing | F32 A1 (ms) | F16 B1 (ms) | F16 B2 (ms) | F32 A2 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 2.334 | 2.311 | 2.327 | 2.363 |
| Skewed | 2.333 | 2.311 | 2.306 | 2.318 |

The mean of the two medians fell by 1.26% for balanced routing and 0.73% for skewed routing. The stock path already used the cooperative matrix shader. I did not run a full-window test for this small fixture difference. I verified the production worker after the fixture.

## Pack the key and query positions

At 172,288 KV cells and 256 queries, the dense I32 index matrix occupies 168.25 MiB. The [packed input](https://github.com/lambda-symbolics/llama.cpp/commit/5950c13) occupies 0.658 MiB. It contains one position per key and query. The attention kernel derives the same bias bin from those positions. These sizes describe the input tensors, not the measured memory traffic.

I tested five synthetic cases on the CPU and Intel Xe Vulkan. The packed and dense outputs matched bit for bit on each backend. The largest absolute difference between Intel Xe and the CPU was 0.000525391. I also compared every host index at 65,536 and 172,288 KV cells and 256 queries.

### RX 7800 XT attention fixture

I compared packed and dense bias inputs in five synthetic cases on the RX 7800 XT. The outputs matched bit for bit both with and without F16 staging. The largest absolute difference from the CPU was 0.000338 without staging and 0.000312 with staging. The trace confirmed staged F16 and a 64 by 32 tile at 2,048 and 4,096 KV cells.

| KV cells | Dense A1 (ms) | Packed B1 (ms) | Packed B2 (ms) | Dense A2 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1.529 | 2.765 | 2.749 | 2.748 |
| 65,536 | 13.829 | 13.432 | 13.114 | 13.864 |
| 131,072 | 27.843 | 25.378 | 25.086 | 27.586 |
| 172,288 | 33.455 | 31.967 | 32.011 | 32.943 |

All timed runs used F16 staging and 256 queries. Each entry is the median of seven graph executions after three warm-ups. The timings include conversion and exclude input upload. At 172,288 KV cells, the mean of the two medians fell from 33.199 ms to 31.989 ms (3.64%). At 8,192 cells, the two dense runs varied by 1.219 ms, and the packed input did not improve the timing there. The lowest samples during the build and fixtures were 2,237.434 MiB of free VRAM and 10.794 GiB of MemAvailable. I verified the production worker after these tests.

### Full-window packed position comparison

I tested [packed positions in the model graph](https://github.com/lambda-symbolics/llama.cpp/commit/705f261) at batch 512 and microbatch 256. All four runs used the same libraries and F16 history staging. I set `LLAMA_TRY_REL_POS_AXES=1` in B1 and B2. The packed input was used for eligible Vulkan global prefill layers. The sliding-window layers and single-token decode used dense indices.

In a separate short run I verified that the packed tensor was used by Vulkan attention. I disabled tracing for the four timed runs. Each run retrieved the exact answer after 172,063 uncached tokens, passed the ticket round trip and generated 138 tokens.

| Run | Engine prefill (s) | HTTP (s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: |
| A1 | 348.280 | 351.996 | 1,969.406 | 12.988 |
| B1 | 277.355 | 281.067 | 2,148.730 | 13.262 |
| B2 | 277.069 | 280.776 | 2,106.723 | 13.243 |
| A2 | 349.655 | 353.358 | 1,983.102 | 13.001 |

Mean engine prefill fell from 348.967 s to 277.212 s (20.56%). Mean HTTP time fell from 352.677 s to 280.922 s (20.35%). Unlike the fixture, the model timings include preparing the bias input and transferring it to the GPU. I did not time those costs separately. I verified the restored production worker and did not deploy the change.

## Narrow the Q2_K routed tile

I tested a [32 by 16 output tile](https://github.com/lambda-symbolics/llama.cpp/commit/d23ad71) against the 64 by 64 tile on the RX 7800 XT. I kept F32 activations and F16 accumulation in both arms. The synthetic fixture used 256 tokens and the same projection shape as the earlier routed test. All 4,718,592 outputs matched bit for bit in both routing layouts. The relative RMS difference from the CPU was 0.005066 for balanced routing and 0.005119 for skewed routing.

| Routing | Stock A1 (ms) | Narrow B1 (ms) | Narrow B2 (ms) | Stock A2 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 2.364712 | 2.330347 | 2.335938 | 2.345876 |
| Skewed | 2.320007 | 2.188448 | 2.199098 | 2.318274 |

Each entry is the median of 17 graph executions. The mean of the two medians fell by 0.94% for balanced routing and by 5.41% for skewed routing. The lowest samples were 3,238.816 MiB of free VRAM and 10.325 GiB of MemAvailable. I verified the production worker after the fixture. The timings do not establish a model speedup.

## Share the staged key and value tiles

I used the [packed attention fixture](https://github.com/lambda-symbolics/llama.cpp/blob/705f261/tests/test-majorana-attn.cpp) to compare direct F16 loads against loading each key and value tile once into workgroup memory. I selected the two paths with `GGML_VK_FORCE_FA_FLIP=direct` and `GGML_VK_FORCE_FA_FLIP=kvsep`. In each path, packed and dense bias outputs matched bit for bit in five cases. The maximum absolute difference from the CPU was 0.000312 in both paths.

| KV cells | Direct A1 (ms) | Shared B1 (ms) | Shared B2 (ms) | Direct A2 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1.625 | 2.748 | 2.726 | 2.773 |
| 65,536 | 12.935 | 12.399 | 12.567 | 13.067 |
| 131,072 | 25.470 | 22.880 | 22.830 | 25.316 |
| 172,288 | 32.419 | 29.371 | 29.484 | 32.158 |

Each entry is the median of seven attention graph executions at 256 queries after three warm-ups. The timings include F16 conversion and exclude input upload. The mean of the two medians fell by 9.99% at 131,072 cells and by 8.86% at 172,288 cells. The direct runs at 8,192 cells differed by 1.148 ms. The lowest samples were 2,405.027 MiB of free VRAM and 12.403 GiB of MemAvailable. I verified the production worker after the fixture.

## Reuse the far bias for a tile

I tested [far-bin reuse](https://github.com/lambda-symbolics/llama.cpp/commit/69362f3) with direct staged loads and packed positions. If the largest key position is at least 1,024 positions behind a query, the shader uses the same far bias for the whole tile. Otherwise it looks up the bias for each key. The test included reordered keys and positions at the ends of the signed 32-bit range.

The packed and dense outputs matched bit for bit in five cases per arm on the RX 7800 XT. The maximum absolute difference from the CPU was 0.000348. The trace confirmed that the far-bin path was selected in the candidate at 2,048 and 4,096 KV cells.

| KV cells | Control A1 (ms) | Reuse B1 (ms) | Reuse B2 (ms) | Control A2 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1.614 | 2.609 | 2.611 | 2.752 |
| 65,536 | 13.133 | 12.138 | 12.123 | 12.636 |
| 131,072 | 25.096 | 22.064 | 21.947 | 25.413 |
| 172,288 | 32.141 | 28.207 | 28.356 | 32.117 |

Each entry is the median of seven attention graph executions at 256 queries after three warm-ups. The timings include F16 conversion and exclude input upload. At 172,288 cells the mean fell from 32.129 ms to 28.282 ms (11.98%). The controls differed by 1.138 ms at 8,192 cells. The lowest samples during the build and fixture were 1,893.023 MiB of free VRAM and 10.546 GiB of MemAvailable. I verified the production worker after the fixture.

### Full-window far-bin comparison

I used the same Vulkan library from `69362f3` and the same model libraries from `705f261` in all four runs. I kept packed positions and direct staged loads enabled at batch 512 and microbatch 256. I enabled `GGML_VK_TRY_MAJORANA_FAR_BIAS` in B1 and B2. In a separate short run I verified 36 Vulkan splits that used packed positions and 272 attention calls that selected far-bin reuse. I disabled tracing for the timed runs.

All four runs retrieved the exact answer after 172,063 uncached tokens. All four passed the ticket round trip and generated 138 tokens.

| Run | Engine prefill (s) | HTTP (s) | Decode (tok/s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 276.546 | 280.253 | 40.014 | 2,104.730 | 13.214 |
| B1 | 269.012 | 272.722 | 39.950 | 2,146.734 | 13.241 |
| B2 | 268.925 | 272.638 | 39.941 | 2,146.695 | 13.222 |
| A2 | 277.207 | 280.914 | 39.928 | 2,110.734 | 13.239 |

Mean engine prefill fell from 276.877 s to 268.969 s (2.86%). Mean HTTP time fell from 280.583 s to 272.680 s (2.82%). I verified the restored production worker after the trial. I did not deploy the change.

## Compare far-bin reuse with direct and shared loads

I used [one Vulkan build](https://github.com/lambda-symbolics/llama.cpp/commit/e8ceaa0) to test all four combinations of far-bin reuse and staged key and value loads. I compared packed and dense bias outputs bit for bit in five cases per combination. The largest absolute difference from the CPU was 0.000348. The trace confirmed both load modes and the far-bin setting at 2,048 and 4,096 KV cells.

I ran the four combinations in one order and then in reverse order. Each entry is the mean of two medians in milliseconds. Each median covers seven graph executions at 256 queries after three warm-ups. The timings include F16 conversion and exclude input upload.

| KV cells | Direct | Shared | Shared + far-bin reuse | Direct + far-bin reuse |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 2.174 | 2.717 | 2.624 | 2.595 |
| 65,536 | 13.105 | 12.506 | 12.435 | 12.242 |
| 131,072 | 25.395 | 22.765 | 22.546 | 22.044 |
| 172,288 | 32.412 | 29.232 | 28.933 | 28.198 |

At 172,288 cells, far-bin reuse reduced the time with shared loads by 1.02%. With far-bin reuse enabled, shared loads took 2.61% longer than direct loads. The two direct runs without far-bin reuse differed by 1.126 ms at 8,192 cells. The lowest samples were 2,395.598 MiB of free VRAM and 10.711 GiB of MemAvailable. I verified the production worker after the fixture. I kept direct loads for the full-window profile.

## Widen the staged key tile

I tested [64 key columns per tile](https://github.com/lambda-symbolics/llama.cpp/commit/ead7df7) against 32 on the RX 7800 XT. I used direct staged loads and F32 accumulation in both arms. I disabled far-bin reuse to isolate the tile change.

The packed and dense bias outputs matched bit for bit within each arm in seven cases. The maximum absolute difference from the CPU was 0.000312. At 8,192 cells I verified that the candidate used 64 columns. At 8,224 cells I verified that it fell back to 32 columns because the cache extent was not divisible by 64.

| KV cells | 32 columns A1 (ms) | 64 columns B1 (ms) | 64 columns B2 (ms) | 32 columns A2 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 1.531 | 2.603 | 2.598 | 2.783 |
| 65,536 | 13.341 | 12.287 | 12.116 | 13.149 |
| 131,072 | 25.557 | 23.206 | 23.276 | 25.317 |
| 172,288 | 31.496 | 29.049 | 29.192 | 31.819 |

Each entry is the median of seven attention graph executions at 256 queries after three warm-ups. The timings include F16 conversion and exclude input upload. At 172,288 cells the mean fell from 31.658 ms to 29.121 ms (8.01%). The controls differed by 1.252 ms at 8,192 cells. The lowest samples were 2,405.027 MiB of free VRAM and 12.502 GiB of MemAvailable. I verified the production worker after the fixture. The comparison does not establish a speedup over 32 columns with far-bin reuse enabled.

## Profile packed positions, staging and far-bin reuse together

I profiled the faster full-window configuration at batch 512 and microbatch 256. The instrumented run retrieved the exact answer after 172,063 uncached tokens and passed the ticket round trip. Engine prefill took 295.059 s and the HTTP request took 300.027 s. I used those times to check the run, not to compare uninstrumented latency. The lowest samples were 2,114.605 MiB of free VRAM and 13.246 GiB of MemAvailable. I verified the restored production worker after profiling.

I attributed the GPU timestamps in 29 complete blocks to the first operation of each timed group. The sums include the ticket and retrieval decode. The projection groups include matrix-vector paths. These sums do not measure elapsed time or CPU work.

| First operation | GPU s | Groups |
| --- | ---: | ---: |
| Attention | 92.969 | 44,064 |
| Routed projection | 78.504 | 76,752 |
| Dense projection | 39.863 | 692,682 |
| Other | 67.345 | 2,421,636 |
| Total | 278.680 | 3,235,134 |

Deep multiquery attention accounted for 79.767 GPU s. Deep calls with at least 131,072 KV cells accounted for 34.234 GPU s. The largest non-attention group was the 256-token Q2_K routed gate and up projection, at 57.362 GPU s. The Q4_0 routed down projection at the same width accounted for 20.432 GPU s. I will compare wider microbatches to reduce the number of passes through those projections and the attention staging code.

## Compare microbatch 256 and 512 at the full window

I kept batch 512 in all four runs. I kept packed positions, direct F16 staging and far-bin reuse enabled. In a separate short run I verified that the 512-query Vulkan dispatch used all three changes. I disabled tracing for the timed runs.

All four runs processed 172,063 uncached tokens, retrieved the exact answer and passed the ticket round trip. The wider microbatch produced 127 generated tokens rather than 138. The prefill workload matched, but the generated output did not. I report HTTP times as observed rather than as an equal-decode comparison.

| Run | Microbatch | Engine prefill (s) | HTTP (s) | Generated tokens | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 256 | 268.473 | 272.183 | 138 | 2,116.516 | 13.200 |
| B1 | 512 | 236.077 | 239.527 | 127 | 2,022.070 | 13.164 |
| B2 | 512 | 235.830 | 239.277 | 127 | 2,030.035 | 13.141 |
| A2 | 256 | 268.888 | 272.598 | 138 | 2,182.734 | 13.242 |

Mean engine prefill fell from 268.681 s to 235.954 s (12.18%). Mean HTTP time was 272.391 s at 256 and 239.402 s at 512. I verified the restored production worker after the trial. I did not deploy microbatch 512.

## Compare 32 and 64 key columns with far-bin reuse

I tested [64 key columns with far-bin reuse](https://github.com/lambda-symbolics/llama.cpp/commit/945b4dc) on the RX 7800 XT. I used the same build, direct staged loads, F32 accumulation and far-bin reuse in both arms. The packed and dense bias outputs matched bit for bit within each arm across seven cases. The maximum absolute difference from the CPU was 0.000312. I verified the packed far-bin path at 8,192 cells and the fallback to 32 columns at 8,224 cells.

| KV cells | 32 columns A1 (ms) | 64 columns B1 (ms) | 64 columns B2 (ms) | 32 columns A2 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 1.459 | 2.498 | 2.514 | 2.637 |
| 65,536 | 12.041 | 11.559 | 11.608 | 12.126 |
| 131,072 | 21.962 | 21.979 | 22.020 | 21.945 |
| 172,288 | 28.262 | 27.100 | 27.639 | 28.332 |

Each entry is the median of seven attention graph executions at 256 queries after three warm-ups. At 172,288 cells the mean fell from 28.297 ms to 27.370 ms (3.28%). The controls differed by 1.178 ms at 8,192 cells. The lowest samples were 2,404.816 MiB of free VRAM and 10.593 GiB of MemAvailable. I verified the production worker after the fixture. The measurements cover the attention graph, not the full model.

## Compare microbatch 512 and 1,024 at the full window

I used Vulkan far-bin reuse from `69362f3` and the model graph from `705f261` in all four runs. I kept batch at 1,024 and used packed positions, direct F16 staging and 32 key columns. In a separate short run I verified 11 Vulkan splits that used packed positions and 64 staged calls that used far-bin reuse at 1,024 queries. The short run retrieved the exact answer after 16,435 uncached tokens and passed the ticket round trip. I disabled tracing for the timed runs.

All four runs processed 172,063 uncached tokens, retrieved the exact answer and passed the ticket round trip. The generated count matched within each microbatch width. I report HTTP times as observed because the decode lengths differed between widths.

| Run | Microbatch | Engine prefill (s) | HTTP (s) | Generated tokens | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 512 | 234.669 | 238.090 | 126 | 1,982.070 | 13.166 |
| B1 | 1,024 | 220.755 | 224.439 | 136 | 1,965.812 | 12.954 |
| B2 | 1,024 | 220.658 | 224.345 | 136 | 1,645.746 | 12.965 |
| A2 | 512 | 235.835 | 239.248 | 126 | 1,958.070 | 13.146 |

Mean engine prefill fell from 235.252 s to 220.706 s (6.18%). The planning estimate at 1,024 was 761 MiB of free VRAM. The lowest measured sample was 1,645.746 MiB. I verified the restored production worker after the trial. I did not deploy microbatch 1,024.

## Compare routed projections at wider microbatches

I used the [routed projection fixture](../bench/routed-f16-check.cpp) with the same Vulkan library as in the full-window comparison. It uses synthetic weights and eight experts per token. The Q2_K gate and up shape has 2,304 output rows and 2,304 input values shared across routes. The Q4_0 down shape has 2,304 output rows and 1,152 input values per route. In the skewed cases, the first 97/256 of the batch uses the same eight experts. The length of that prefix is rounded up to a whole token. The other tokens use the balanced generator.

All 12 RX 7800 XT cases had finite outputs and passed the CPU comparison. The largest relative RMS error was 0.005106. I verified the subgroup F16-accumulation pipeline for Q2_K and the subgroup Q8_1 pipeline for Q4_0 at all three widths. On Intel Xe I also checked Q2_K at 256 and 512 and Q4_0 at 512 and 1,024. The largest relative RMS error there was 0.003928.

I ran widths 512, 768 and 1,024 in that order and then in reverse. Each table entry is the mean of two medians in milliseconds. Each median covers 17 executions after three warm-ups and excludes tensor upload.

| Weight and routing | 512 tokens (ms) | 768 tokens (ms) | 1,024 tokens (ms) |
| --- | ---: | ---: | ---: |
| Q2_K balanced | 3.087 | 3.953 | 4.717 |
| Q2_K skewed | 3.184 | 3.955 | 4.598 |
| Q4_0 balanced | 1.955 | 2.305 | 2.740 |
| Q4_0 skewed | 1.965 | 2.368 | 2.644 |

From 512 to 1,024 tokens, time per token fell by 23.60% to 27.79% for Q2_K and by 29.94% to 32.74% for Q4_0. In all four cases, 768 tokens fell between 512 and 1,024 in time per token. These are isolated projection times. The lowest samples were 3,172.547 MiB of free VRAM and 13.410 GiB of MemAvailable. I verified the production worker before and after the fixture.

## Profile the full window at microbatch 1,024

I profiled the 1,024/1,024 configuration from the full-window comparison. The run processed 172,063 uncached tokens, retrieved the exact answer, generated 136 tokens and passed the ticket round trip. Engine prefill took 225.307 s with instrumentation enabled. I used the uninstrumented comparison above for latency. The lowest samples were 1,573.754 MiB of free VRAM and 12.989 GiB of MemAvailable. I verified the restored production worker after profiling.

I attributed the GPU timestamps in 13 complete blocks to the first operation of each timed group. The sums include ticket and retrieval decode. They do not measure elapsed time or CPU work.

| First operation | GPU s | Groups |
| --- | ---: | ---: |
| Attention | 70.570 | 19,776 |
| Routed projection | 49.682 | 28,272 |
| Dense projection | 32.095 | 324,787 |
| Other | 60.847 | 1,079,168 |
| Total | 213.195 | 1,452,003 |

Deep multiquery attention accounted for 69.071 GPU s. Deep calls with at least 131,072 KV cells accounted for 27.287 GPU s. The Q2_K routed projections accounted for 36.428 GPU s and the Q4_0 routed projections for 13.254 GPU s. In the other category, groups that began with `MUL` accounted for 13.725 GPU s and groups that began with `SCALE` for 8.388 GPU s. These times can include later operations fused into the same group.

## Compare 32 and 64 key columns at the full window

I used Vulkan build `945b4dc` and model graph `705f261` in all four runs. Batch and microbatch were both 1,024. I kept packed positions, direct F16 staging and far-bin reuse enabled. In a separate short pair I verified 64 eligible far-bin calls per arm. The control used 32 columns for those calls and the candidate used 64. Both used 32 columns for 608 ineligible staged calls. The short pair passed exact retrieval at 16,435 uncached tokens and both ticket round trips. I disabled tracing for the timed runs.

All four full-window runs processed 172,063 uncached tokens, retrieved the exact answer and passed the ticket round trip. The generated count matched within each arm and differed between arms. The HTTP times are observed rather than an equal-decode comparison.

| Run | Key columns | Engine prefill (s) | HTTP (s) | Generated tokens | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 32 | 219.993 | 223.682 | 136 | 1,829.242 | 12.937 |
| B1 | 64 | 234.636 | 238.077 | 126 | 1,540.090 | 12.981 |
| B2 | 64 | 235.403 | 238.851 | 126 | 1,644.176 | 12.984 |
| A2 | 32 | 220.776 | 224.462 | 136 | 1,925.332 | 12.972 |

Mean engine prefill rose from 220.385 s to 235.020 s (6.64%). The full-model result reversed the small gain in the 256-query fixture. I kept 32 columns and verified the restored production worker after the trial.

## Compare subgroup integer dot and F16 accumulation for routed Q2_K

I tested [the opt-in Q2_K pipeline](https://github.com/lambda-symbolics/llama.cpp/commit/6f6d82e) on the RX 7800 XT with the [routed fixture](../bench/routed-f16-check.cpp). Both arms used the same build. The fixture used 128 experts, eight routes per token and matrices of 2,304 by 2,304 elements. The control used F32 activations and F16 accumulation. The candidate quantized activations to Q8_1 and used the existing integer-dot shader. I checked the pipeline separately from timing.

Each cell contains the mean of two medians in milliseconds. Each median covers 17 graph executions after three warmups. I ran the control, the candidate twice, then the control again for each width and routing layout.

| Tokens | Routing | Control (ms) | Integer dot (ms) |
| ---: | --- | ---: | ---: |
| 512 | Balanced | 3.055 | 15.477 |
| 512 | Skewed | 3.145 | 16.424 |
| 768 | Balanced | 3.893 | 15.549 |
| 768 | Skewed | 3.946 | 17.609 |
| 1,024 | Balanced | 4.601 | 15.642 |
| 1,024 | Skewed | 4.526 | 18.450 |

I found a maximum relative RMS error of 0.003928 against the CPU reference for the candidate and 0.005106 for the control. At 1,024 tokens, integer dot took 3.40 times as long for balanced routing and 4.08 times as long for skewed routing. The 256-token Q2_K check and the Q4_0 check used their usual pipelines with the flag enabled. I skipped full-model timing for this candidate and verified the production worker after the fixture.

## Compare cooperative INT8 matrices and F16 accumulation for routed Q2_K

I tested [native 16-by-16-by-16 cooperative INT8 matrices](https://github.com/lambda-symbolics/llama.cpp/commit/76eb924) against the F16 control on the RX 7800 XT. I used the same build and the same routed fixture as in the subgroup integer-dot comparison. I verified the cooperative pipeline at widths 512, 768 and 1,024. The 256-token Q2_K check and the Q4_0 check used their usual pipelines with the flag enabled.

Each cell contains the mean of two medians in milliseconds. Each median covers 17 graph executions after three warmups. I ran the control, the candidate twice, then the control again for each width and routing layout.

| Tokens | Routing | Control (ms) | Cooperative INT8 (ms) | Time increase |
| ---: | --- | ---: | ---: | ---: |
| 512 | Balanced | 3.040 | 3.055 | 0.50% |
| 512 | Skewed | 3.136 | 3.159 | 0.73% |
| 768 | Balanced | 3.905 | 4.024 | 3.05% |
| 768 | Skewed | 3.955 | 4.074 | 3.02% |
| 1,024 | Balanced | 4.619 | 4.912 | 6.34% |
| 1,024 | Skewed | 4.509 | 4.614 | 2.33% |

I found a maximum relative RMS error of 0.003928 against the CPU reference for the candidate and 0.005106 for the control. At width 1,024, both cooperative INT8 runs took longer than either control in both routing layouts. I skipped full-model timing for this candidate. The lowest samples were 3,170.023 MiB of free VRAM and 10.875 GiB of MemAvailable. I verified the production worker before and after the fixture.

## Precompute key tile maxima for far relative bias

I compared [precomputed key tile maxima](https://github.com/lambda-symbolics/llama.cpp/commit/1cc801d) with in-kernel reduction on the RX 7800 XT. Both arms used staged Q8 keys and Q4 values, 32 key columns, far relative bias and 1,024 queries. I ran the control, the candidate twice, then the control again. The table gives graph medians in milliseconds over seven samples per arm.

| KV rows | Control A1 | Key maxima B1 | Key maxima B2 | Control A2 |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 4.260 | 5.991 | 6.085 | 6.151 |
| 65,536 | 34.349 | 33.275 | 33.126 | 34.570 |
| 131,072 | 69.115 | 66.967 | 67.361 | 69.533 |
| 172,288 | 92.279 | 88.412 | 88.482 | 91.800 |

At 172,288 KV rows, the mean fell from 92.040 to 88.447 ms (3.90%). Both candidate runs took less time than either control at depths of 65,536 and above. At 8,192 rows, both candidates fell within the control spread.

I checked eight cases on the CPU and eight on Vulkan in each arm. The dense and packed outputs matched bit for bit within each case. The largest absolute error against the CPU reference was 0.00031209. I verified the key maxima route at 1,024 queries. The lowest samples were 2,062.543 MiB of free VRAM and 10.536 GiB of MemAvailable. I verified production independently after the fixture released the GPU lock.

## Compare key tile maxima at the full window

I used the same staged Q8 keys and Q4 values, the same packed positions and the same 32-column far-bias path in both arms. I set the batch and microbatch to 1,024. The short replay checked that the candidate used the precomputed maxima and the control did not. Both short runs retrieved the exact answer from 16,435 uncached tokens and passed the ticket check.

| Arm | Engine prefill (s) | HTTP request (s) | Generated tokens | Free VRAM (MiB) | MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control A1 | 219.091801 | 222.735347 | 136 | 1,765.852 | 12.942 |
| Key maxima B1 | 218.141488 | 221.830645 | 136 | 1,661.852 | 13.007 |
| Key maxima B2 | 218.443611 | 222.111965 | 136 | 1,589.848 | 12.986 |
| Control A2 | 220.341436 | 224.006382 | 136 | 1,605.848 | 12.984 |

All four full-window runs retrieved the exact answer from 172,063 uncached tokens and passed the ticket check. The mean engine time fell from 219.717 to 218.293 s (0.65%). The control times differed by 1.250 s, and the candidate times differed by 0.302 s. Both candidate times were below both control times. The mean HTTP request time fell from 223.371 to 221.971 s (0.63%). I verified the restored production worker independently. I did not deploy the candidate.
## Check a compact representation of the causal mask

I tested [a row threshold for each KV cell](https://github.com/lambda-symbolics/llama.cpp/commit/de09320). The threshold is the first query row that can attend to the cell. The query count marks cells that all queries must mask. The representation requires one sequence and queries in causal order.

The host test compared the masked entries against the dense predicate. It covered holes, cells outside the sequence, repeated positions, 2D ordering and padding. I also checked that out-of-order queries were rejected. The release build, the AddressSanitizer and UndefinedBehaviorSanitizer build, and the registered CTest test passed. The test did not change the model graph or measure prefill.

## Compare compact and dense masks in staged Vulkan attention

I tested [the compact mask on the RX 7800 XT](https://github.com/lambda-symbolics/llama.cpp/commit/26e8d96). The fixture used Q8_0 keys, Q4_0 values and packed relative positions. The three cases used 2,048, 4,096 and 8,192 KV cells, paired with 67, 256 and 1,024 queries, respectively. All compact outputs matched the dense outputs bit for bit in the same staged path. The largest absolute error against the CPU reference was 0.00020026.

I verified the 32-column compact route in all three cases. The graph allocator did not allocate the replaced dense tensor. The CPU, Intel Xe and RX 7800 XT without staging used the dense path. I also checked that the RX 7800 XT rejected a compact mask for 1,537 KV cells. The lowest samples were 3,267.004 MiB of free VRAM and 10.642 GiB of MemAvailable. I verified the production worker after releasing the GPU lock. The test did not change the model graph or measure prefill.

## Check causal thresholds in the Majorana model

I tested [the opt-in model graph](https://github.com/lambda-symbolics/llama.cpp/commit/4377602) on the RX 7800 XT. I used the same build for both runs and changed only `LLAMA_TRY_CAUSAL_THRESHOLDS`. Both runs used batch and microbatch 1,024, packed positions, direct staging, 32 key columns and far relative bias. This branch does not include precomputed key maxima.

Both runs retrieved the exact answer from 16,435 uncached tokens, generated 130 tokens and passed the ticket round trip. I matched all 72 scheduled compact nodes to Vulkan dispatches by KV extent and query count. There were eight groups of 1,024 queries and a final group of 1,020 queries. Each group used the compact mask in all eight global attention layers. The dense control did not dispatch any compact nodes. I did not observe compact graph reuse at this microbatch width.

| Mask | Engine prefill (s) | HTTP request (s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Dense | 15.052458 | 17.206852 | 2,793.035 | 13.040 |
| Compact | 14.792428 | 16.926364 | 3,111.051 | 13.394 |

I verified the restored production worker after releasing the GPU lock. The short pair used tracing and does not establish a full-window speedup.

In a separate run at microbatch 64, I counted 99 reuses of a compact graph at the same KV extent and query count as the preceding graph. I matched all 1,064 scheduled nodes to Vulkan dispatches. The run retrieved the exact answer from 16,435 uncached tokens, generated 95 tokens and passed the ticket round trip. The lowest samples were 3,542.070 MiB of free VRAM and 13.409 GiB of MemAvailable. I verified the restored production worker independently. I used this run to check reuse, not to compare microbatch speeds.

## Compare causal masks at the full window

I ran dense, compact, compact, then dense on the same [Vulkan build](https://github.com/lambda-symbolics/llama.cpp/commit/4377602) without tracing. I changed only `LLAMA_TRY_CAUSAL_THRESHOLDS`. Both arms used batch and microbatch 1,024, packed positions, direct staging, 32 key columns and far relative bias. This build did not include precomputed key maxima.

| Run | Engine prefill (s) | HTTP request (s) | Generated tokens | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense A1 | 219.260126 | 222.925183 | 136 | 2,186.746 | 12.923 |
| Compact B1 | 199.922090 | 203.589146 | 136 | 2,147.090 | 13.311 |
| Compact B2 | 199.854960 | 203.523162 | 136 | 1,851.090 | 13.286 |
| Dense A2 | 220.095658 | 223.769322 | 136 | 2,186.820 | 12.985 |

All four runs retrieved the exact answer from 172,063 uncached tokens and passed the ticket round trip. Mean engine prefill fell from 219.678 to 199.889 s (9.01%). Both compact runs took less time than either dense run. The two dense times differed by 0.836 s, and the two compact times differed by 0.067 s. Mean HTTP request time fell from 223.347 to 203.556 s (8.86%) at the same generated length.

Both fit checks passed. The run did not skip an arm or cross the resource floors. The sampled minima are for the whole board and host. They do not measure the allocation of the mask. I verified the restored production worker independently after releasing the GPU lock. I did not deploy the candidate.

## Compare routed Q2_K tile sizes at 1,024 tokens

I tested the [32×16 tile](https://github.com/lambda-symbolics/llama.cpp/commit/f7cdcf9) against the 64×64 control on the RX 7800 XT. I used the same build and the same 2,304-by-2,304 routed fixture in both arms. Both tiles used F32 activations and F16 accumulation. I verified the selected tiles separately from timing.

Each entry is the median of 17 graph executions after three warmups. I ran the control, the candidate twice, then the control again for each routing layout.

| Routing | Control A1 (ms) | 32×16 B1 (ms) | 32×16 B2 (ms) | Control A2 (ms) | Mean time increase |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 4.650887 | 6.695843 | 6.737923 | 4.680212 | 43.97% |
| Skewed | 4.549073 | 6.784011 | 6.769924 | 4.531320 | 49.27% |

I compared every output bit in both routing layouts. The tiles produced identical outputs. The largest relative RMS error against the sampled CPU reference at 1,024 tokens was 0.005015. Q2_K at 256 tokens and Q4_0 at 1,024 tokens used the same fallback pipelines and produced identical outputs with the flag on and off.

I kept the 64×64 tile at 1,024 tokens and skipped a full-model comparison. The lowest samples were 3,178.043 MiB of free VRAM and 10.665 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Profile the compact mask at the full window

I profiled one compact run on the [qualified build](https://github.com/lambda-symbolics/llama.cpp/commit/4377602) at batch and microbatch 1,024. The run retrieved the exact answer from 172,063 uncached tokens, generated 136 tokens and passed the ticket round trip. Engine prefill took 208.614 s with Vulkan timestamps enabled. Use the uninstrumented comparison above for elapsed time.

| First operation in the timed group | Sum of GPU timestamps (s) | Groups |
| --- | ---: | ---: |
| Flash attention | 68.978 | 19,776 |
| Routed matrix multiplication | 48.612 | 28,272 |
| Dense matrix multiplication | 31.674 | 324,809 |
| Other | 60.114 | 1,079,149 |
| Total | 209.377 | 1,452,006 |

I summed 13 complete timing blocks. The sums include the ticket round trip and decode, and some groups include fused operations. They do not measure isolated prefill time or the time that an optimization would save.

Of the attention groups, multiquery attention at KV extents of at least 8,192 took 61.326 GPU s. The subset at 131,072 or greater took 26.654 GPU s. At width 1,024, the routed Q2_K gate/up projection took 34.825 GPU s and the Q4_0 down projection took 12.791 GPU s. The largest other signatures included `MUL` (8.517 GPU s), `SUB` (5.191 GPU s) and `SCALE + SIGMOID + SCALE` (3.188 GPU s). The profiler grouped these by operation sequence, not by model tensor name, so these sums do not isolate SiTU.

Both fit checks passed. The lowest samples were 2,106.930 MiB of free VRAM and 13.304 GiB of MemAvailable. I verified the restored production worker after releasing the GPU lock.

### Identify dense projection shapes in the same profile

I grouped the existing timings by weight type and matrix dimensions. At width 1,024, the F32 shape with 1,025 bias bins, 24 heads and reduction width 16 accounted for 2.019 GPU s. The F32 shapes consistent with depth mixing accounted for 1.663 GPU s for the queries and 9.195 GPU s for the weighted outputs. I identified these groups by shape, not by tensor name. The groups can include fused work. These are not estimates of the time that a change would save.

## Compare query tile heights for compact Vulkan attention

I tested [32 and 128 query rows per tile](https://github.com/lambda-symbolics/llama.cpp/commit/38cb8df) against 64 on the RX 7800 XT. All runs used the compact mask, 32 key columns, direct staging and far relative bias. I verified the query tile heights and `split_k=1` in a separate trace.

Each entry is the median of 11 graph executions after three warmups. I ran the control, the candidate twice, then the control again for each candidate. The timings are for 1,024 queries.

| Candidate rows | KV cells | Control A1 (ms) | Candidate B1 (ms) | Candidate B2 (ms) | Control A2 (ms) | Mean time increase |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 8,192 | 5.688504 | 6.015693 | 6.061881 | 5.703602 | 6.02% |
| 32 | 65,536 | 32.993073 | 38.237054 | 38.475826 | 33.117339 | 16.04% |
| 32 | 172,288 | 89.734143 | 109.366299 | 108.793853 | 90.101390 | 21.31% |
| 128 | 8,192 | 5.723650 | 6.292078 | 6.310232 | 5.760681 | 9.73% |
| 128 | 65,536 | 33.153217 | 38.651068 | 38.696535 | 33.245632 | 16.49% |
| 128 | 172,288 | 90.028542 | 103.607552 | 103.473919 | 90.131697 | 14.94% |

I compared every output bit in four cases: the fallback to 64 rows at 4,096 KV cells, a mask with holes at 8,192 cells, a partial tile with 1,003 queries and the deepest case at 172,288 cells. Both candidates matched the control bit for bit. The largest absolute error against the CPU reference was 0.00020025112 across the three oracle cases, which reached 8,192 cells.

Both candidates took longer than either control at every depth. I kept 64 query rows and skipped a full-model comparison. The lowest samples were 2,398.391 MiB of free VRAM and 10.387 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Inspect the SiTU graph after Vulkan optimization

I used an [opt-in trace](https://github.com/lambda-symbolics/llama.cpp/commit/bf75fa8) to inspect one graph at microbatch 1,024 on the RX 7800 XT. All 48 SiTU outputs had the same F32 shape and operation order. The gate and up views each had shape `[1152, 8, 1024, 1]`. They read from the same `[2304, 8, 1024, 1]` routed projection at byte offsets 0 and 4,608. Both views had strides of 4, 9,216, 73,728 and 75,497,472 bytes.

After the two views, the executable operations were gate scale, gate sigmoid, up scale, gate tanh, up tanh, gate scale, up scale and two multiplies. These operations were consecutive in the optimized graph. The sigmoid took the unscaled gate. The four scale factors, in order within each branch, had these F32 bit patterns:

| Branch | Scale before tanh | Scale after tanh |
| --- | ---: | ---: |
| Gate | `0x3e800000` | `0x40800000` |
| Up | `0x3d23d70a` | `0x41c80000` |

All four scale offsets were positive zero. Within the Vulkan graph, the gate view had two consumers. The up view and each arithmetic intermediate had one consumer. The trace establishes the pattern for a fixture. It does not establish that the allocator permits early writes to the final output.

The short run retrieved the exact answer from 16,435 uncached tokens, generated 130 tokens and passed the ticket round trip. The lowest samples were 3,111.078 MiB of free VRAM and 13.375 GiB of MemAvailable. I verified the restored production worker after releasing the GPU lock. I did not fuse or time SiTU in isolation.

## Fuse the SiTU operations

I tested an [opt-in Vulkan fusion and fixture](https://github.com/lambda-symbolics/llama.cpp/commit/51e6041) on the RX 7800 XT. I compared the raw F32 bits at the final multiply and at a downstream scale for shapes `[137, 3, 5, 1]` and `[1152, 8, 1024, 1]`. Both shapes matched bit for bit. I included signed zeros, subnormals, large finite values, infinities and NaNs.

I counted one fused dispatch for each of the two eligible shapes. I also tested an incorrect up-view offset and an intermediate with a consumer outside the fusion. Neither case dispatched the fusion, and all fallback outputs matched bit for bit.

I timed the model-sized fixture after the correctness checks. Each arm is the median of 11 graph executions after three warmups. The graph includes a copy that produces the packed input and a scale that reads the final multiply.

| Control A1 (ms) | Fused B1 (ms) | Fused B2 (ms) | Control A2 (ms) |
| ---: | ---: | ---: | ---: |
| 1.925966 | 0.795075 | 0.794003 | 2.726732 |

The mean of the medians fell from 2.326 to 0.795 ms (65.85%). The two control medians differed by 0.801 ms. Both fused medians were below both control medians. These timings apply to the fixture, not to full-model prefill.

The lowest samples were 3,466.102 MiB of free VRAM and 10.582 GiB of MemAvailable. I verified the production worker after releasing the GPU lock. I did not deploy the candidate.

### Check SiTU dispatch on Majorana

I ran two instrumented Majorana requests at batch and microbatch 1,024. Both used the same Vulkan library and compact causal masks. I enabled the fusion only in the second run. I counted no SiTU dispatches in the first run and 12,192 in the second, across 16 complete profiler blocks per run. These counts include the ticket and decode. I used the profiler to check dispatch, not to compare latency.

Both runs retrieved the exact answer from 16,435 uncached tokens, generated 130 tokens and passed the ticket round trip. The fit estimate was 761 MiB of free VRAM in both arms. The lowest samples were 3,110.984 MiB of free VRAM and 13.340 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

### Time SiTU fusion at the full window

I ran fusion off, on, on, then off on the RX 7800 XT. I used the same [Vulkan build](https://github.com/lambda-symbolics/llama.cpp/commit/51e6041) in all four runs and changed only `GGML_VK_TRY_MAJORANA_SITU`. I kept compact causal masks, packed positions, direct staging, 32 key columns and far relative bias enabled at batch and microbatch 1,024. I disabled profiling and tracing.

| Run | Engine prefill (s) | HTTP request (s) | Generated tokens | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off A1 | 199.245057 | 202.881043 | 136 | 2,035.090 | 13.286 |
| On B1 | 189.335895 | 192.931386 | 136 | 2,155.090 | 13.291 |
| On B2 | 189.463002 | 193.076402 | 136 | 2,179.090 | 13.294 |
| Off A2 | 199.745253 | 203.414320 | 136 | 2,503.000 | 13.319 |

All four runs retrieved the exact answer from 172,063 uncached tokens and passed the ticket round trip. Mean engine prefill fell from 199.495 to 189.399 s (5.06%). Both fused runs took less time than either control. The control times differed by 0.500 s. Mean HTTP request time fell from 203.148 to 193.004 s (4.99%) at the same generated length.

Both fit estimates left 761 MiB of free VRAM. All resource samples were above the floors. I verified the restored production worker after releasing the GPU lock. I did not deploy the candidate. The qualified Qwen run took 88.906 s for 172,016 uncached tokens, 100.493 s less than the fused Majorana mean.

## Compare F32 and F16 accumulation in staged attention

I used the existing Vulkan pipelines in [a synthetic fixture](https://github.com/lambda-symbolics/llama.cpp/commit/b578f4c). Both paths used compact causal masks, packed positions, direct staging, far relative bias and a tile of 64 query rows by 32 key columns. I verified the two accumulator modes in a separate traced run.

| KV cells | F32 A1 (ms) | F16 B1 (ms) | F16 B2 (ms) | F32 A2 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 5.767478 | 6.882640 | 6.912036 | 5.653984 |
| 65,536 | 33.165257 | 43.827974 | 43.795362 | 33.129400 |
| 172,288 | 89.843589 | 114.994212 | 114.939489 | 89.865339 |

Each entry is the median of 11 untraced executions at 1,024 queries after three warmups. F16 took longer at all three depths. At 172,288 KV cells, the mean of the medians rose from 89.854 to 114.967 ms (27.95%).

Against the CPU reference at 2,048 and 8,192 cells, the largest absolute errors were 0.00020320 for F32 and 0.00115466 for F16. At 172,288 cells, the randomized case differed from Vulkan F32 by at most 0.00078442. In the case with uniform logits and unit values at the same depth, the F16 output was finite, but the maximum absolute difference from F32 was 0.97614.

I kept F32 accumulation and skipped the model comparison. The lowest samples were 2,396.238 MiB of free VRAM and 11.607 GiB of MemAvailable. I verified production after releasing the GPU lock.

## Fuse the weighted depth mix

I tested [an opt-in Vulkan fusion](https://github.com/lambda-symbolics/llama.cpp/commit/fceb7da) that reads the original states instead of copying the transpose before the weighted sum. The stock batched CM1 path rounds the operands to F16 and accumulates in F32. I used explicit round-to-nearest-even in the fusion after two shader conversions failed the numerical check. I checked the rounding code against `_Float16` on both sides of every F16 midpoint.

I compared 39,296,912 weighted outputs per arm. The largest absolute error against the double sum of F16-rounded operands was 3.46e-7 for stock and 2.46e-7 for fusion. The largest difference between the two paths was 3.58e-7. The largest absolute error against the native F32 operand reference was 0.00123037 in both arms. The fallback cases matched bit for bit. I counted no fusion dispatches in the control and 11 in the candidate.

| Depth | Queries | Control A1 (ms) | Fused B1 (ms) | Fused B2 (ms) | Control A2 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 0.936215 | 0.458428 | 0.451586 | 1.723968 |
| 2 | 3 | 1.772049 | 1.189955 | 1.184806 | 2.391703 |
| 3 | 1 | 1.980072 | 0.532509 | 0.539002 | 1.988759 |
| 3 | 3 | 2.583156 | 1.300264 | 1.301957 | 2.595900 |
| 4 | 1 | 1.923025 | 0.627068 | 0.626698 | 1.916312 |
| 4 | 3 | 2.479459 | 1.382761 | 1.387770 | 2.421329 |
| 5 | 1 | 2.189329 | 0.707001 | 0.710977 | 2.225037 |
| 5 | 3 | 2.711499 | 1.518468 | 1.526803 | 2.708915 |

Each entry is the median of 11 graph executions after three warmups at embedding width 2,304 and 1,024 tokens. Both fused medians were below both controls for all eight shapes. The timings include the query projection and softmax in the fixture. The lowest samples were 3,348.414 MiB of free VRAM and 10.697 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

### Check depth-mix dispatch on Majorana

I ran two instrumented requests at batch and microbatch 1,024. Both used compact causal masks and SiTU fusion. Both retrieved the exact answer from 16,435 uncached tokens and passed the ticket round trip. The original path generated 130 tokens and the fused path generated 95. I counted no depth-mix dispatches in the original path and 2,400 in the fused path. These counts include the ticket and decode. I used the profiler to check dispatch, not to compare latency. Both fit estimates left 761 MiB of free VRAM. I verified the restored production worker after releasing the GPU lock.

### Compare depth-mix fusion at the full window

I used Vulkan `fceb7da` at batch and microbatch 1,024 in all four uninstrumented runs. I enabled depth-mix fusion in B1 and B2. Both arms used compact causal masks and SiTU fusion. All four runs retrieved the exact answer from 172,063 uncached tokens and passed the ticket round trip.

| Run | Engine prefill (s) | HTTP (s) | Generated tokens | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 188.960317 | 192.562537 | 136 | 1,939.090 | 13.299 |
| B1 | 178.731465 | 182.164441 | 129 | 1,813.988 | 13.253 |
| B2 | 178.951050 | 182.409084 | 129 | 1,981.988 | 13.282 |
| A2 | 189.447255 | 193.061222 | 136 | 2,502.996 | 13.287 |

Mean engine prefill fell from 189.204 to 178.841 s (5.48%). Both fused runs took less time than either control. The control times differed by 0.487 s. Mean HTTP time fell from 192.812 to 182.287 s. The HTTP comparison includes seven fewer generated tokens per fused run.

Both fit estimates left 761 MiB of free VRAM. I verified the restored production worker after releasing the GPU lock. I did not deploy the fusion. The qualified Qwen run took 88.906 s for 172,016 uncached tokens, 89.935 s less than the fused Majorana mean.

## Load the first V fragments before softmax

I tested [an opt-in load order](https://github.com/lambda-symbolics/llama.cpp/commit/e1d5710) for the direct CM1 shader. The candidate reads the first two V fragments for the current key tile before the softmax update. Both arms use the same staged F16 cache, compact causal masks, Br64/Bc32 tiles and F32 accumulation. The load order does not change the order of the floating-point operations.

All five output comparisons matched bit for bit. I verified that the candidate used the early loads in three eligible cases and took the original path in two fallback cases.

| KV cells | Control (ms) | Early V loads (ms) | Change |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.688032 | 5.666889 | -0.37% |
| 131,072 | 67.701868 | 69.367738 | +2.46% |
| 172,288 | 89.837921 | 93.336463 | +3.89% |

Each value is the mean of six medians from three ABBA blocks. Each median covers 11 untraced executions at 1,024 queries after three warmups. At both deeper extents, every early-load median was slower than both controls in the same block. I kept the original load order and skipped the model comparison. The lowest samples were 2,396.531 MiB of free VRAM and 10.478 GiB of MemAvailable. I verified production after releasing the GPU lock.

## Group attention workgroups by KV head

I tested [a different workgroup order](https://github.com/lambda-symbolics/llama.cpp/commit/2ed6283) on the RX 7800 XT. The candidate puts the three query heads that read the same K and V next to each other on the X axis of the dispatch. Both arms use the same staged F16 cache, compact causal masks, Br64/Bc32 tiles and F32 accumulation. The order of operations within a workgroup does not change.

All six [fixture comparisons](https://github.com/lambda-symbolics/llama.cpp/blob/ee18186/tests/test-majorana-attn.cpp) matched bit for bit. I verified that both arms used compact masks in five cases and that only the candidate used the new order in the three eligible cases.

| KV cells | Control (ms) | Grouped by KV head (ms) | Change |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.730887 | 5.719016 | -0.21% |
| 131,072 | 67.948580 | 67.994532 | +0.07% |
| 172,288 | 90.079043 | 89.911726 | -0.19% |

Each value is the mean of six medians from three ABBA blocks. Each median covers 11 untraced executions at 1,024 queries after three warmups. At 131,072 cells, neither candidate in any block was 5% faster than the faster control. I kept the original order and skipped the model comparison. The lowest samples were 2,398.230 MiB of free VRAM and 10.405 GiB of MemAvailable. I verified production after releasing the GPU lock.

## Double the reduction tile for routed Q2_K

The existing compact profile attributed 34.825 GPU s to the Q2_K gate and up projection at width 1,024. I used the [routed fixture](../bench/routed-f16-check.cpp) to test [64 instead of 32 reduction elements per tile](https://github.com/lambda-symbolics/llama.cpp/commit/39b4e87). I kept the 64 by 64 output tile and F16 accumulation in both arms. The deeper tile halves the number of workgroup barrier pairs in the reduction loop and uses more shared memory.

| Routing at 1,024 tokens | BK32 (ms) | BK64 (ms) | Time increase |
| --- | ---: | ---: | ---: |
| Balanced | 4.676712 | 5.322293 | 13.80% |
| Skewed | 4.610596 | 5.057100 | 9.68% |

Each value is the mean of six medians from three ABBA blocks. Each median covers 17 untraced graph executions after three warmups. In every block, both BK64 medians were slower than both BK32 medians.

The full output matched bit for bit in both routing layouts. The largest relative RMS error against the sampled CPU reference at 1,024 tokens was 0.005015. Q2_K at 256 tokens and Q4_0 at 1,024 tokens used the same fallback pipelines and also matched bit for bit. I kept BK32 and skipped a model comparison. The lowest samples were 3,172.418 MiB of free VRAM and 10.452 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Fuse the bias projection and sink subtraction

I tested the [CM1 writeback fusion](https://github.com/lambda-symbolics/llama.cpp/commit/39cdb18) on the RX 7800 XT with the [corrected fixture](https://github.com/lambda-symbolics/llama.cpp/blob/6d209cd/tests/test-majorana-bias-sub.cpp). The fixture uses 1,025 bins, 24 heads, and 16 reduction elements. The fused shader subtracts the sink after rounding the projection to F32.

| Projection order | Separate (ms) | Fused (ms) | Time reduction |
| --- | ---: | ---: | ---: |
| Sink first | 1.682161 | 0.623835 | 62.915% |
| Bias first | 1.334362 | 0.608324 | 54.411% |

Each value is the mean of six medians from three ABBA blocks. Each median covers 21 untraced executions after warmup. Both fused medians were faster than both controls in all blocks for both orders.

I compared 50,380,800 values bit for bit per order and counted zero fused dispatches in the control and two in the candidate. I also compared three fallbacks bit for bit. An additional consumer, a different bin count, and a strided sink each prevented fusion. The maximum absolute error against the fixture oracle was 4.77e-7. The lowest samples were 3,175.809 MiB of free VRAM and 10.449 GiB of MemAvailable. I verified production after releasing the GPU lock.

### Verify dispatch on the model

I tested the same build at 16,435 uncached tokens with compact masks, SiTU and depth mixing enabled in both arms. Both arms passed exact retrieval and the ticket round trip. Both generated 95 tokens. I counted no bias fusions in the control and 720 in the candidate. I counted 2,400 depth-mix dispatches and 9,888 SiTU dispatches in each arm. The original parser expected the wrong bias label. I corrected the parser and checked the existing complete timing blocks without repeating the request. I verified the restored production worker. The short run was instrumented, so I did not use it to qualify prefill speed.

### Measure bias fusion at the full window

I used the same `6d209cd` build as in the short test. I kept batch and microbatch at 1,024. The bias fusion flag was the only difference between arms. I disabled profiling and tracing for all four runs.

| Run | Bias fusion | Engine prefill (s) | HTTP (s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Off | 178.583005 | 182.023346 | 1,837.988 | 13.272 |
| B1 | On | 174.522386 | 177.955530 | 1,812.988 | 13.300 |
| B2 | On | 174.448502 | 177.886954 | 2,004.988 | 13.342 |
| A2 | Off | 179.063910 | 182.503450 | 1,837.988 | 13.333 |

All four runs processed 172,063 uncached tokens and retrieved the exact answer. Each run generated 129 tokens and passed the ticket round trip. The fit estimate left 761 MiB of free VRAM in both configurations.

Mean engine prefill fell from 178.823 to 174.485 s (2.43%). Mean HTTP time fell from 182.263 to 177.921 s. Both fused runs were faster than both controls. I verified the restored production worker after releasing the GPU lock.

## Summarize key maxima with compact causal masks

I tested [a key maximum per 32 key cells](https://github.com/lambda-symbolics/llama.cpp/commit/64f2002) with the [compact attention fixture](https://github.com/lambda-symbolics/llama.cpp/blob/fca3d9b/tests/test-majorana-attn.cpp). The existing mask summary writes the maximum as a signed integer. The attention shader reads it instead of reducing the key positions in each subgroup. Both arms used staged F16 K and V, 64 query rows per tile, 32 key columns per tile, and F32 accumulation.

The five compact cases and the dense fallback matched bit for bit across 12,923,904 output values. The shallow case at 1,600 KV cells used two K splits in both arms. The maximum absolute error against the CPU reference was 0.00028406316 across four oracle cases per arm.

| KV cells at 1,024 queries | Control (ms) | Key maxima (ms) | Time reduction |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.672687 | 5.560989 | 1.97% |
| 65,536 | 33.134646 | 31.969617 | 3.52% |
| 172,288 | 89.854757 | 87.185011 | 2.97% |

Each value is the mean of six medians from three ABBA blocks. Each median covers 11 untraced graph executions after three warmups. Both candidate medians were faster than both controls in every block at all three extents. The deepest case missed the required 5% reduction, so I skipped a full-model run. The lowest samples were 2,142.465 MiB of free VRAM and 10.463 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Quantize SiTU output directly to Q8_1

I tested a [shader that combines SiTU and Q8_1 quantization](https://github.com/lambda-symbolics/llama.cpp/commit/afa5e7f). It writes Q8_1 blocks without writing the intermediate F32 activation. In a [standalone Vulkan fixture](https://github.com/lambda-symbolics/llama.cpp/blob/d9313fd/tests/test-majorana-situ-q8-bytes.cpp), I compared the packed bytes with the output of separate SiTU and quantization shaders on the RX 7800 XT.

| Subgroup size | Rows at width 1,152 | Bytes compared | Bytes that differed |
| ---: | ---: | ---: | ---: |
| 32 | 257 | 333,072 | 0 |
| 32 | 8,192 | 10,616,832 | 0 |
| 64 | 257 | 333,072 | 0 |
| 64 | 8,192 | 10,616,832 | 0 |

I used seeded inputs of varied magnitudes and included a zero block. At 257 rows I also limited the number of workgroups to exercise the loop over blocks. The lowest samples were 3,467.023 MiB of free VRAM and 13.463 GiB of MemAvailable.

The first [graph fixture](https://github.com/lambda-symbolics/llama.cpp/commit/9292f1d) did not select the new fusion at 1,024 tokens. Both arms used ordinary SiTU in all three cases. I skipped graph timings for that revision because it did not test the fused path. I verified the production worker after both fixtures.

I [extended the lifetime of the packed input](https://github.com/lambda-symbolics/llama.cpp/commit/4f118cc) through the routed projection so that the allocator could not reuse the input for the output. At 1,024 tokens the control used ordinary SiTU and the candidate used direct Q8_1 quantization. Both arms used ordinary SiTU at 256 tokens and at 1,024 tokens if another node read the F32 activation. I compared 207,618,048 output bytes per arm across the three cases and found no differences.

| Block | Control first (ms) | Candidate first (ms) | Candidate second (ms) | Control last (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.618501 | 2.464319 | 2.526417 | 2.631475 |
| 2 | 2.640432 | 2.527739 | 2.543378 | 2.659459 |
| 3 | 2.638860 | 2.522859 | 2.513962 | 2.652806 |

Each entry is the median of 17 graph executions after three warmups. Both candidate medians were faster than both controls in every block. The mean fell from 2.640255 to 2.516446 ms, a reduction of 4.689%. I skipped the model replay because the reduction fell short of 5%. The lowest samples were 3,073.418 MiB of free VRAM and 10.511 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Rescale the attention accumulators in registers

I [loaded the row scales into one cooperative matrix fragment](https://github.com/lambda-symbolics/llama.cpp/commit/24ced2c) and reused that fragment to rescale all eight output fragments. The control wrote each output fragment to shared memory to multiply it by the same row scales. Both arms used F32 accumulation and tiles of 64 query rows by 32 key columns.

I compared 12,923,904 F32 outputs per arm and found no bit differences across five compact cases and the dense fallback. The 1,600-cell case used two KV splits and forced repeated changes to the running maximum. The highest absolute error against the CPU reference was 0.000205324 across four cases per arm.

| KV cells at 1,024 queries | Control (ms) | Candidate (ms) | Reduction | Both candidate medians faster in every block |
| ---: | ---: | ---: | ---: | --- |
| 8,192 | 5.656160 | 5.602924 | 0.941% | No |
| 65,536 | 33.159185 | 32.398180 | 2.295% | Yes |
| 172,288 | 89.864067 | 88.447355 | 1.577% | Yes |

Each entry is the mean of six medians from three ABBA blocks. Each median covers 11 untraced graph executions after three warmups. I skipped the model replay because the deepest case fell short of 5%. The lowest samples were 2,398.484 MiB of free VRAM and 10.254 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Pack attention values into panels

I [packed the F16 values into contiguous 16 by 16 panels during Q4_0 conversion](https://github.com/lambda-symbolics/llama.cpp/commit/ba70a28). The direct CM1 shader read the panels in the probability-by-value multiplication. Both arms used the same scratch size, key layout, tile size and F32 accumulation.

I compared 12,923,904 F32 outputs per arm. All five compact cases and the dense fallback matched bit for bit. I verified that the candidate used the panels in all five compact cases. The maximum absolute error against the CPU reference was 0.00028406316 across four cases per arm.

| KV cells at 1,024 queries | Control (ms) | Packed values (ms) | Time increase |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.704291 | 5.780189 | 1.331% |
| 65,536 | 33.107301 | 37.669447 | 13.780% |
| 172,288 | 89.902291 | 94.711567 | 5.349% |

Each entry is the mean of six medians from three ABBA blocks. Each median covers 11 untraced graph executions after three warmups. At all three extents, both packed medians were slower than both controls in every block. I kept the original layout and skipped the model replay. The lowest samples were 2,142.473 MiB of free VRAM and 10.410 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Reuse activation fragments in routed Q2_K

I tested [activation fragment reuse](https://github.com/lambda-symbolics/llama.cpp/commit/7ffecf1) on the RX 7800 XT at width 1,024. The candidate loaded each active activation fragment once per inner K step and used it for all weight row fragments. Both arms used the same 64 by 64 tile, K block size of 32 and F16 accumulation.

| Routing | Control (ms) | Reuse (ms) | Time reduction |
| --- | ---: | ---: | ---: |
| Balanced | 4.678471 | 4.578219 | 2.143% |
| Skewed | 4.587059 | 4.390572 | 4.284% |

Each entry is the mean of six medians from three ABBA blocks. Each median covers 17 untraced graph executions after three warmups. Both candidate medians were faster than both control medians in every block.

I verified that both routing layouts used the candidate pipeline and that all 18,874,368 F32 outputs per layout matched bit for bit. The largest relative RMS error against the sampled CPU reference at width 1,024 was 0.0050147914 for Q2_K. Q2_K at width 256 and Q4_0 at width 1,024 used the original pipelines and matched bit for bit.

Neither layout reached the 5% threshold, so I skipped the model replay. The lowest samples were 3,178.043 MiB of free VRAM and 10.365 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Estimate memory for larger microbatches

I used the memory estimator on the [qualified Majorana build](https://github.com/lambda-symbolics/llama.cpp/commit/6d209cd) at a context of 176,128 tokens. I set batch and microbatch to the same width and kept the qualified Q8_0 key cache and Q4_0 value cache. The estimates subtract the same allowances of 767 and 688 MiB as the 1,024-token comparison. The planning floor was 544 MiB of projected free VRAM.

| Batch and microbatch | Context (MiB) | Compute (MiB) | Projected free VRAM (MiB) |
| ---: | ---: | ---: | ---: |
| 1,024 | 2,373 | 1,575 | 761 |
| 1,152 | 2,389 | 1,772 | 548 |
| 1,216 | 2,389 | 1,871 | 449 |
| 1,280 | 2,389 | 1,969 | 351 |
| 1,536 | 2,405 | 3,382 | −1,078 |

Of the larger widths, 1,152 was the only one that passed the planning screen. These estimates do not establish runtime fit. I ran the estimator without stopping production and verified the worker after releasing the GPU lock.

### Compare 1,024 and 1,152 on the short replay

I used the same build and started a fresh worker for every run. I compared 1,024, 1,152, 1,152 and then 1,024 without tracing. The context was 176,128 tokens in every run.

| Run | Batch and microbatch | Engine prefill (s) | HTTP request (s) | Generated tokens | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 1,024 | 12.363714 | 13.898277 | 95 | 3,081.980 | 13.340 |
| B1 | 1,152 | 14.596657 | 16.207024 | 98 | 2,687.914 | 12.976 |
| B2 | 1,152 | 14.650808 | 16.254801 | 98 | 2,687.926 | 13.040 |
| A2 | 1,024 | 12.383957 | 13.913166 | 95 | 3,081.980 | 13.339 |

All four runs processed 16,435 uncached tokens, retrieved the exact answer and passed the ticket round trip. Mean engine time rose from 12.374 to 14.624 s (18.18%). I kept 1,024 for the full-window comparison and verified the restored production worker after releasing the GPU lock.

## Apply far attention bias after the score matmul

I tested [an opt-in CM1 shader change](https://github.com/lambda-symbolics/llama.cpp/commit/6a9b0f4) on the RX 7800 XT. If every key in the tile is visible and the row uses the far bias for all keys, the shader adds the same bias directly to every score after the matrix multiplication. It computes the per-column bias after the multiplication in the other cases. Both arms used compact causal masks, staged F16 K and V, Br64/Bc32 tiles and F32 accumulation.

All 12,923,904 outputs per arm matched bit for bit across five compact cases and one dense fallback. The largest absolute error against the CPU reference was 0.00028406316 in both arms. One compact case used two KV splits. The others used one.

| KV cells at 1,024 queries | Control (ms) | Far bias after matmul (ms) | Time reduction |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.744013 | 5.551779 | 3.347% |
| 65,536 | 33.503256 | 32.035732 | 4.380% |
| 172,288 | 92.239750 | 87.526549 | 5.110% |

Each entry is the mean of six medians from three ABBA blocks. Each median covers 11 untraced graph executions after three warmups. At all three extents, both candidate medians were faster than both controls in every block. The deepest case passed the 5% fixture threshold. The lowest samples were 2,142.484 MiB of free VRAM and 10.423 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

### Short replay and full-window comparison

I used the same five private libraries for the short and full replays. Both arms used a 176,128-token slot, batch and microbatch 1,024, and the qualified compact attention, SiLU, depth mix and bias subtraction paths. I enabled `GGML_VK_TRY_MAJORANA_FAR_EPILOGUE` in B.

The short replay passed the ticket round trip and retrieved the exact answer in both arms. Both processed 16,435 uncached tokens and generated 95 tokens. I counted 72 compact dispatches per arm, of which 64 had 1,024 queries. The dispatch sequence matched after I excluded the far epilogue flag, which was 0 in A and 1 in B. Engine prefill took 12.439 s in A and 12.375 s in B. I used the short replay to verify routing and correctness.

| Run | Engine prefill (s) | HTTP request (s) | Min. free VRAM (MiB) | Min. MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: |
| A1 | 175.228949 | 178.648418 | 2,004.988 | 13.273 |
| B1 | 172.481307 | 175.916966 | 1,828.988 | 13.291 |
| B2 | 172.521268 | 175.934745 | 1,956.988 | 13.257 |
| A2 | 175.439049 | 178.857608 | 1,828.988 | 13.255 |

I started a fresh worker for every run and timed the four runs without tracing. All four processed 172,063 uncached tokens, generated 129 tokens, retrieved the exact answer and passed the ticket round trip. The fit estimate was 761 MiB of free VRAM in both arms.

Mean engine prefill fell from 175.334 s to 172.501 s (1.62%). Mean HTTP time fell from 178.753 s to 175.926 s (1.58%). Both B runs were faster than both A runs. I verified the restored production worker after releasing the GPU lock. I did not deploy the candidate.

## Compare compact masks at 1,024 and 1,152 queries

I [raised the compact-mask limit to 1,152 queries](https://github.com/lambda-symbolics/llama.cpp/commit/df7dd3e) and tested both widths on the same RX 7800 XT build. Both widths used staged F16 K and V, Br64/Bc32 tiles and F32 accumulation. I used the compact mask at both widths to separate the width change from the dense fallback in the earlier short replay.

The [fixture](https://github.com/lambda-symbolics/llama.cpp/commit/5371d71) passed the CPU reference at 1,024, 1,025 and 1,152 queries at 4,096 KV cells. The largest absolute error was 0.00021222234. The trace confirmed the compact path for the padded tile at 1,025 queries and fallback at 1,153 queries or an unaligned KV extent. At 172,288 KV cells, the 3,538,944 outputs at 1,152 queries matched the dense-mask output bit for bit.

| KV cells | 1,024 queries (µs/query) | 1,152 queries (µs/query) | Change in time per query |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.480253 | 5.254080 | -4.127% |
| 65,536 | 32.244034 | 32.485266 | +0.748% |
| 172,288 | 87.515394 | 89.033081 | +1.734% |

I divided each median by the query count and averaged six medians per width across three ABBA blocks. Each median covers 11 untraced graph runs. Both runs at the wider width were faster per query than both controls in every block at 8,192 cells. At the deepest extent, the wider width missed the 5% threshold. The lowest samples were 2,004.914 MiB of free VRAM and 10.806 GiB of MemAvailable. I kept 1,024 for model replay and verified the production worker after releasing the GPU lock.

## Use subgroup barriers for routed writeback

I tested [subgroup-local writeback](https://github.com/lambda-symbolics/llama.cpp/commit/a19f48d) for the routed Q2_K CM1 pipeline on the RX 7800 XT. The candidate kept the 64×64 output tile and the reduction depth of 32. It used subgroup barriers instead of workgroup barriers around the shared-memory writeback.

I compared the outputs bit for bit in five cases from the [synthetic fixture](https://github.com/lambda-symbolics/artix-inference/commit/7a84385). At width 1,024, the candidate ran on balanced, skewed and skipped routes. The skipped case used a different input seed and produced zero for every skipped route. The Q2_K case at width 256 and the Q4_0 case at width 1,024 used the original pipelines. All five comparisons matched. The largest relative RMS error against the sampled CPU reference was 0.0050656197 across the five cases.

| Routing at width 1,024 | Control (ms) | Subgroup writeback (ms) | Time reduction |
| --- | ---: | ---: | ---: |
| Balanced | 4.678186 | 4.673515 | 0.100% |
| Skewed | 4.587763 | 4.564945 | 0.497% |

Each entry is the mean of six medians from three ABBA blocks. Each median covers 17 untraced graph runs. Neither layout met the 5% threshold or separated the candidate medians from the controls in every block. I skipped the model replay. The lowest samples were 3,177.941 MiB of free VRAM and 10.578 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Measure key and value conversion

I [added timestamps around K and V conversion](https://github.com/lambda-symbolics/llama.cpp/commit/90c5304) on the RX 7800 XT. I compared the outputs with and without the timestamps. All 51,695,616 bytes matched. At 1,024 queries, I measured three sets of 11 runs per KV extent with compact attention.

| KV cells | Mean K (µs) | Mean V (µs) |
| ---: | ---: | ---: |
| 8,192 | 54.318 | 51.859 |
| 65,536 | 392.822 | 410.161 |
| 172,288 | 1,214.308 | 1,083.364 |

I used all-command timestamps and added barriers before K and between K and V. These intervals include synchronization and may serialize work that otherwise overlaps. I did not use them to compare end-to-end times.

I weighted the fixture means by the shapes in the [archived compact profile](https://github.com/lambda-symbolics/artix-inference/commit/0a5d1b5). For 1,288 calls at 1,020 or 1,024 queries and at least 8,192 KV cells, linear interpolation gives about 1.51 GPU s of conversion. The archived time for those whole attention calls was 61.23 GPU s. Including all 8,016 calls that matched the head dimensions, query minimum and KV minimum gives about 1.69 GPU s if every call staged. That estimate scales the 8,192-cell measurement by cell count below 8,192. The archive does not record eligibility for each call. The backend also checks the types, bias, sparse route, tensor layout and scratch fit.

I kept the shared scratch. A persistent F16 copy of either K or V for one full layer at 176,128 cells would cost 344 MiB before any savings from scratch. The planning margin above the 544 MiB floor was 217 MiB. I did not establish that the shared scratch could be reclaimed. The fixture sampled at least 2,396.574 MiB of free VRAM and 10.499 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Separate probability and score scratch in attention

I tested [a separate F16 buffer for the probabilities](https://github.com/lambda-symbolics/llama.cpp/commit/d8176cc) on the RX 7800 XT. The buffer adds 4 KiB of LDS per workgroup and removes two subgroup barriers per KV tile. Both arms used wave64, Br64/Bc32, F32 accumulation and the far-bias epilogue.

I compared the five compact cases and the dense fallback bit for bit. All 12,923,904 values matched. The largest absolute error against the CPU reference was 0.00028406316 across four cases per arm. The trace confirmed that the candidate used the separate buffer in all five compact cases.

| KV cells at 1,024 queries | Control (ms) | Separate buffer (ms) | Time increase |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.554661 | 5.569467 | 0.267% |
| 65,536 | 31.858871 | 31.925169 | 0.208% |
| 172,288 | 87.282606 | 88.464098 | 1.354% |

I averaged six medians per arm from three ABBA blocks. Each median covers 11 untraced graph runs. The candidate missed the 5% threshold, so I kept the original buffer layout and skipped the model replay. The lowest samples were 2,396.496 MiB of free VRAM and 10.748 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Compare wave32 and wave64 in compact attention

I tested [wave32](https://github.com/lambda-symbolics/llama.cpp/commit/59cf712) on the RX 7800 XT. Both arms used staged F16 K and V, Br64/Bc32, F32 accumulation and the far-bias epilogue. I used two denominator accumulators per lane in wave32 to preserve the wave64 groups of eight keys and the order of the final sum.

The traces confirmed wave64 in the control and wave32 in the candidate for all five compact cases. The compact cases and the dense fallback matched bit for bit across 51,695,616 bytes per arm. The largest absolute error against the CPU reference was 0.00028406316 across four cases per arm.

| KV cells at 1,024 queries | Wave64 (ms) | Wave32 (ms) | Change in time |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.570798 | 5.301847 | −4.828% |
| 65,536 | 31.904238 | 56.440451 | +76.906% |
| 172,288 | 87.497545 | 166.765063 | +90.594% |

I averaged six medians per arm from three ABBA blocks. Each median covers 11 untraced graph runs. The deepest case took 90.594% longer with wave32, so I kept wave64 and skipped the model replay. The lowest samples were 2,396.562 MiB of free VRAM and 10.431 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Prefetch four blocks in the routed down projection

I tested [a four-block prefetch](https://github.com/lambda-symbolics/llama.cpp/commit/45907b9) in the Q4_0/Q8_1 CM1 down projection on the RX 7800 XT. I kept wave32, the 64×64 tile and the order of the per-block arithmetic. The shader loop ran nine iterations instead of 18 at a reduction width of 1,152. The compiler reported 168 VGPRs instead of 144. The workgroup used 21 KiB of LDS instead of 12 KiB, and neither pipeline spilled registers.

I compared the outputs bit for bit using the [routed fixture](https://github.com/lambda-symbolics/artix-inference/commit/7a84385). All three layouts at 1,024 tokens matched, including the case with skipped routes. Both arms used the original pipelines for Q4_0 at 256 tokens and Q2_K at 1,024 tokens. Those outputs also matched. For the three cases that selected the new pipeline, the largest relative RMS error against the sampled CPU reference was 0.0038079011.

| Routing at 1,024 tokens | Two blocks (ms) | Four blocks (ms) | Time increase |
| --- | ---: | ---: | ---: |
| Balanced | 2.720745 | 2.764965 | 1.625% |
| Skewed | 2.656265 | 2.703954 | 1.795% |

I averaged six medians per arm from three ABBA blocks. Each median covers 17 untraced graph runs after three warmups. I kept the two-block prefetch and skipped the model replay. The lowest samples were 3,165.781 MiB of free VRAM and 10.296 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Measure the dynamic short convolution

I ran one full-window Majorana retrieval on the RX 7800 XT with [fixed Vulkan profiler labels](https://github.com/lambda-symbolics/llama.cpp/commit/b567e07). I kept batch and microbatch at 1,024 and enabled the far-bias epilogue. The run retrieved the exact answer from 172,063 uncached tokens, generated 129 tokens and passed the ticket round trip.

| Timed operation | Dispatches in prefill | Sum of GPU timestamps (s) |
| --- | ---: | ---: |
| Lag copy (`CONT`) | 10,944 | 0.151 |
| Lag multiply | 10,944 | 0.324 |
| Unfused lag add | 8,208 | 0.164 |
| Fused last lag add and residual add | 2,736 | 0.059 |
| Input concatenation | 2,736 | 0.031 |
| Static convolution in the dynamic path | 2,736 | 0.033 |
| Residual scale | 2,736 | 0.057 |
| Total | 41,040 | 0.819 |

I counted 167 full and four partial prefill microbatches. I verified the expected dispatch counts for four taps and 16 dynamic convolutions per microbatch. I excluded the ticket and the 128 single-token decode graphs from the table. The named dispatches in those phases accounted for 0.073 and 0.093 GPU s, respectively.

I used Vulkan timestamps after individual dispatches, including existing fusions. The timestamps and barriers can change execution time. These sums do not predict the elapsed time saved by a fusion. The lag copies, multiplies and adds accounted for 0.698 GPU s, so I did not pursue lag fusion to close the 83.595 s gap to Qwen.

The fit estimate left 761 MiB of free VRAM. The lowest samples were 2,172.891 MiB of free VRAM and 13.312 GiB of MemAvailable. I verified the restored production worker after releasing the GPU lock.

## Read attention scores from registers

I tested [a wave64 register transpose](https://github.com/lambda-symbolics/llama.cpp/commit/c88acf6) on the RX 7800 XT. The candidate exchanges bits between lanes to read the score fragments without writing them to shared memory. Both arms used staged F16 keys and values, F32 accumulation, tiles of 64 query rows by 32 key columns, and the far-bias epilogue.

I verified that the backend selected the candidate pipeline in all five compact cases. The final outputs of those cases and the dense fallback matched bit for bit across 51,695,616 bytes per arm. The largest absolute error against the CPU reference was 0.00028406316 across four cases per arm. The backend trace identifies the pipeline. I did not verify that the compiler removed the fallback inside the shader.

| KV cells at 1,024 queries | Shared memory (ms) | Register transpose (ms) | Time increase |
| ---: | ---: | ---: | ---: |
| 8,192 | 5.550187 | 5.576387 | 0.472% |
| 65,536 | 31.744913 | 31.951284 | 0.650% |
| 172,288 | 87.481974 | 87.758184 | 0.316% |

I averaged six medians per arm from three ABBA blocks. Each median covers 11 untraced graph runs after three warmups. The candidate missed the 5% threshold, so I kept the original kernel and skipped the model replay. The lowest samples were 2,398.266 MiB of free VRAM and 10.551 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Reuse packed weights in the routed Q2_K projection

I tested [packed weight reuse](https://github.com/lambda-symbolics/llama.cpp/commit/cf637e1) on the RX 7800 XT. The candidate loads the packed codes, scales and scale factors once for four consecutive reduction steps. I kept the 64×64 output tile, the 32-wide reduction step and the order of the F16 matrix operations.

I verified that the candidate ran on balanced, skewed and skipped routes at 1,024 tokens. The Q2_K case at 256 tokens and the Q4_0 case at 1,024 tokens used the original pipelines. All five outputs matched bit for bit. The largest relative RMS error against the sampled CPU reference was 0.0050656197 across the five cases.

| Routing at 1,024 tokens | Control (ms) | Packed weight reuse (ms) | Time reduction |
| --- | ---: | ---: | ---: |
| Balanced | 4.680753 | 4.448860 | 4.954% |
| Skewed | 4.543393 | 4.328366 | 4.733% |

I averaged six medians per arm from three ABBA blocks. Each median covers 17 untraced graph runs. Both candidate medians were faster than both controls in every block. Neither layout met the 5% threshold, so I skipped the model replay. The lowest samples were 3,172.500 MiB of free VRAM and 10.542 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

## Reuse packed weights and activation fragments together

I tested [combined reuse](https://github.com/lambda-symbolics/llama.cpp/commit/eb37453) against the original routed Q2_K projection on the RX 7800 XT. The candidate reuses packed weights across four 32-wide reduction steps. Within each step it also loads each active activation fragment once per subgroup and uses it for all four weight fragments. Both arms used the 64×64 output tile and F16 accumulation.

I verified the selected pipeline and the specialization values. The outputs matched bit for bit for balanced, skewed and skipped routes at 1,024 tokens. The Q2_K fallback at 256 tokens and the Q4_0 fallback at 1,024 tokens also matched. The largest relative RMS error against the sampled CPU reference was 0.0050656197 across the five cases.

| Routing at 1,024 tokens | Control (ms) | Combined reuse (ms) | Time reduction |
| --- | ---: | ---: | ---: |
| Balanced | 4.674178 | 4.310991 | 7.770% |
| Skewed | 4.577790 | 4.122761 | 9.940% |

I averaged six medians per arm from three ABBA blocks. Each median covers 17 untraced graph runs. In every block the slower candidate median was strictly below 95% of the faster control median. I did not compare combined and packed-only reuse in a paired trial.

I counted 16 static WMMA instructions in both arms. Static LDS loads fell from 143 to 119, and LDS stores rose from 50 to 52. The driver reported 84 VGPRs for the control and 96 for the candidate. Both used 12 KiB of LDS and neither spilled registers. These are counts from the compiled shader, not counts of executed instructions. The timing trial sampled at least 3,177.328 MiB of free VRAM and 10.565 GiB of MemAvailable. I verified the production worker after releasing the GPU lock.

### Measure combined reuse at the full window

I used the same libraries for the short trace and the full comparison. Both arms used a 176,128-token slot, batch and microbatch 1,024, and the far-bias epilogue. I enabled `GGML_VK_TRY_MAJORANA_Q2_K_REUSE_AB` in B.

In the short trace, both arms processed 16,435 uncached tokens, generated 95 tokens and passed exact retrieval and the ticket round trip. I counted 720 routed Q2_K dispatches per arm and verified the selected pipeline. The sequence of compact attention dispatches matched across arms, including the 64 dispatches at 1,024 queries.

| Run | Engine prefill (s) | HTTP request (s) | Free VRAM minimum (MiB) | MemAvailable minimum (GiB) |
| --- | ---: | ---: | ---: | ---: |
| A1 | 172.242196 | 175.664637 | 1,828.988 | 13.292 |
| B1 | 168.151554 | 171.581988 | 1,924.988 | 13.284 |
| B2 | 168.183264 | 171.624858 | 1,988.988 | 13.283 |
| A2 | 172.628219 | 176.057922 | 2,473.984 | 13.255 |

I started a fresh worker for every run and timed the four runs without tracing. All four processed 172,063 uncached tokens, generated 129 tokens and passed exact retrieval and the ticket round trip. The fit estimate was 761 MiB of free VRAM in both arms.

Mean engine prefill fell from 172.435 s to 168.167 s (2.48%). Mean HTTP time fell from 175.861 s to 171.603 s (2.42%). The slower B run beat the faster A run by 4.059 s in engine time and 4.040 s in HTTP time. The candidate mean was 79.261 s above the separate Qwen result of 88.906 s at 172,016 uncached tokens. I verified the production worker after releasing the GPU lock. I did not deploy the candidate.

## Trace the dense Q2_K projection

I used the [dense pipeline trace](https://github.com/lambda-symbolics/llama.cpp/commit/b4930fa8aa28c6c7f677ee6975bc58453ea1d7e2) on top of combined routed reuse. The earlier full-window profile attributed 8.834 GPU s across 16,032 dispatches to the dense projection at M=3,072, N=1,024 and K=2,304. This trace checked the pipeline for that shape in a short replay at batch and microbatch 1,024.

All 1,440 matching dispatches used `matmul_quant_f16_f16acc_aligned_2`. The weights were Q2_K. Vulkan converted the F32 activations to F16 before the matrix multiply. The pipeline used F16 accumulation in a 128 × 128 tile on the first cooperative matrix path (CM1), without split-K or Stream-K.

The replay processed 16,435 uncached tokens, generated 95 tokens and passed exact retrieval and the ticket round trip. The fit estimate left 761 MiB of free VRAM. The lowest samples were 3,081.980 MiB of free VRAM and 13.220 GiB of MemAvailable. I verified the replay seals and the restored paired Qwen profile. This was a route check, not a timing comparison.

## Test packed weight reuse in the dense Q2_K projection

I tested [packed weight reuse](https://github.com/lambda-symbolics/llama.cpp/commit/ee3e31c7b4bd6726e26eb82d67465266466a1004) on the RX 7800 XT at M=3,072, N=1,024 and K=2,304. I built the library with GCC 15.2.1 and glslc 2026.1. Both arms used the same library and [synthetic fixture](../bench/dense-activation-route.cpp). I set `GGML_VK_TRY_MAJORANA_DENSE_Q2_K_REUSE=1` only in B. I used `majorana-q2-k default <snapshot>` to check the route and output, then `majorana-q2-k time-default` to measure the graph without tracing.

The traces confirmed that A used `matmul_quant_f16_f16acc_aligned_2` and B used `matmul_quant_f16_f16acc_majorana_dense_reuse_aligned_0`. Both converted F32 activations to F16 and used F16 accumulation in a 128 × 128 CM1 tile without split-K or Stream-K. All 3,145,728 output floats matched bit for bit. Against 928 CPU-sampled double-precision dot products in each arm, the maximum absolute error was 0.009004895 and the relative RMS error was 0.004715962.

| Block | A1 (ms) | B1 (ms) | B2 (ms) | A2 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.5778 | 0.9773 | 0.9771 | 1.0199 |
| 2 | 1.0205 | 0.9771 | 0.9741 | 1.0227 |
| 3 | 1.0214 | 0.9766 | 0.9744 | 1.0287 |

I used a fresh process for each leg. Each median covers 20 graph executions after four warmups and includes activation conversion. The first control was much faster than the other controls. I kept it in the comparison. The mean of the six medians rose from 0.9485 to 0.9761 ms. The candidate was faster in blocks 2 and 3, but neither block reached a 5% reduction. I did not run a model replay or deploy dense reuse.

The 63 resource samples recorded at least 3,399.652 MiB of free VRAM and 6.645 GiB of MemAvailable. I left the idle Majorana production worker loaded and verified the paired profile after releasing the GPU lock.

## Widen the shared-memory pitch in staged attention

I tested [a wider row pitch](https://github.com/lambda-symbolics/llama.cpp/commit/e820b5979242913cb7a80d425c6515bc33e36ac2) for the shared slab used by scores, queries and probabilities. I increased the row pitch from 9 to 11 `vec4` elements and added 2 KiB to the slab per workgroup. I used the same staged F16 keys and values in both arms. Both arms used wave64 and F32 accumulation, with tiles of 64 query rows by 32 key columns. I did not change the arithmetic or the causal mask.

I verified the two pitches in the traces for all five compact cases. The compact cases and the dense fallback matched bit for bit across 51,695,616 bytes per arm. The largest absolute error against the CPU reference was 0.00028406316 across four cases per arm.

| KV cells at 1,024 queries | Control (ms) | Wider pitch (ms) | Change in time |
| --- | ---: | ---: | ---: |
| 8,192 | 5.530460 | 5.553815 | +0.422% |
| 65,536 | 31.696008 | 31.650521 | −0.144% |
| 172,288 | 87.439479 | 87.221646 | −0.249% |

I averaged six medians per arm from three ABBA blocks. Each median covers 11 untraced graph runs after three warmups. At 172,288 cells, both candidate medians were below both controls in one block out of three. I kept the original pitch and skipped the model replay because the reduction fell short of 5% at every depth.

I recorded 455 resource samples. The minima were 2,361.551 MiB of free VRAM and 4.633 GiB of MemAvailable. I verified the idle production worker after releasing the GPU lock.

## Share only the key tile in staged attention

I [loaded each F16 key tile once per workgroup](https://github.com/lambda-symbolics/llama.cpp/commit/60b96d11039beefc5121fd57abc44e2ec0f56068) into shared memory. The four subgroups used that copy for the score products. They still loaded the F16 values directly. I used the same wave64 tile of 64 query rows by 32 key columns, the same mask and the same arithmetic in both arms. I allocated 8.5 KiB of workgroup memory for the keys and used two workgroup barriers per key tile in the candidate.

I verified the two routes in separate traces. All 51,695,616 output bytes matched across five compact cases and the dense fallback. The largest absolute error against the CPU reference was 0.00028406316 across four cases per arm.

| KV cells at 1,024 queries | Direct keys (ms) | Shared keys (ms) | Increase in time |
| --- | ---: | ---: | ---: |
| 8,192 | 5.558106 | 5.865012 | 5.522% |
| 65,536 | 31.814015 | 35.005572 | 10.032% |
| 172,288 | 87.562035 | 96.528676 | 10.240% |

I averaged six medians per arm from three ABBA blocks. Each median covers 11 untraced graph runs after three warmups. Both candidate medians exceeded both controls in every block at all three depths. I kept direct loads and skipped the model replay.

I recorded 462 resource samples. The minima were 2,361.555 MiB of free VRAM and 4.623 GiB of MemAvailable. I verified the idle production worker after releasing the GPU lock.

In a separate diagnostic I measured 192 VGPRs and 108 SGPRs in both arms. Neither arm used scratch or spilled registers. The reported workgroup memory allocation was 9 KiB for direct loads and 18 KiB for shared keys. I excluded this diagnostic from the timing comparison.

## Reuse K and V across two query panels per wave

I tested [two query panels per wave](https://github.com/lambda-symbolics/llama.cpp/commit/b8f264baf5444c0b6752d00bdeff1ecfd61fe956) on the RX 7800 XT. I used two wave64 waves in place of four. The two 16-row panels in a wave used the same K and V fragments and separate softmax accumulators. I kept the 64 × 32 mask tile and the staged F16 K and V buffers. The host enables this path only for the direct F32 accumulation variant with the far-bias epilogue and causal thresholds.

I validated the built F32 SPIR-V and checked the route at five compact shapes. I compared the candidate with the option off and on against `eb37453`. Each comparison covered 51,695,616 bytes from the compact cases and the dense fallback. The outputs matched bit for bit. The largest absolute error against the CPU reference was 0.00028406316 across four cases per arm.

| Build | VGPRs | SGPRs | Spilled VGPRs | Scratch (bytes) | LDS (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eb37453` | 192 | 108 | 0 | 0 | 9,216 |
| Candidate, option off | 192 | 108 | 0 | 0 | 9,216 |
| Candidate, option on | 256 | 108 | 6 | 1,536 | 9,216 |

I stopped before timing because the two-panel shader spilled registers. I kept one panel per wave and did not run a model replay. The 199 resource samples recorded at least 2,359.820 MiB of free VRAM and 4.622 GiB of MemAvailable. I verified the idle production worker after releasing the GPU lock.

## Split the key range in deep staged attention

I tested [two key splits](https://github.com/lambda-symbolics/llama.cpp/commit/f94d9836cccc15e9e1cf91ef14f5b8786d528cbd) on the RX 7800 XT. I kept the original Br64/Bc32 wave64 shader and the causal mask. I enabled the second split for eligible calls with at least 256 queries and 8,192 KV cells. The existing F32 reduction combines the partial softmax results. At 1,024 queries the two splits require 24.375 MiB for the partial outputs and softmax statistics.

I verified both split counts in separate traces, including an uneven partition at 8,224 cells and a partial query tile at 257 queries. The upper bound on the absolute error against the CPU reference was 0.000196 in all three arms. The option-off build matched `eb37453` across all 51,695,616 snapshot bytes. The two unchanged compact cases and the dense fallback also matched bit for bit with the option on. Split-K changes the order of the floating-point operations in the eligible cases.

| KV cells at 1,024 queries | One split (ms) | Two splits (ms) | Time reduction |
| --- | ---: | ---: | ---: |
| 8,192 | 5.542213 | 5.340429 | 3.641% |
| 65,536 | 31.675536 | 30.702046 | 3.073% |
| 172,288 | 87.785452 | 85.583442 | 2.508% |

I averaged six medians per arm from three ABBA blocks. Each median covers 11 untraced graph runs after three warmups. Both candidate medians beat both controls in every block at all three depths. The reduction fell short of 5% at every depth, so I skipped the model replay.

The 455 samples recorded at least 2,336.996 MiB of free VRAM and 4.609 GiB of MemAvailable. I verified the idle production worker after releasing the GPU lock.

## Widen the routed Q2_K tile to 128 rows

I tested [BM128](https://github.com/lambda-symbolics/llama.cpp/commit/b851730280846e068bd6d799e24cd87b83a4e954) on the RX 7800 XT against `eb37453`. Both builds used GCC 15.2.1, glslc 2026.1 and the same compiler flags. I validated the identical built SPIR-V in both. I enabled packed weight and activation reuse in both arms. I set `GGML_VK_TRY_MAJORANA_Q2_K_BM128=1` in B.

The new tile uses four wave64 subgroups instead of two. Both tiles cover 64 routed columns and advance in 32-element reduction steps. The order of F16 accumulation in each output is unchanged. The driver reported 96 VGPRs and 108 SGPRs for both tiles. Workgroup memory rose from 12 to 18 KiB. Neither tile spilled registers or used scratch.

I checked the selected pipelines and specialization values in the [routed fixture](https://github.com/lambda-symbolics/artix-inference/blob/7a84385cb4bc2bc9f934ef5c814406b05eefe25b/bench/routed-f16-check.cpp). Balanced, skewed and skipped routes at 1,024 tokens matched bit for bit across the rebuilt control and both settings of the candidate. The same was true for the 256-token Q2_K fallback and the 1,024-token Q4_0 fallback. The largest relative RMS error against the sampled CPU reference was 0.00506562.

| Routing at 1,024 tokens | 64 × 64 (ms) | 128 × 64 (ms) | Time reduction |
| --- | ---: | ---: | ---: |
| Balanced | 4.285428 | 3.763742 | 12.173% |
| Skewed | 4.112466 | 3.652807 | 11.177% |

I used the candidate build in both timed arms. Each entry is the mean of six medians from three ABBA blocks. Each median covers 17 untraced graph runs after three warmups. In every block the slower candidate median was below 95% of the faster control median. The 486 resource samples recorded at least 3,135.820 MiB of free VRAM and 6.341 GiB of MemAvailable. I verified the idle production worker after releasing the GPU lock.

### Measure BM128 at the full window

I used the same BM128 Vulkan library in both arms. I kept combined routed reuse on and set `GGML_VK_TRY_MAJORANA_Q2_K_BM128` to `0` in A and `1` in B. Both arms used a 176,128-token slot and batch and microbatch sizes of 1,024.

In the short trace, both arms processed 16,435 uncached tokens and generated 95 tokens. Both passed exact retrieval and the ticket round trip. I verified the tile and all specialization values for 720 routed Q2_K dispatches per arm. The sequence of 72 compact attention dispatches matched across arms, including the 64 dispatches at 1,024 queries.

| Run | Engine prefill (s) | HTTP request (s) | Free VRAM minimum (MiB) | MemAvailable minimum (GiB) |
| --- | ---: | ---: | ---: | ---: |
| A1 | 167.913576 | 171.367167 | 1,972.988 | 13.166 |
| B1 | 164.949909 | 168.402464 | 2,068.988 | 13.147 |
| B2 | 165.157005 | 168.618135 | 1,860.988 | 13.197 |
| A2 | 168.306097 | 171.762037 | 2,052.988 | 13.171 |

I started a fresh worker for every run and timed the four runs without tracing. All four processed 172,063 uncached tokens and generated 129 tokens. All passed exact retrieval and the ticket round trip. The fit estimate left 761 MiB of free VRAM in both arms.

Mean engine prefill fell from 168.110 s to 165.053 s (1.82%). Mean HTTP time fell from 171.565 s to 168.510 s (1.78%). The slower B run beat the faster A run by 2.757 s in engine time. The mean for B was 76.222 s above the separate [live Qwen result](qwen-paired-attention.md) of 88.832 s at 172,016 uncached tokens. I verified the restored production worker after releasing the GPU lock. I did not deploy BM128.

## Summarize fully visible tiles that use the far bias

I tested an [opt-in fourth code](https://github.com/lambda-symbolics/llama.cpp/commit/b7a96df63e9e13ddb73ec4ba9d50e8b86a1b1d92) in the two-bit causal mask summary. I used the code only for complete 64 × 32 tiles. All thresholds had to admit the first query row. The minimum query position also had to exceed the maximum key position by at least 1,024. The new code skips the key position reduction in each attention subgroup and uses the existing far-bias calculation. It does not change which keys are visible.

The [pairwise oracle](../bench/majorana-far-mask-oracle.lisp) agreed with the classification on 4,096 randomized tiles and fixed cases that cover holes, partial tiles, nonmonotone positions, signed limits and the 1,023/1,024 boundary. At 1,024 queries and 172,288 cells in the synthetic causal context, 99.37% of the unmasked or partly masked tiles qualified. That percentage comes from the CPU oracle, not from a model trace.

I used the same Vulkan library in both arms. I set `GGML_VK_TRY_MAJORANA_FAR_MASK_SUMMARY` to `0` in A and `1` in B. I verified that the producer and consumer were enabled together in all five compact cases and disabled in the dense fallback. The outputs matched bit for bit across 51,695,616 bytes per arm. The largest absolute error against the CPU reference was 0.00028406316 across four cases per arm.

| KV cells at 1,024 queries | Control (ms) | Far mask summary (ms) | Change in time |
| --- | ---: | ---: | ---: |
| 8,192 | 5.548898 | 5.561281 | +0.223% |
| 65,536 | 31.701328 | 31.657494 | −0.138% |
| 172,288 | 87.373689 | 87.064951 | −0.353% |

I averaged six medians per arm from three ABBA blocks. Each median covers 11 untraced graph runs after three warmups. The timings include F16 staging and mask summary construction. At 172,288 cells both candidate medians beat both controls in one block out of three. No block met the 5% threshold. I skipped the model replay and did not deploy the code.

The 419 samples recorded at least 2,142.484 MiB of free VRAM and 11.471 GiB of MemAvailable. I left the production worker loaded and verified it after releasing the GPU lock.
