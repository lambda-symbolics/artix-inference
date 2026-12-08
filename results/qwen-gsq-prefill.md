# Cold prefill for 172,016 tokens on GSQ-RCO

The fixture starts with zero cached tokens. For the batch comparison I used one 176,128-token slot, Q8 KV, Vulkan `72017a5` and cache `692c855`.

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

The full replay with dispatch tracing took **98.432 s** of cold prefill for 172,016 uncached tokens and 98.640 s for the request. I counted 2,620 compact dispatches across the replay. Of those, 2,580 used 896 queries and 30 ran at depths of at least 170,000 cache cells. All used F16 staging. The A/B/A/B retrievals were exact, both returns needed 23 new tokens, and the count and ticket passed. Minimum free VRAM was 1,658 MiB and minimum MemAvailable was 4.76 GiB. This run used less VRAM than the isolated production build, which had 1,065 MiB free. The measured cold times differed by 0.033 s. I restored production and did not deploy the prototype.

I repeated the replay with compact attention disabled in the same build. Both runs passed exact retrieval, count and the ticket round trip. Both returns needed 23 new tokens in each run. I verified the same engine and cache libraries in both arms. The disabled arm produced no compact dispatches.

| Compact attention | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | ---: | ---: | ---: | ---: |
| On | 98.432 s | 98.640 s | 1,658 MiB | 4.76 GiB |
| Off | 98.603 s | 98.822 s | 1,296 MiB | 4.79 GiB |

I measured 362 MiB more free VRAM in the compact arm. The difference in cold prefill was 0.171 s in one pair. This does not establish a speedup. At 896 / 896, the same-build fit estimate was 14,642 MiB with the compact path disabled and 14,639 MiB with it enabled. The estimate and the sampled peak answer different questions. Neither establishes that 960 / 960 meets the 512 MiB floor.

## Profile the current GSQ-RCO prefill

I profiled the same 172,016-token cold request on the pinned production engine and cache, at 896 / 896 with six batch threads. The request returned the exact retrieval answer. The concurrent Vulkan logger recorded 314,836 timed operation groups and 101.369 s of summed GPU group time. The instrumented prefill took 105.833 s. Use the uninstrumented runs above to compare speed.

| First operation in the group | Summed GPU time | Share |
| --- | ---: | ---: |
| `MUL_MAT` | 30.144 s | 29.74% |
| `MUL_MAT_ID` | 20.593 s | 20.32% |
| `FLASH_ATTN_EXT` | 17.628 s | 17.39% |
| `LIGHTNING_INDEXER` | 6.984 s | 6.89% |
| `TOP_K` | 3.189 s | 3.15% |
| `TOP_K_MASK` | 2.030 s | 2.00% |

A group can include fused work. These shares do not attribute time to individual dispatches. The largest single label was `LIGHTNING_INDEXER`. The largest routed label was a pair of IQ2_XXS projections at 6.707 s. The largest dense label was the IQ4_XS 12,288 × 896 × 2,048 projection at 5.062 s. Dense and routed groups together account for half the summed time. Removing the mask alone cannot account for the 8.38 s still needed.

To repeat the profile, use the same cold fixture with `MODE=prefill PREFILL_GPU_PROFILE=1` in [`tune-sparse.sh`](../bench/tune-sparse.sh). Run `LC_ALL=C awk -f bench/sum-vulkan-prefill.awk server.log | sort -nr` to sum microseconds and counts by group label. The raw log and reply are not needed to reproduce the table.

## Compare activation precision for the largest dense projection

I tested the 12,288 × 896 × 2,048 IQ4_XS product on the pinned `72017a5` Vulkan library. The [fixture](../bench/dense-activation-route.cpp) uses the same synthetic F32 activations in both arms. Setting the minimum activation precision to F16 disables Q8_1 conversion without changing the existing dense K flag. I verified the shader used by each arm in separate traced runs.

| Activation route | Median of four block medians | Relative RMS error against CPU |
| --- | ---: | ---: |
| Q8_1 (`matmul_iq4_xs_q8_1_2`) | 1.4146 ms | 0.3622% |
| F16 (`matmul_iq4_xs_f16_f16acc_aligned_2`) | 1.4034 ms | 0.4566% |

I checked 928 sampled outputs against double-precision dot products of the dequantized weights and the original F32 activations. I timed 20 synchronized products per block after four warmups. The eight blocks followed the order Q8_1, F16, F16, Q8_1, F16, Q8_1, Q8_1, F16. The times include activation conversion and exclude readback and tracing. The differences between blocks were larger than the difference between routes. Applying the measured difference to all 3,420 groups from the profile gives about 0.04 s. This calculation is not a full-model timing. I did not change production or run a full replay for this candidate.

To reproduce the fixture, set `GGML_INCLUDE` to the GGML include directory for the build and `GGML_LIB` to the directory of the matching core libraries. Set `VULKAN_DSO` to the absolute path of the Vulkan library and include both library directories in `LD_LIBRARY_PATH`. Select one Vulkan device and run the fixture during an exclusive test window:

```sh
c++ -std=c++17 -O3 -I "$GGML_INCLUDE" bench/dense-activation-route.cpp \
    -L "$GGML_LIB" -lggml -lggml-base "$VULKAN_DSO" -o dense-activation-route
./dense-activation-route iq4 pair
for route in default min-f16; do
    GGML_VK_PIPELINE_STATS=matmul ./dense-activation-route iq4 "$route"
done
```

## Compare activation precision for the Q8_0 hyper-connection projections

I used the same fixture and pinned Vulkan library for both Q8_0 shapes. I verified the `matmul_q8_0_q8_1_2` shader in the default arm and `matmul_quant_f16_f16acc_aligned_2` in the F16 arm. Both arms passed the 928-output CPU check for both shapes.

| Projection (M × N × K) | Q8_1 wall time | F16 wall time | Q8_1 RMS error | F16 RMS error |
| --- | ---: | ---: | ---: | ---: |
| 260 × 896 × 8,192 (`q8-down`) | 0.3007 ms | 0.3677 ms | 0.3813% | 0.6347% |
| 8,192 × 896 × 256 (`q8-up`) | 0.4898 ms | 0.3027 ms | 0.3884% | 0.1792% |

The table gives the median of four block medians for each arm. The Q8_1 arm of the down projection took 0.5200 ms in the first block and 0.3004–0.3008 ms in the other three. The F16 arm of the up projection was faster in all four blocks. These are isolated wall times. The exact model profile gives 0.244 ms of GPU time per group for the up projection. The profile does not include the shader name, so it cannot establish that the model uses the same route as the fixture. I kept the production configuration.

## Replay the F16 route for the up projection

I used the [same experimental Vulkan build](https://github.com/lambda-symbolics/llama.cpp/commit/1bf3ceaea36c1b829b4588f4da5d22f6f3d6bc0a) for both arms. I varied `HC_UP_F16` in `bench/tune-sparse.sh` and set `TRACE_HC_UP=1` in both arms. The override applies to the Q8_0 `hc_gate` projection at 8,192 × 896 × 256 on RDNA3. The down projection and Q8 KV cache were unchanged. The trial used 896 / 896, six batch threads and a 768-token thinking budget. I kept compact attention disabled.

I verified `matmul_q8_0_q8_1_2` in the control and `matmul_quant_f16_f16acc_aligned_2` in the F16 arm. Both used one K split. The cold request used 172,016 uncached tokens. The first B request used 78,176 new tokens and 13 cached tokens. Both returns needed 23 new tokens. All four retrievals, the count from 1 to 80 and the ticket round trip passed. I verified the production worker after each arm.

| Order | Activation route | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Q8_1 control | 98.404 s | 98.614 s | 1,353 MiB | 4.77 GiB |
| 2 | F16 | 97.498 s | 97.714 s | 1,082 MiB | 4.80 GiB |
| 3 | F16 | 97.478 s | 97.668 s | 1,082 MiB | 4.84 GiB |
| 4 | Q8_1 control | 98.737 s | 98.931 s | 1,040 MiB | 4.78 GiB |

I repeated the comparison in reverse order. The same dispatch and replay checks passed in both repeats. F16 reduced cold prefill by 0.906 s in the first pair and 1.259 s in the second. The mean reduction was 1.082 s (1.1%). The minimum free VRAM was 271 MiB lower with F16 in the first pair and 42 MiB higher in the second. Both routes met the 512 MiB VRAM floor and the 4 GiB MemAvailable target in all four runs. I kept the production build. I have not measured F16 together with compact attention.

## Compare pooled top-k selectors

I compared the tournament path with the [existing radix kernel](https://github.com/lambda-symbolics/llama.cpp/commit/e23bf5cf6025fa655ba5afd669d3a212685c9563) for 512 picks per query and 896 queries per batch. I used the same Vulkan library in both arms. In the exact model profile, top-k groups with this shape accounted for 3.120 s of summed GPU time.

| Score columns | Tournament, distinct scores | Radix, distinct scores | Tournament, tied scores | Radix, tied scores |
| ---: | ---: | ---: | ---: | ---: |
| 4,992 | 0.747–0.749 ms | 0.188–0.192 ms | 0.968–0.969 ms | 0.205–0.209 ms |
| 16,384 | 2.022–2.037 ms | 0.381–0.394 ms | 2.642–2.674 ms | 0.458–0.459 ms |
| 32,768 | 3.134–3.142 ms | 0.674–0.683 ms | 3.996–4.030 ms | 0.807–0.808 ms |
| 42,624 | 3.895–3.914 ms | 0.874–0.875 ms | 4.851–4.855 ms | 1.049–1.051 ms |

The ranges span two block medians per route. I timed 21 synchronized graphs per block after four warmups. The [fixture](../bench/pool-topk-route.cpp) checked all 896 rows at each width against CPU. Both routes returned the correct scores and the same live indices for distinct scores and sparse rows. The routes chose different indices for ties at the cutoff. Each route reproduced the same set of indices on repeat. The radix path bypasses the tournament double buffer, which is 294 MiB at 42,624 columns before alignment. This is a scratch size from the source, not a measured board memory saving.

Build the fixture as for `dense-activation-route.cpp` above, using the experimental Vulkan library. Run `GGML_VK_PIPELINE_STATS=topk ./pool-topk-route check` once per route. Then run `./pool-topk-route time` without tracing. Leave `GGML_VK_TRY_POOL_TOPK_RADIX` unset for the control and set it to `1` for the radix arm.

### Replay the selector routes in the model

I used the same Vulkan library and varied `POOL_TOPK_RADIX` at 896 / 896. I verified the radix dispatch in a separate smoke run. I disabled pipeline tracing for the timed replays and kept the F16 hyper-connection override and compact attention disabled.

| Order | Selector | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Tournament | 98.422 s | 98.612 s | 1,089 MiB | 4.78 GiB |
| 2 | Radix | 96.141 s | 96.360 s | 1,058 MiB | 4.82 GiB |
| 3 | Radix | 96.108 s | 96.328 s | 1,058 MiB | 4.87 GiB |
| 4 | Tournament | 98.521 s | 98.738 s | 1,121 MiB | 4.81 GiB |

Radix reduced cold prefill by 2.281 s in the first pair and 2.413 s in the reverse pair. The mean fell from 98.472 s to 96.125 s, a reduction of 2.347 s (2.38%). Minimum free VRAM was 32 MiB lower with radix in the first pair and 63 MiB lower in the reverse pair.

I recovered the second radix run from the trial files after the controller job was canceled. I ran the missing tournament arm later, using the same build and settings. All four runs processed 172,016 uncached tokens and passed the exact retrievals. Both returns needed 23 new tokens in all four runs. The count from 1 to 80 and the ticket round trip passed. I verified the restored production worker after all four runs.

## Combine radix selection and F16 hyper-connection up

I tested both overrides in the [same Vulkan build](https://github.com/lambda-symbolics/llama.cpp/commit/c4e00d0917dc7b3cd79e81dd3f39d7b502388a64) at 896 / 896. I set `POOL_TOPK_RADIX=0 HC_UP_F16=0` for the control and `POOL_TOPK_RADIX=1 HC_UP_F16=1` for the candidate. I kept compact attention disabled. A separate smoke run showed `topk_radix_f32` and the F16 route for `hc_gate`. I timed the two full replays without tracing.

| Order | Overrides | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Both disabled | 98.461 s | 98.667 s | 1,353 MiB | 4.79 GiB |
| 2 | Both enabled | 94.838 s | 95.034 s | 1,047 MiB | 4.81 GiB |

I measured a reduction of 3.623 s (3.68%) in this pair. Both runs processed 172,016 uncached tokens and passed the exact retrievals. Both returns needed 23 new tokens in each run. The count from 1 to 80 and the ticket round trip passed. I verified the restored production worker after both runs. The combined run was 4.838 s above the 90 s target.

## Deploy the combined build

I deployed Vulkan `c4e00d0` as `router-lru-radix-hc-176128`. I kept cache `692c855` and the GSQ-RCO preset at 896 / 896. I verified one 176,128-token slot for each alias and checked the WireGuard listener.

| Live Vulkan build | Uncached tokens | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| `72017a5` | 172,016 | 98.382346 s | 98.603528 s | 1,089 MiB | 4.720 GiB |
| `c4e00d0` | 172,016 | 94.579271 s | 94.801092 s | 1,353 MiB | 4.797 GiB |

I measured 3.803 s less prefill than in the previous live run. This was 4.579 s above the 90 s target. All four alternating retrievals were exact. The two returns each needed 23 new tokens and took 1.754 s and 1.468 s over HTTP. The count from 1 to 80 and the ticket round trip passed. I also checked a short Inkling chat before loading Qwen for the cold replay.

The selectors can choose different indices for equal scores at the cutoff. The replay does not establish how often those ties occur in real requests. See [the deployment and rollback commands](../SETUP.md#switch-to-radix-top-k-and-f16-hyper-connection-up).

## Bound the routed activation loads

In [the routed load repair](https://github.com/lambda-symbolics/llama.cpp/commit/2b52ea8c988db7b67d73ca3faf88cc2602c2af27), I checked each column before looking up its routed ID. I zeroed the shared memory for inactive columns because a partially active matrix fragment can still read them. I kept the existing fragment skip and dispatch unchanged. I validated the 376 changed SPIR-V modules and checked that the other 223 were byte-identical.

On the RX 7800 XT, three `MUL_MAT_ID` cases passed in `test-backend-ops`. A separate fixture assigned 257 and 17 columns to two experts. For each of K=256 and K=258, I compared all 35,072 finite outputs with double-precision CPU dot products. The traces confirmed the aligned and scalar B loaders, respectively. Relative RMS error was 0.167% and 0.169%.

I then ran one uninstrumented control/candidate pair at 896 / 896. I enabled radix top-k and F16 hyper-connection up in both arms. The Vulkan library was the only change between the two runs.

| Order | Vulkan build | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `c4e00d0` | 95.363 s | 95.584 s | 1,022 MiB | 4.750 GiB |
| 2 | `2b52ea8` | 95.320 s | 95.521 s | 1,326 MiB | 4.826 GiB |

Both runs processed 172,016 uncached tokens. The exact retrievals, count and ticket passed. Both cached returns needed 23 new tokens in each arm. The 43 ms prefill difference does not establish a speed gain. The sampled VRAM minima do not establish an allocation saving. I restored the production `c4e00d0` worker after both runs.

## Skip empty fragments in more routed projections

I tested [the wider cooperative fragment skip](https://github.com/lambda-symbolics/llama.cpp/commit/b5d521903891ee888962113c46000144a49d6528) on top of the routed load repair. I validated the 62 changed SPIR-V modules and checked that every other module was byte-identical to the repair. The Vulkan numerical tests passed for IQ2_XXS, IQ1_S, IQ1_M, IQ3_S and IQ3_XXS. I verified that each case used one of the changed cooperative pipelines with integer dot support left at the default. I reran the F16 fixture for both K sizes and observed the same errors as with the repair.

| Order | Vulkan build | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `2b52ea8` | 94.649 s | 94.866 s | 1,078 MiB | 4.776 GiB |
| 2 | `b5d5219` | 93.916 s | 94.130 s | 1,120 MiB | 4.766 GiB |

I measured 0.732 s less prefill in this pair at 896 / 896. One pair does not establish a repeatable gain. The candidate was 3.916 s above the 90 s target. Both arms processed 172,016 uncached tokens and passed the exact retrievals, count and ticket. Both cached returns needed 23 new tokens in each arm. I verified the restored `c4e00d0` production worker after each arm.

## Measure dense F16 routes at 896 tokens

I used `bench/dense-activation-route.cpp` with the production Vulkan build, `c4e00d0`. I traced each arm separately. The default used Q8_1 activations for all ten shapes. The F16 request used `matmul_quant_f16_f16acc_aligned_2`. I measured eight uninstrumented blocks per shape, with four blocks per arm and 20 synchronized products per block after warmup. The table gives the mean of the four block medians for each arm.

| Weight type | M × N × K | Default | F16 | Change |
| --- | --- | ---: | ---: | ---: |
| Q4_K | 12288 × 896 × 2048 | 1.534 ms | 1.335 ms | −13.0% |
| Q4_K | 8192 × 896 × 2048 | 1.357 ms | 1.071 ms | −21.0% |
| Q4_K | 2048 × 896 × 4096 | 0.800 ms | 0.743 ms | −7.1% |
| Q5_K | 12288 × 896 × 2048 | 1.571 ms | 1.418 ms | −9.7% |
| Q5_K | 8192 × 896 × 2048 | 1.374 ms | 1.112 ms | −19.1% |
| Q5_K | 2048 × 896 × 4096 | 0.807 ms | 0.761 ms | −5.6% |
| Q5_K | 8192 × 896 × 256 | 0.520 ms | 0.297 ms | −42.8% |
| Q6_K | 2048 × 896 × 4096 | 0.808 ms | 0.811 ms | +0.4% |
| Q8_0 | 2048 × 896 × 512 | 0.253 ms | 0.174 ms | −31.2% |
| Q8_0 | 512 × 896 × 2048 | 0.221 ms | 0.206 ms | −6.9% |

All outputs were finite. I compared 928 outputs per arm and shape against CPU dot products with the original F32 activations. Relative RMS error ranged from 0.364% to 0.395% for the default and from 0.181% to 0.681% for F16. Some longer K shapes had large variation across blocks. These timings are for isolated products.

I matched the shapes against the exact GSQ profile above. That run included the six Q4_K and Q5_K shapes with K of 2,048 or 4,096 and both Q8_0 shapes. It included 380 instances of the Q6_K shape and none of the short Q5_K shape. Multiplying the isolated differences for the eight faster shapes by their observed counts gives 1.65 s. This estimate includes products in fused groups and does not measure a gain in full prefill.

## Try F16 activations for routed gate and up

I tested [an opt-in RDNA3 preference for F16](https://github.com/lambda-symbolics/llama.cpp/commit/602a48006336a2e3a92cc8f87edcbaf15db9b2ee) on top of the routed load repair. It applies to the broadcast gate and up projections at 512 or 896 tokens. Available Q8_1 pipelines keep precedence. I used the same Vulkan library in both arms and omitted `GGML_VK_TRY_GSQ_ROUTED_F16` in the control.

The [fixture](../bench/routed-f16-check.cpp) checked seven IQ types at both token counts. All outputs were finite. I compared 3,256 outputs per case with CPU dot products and measured relative RMS error below 0.5% in both arms. I traced the model separately at 896 tokens. Six observed gate and up weight types switched from F32 to F16 activation loads.

| Order | Preference | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Default | 95.121 s | 95.334 s | 1,346 MiB | 4.722 GiB |
| 2 | F16 | 94.590 s | 94.798 s | 1,123 MiB | 4.767 GiB |

I measured 0.532 s less prefill in one pair. Both runs processed 172,016 uncached tokens and passed the exact retrievals, count and ticket. Both cached returns needed 23 new tokens in each arm. The F16 run had 223 MiB less sampled free VRAM. One pair does not establish a repeatable gain or a fixed memory cost. I restored the `c4e00d0` production worker after each arm.

## Try F16 activations for eight dense shapes at 896

I tested [an opt-in F16 preference](https://github.com/lambda-symbolics/llama.cpp/commit/bea3e80ad118d0bff0e2545e30a97f5702c0c05e) on `c4e00d0`. I used the same Vulkan library in both arms. In a separate trace at 896 tokens, all eight selected shapes switched from Q8_1 to the aligned F16 pipeline. Those were the six long Q4_K and Q5_K shapes and both shared Q8_0 shapes from the sweep. The Q6_K and short Q5_K shapes were excluded.

| Order | Preference | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Default | 95.719 s | 95.911 s | 1,060 MiB | 4.805 GiB |
| 2 | F16 | 95.123 s | 95.314 s | 1,099 MiB | 4.824 GiB |

Both arms processed 172,016 uncached tokens and passed the exact retrievals, count and ticket. Both cached returns needed 23 new tokens in each arm. I measured 0.595 s less prefill in one pair, compared with the 1.65 s estimate from isolated products. I did not repeat the pair or deploy the preference. I verified the restored production worker after each arm.

## BT32 WMMA indexer

I tested [d14c9bd](https://github.com/lambda-symbolics/llama.cpp/commit/d14c9bd8574764351f93c2f23269afb52120b68c) against scalar BT32 on the RX 7800 XT. Both arms used the same Vulkan library. I verified the pipeline in each arm before timing. The WMMA shader used four wave32 subgroups, F16 tiles and F32 accumulation. I kept the key store and the BT1 decode route unchanged.

I compared 485,141 live scores per arm against a CPU reference. The cases covered partial key and query tiles, shared and per-stream masks, and 896 queries. All masked scores were negative infinity. Relative RMS error ranged from 0.0260% to 0.0271% for WMMA and from 0.0433% to 0.0450% for scalar BT32.

| Pooled keys | Scalar BT32 median, ms | WMMA BT32 median, ms |
| ---: | ---: | ---: |
| 4,992 | 1.698–1.714 | 2.546–2.557 |
| 16,384 | 3.827–3.855 | 6.469–6.506 |
| 42,624 | 7.352–7.511 | 14.736–16.131 |

I ran two blocks of 15 synchronized graphs per arm at 896 queries. RADV reported 34,816 bytes of LDS for WMMA and 25,600 for scalar BT32. Neither pipeline spilled registers. I skipped full-model timing because this prototype lost at all three depths. I verified the restored production worker after the fixture.

I removed the shared score tile in [442dc11](https://github.com/lambda-symbolics/llama.cpp/commit/442dc11a2f4bf46f3f89eb5cd50df2337c643f0f). I verified the same CPU error bounds and score masks. This variant used 26,624 bytes of LDS and did not spill registers.

| Pooled keys | Scalar BT32 median, ms | Register WMMA median, ms |
| ---: | ---: | ---: |
| 4,992 | 1.711–1.727 | 1.889–1.908 |
| 16,384 | 3.903–3.919 | 4.670–4.721 |
| 42,624 | 7.451–7.540 | 9.522–10.521 |

I used the same two blocks of 15 synchronized graphs per arm. The register variant reduced the gap at all three depths. It did not beat scalar BT32, so I skipped full-model timing. I verified the restored production worker after this trial as well.

## Combine the routed changes and dense F16

I tested [cda4d15](https://github.com/lambda-symbolics/llama.cpp/commit/cda4d15718bf9437a8638127033455b6d39812e6) against the production Vulkan pin, `c4e00d0`, in isolated workers at 896/896. I combined the routed load repair, the wider empty fragment skip, and the two F16 preferences. I checked the routes in a separate smoke test. Six routed gate and up weight types switched from F32 to F16. All eight selected dense shapes switched from Q8_1 to aligned F16.

| Order | Vulkan revision | Cold prefill | Cold request | Count decode | Minimum free VRAM | Minimum MemAvailable |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `cda4d15` | 92.194 s | 92.385 s | 81.62 tok/s | 1,345 MiB | 4.820 GiB |
| 2 | `c4e00d0` | 95.430 s | 95.648 s | 81.90 tok/s | 1,116 MiB | 4.833 GiB |

Both arms processed 172,016 uncached tokens and passed the exact retrievals, count and ticket. Both cached returns needed 23 new tokens in each arm. The count used 328 generated tokens in each arm. I verified the restored production worker after both runs.

The controller shut down after the candidate finished. I recovered the complete candidate ledger and ran the missing control about 20 minutes later on the same Artix boot. I measured 3.236 s less cold prefill (3.4%) in that pair. The candidate was 2.194 s above the 90 s target. I did not repeat the isolated pair. The live replay is recorded below.

## Stage full rows for direct Q8 sparse attention

I tested [74e48d7](https://github.com/lambda-symbolics/llama.cpp/commit/74e48d78ce991aa0c113bb05e6e95b3d59e0cb06) on the RX 7800 XT. I enabled the existing full-row staging code in the CM1 shader without changing the shader or joining the key lists of two queries. I tested 64 columns at wave64 and 32 columns at wave32. The 64-column test isolates the effect of full-row staging against unstaged direct Q8.

All four settings passed the CPU comparison at 33,280 KV positions and 64 queries. I verified the direct Q8 route, staging setting and tile for each direct Q8 variant. I then timed isolated attention graphs at 512 queries, two KV heads, eight query heads per KV head and a sparse bound of 2,051. I ran the four settings in order and then in reverse, without tracing.

| Setting | 33,280 KV positions | 131,072 KV positions |
| --- | ---: | ---: |
| F16 history scratch | 5.014–5.111 ms | 6.981–6.987 ms |
| Direct Q8, 64 columns | 5.505–5.521 ms | 6.788–6.793 ms |
| Full-row staging, 64 columns | 9.293–9.326 ms | 11.846–11.869 ms |
| Full-row staging, 32 columns | 10.679–10.716 ms | 13.531–13.554 ms |

Both full-row staging variants were slower than unstaged direct Q8 at both depths. I skipped full-model timing for these variants and verified the restored production worker. The timings do not test a different Q8 loader or a paired-query kernel.

## Try one wave64 for a 64 × 32 routed tile

I tested [a28ad22](https://github.com/lambda-symbolics/llama.cpp/commit/a28ad22c43d42c131cedb470a4daa24646797620) on top of `cda4d15`. The opt-in uses the existing CM1 shader with a 64 × 32 × 32 tile for IQ2_XXS and IQ3_S at 896 tokens. I used the same rebuilt Vulkan library and F16 activations in both arms. The control used the default 64 × 64 tile.

I verified both routes in the [fixture](../bench/routed-f16-check.cpp). The row map used 24,223 words at 64 × 64 and 16,287 at 64 × 32. All outputs were finite for both expert distributions. I compared 3,256 outputs per type and arm against CPU dot products for the balanced case and 3,960 for the skewed case. Relative RMS error ranged from 0.457% to 0.480% in both arms.

| Weight type | Expert distribution | 64 × 64 median | 64 × 32 median |
| --- | --- | ---: | ---: |
| IQ2_XXS | Balanced | 1.230–2.081 ms | 2.160–2.167 ms |
| IQ2_XXS | Skewed | 2.119–2.207 ms | 2.152–2.210 ms |
| IQ3_S | Balanced | 2.207–2.239 ms | 2.449–2.461 ms |
| IQ3_S | Skewed | 2.304–2.403 ms | 2.595–2.642 ms |

I ran two blocks of 17 synchronized graphs per arm without tracing. The skewed IQ2_XXS ranges overlapped. The other cases were slower at 64 × 32. RADV reported 11,264 bytes of LDS for 64 × 32 and 14,336 for 64 × 64. The VGPR count rose from 96 to 144 without spills. I skipped full-model timing and verified the restored production worker.

## Verify the combined build in production

I deployed `cda4d15` under `router-lru-gsq-combined-176128`. I kept cache `692c855` and the GSQ-RCO preset at 896 / 896. I checked the mapped Vulkan and cache libraries, the worker settings for both aliases and the WireGuard listener. I checked an Inkling completion before loading a fresh Qwen worker.

| Live Vulkan build | Uncached tokens | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| `c4e00d0` (previous live run) | 172,016 | 94.579271 s | 94.801092 s | 1,353 MiB | 4.797 GiB |
| `cda4d15` | 172,016 | 92.135812 s | 92.351247 s | 1,106 MiB | 4.765 GiB |

I measured 2.443 s less prefill than in the previous live run. Both cache returns needed 23 new tokens and took 1.716 s and 1.502 s over HTTP. The exact retrievals, count and ticket passed. The count used 328 generated tokens at 77.82 tok/s in this run. The two live measurements were taken on different days. The isolated pair above is the comparison that holds the worker configuration fixed apart from the candidate changes.

Use [the combined deployment procedure](../SETUP.md#deploy-the-combined-gsq-prefill-changes) to verify the profile or restore `c4e00d0`.

## Measure compact attention on the combined build

I compared compact attention on and off in [`9d4e12d`](https://github.com/lambda-symbolics/llama.cpp/commit/9d4e12d), which adds the compact path to `cda4d15`. Both workers used 896 / 896, one 176,128-token slot and cache `692c855`. The timed pair ran without tracing.

| Compact attention | Cold prefill | Cold request | Minimum free VRAM | Minimum MemAvailable |
| --- | ---: | ---: | ---: | ---: |
| Off | 92.595172 s | 92.804772 s | 1,022.105 MiB | 4.806 GiB |
| On | 92.301656 s | 92.523194 s | 1,630.465 MiB | 4.782 GiB |

I measured **608.360 MiB more free VRAM** with compact attention. Cold prefill differed by 0.294 s in one pair. Both runs passed exact retrieval, the two 23-token cache returns, the count and the ticket round trip. In a separate traced run I counted 2,620 compact dispatches. Ten used 896 queries and at least 170,000 cache cells. Both compact fixtures passed on CPU and Vulkan. I verified the restored `cda4d15` router.
