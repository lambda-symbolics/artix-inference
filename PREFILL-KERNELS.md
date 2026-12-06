# Faster sparse prefill on Navi 32

At 78,189 uncached tokens the earlier sparse-attention dispatch reduced Qwen's prefill from 53.67s to 49.44s. On a separate model-free test of Qwen's pooled indexer at 128k depth, the wider token tile reduced execution time from 8.06–8.28 ms to 3.18–3.23 ms per call. The second comparison measures one kernel, not a whole prompt.

The combined changes reduced the 172,016-token cold prefill from 130.49s to **115.48s** on the supervised router, a reduction of 11.5% (1,318 to 1,490 tokens/s). Both runs started with zero cached tokens on the full-BAR machine. An isolated run of the same candidate took 115.20s. In that run the 172k and 78k follow-ups each required 23 new tokens and took 1.33s and 1.09s including generation. All four approval-word answers, the counting follow-up and a tool continuation were correct. See [measurements](results/prefill-kernels.json).
## What changed

Qwen4-35B-A3B selects up to 512 four-token pools plus a partial tail per query. With Q8 KV and a large microbatch, the Vulkan backend can unpack the contiguous history into a shared FP16 scratch buffer before attention. On this path the old RDNA3 dispatch still waited until history length was 16 times the bound on selected positions before using grouped sparse attention. For this model we tried the gather at four times the bound, around 8.2k tokens. With the existing kernel we also tried reading Q8 directly at depth instead of unpacking the full history first. That second trial took 53.66s on the same ledger, effectively the control time. Direct Q8 is off in the faster configuration.

For the indexer, the original 256-thread workgroup staged 64 pooled keys and scored eight query tokens. The new variant scores 32 tokens before discarding those keys. That reduces the number of workgroups and redundant key loads by four for this shape. It doesn't remove any keys, change the indexer's selection budget, or reduce the KV precision. We used the F32 pooled-key shape, 32,768 keys, four heads of dimension 128 and 512 queries, and ran the two tiles in order 8, 32, 32, 8. Each tile passed nine numerical comparisons with CPU, including partial tiles and two-stream masks. The two Q8 attention cases compare 64 distinct queries against CPU at KV depths of 8,704 and 33,280.

[AMD's Qwen4 article](https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-qwen-4-0-on-amd-instinct-gpus.html) distinguishes the MI350X decode/verify monokernel (up to 16 rows) from the MI355X prefill work on sparse attention, the pooled indexer and chunked recurrent layers. The 12-launch result is not a prefill measurement. Our 128k Vulkan trace contains about 1,561 timed **operation groups** per 512-token chunk. A group can include multiple operations or internal dispatches. It is not a count of kernel launches or CPU submissions. See the [time breakdown](TUNING.md#gpu-profile-at-depth).

## Reproduce the checks

Use [the Vulkan build recipe](SPARSE-PREFILL.md) with the [fork at d4e7672](https://github.com/lambda-symbolics/llama.cpp/tree/d4e76724588f2e44329349a08e474b9ada1af46b). Set `MESA_VK_DEVICE_SELECT='1002:747e!'` and check `llama-cli --list-devices` before reserving the GPU. Use a fresh, isolated worker for each prompt comparison. Example numerical and kernel checks from the engine checkout with `LD_LIBRARY_PATH=$PWD/build/bin`:

```sh
export GGML_VK_TRY_SPARSE_PREFILL=1
for flag in GGML_VK_TRY_EARLY_QSA GGML_VK_TRY_DIRECT_QSA; do
    env "$flag=1" build/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT -p 'nb=64,.*n_kv_max=2051'
done
for tile in 0 1; do
    GGML_VK_TRY_INDEXER_BT32=$tile build/bin/test-backend-ops test -b Vulkan0 -o LIGHTNING_INDEXER -p 'nh=4,kv=(1091|32769),.*type_K=f32'
done
for tile in 0 1 1 0; do
    GGML_VK_TRY_INDEXER_BT32=$tile build/bin/test-backend-ops perf -b Vulkan0 -o LIGHTNING_INDEXER -p 'nh=4,kv=32768,nb=512,ns=1,nm=1,type_K=f32'
done
```

Require 2/2 attention and 9/9 indexer comparisons per arm and a nonempty timing for the intended shape. In the setup repository generate A and B with `sh bench/long-chats.sh --prepare`. For a full-window run export their absolute paths as `A` and `B`, `CLIENT=$PWD/bench/full-window.pl`, `LLAMA_URL` set to the reserved WireGuard router origin, and `VULKAN_LIB` set to the candidate library directory. With the measured allowance on this board, run `MODE=full EXTRA_MIB=767 QSA_MODE=early INDEXER_BT32=1 sh bench/tune-sparse.sh`. Set `TOOL_CLIENT` and `TOOL_FIXTURE` as in [SPECULATION.md](SPECULATION.md) to check a tool continuation.

## Routed expert trial

A [32 by 16 tile for routed IQ2 projections](https://github.com/lambda-symbolics/llama.cpp/tree/gfx1101-mmid-bn16-trial) was faster in the isolated gate/up shape. IQ2_XS fell from 1.17 ms to 0.94 ms, and IQ2_S from 1.28 ms to 1.18 ms. Both passed the CPU comparison. Across the whole model the same override made the cold 172,016-token prefill slower: **117.30s versus 115.20s**. It also affected other routed projections. We did not deploy it. See [the timings](results/expert-bn16.json).

We then [limited the override to the gate and up projection shape](https://github.com/lambda-symbolics/llama.cpp/tree/gfx1101-mmid-bn16-scoped). Both arms passed six comparisons against CPU. The smaller tile cut isolated projection time by 20% for IQ2_XS and 8% for IQ2_S. In four fresh 78,189-token prefills, the mean was 47.22s with the original tile and 47.36s with the smaller one. We kept the original tile. See [the timings](results/expert-bn16-scoped.json).

We also timed a single stacked projection against two projections. Both graphs included SwiGLU in each run, and all four comparisons against CPU passed. Packing reduced the average time by 1.0% for IQ2_XS and 0.4% for IQ2_S in this isolated test. We did not repack the model. See [the timings](results/expert-gate-up-pair.json).

We also [used a subgroup barrier after each cooperative matrix store](https://github.com/lambda-symbolics/llama.cpp/commit/36c4271deef8c3f6cc2d2f1f7c9085af3d3341e7) and skipped stores for empty fragments. We kept the workgroup barrier after the scatter because lanes can take different paths there. Both arms used the same 64 by 64 CM1 tile and passed ten comparisons against CPU. The mean for each single projection changed by less than 0.1%. The largest change in the paired graphs was 0.4%. We did not test this patch in a full prefill or deploy it. See [the timings](results/expert-iq2-wave-store.json).

## Dense Q6 trial

We tried [reusing activation fragments across rows](https://github.com/lambda-symbolics/llama.cpp/tree/gfx1101-q6-cm1-reuse-b) in the dense Q6_K integer cooperative matrix shader. Both arms passed three comparisons against CPU, and the dispatch trace showed the intended path with native 16×16×16 matrices. For the larger projection (12,288 × 512 × 2,048), the two control measurements bracketed the two reuse measurements. For the other projection (2,048 × 512 × 4,096), the graph took 405.6–405.7 µs without reuse and 403.8–403.9 µs with reuse. That is less than 0.5%, including activation conversion. We kept the deployed shader and did not time a full prompt with this variant. See [the four runs per shape](results/dense-q6-cm1.json).

We compared [two wider integer tiles](https://github.com/lambda-symbolics/llama.cpp/commit/93d95b4c598cce18aef57037501a23c261c11f2c) against the deployed 64×128 tile. Both wider tiles passed two comparisons against CPU. For the 12,288 × 512 × 2,048 projection, the mean rose from 899 µs to 1,024 µs for 128×64 and to 1,003 µs for 128×128. For the 512 × 512 × 2,048 projection, both wider tiles took about 80 µs against 73 µs for the control. We kept the 64×128 tile. See [the six runs per shape](results/vulkan-q6-prefill-wide.json).

I [varied the number of K splits](https://github.com/lambda-symbolics/llama.cpp/commit/2e45cb4) without changing the tiles or activation types. All ten CPU comparisons passed. On the 12,288-row projection, two, three and four splits took about 1,052, 1,232 and 1,392 µs per graph. The default single split took about 902 µs. On the 2,048-row projection, one, two and four splits lost to the default of three. I kept both defaults. See the [isolated timings](results/vulkan-q6-prefill-splits.json).

## Dense Q5 tail trial

For [the Q5_K projection with 260 output rows](https://github.com/lambda-symbolics/llama.cpp/tree/gfx1101-q5-tail-tile), the 64×64 tile cut the padding in the final row tile. The split count also changed from five to three. Both arms passed the CPU comparison. The projected graph took 134.2–139.0 µs with the original tile and 120.6–120.8 µs with the smaller one. In one pair of fresh 78,189-token prefills, the times were 47.23s and 47.16s. That difference does not establish a whole-model gain. The smaller tile was not deployed. See [the timings](results/dense-q5-tail.json).

## Direct sparse attention rows

The [standalone Vulkan prototype](https://github.com/lambda-symbolics/llama.cpp/tree/gfx1101-qsa-direct-rows) builds ordered rows without writing a dense mask. On the RX 7800 XT, the rows matched the CPU reference byte for byte at cache lengths 176,127 and 176,128. The test covered invalid picks, duplicate cells, empty rows and padding.

We timed the direct shader against the original F16 mask plus subgroup compaction on one compute queue. Each path processed the same 512 synthetic query rows. All buffers were in device-local memory. Both paths matched the expected rows and left the guard bytes untouched.

| KV cells | Mask plus compaction | Direct rows | Speedup |
| ---: | ---: | ---: | ---: |
| 32,768 | 0.376 ms | 0.099 ms | 3.8× |
| 131,072 | 1.348 ms | 0.101 ms | 13.4× |
| 176,128 | 1.787 ms | 0.131 ms | 13.6× |

At 176,128 cells, the old path writes a 172 MiB dense mask. The direct shader replaces that intermediate with ordered rows. These are medians from 21 samples per path after warmup. They exclude attention, K/V staging and the rest of the model. We did not deploy the prototype. See [the timings](results/qsa-direct-rows.json).

We also [timed the stages in Qwen](https://github.com/lambda-symbolics/llama.cpp/commit/b415877) during a 131,072-token prefill. The mask and compaction took 0.91s and 0.92s of GPU time. K/V staging took 1.45s, and sparse attention including reduction took 11.43s. These samples cover the matching sparse stages, not every attention call. The selector accounts for about 1.8s in this profile even if the cost of the new shader is ignored. Removing the dense mask could reduce memory use, but the selector alone cannot close the gap to a 75s prefill. See [the stage profile](results/qsa-stage-profile.json).

## Measure routing on real input

We [sampled Qwen](bench/qwen-routing-overlap.md) on public source code and prose. At 131,072 tokens, 39 routed layers required 14,715 expert tiles at width 16 and 8,730 at width 64. One expert received 492 of the 512 tokens in one layer. This skew could explain why smaller tiles did not help across the whole model. The isolated tile fixture used about 16 assignments per expert on average.

At that depth, groups of 4, 8 and 16 adjacent queries had 1.84, 2.49 and 3.40 selections per distinct pool, respectively. At 16,384 tokens, the same ratios were 2.76, 4.57 and 7.41. These are bounds on reuse of selected pools in this corpus. They do not measure memory traffic or kernel speed. See [the counts at all four depths](results/qwen-routing-overlap.json).

## Skip inactive routed IQ2 fragments

The [shader patch](https://github.com/lambda-symbolics/llama.cpp/commit/712bcab) skips column fragments that contain no routed tokens. Both arms passed the CPU checks and used the same 64×64 tile and F16 accumulator. In the single-projection fixture, elapsed time fell by 12% for IQ2_XS and 7% for IQ2_S. The paired gate and up graphs took 1–2.4% less time, including SwiGLU.

Four fresh prefills at 78,189 uncached tokens took 47.241s and 47.272s on the control, and 46.045s and 46.031s on the candidate. The mean fell by 2.6%. See [the timings](results/expert-iq2-active-fragments.json).

At 172,016 uncached tokens the same change reduced cold prefill from 115.580s to 112.667s. Both arms passed the alternating retrievals, the count and the ticket round trip. Both chats needed 23 new tokens on their second turn. The count still decoded at about 70 tokens/s. We installed `712bcab` after checking both 176,128-token aliases. The prior LRU profile is available for rollback.

## Test shared K/V rows across adjacent queries

The [query-tile fixture](https://github.com/lambda-symbolics/llama.cpp/commit/48d854e) gives eight or sixteen adjacent queries one sorted union of selected cells. Each query keeps a mask over its own cells. The unions approximate the measured overlap. All eight cases passed the CPU and GPU comparisons. At 131,072 tokens, the eight-query graph took 7.63ms against 6.60ms on the control. The sixteen-query graph took 10.95ms against 6.50ms. Only the eight-query case at 16,384 tokens was faster. These times exclude construction of the unions. We did not deploy this path. See [the eight cases](results/qsa-query-tiles.json).

## Compare FP16, INT8 and HIP on dense projections

All twelve CPU comparisons passed in the [exact-shape fixture](https://github.com/lambda-symbolics/llama.cpp/commit/ab97aed). On Vulkan, FP16 reduced the Q5_K 8192×512×256 graph from about 150µs to 84µs. HIP took about 80µs for that shape. FP16 also reduced the Q6_K 2048×512×4096 graph from 399µs to 358µs, with three K splits instead of one. INT8 was faster than HIP on both Q6 shapes and on the 260-row Q5 projection.

Setting `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` left the largest Q6 projection on the same integer cooperative matrix pipeline. The comparison patch disables activation quantization directly for dense Q5_K and Q6_K. These are isolated graph timings, not full-model results. See [the timings](results/dense-cm1-comparison.json).

## Use FP16 for two dense projections

The [scoped Vulkan patch](https://github.com/lambda-symbolics/llama.cpp/commit/23527db) uses FP16 activations for those two winning shapes on RDNA3. Eight CPU comparisons passed, including the two unmodified shapes. Four fresh runs at 78,189 uncached tokens took 46.040s and 46.059s on the control, and 45.207s and 45.231s on the candidate. The mean fell by 1.8%. See [the timings](results/dense-f16-prefill.json).

At 172,016 uncached tokens the control took 112.843s and the candidate took 110.811s. Both arms passed retrieval, the count and the tool round trip. The count decoded at 70.9 and 70.8 tokens/s, respectively. The candidate generated 31 more tokens for the count, so its wall time was longer. I deployed `23527db` after the paired run. Both aliases passed at 176,128 tokens with one slot each. To roll back, use `router-lru-routed-176128`.

## Measure single-token decode at depth

I used `llama-bench` on `712bcab` to time 128 single-token steps after untimed prefill. Throughput fell from 97.8 tokens/s at 4,096 tokens to 74.3 at 131,072 and 69.3 at 172,016. A separate GPU profile covered 32 decode steps at each of the shortest and longest depths. At 172,016 tokens the largest group was the lightning indexer at 2.25ms per step of instrumented GPU time. The large Q6_K projection took 1.19ms per step. These group timings do not measure changes in wall time. See [the timings](results/vulkan-decode.json).

## Score one query token without padding to eight

The [BT1 patch](https://github.com/lambda-symbolics/llama.cpp/commit/2d4b4f7) gives one query token a 64-thread workgroup. The BT8 control uses 256 threads and computes eight query lanes even if only one is used. Both paths use the same key tile and score calculation. BT1 applies to the RDNA3 shape that Qwen uses for decode: F32 pooled keys and four query heads of width 128.

At 43,008 pooled keys, the isolated kernel took 177.17–179.84µs with BT8 and 65.27–65.84µs with BT1. Each arm passed 12 comparisons against CPU and 36 cases for the existing multi-token path. See [the timings](results/vulkan-indexer-bt1.json).

After prefilling 172,016 tokens, I timed four runs of 128 single-token steps in order BT8, BT1, BT1, BT8. The BT8 runs averaged 69.26 tokens/s. The BT1 runs averaged 75.47 tokens/s, a 9.0% gain. This comparison used the same library in all four runs. I checked the selected pipeline in each run. These figures exclude prefill and use an allocated context of 172,288 tokens.

I replayed both alternating chats in a 176,128-token service slot. Cold prefill for 172,016 tokens took 111.079s with BT8 and 110.892s with BT1. Each return used 23 new tokens. All retrievals, the count and the tool round trip passed. Both arms generated 371 tokens for the count. Decode rose from 70.86 to 76.77 tokens/s. HTTP times varied across the two runs, so this pair does not establish a gain in return latency. The lowest sampled headroom with BT1 was about 1,353 MiB of free VRAM and 5,020 MiB of available RAM. See [the timings](results/vulkan-indexer-bt1.json).

I deployed `2d4b4f7` as `router-lru-indexer-bt1-176128`. I checked both 176,128-token aliases, the two mapped libraries, the tool round trip and the WireGuard listener. The cache and prefill settings are the same as in the dense FP16 profile. To roll back, activate `router-lru-dense-f16-176128`.

I profiled 32 more decode steps at 172,016 tokens on the deployed BT1 library. The largest timed group was the BF16 projection and row operations at 1.35 ms of GPU time per step. The largest Q6_K projection took 1.21 ms. The two attention cache depths together accounted for 1.19 ms per step, and the indexer took 0.92 ms. Use [these timings](results/vulkan-decode-bt1-profile.json) to choose which kernels to test. Use the uninstrumented runs above to compare throughput.

## Compare Q6_K decode vector routes

I used [three single-token fixtures](https://github.com/lambda-symbolics/llama.cpp/commit/55f64fe) to compare the default F32 activation path against the Q8_1 activation path. Both passed all three CPU comparisons. The graph timings include activation conversion and exclude dispatch tracing.

| Projection (M × N × K) | F32 activation | Q8_1 activation |
| --- | ---: | ---: |
| 12,288 × 1 × 2,048 | 19.84 µs | 20.77 µs |
| 2,048 × 1 × 4,096 | 7.95 µs | 7.48 µs |
| 12,287 × 1 × 2,048 | 20.17 µs | 20.70 µs |

The larger projection lost time. The smaller projection saved about 0.47 µs per call, or about 0.019 ms per token at 40 calls. I kept the F32 path for both. See [the four timing runs](results/vulkan-q6-decode-route.json).

## Compare smaller Q6_K prefill tiles

I compared [three integer cooperative matrix tiles](https://github.com/lambda-symbolics/llama.cpp/commit/3bd9fed) on two 512-token Q6_K projections. Both projections passed the CPU comparison with all three tiles. The timings include activation conversion and any split-K reduction.

| Projection (M × N × K) | 64 × 128 | 64 × 64 | 32 × 32 |
| --- | ---: | ---: | ---: |
| 12,288 × 512 × 2,048 | 897.02 µs | 1,022.19 µs | 1,921.17 µs |
| 512 × 512 × 2,048 | 72.54 µs | 69.47 µs | 95.79 µs |

I kept the 64 × 128 tile for both. The smaller projection saved about 3 µs per call with 64 × 64. I did not measure that tile on a full prompt. See [the six timing runs](results/vulkan-q6-prefill-tiles.json).

## Compare direct stores for routed IQ2

I tested [an opt-in RDNA3 patch](https://github.com/lambda-symbolics/llama.cpp/commit/389400b31c073f2b748e4dd8cbebd7eb89db82c9) that writes the routed IQ2 accumulator lanes to their output rows without staging the tile in shared memory. Both paths passed ten CPU comparisons per arm. I verified the direct and staged pipelines on the 512-token IQ2_XS and IQ2_S shapes.

Direct stores reduced the time of each isolated projection by less than 1%. All four mean gate/up graph timings were within 0.2% of the staged path. I kept the staged path in production and skipped the full-prompt trial. See [the four timing runs](results/iq2-direct-store.json).

## Score pooled keys directly from the Q8_0 cache

At 43,008 pooled keys, the [standalone fixture](https://github.com/lambda-symbolics/llama.cpp/commit/108f91c908fa22c75bfa8dfc79e37d495a6d7629) took a median of 314.24 µs for the F32 gather and BT1 scorer. The direct Q8_0 scorer took 149.68 µs. Both paths produced bitwise identical scores in all five cases, including shuffled cells and padded strides. See [the fixture results](results/vulkan-indexer-pooled-rows.json). These are GPU timings for one layer and one query. They do not measure throughput in the model.

## Share K/V loads across adjacent queries

At 131,072 tokens, adjacent queries nominated about 266 of the same pools out of 512 per query. See the [measured pool membership](results/qsa-pool-membership.json). I used that overlap in a [standalone staging test](https://github.com/lambda-symbolics/llama.cpp/commit/ae05528). The paired arm searched for shared cells within matching tiles of the two ordered rows. On synthetic rows at the same depth, a 16-cell tile could avoid 5.2% of the cell visits. That tile took 1.90 ms with sharing and 1.29 ms without it. Larger tiles lost more time. The checksums matched the CPU results for both K/V heads in all 13 cases. I skipped graph integration. See the [timings](results/vulkan-qsa-paired-cell-stage.json).
