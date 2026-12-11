# Measurements on the RX 7800 XT

See the [Swift rollout](results/qwen-swift.md#deploy-swift) for the live timings and [paired row reuse](results/qwen-paired-attention.md#deploy-paired-row-reuse) for the previous decoder. The measurements below cover earlier profiles.

## Cold prefill and the cost of switching chats

On December 5, 2026, we sent the same 172,016-token prompt to Qwen twice, once per configuration. Each run started with zero cached tokens. An override was buried one-third of the way through a synthetic ledger. Qwen returned the correct word on both runs. The weights, GPU placement, 176,128-token window, 512-token logical batch and Q8_0 key/value precision were the same.

| Stock Vulkan setting | Original profile | Tuned stock profile |
| --- | ---: | ---: |
| GPU microbatch | 128 | 512 |
| Host prompt cache limit | 0 | 5 GiB |
| Cold prefill | 310.60 s | 239.04 s |
| Cold prefill tokens/s | 553.81 | 719.61 |

That saved 71.57 seconds on this prompt. The comparison is one run per profile, not a distribution. See [the recorded timings](results/prefill-and-cache.json).

We then sent two separate chats in order A, B, A, B. Each follow-up asked for its own approval word. Elapsed time includes the HTTP response and generation. New tokens are the prompt tokens actually evaluated.

| Request | Prompt tokens | Reused tokens | New tokens | Elapsed | Answer |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 172,016 | 0 | 172,016 | 239.44 s | amberlark |
| B | 78,189 | 13 | 78,176 | 78.62 s | bluejay |
| Return to A | 172,060 | 172,037 | 23 | 1.44 s | amberlark |
| Return to B | 78,223 | 78,200 | 23 | 1.66 s | bluejay |

Peak sampled board memory use was 14.81 GiB. System `MemAvailable` did not fall below 10.61 GiB during this test. These are samples, not reservations. After installing the profile, we repeated the pattern over WireGuard with two chats that shared the same tools and system prefix. B reused 5,018 tokens from A. On return, each chat evaluated 21 new tokens, answered correctly and took about 1.43s.

In the tuned stock profile, Qwen had one active slot and a 5,120 MiB limit for saved prompt states in system RAM. `slot-prompt-similarity = 0.90` selected states by token-prefix overlap. Saved states had no expiry time. The worker discarded older states to make room. A restart or model switch cleared the cache. Changes near the start of the prompt could force prefill even if the old state was still present. Neither user needed a cache key or a keepalive. Inkling used the original settings without the host prompt cache.

## Autolith and generation

A real sandboxed Autolith child on Qwen called a file-reading tool and returned exactly the first line it had read. An independent API test called a ticket lookup and correctly used its return value. Before the cache change, the child's cold 74,748-token prefill took 104s at microbatch 128. One uninterrupted follow-up took 11s and processed 4,960 new tokens. Interleaving another request before a tool continuation forced about 75k tokens of prefill again. The alternating-chat tests above measure that specific cost after the change. They do not measure general agent quality.

After deploying sparse Vulkan, a sandboxed Qwen child read a specified workspace line and returned that exact line. The final continuation evaluated 5,066 new tokens in 3.66s. The worker released the slot at 75,557 tokens without truncation. See the [sanitized tool-turn result](results/tool-turn.json).

The original near-full run reported 59.26 generated tokens/s over 22 completion tokens. Short benchmarks below use a different context, so their generation rates should not be used to predict near-full speed.

## Vulkan, HIP and Radiance

We ran `llama-bench` on one GPU with no concurrent model and no compilation during timing. These short tests used F16 KV, depth zero and microbatch 512. They are separate from the deployed Q8_0 long-window tests. All numbers are tokens/s.

| Model and backend | Prefill 512 | Generation 64 |
| --- | ---: | ---: |
| Qwen, Vulkan | 1,564 | 95.50 |
| Qwen, HIP | 1,644 | 64.84 |
| Inkling, Vulkan | 1,142 | 58.39 |
| Inkling, HIP | 1,204 | 50.53 |

At 2,048 prompt tokens, Qwen reached 1,967 tokens/s on Vulkan and 1,869 on HIP. At 172,016 **uncached** prompt tokens, HIP was faster: 211.72s (812 tokens/s) versus 239.04s (720 tokens/s) on Vulkan. Both runs used microbatch 512 and Q8_0 KV and returned `amberlark`. On the 22-token completion HIP reported 26.17 tokens/s versus 57.09 on Vulkan. We kept Vulkan for the interactive service. See the [paired response timings](results/long-backends.json).

The native Radiance Qwen graph at `9daa52a` did not run on gfx1101. With the combined HC write/read operation disabled, the 4k text-only graph still had 111 unresolved device operations without speculation. There is no end-to-end Radiance timing for this card. The [RX 7800 XT branch](https://github.com/lambda-symbolics/radiance/tree/rx7800xt) contains the fixture-format fix, not a complete Qwen port.

## Where cold prefill slows down

In the [server progress samples](results/vulkan-cold-by-depth.tsv) from the 172k Vulkan run, the first 6,157 tokens took 3.10s (1,986 tokens/s). Tokens 153,614 through 169,997 took 32.08s (511 tokens/s). The final 508-token interval took 1.05s. These are rates **within** the request, not the cumulative average or output speed. A benchmark on a fresh 512-token prompt misses most of this cost.

We also profiled a separate 32,768-token Vulkan prefill with Q8_0 KV and a 512-token microbatch. Of the summed instrumented GPU times, 29.5% fell in groups beginning with `MUL_MAT`, 26.6% in `FLASH_ATTN_EXT`, and 21.5% in `MUL_MAT_ID` (routed expert matrix products). Fused groups are counted under their first operation. These percentages exclude host time and cannot be extrapolated to 172k. To repeat on an idle host with the server stopped, run `sh bench/profile-vulkan-prefill.sh` as the service account. See the [logged group times in microseconds](results/vulkan-32k-gpu-us.tsv).

Changing KV precision alone did not help. On identical 78,189-token cold prompts with an 81,920-token slot, Q8_0 took 77.04s and F16 took 77.47s. Both returned `bluejay`. The production slot uses Q8_0 and the full context. See the [paired KV timings](results/vulkan-78k-kv.json).

## Experimental sparse prefill on RDNA3

Qwen's indexed attention layers have a 2,048-token selection budget and four-token pools. In the [stock Vulkan backend](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L9580-L9624), the grouped-query gather path requires at most eight queries. A 512-token microbatch uses masked attention instead. We [changed the dispatch](https://github.com/lambda-symbolics/llama.cpp/commit/34c544612b4c01f72e9c0f5aad414cf20cf4f0a2) to allow larger batches on RDNA3 when the KV length is at least 16 times the sparse bound. Each query keeps its own selected positions.

The first cold run took 127.27s (1,352 tokens/s) against 239.04s (720 tokens/s) on stock Vulkan. Both processed the same 172,016 tokens, reused none and returned `amberlark`. At tokens 153,614 through 169,997 the experimental path took 14.11s (1,161 tokens/s); stock took 32.08s (511 tokens/s). The experimental worker used the production weights, Q8_0 KV, 176,128-token window and 512-token microbatch. The s6 service now uses this backend. Both model aliases passed a completion check after the switch.

We compared Q8_0 attention with the experiment off and on against the CPU reference. Both passed the same 16-query test, with a different shuffled mask on each query. The full-model ledgers test retrieval at long context, not general agent quality. See the [build and test recipe](SPARSE-PREFILL.md).

On a second fresh worker the same request took 127.26s, again with 172,016 uncached tokens and the correct answer. That is 1.88× the throughput of stock Vulkan at microbatch 512 and 2.44× the throughput of the original microbatch-128 profile. B then took 53.09s of prefill for 78,176 new tokens (13 reused) and returned `bluejay`. On return, A restored 172,037 tokens and B restored 78,200. Both processed 23 new tokens and answered correctly in 1.57s and 1.62s end to end. The [response timings](results/vulkan-sparse-prefill.json) separate cold prefill from chat restoration.

## Quality and placement

The higher-quality candidate, AtomicChat AD-IQ1-Quality-v4, has only been checked with the memory planner. At 176,128 tokens with Q8_0 KV and the PLE on the host, the projection was 16,539 MiB for GPU-resident experts, or 15,679 MiB with the experts from the first four layers on the CPU. We have no measured throughput or quality result for either placement. The deployed model is AD-IQ2_XS. The retrieval test establishes that one near-full prompt worked, not equivalence to full-precision weights.

## Repeat the checks

Reserve the single slot first. From a WireGuard peer with `curl` and `jq`, set `LLAMA_URL` to the origin (for example `http://192.0.2.1:8080`, using your own address). `sh bench/cache-check.sh` runs the two chats with a shared tools header and prints cached and new token counts. It writes the synthetic responses to a private temporary directory. Do not mix other requests into a timing sequence.

To reproduce the near-full cold request, start with a freshly loaded Qwen worker in an agreed maintenance window. Use SBCL on the client to generate the original fixture:

```sh
export LLAMA_URL=http://192.0.2.1:8080  # substitute the WireGuard address
sbcl --script bench/make-long-prompts.lisp > prompt.txt
jq -Rs '{model:"qwen4-35b-a3b",messages:[{role:"user",content:.}],temperature:0,reasoning_effort:"low",max_tokens:192}' prompt.txt > request.json
curl --noproxy '*' -fsS --max-time 700 -H 'Content-Type: application/json' \
  --data-binary @request.json "$LLAMA_URL/v1/chat/completions" > reply.json
jq '{answer:.choices[0].message.content,usage,timings}' reply.json
```

Compare cold runs only if `timings.cache_n` is zero, `timings.prompt_n` is 172016 and the answer is `amberlark`. Use `timings.prompt_ms` for prefill, not total HTTP time.
