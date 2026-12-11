# Compare Swift and the original Qwen4-35B-A3B

At the original thinking budget of 768 tokens, I measured 16% less time for the short tasks on Swift. Both models passed 7 of 14 cases. Swift passed more of the Lisp tests and fewer of the exact tool continuations. I found no clear advantage in accuracy.

## Cold prefill and cache reuse

I compared [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/a8525bde2c99870b6a82ea348268cd88faad8403) and [the original decoder](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce) at GSQ-RCO IQ2_S on the RX 7800 XT. I verified both decoder hashes and used the same CPU-mapped Q4_0 n-gram table. I used [paired attention](qwen-paired-attention.md#deploy-paired-row-reuse) at 896/896, Q8_0 K/V, six threads and one 176,128-token slot.

I started a fresh private router for the original decoder, then another for Swift. I ran the same five requests and ticket round trip on both. These are single runs.

| Request | New tokens | Original prefill (s) | Swift prefill (s) | Original HTTP (s) | Swift HTTP (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 172,016 | 88.667 | 88.974 | 88.928 | 89.245 |
| B1 | 78,176 | 37.462 | 37.397 | 39.464 | 39.393 |
| A2 | 23 | 0.300 | 0.247 | 2.107 | 1.955 |
| B2 | 23 | 0.272 | 0.279 | 2.288 | 2.024 |

A1 had no cached tokens. B1 had 13. Both models returned the exact retrieval answers, counted from 1 through 80 and used the ticket result correctly. I sampled at least 1,346 MiB of free VRAM and 4.63 GiB of available RAM across both private replays.

## Short tasks

I started two more fresh routers, Swift first. I used low reasoning effort and the deployed sampler. I requested both thinking budgets at seed 431 and reversed the budget order at seed 827. The maximum completion length was 2,304 tokens per turn.

| Decoder | Thinking budget | Lisp functions | Lisp trace | Filtering | Tool round trips | Total | Reasoning tokens | Completion tokens | HTTP sum (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 768 | 1/6 | 0/2 | 2/2 | 4/4 | 7/14 | 5,319 | 6,249 | 70.565 |
| Swift | 768 | 3/6 | 0/2 | 2/2 | 2/4 | 7/14 | 4,197 | 5,153 | 59.297 |
| Original | 1,536 | 3/6 | 0/2 | 2/2 | 2/4 | 7/14 | 7,764 | 8,761 | 96.782 |
| Swift | 1,536 | 1/6 | 0/2 | 2/2 | 2/4 | 5/14 | 3,346 | 4,263 | 52.924 |

All 16 simulated `resource.read` calls had the correct function and arguments. I also required an exact final answer after supplying the tool result. Swift missed the verbatim line in all four attempts. Both models returned the requested heading without the leading hash in all attempts.

I counted reasoning tokens by tokenizing the returned reasoning text again. Completion counts came from server usage. I summed the elapsed time for the chat requests, including tool continuations. I excluded the separate tokenization requests. The totals include incorrect answers.

To repeat the short comparison, use a private loopback router and a fresh directory per decoder. Set `LLAMA_URL` to the loopback origin. Set `bench` to the absolute path of the `bench` directory in this repository.

```sh
perl "$bench/qwen-swift.pl" >scores.jsonl
perl "$bench/score-qwen-swift.pl"
```

Run the scorer on an isolated Linux test machine. I used Bubblewrap and SBCL 2.6.11. Each proposed function ran in a separate sandbox. I required one readable `defun` and checked the [fixtures](../bench/qwen-swift.lisp). The cases include cached NIL values, repeated items and consecutive runs. These are functional checks. They do not prove asymptotic complexity.

## Deploy Swift

I switched `artix/qwen4-35b-a3b` to Swift GSQ-RCO IQ2_S. I measured the times below at the initial budget of 768 thinking tokens per request. I kept the original weights and profile for [rollback](../SETUP.md#switch-the-qwen-alias-to-swift).

| Live request | New tokens | Engine prefill (s) | HTTP (s) |
| --- | ---: | ---: | ---: |
| A1 | 172,016 | 88.926 | 89.204 |
| B1 | 78,176 | 37.814 | 39.852 |
| A2 | 23 | 0.325 | 4.648 |
| B2 | 23 | 0.262 | 2.008 |
| A-count | 34 | 0.314 | 5.642 |

I verified that A1 had zero cached tokens. All four retrieval answers, the count and the ticket round trip were correct. Inkling and Majorana also passed cold retrieval at 32k tokens and the ticket round trip. The lowest samples were 963.141 MiB of free VRAM and 4.722 GiB of available RAM.

After releasing the GPU lock, I verified the Swift weights, the mapped libraries, the worker settings and the WireGuard listener. Qwen was the only loaded model and was idle.

## Raise the thinking budget

I doubled the default thinking budget for `artix/qwen4-35b-a3b` from 768 to 1,536 tokens per request. I verified `--reasoning-budget 1536` on the running Swift worker. I kept the budget at 512 tokens for Inkling and Majorana.
