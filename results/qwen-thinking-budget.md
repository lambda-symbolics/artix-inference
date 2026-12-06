# Compare per-request Qwen thinking budgets

I tested the live GSQ-RCO IQ2_S worker at low effort, seed 431, and the deployed sampler defaults. The two commands send synthetic requests and print counts and correctness checks. Run them in order against an idle Qwen worker. Set `LLAMA_URL` to the WireGuard origin.

```sh
perl bench/qwen-thinking-budget.pl answers
perl bench/qwen-thinking-budget.pl ticket
```

Set the budget for a request with `reasoning_budget_tokens`. Omit that field to use the alias default. The reasoning counts below come from tokenizing `reasoning_content` again. The completion counts come from server usage and include the final answer or tool call.

| Request | Budget | Reasoning text tokens | Completion tokens | Correct |
| --- | ---: | ---: | ---: | --- |
| Arithmetic | None | 160 | 167 | Yes |
| Arithmetic | 64 | 64 | 71 | Yes |
| Arithmetic | 128 | 128 | 135 | Yes |
| Short retrieval | All three | 12 | 16 | Yes |
| Ticket call plus answer | None | 2 | 44 | Yes |
| Ticket call plus answer | 64 | 2 | 44 | Yes |
| Ticket call plus answer | 128 | 10 | 53 | Yes |

All replies ended with the expected `stop` or `tool_calls`. The budget shortened reasoning on arithmetic. Retrieval and ticket reasoning finished before the budget was reached. In an earlier, harder arithmetic probe, the 32-token budget cut reasoning text from 340 to 32 tokens. Completion usage rose from 439 to 620 tokens. Both answers failed the exact check in that probe.

Qwen used an uncapped default for these probes. The synthetic prompts did not reproduce a long loop.

## Check a 512-token budget

On the uncapped worker, I compared ordinary requests with requests that set a budget of 512. A synthetic arithmetic prompt that asked for twelve checks went from 1,026 to 512 reasoning text tokens and from 1,889 to 1,234 completion tokens. Both replies failed the exact final-answer check. This measured the cutoff, not answer quality.

The short retrieval and the ticket round trip passed in both arms. One short arithmetic pair differed in answer format even though neither reply reached the cap. On a repeat, the uncapped request reproduced the format failure.

## Verify the live default

I set the Qwen alias to 512 and verified `--reasoning-budget 512` in the running worker. The replay used the alias default at low effort. The 172,016-token cold prefill took 104.23 seconds. All four alternating retrievals were exact. Both returns needed 23 new prompt tokens. The count from 1 to 80 and the ticket round trip passed. I kept the uncapped GSQ-RCO preset for rollback.

I later raised the default to 768 at the user's request. I verified the new value in the running worker and repeated the ticket round trip. I kept the 512-token preset for rollback.