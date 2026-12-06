# Compare per-request Qwen thinking budgets

I tested the live GSQ-RCO IQ2_S worker at low effort, seed 431, and the deployed sampler defaults. The two commands send synthetic requests and print counts and correctness checks. Run them in order against an idle Qwen worker. Set `LLAMA_URL` to the WireGuard origin.

```sh
perl bench/qwen-thinking-budget.pl answers
perl bench/qwen-thinking-budget.pl ticket
```

The budget is set with `reasoning_budget_tokens`. Remove that field to use the uncapped Qwen preset. The reasoning counts below come from tokenizing `reasoning_content` again. The completion counts come from server usage and include the final answer or tool call.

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

Use these results for request-level tests. The synthetic prompts did not reproduce a long loop. They do not establish that a default budget preserves full-window answers or longer tool workflows. I left the server preset and Autolith effort unchanged.