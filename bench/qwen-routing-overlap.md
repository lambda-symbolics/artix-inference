# Measure expert routing and attention pool overlap

`qwen-routing-overlap.cpp` samples one 512-token batch at each of four prompt depths: 16,384, 32,768, 77,824 and 131,072 tokens. Use one sequence, a 176,128-token context and a public text file of at least 131,072 tokens. Record the corpus origin, revision, assembly order and hash. Use the same Q8_0 K/V and CPU placement of the per-layer embedding table as in the tuned Qwen profile.

For the published run, we used llama.cpp at `d4e7672`. For prose, we concatenated `README.md` and the Markdown files under `docs`, then took the first 131,072 bytes. For code, we concatenated the `.cpp`, `.h`, `.comp` and `.glsl` files under `src` and `ggml/src/ggml-vulkan`, then took the first 786,432 bytes. We sorted both sets of paths by byte order, except that `README.md` came first. We joined the prose and code without a separator.

Build against the headers and libraries of the same llama.cpp revision. Link with `llama-common`, `llama`, `ggml` and `ggml-base`. Run the resulting executable with `--self-test` to check the aggregation before loading the model. For the measurement, use the common llama.cpp options, including `-f` for the text file and `-b 512 -ub 512` for the batch. Reserve the GPU before loading a model. Run this as a separate process from the server.

The executable prints three kinds of records:

```text
route depth layer assignments active-experts max-expert-assignments tiles-16 tiles-32 tiles-64
pool depth layer available-pools selections union-4 union-8 union-16
membership depth layer group-width pools-picked-once pools-picked-twice ...
```

The tile counts are sums of the tiles required by all nonempty experts. A hot expert may need several tiles. This shows how much extra work a smaller tile could create before accounting for dispatch or shader cost.

The union columns count the distinct pool IDs within groups of 4, 8 or 16 adjacent queries. The ratio of selections to distinct IDs is an upper bound on the reuse of the nominated pools within those groups. It excludes the separate attention tail and does not measure KV traffic. The callback reads only the selected ID tensors and records counts rather than IDs.

For each `membership` record, bin `i` counts the pools selected by exactly `i` queries in a group. The sum of `i` times the count in bin `i` must equal the number of selections. The unweighted sum is the number of distinct pools across the groups.

The [pooled Vulkan run](../results/qsa-pool-membership.json) reused the corpus and measured 2,621,440 selections across ten layers at each depth. At depth 131,072, adjacent pairs shared about 266 of the 512 picks per query. About 65% of distinct pools in the pairs were picked only once. If each distinct pool were fetched once per group, the number of pool visits would decrease by 26% for pairs, 45% for groups of four and 60% for groups of eight. These estimates count nominations before score filtering. They exclude the separate tails and do not account for cache hits or the cost of sharing the loads.

Use these counts to design a kernel test. The callback changes graph scheduling, so use a separate uninstrumented run for latency and throughput.
