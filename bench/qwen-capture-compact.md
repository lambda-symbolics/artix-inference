# Capture the rows used by Qwen compact attention

Build `qwen-capture-compact.cpp` with C++20 and the headers from the same llama.cpp revision as the runtime. Link with `llama-common`, `llama`, `ggml` and `ggml-base`. Use the 896/896 Qwen profile, a 176,128-token context, six threads, Q8_0 K/V and lazy loading of the per-layer embedding tensor on the CPU. Enable compact prefill and `GGML_VK_TRACE_QUERY_ROWS`. Pass a private output directory before the usual llama.cpp arguments.

Use a public corpus of at least 130,816 tokens. The combined prose and code corpus is described in [the earlier overlap measurement](qwen-routing-overlap.md). The capture processes 146 batches and reads the row tensors consumed by `fattn_qsa_rows` in the last batch, which starts at position 129,920. Match each captured layer against its Vulkan trace for the effective K/V format and split count. Use a reserved GPU and restore the service before comparing the kernels.

The capture writes a file for each layer, in query order. The [`test-qsa-pair-attn` fixture](https://github.com/lambda-symbolics/llama.cpp/blob/gfx1101-qsa-paired-union/docs/development/qsa-pair-attn.md) can replay those IDs against synthetic Q/K/V. Publish aggregate counts and timings rather than the row files. The callback changes graph scheduling, so do not use capture time as a prefill measurement.
