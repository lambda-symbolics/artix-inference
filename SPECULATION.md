# Embedded draft on the RX 7800 XT

Depth-one multi-token prediction (MTP) increased generation from 99.18 to 122.44 tokens/s on one counting task with an 8,192-token slot. Both workers returned the exact sequence and stopped. The draft accepted 270 of 279 proposed tokens. The server counted 745 generated tokens without the draft and 550 with it, so the 7.50s versus 4.48s decode times compare different output lengths. Prefill on the 45-token input took 275ms and 330ms respectively. An earlier 512-token output cap cut off both responses. The successful pair had a cap of 2,048. See [measurements and capacity estimates](results/mtp-decode.json).

The embedded draft uses the target's weights and a separate [full-length draft context](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/speculative.cpp#L3243-L3256). At 176,128 tokens, the target and draft together needed an estimated 15,248 MiB. Allowing 640 MiB for board use outside that estimate leaves 480 MiB, below our 512 MiB desktop reserve. The 640 MiB allowance comes from the [deployed long run](TUNING.md), not the shorter decode test. We did not load the full-window draft or change the service. There is no 172k MTP speed, cache-restore or tool-use result.

## Reproduce the short comparison

Use the pinned fork and Artix dependencies from [SPARSE-PREFILL.md](SPARSE-PREFILL.md). The Qwen GGUF contains the embedded draft tensors. For both arms we used an isolated `libllama` with the upstream Qwen draft-graph fixes. Only `src/models/qwen4exp.cpp` differs from the fork in that build. The deployed router uses the stock `libllama`.

In a **separate checkout** at `670550e`, with the same build options as the installed server:

```sh
fix=0a069810e605f3d5486bfea489164dba46647614
git fetch https://github.com/ggml-org/llama.cpp.git "$fix"
git restore --source="$fix" -- src/models/qwen4exp.cpp
printf '%s  %s\n' e2dd53186c2ec62e495fb60cf2e9efdacfa82ba7be1150f28ed89663474016c3 src/models/qwen4exp.cpp | sha256sum -c -
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON
cmake --build build --parallel 4 --target llama llama-common
export GRAPH_LIB=$(mktemp -d /var/lib/llama/benchmarks/mtp-graph.XXXXXXXX)
install -m 755 build/bin/libllama.so.1 "$GRAPH_LIB/libllama.so.1"
chmod 755 "$GRAPH_LIB"
```

As root in the setup repository, reserve the service, set `LLAMA_URL` to the live WireGuard router origin and run the two workers serially. The client checks every number and the stop reason. Use the same `GRAPH_LIB` for both. Do not install the graph library globally.

```sh
(
  set -eu
  export CLIENT="$PWD/bench/mtp-count.pl"
  for draft in 0 1; do
    MODE=decode MTP=$draft sh bench/tune-sparse.sh
  done
)
```

## Size the full window without loading weights

`llama-fit-params -fitp on` prints a single context. Use [mtp-fit.cpp](bench/mtp-fit.cpp) to measure both context graphs with the pinned engine's no-allocation planner. Shared weights count once. Set `s` to the engine checkout with `build/bin` as above, and `MODEL` to the first Qwen shard. Reserve the GPU and finish compilation before timing anything.

```sh
c++ -std=c++17 -O1 -I"$s/common" -I"$s/include" -I"$s/ggml/include" -I"$s/vendor" \
  bench/mtp-fit.cpp -o "$GRAPH_LIB/mtp-fit" -L"$s/build/bin" -lllama-common -lllama -lggml -lggml-base
for ctx in 8192 176128; do
  env LD_LIBRARY_PATH="$GRAPH_LIB:/usr/local/lib/llama-rdna3-670550e:/usr/local/lib" \
    GGML_VK_TRY_SPARSE_PREFILL=1 "$GRAPH_LIB/mtp-fit" --device Vulkan0 -m "$MODEL" \
    -c "$ctx" -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU \
    -b 512 -ub 512 -t 6 --fit off --spec-type draft-mtp --spec-draft-n-max 1 \
    --spec-draft-type-k q8_0 --spec-draft-type-v q8_0
done
```
