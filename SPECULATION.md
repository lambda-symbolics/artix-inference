# Embedded draft on the RX 7800 XT

Depth-one multi-token prediction (MTP) increased generation from 99.18 to 122.44 tokens/s on one counting task with an 8,192-token slot. Both workers returned the exact sequence and stopped. The draft accepted 270 of 279 proposed tokens. The server counted 745 generated tokens without the draft and 550 with it, so the 7.50s versus 4.48s decode times compare different output lengths. Prefill on the 45-token input took 275ms and 330ms respectively. An earlier 512-token output cap cut off both responses. The successful pair had a cap of 2,048. See [measurements and capacity estimates](results/mtp-decode.json).

The embedded draft uses the target's weights and a separate [full-length draft context](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/speculative.cpp#L3243-L3256). At 176,128 tokens with a 512-token draft microbatch, the planner estimated 15,248 MiB. On the original desktop layout we did not load it: allowing 640 MiB of non-planner use left 480 MiB free, below the 512 MiB reserve.

## Full-window retry after enabling ReBAR

With the desktop on the iGPU, a fresh ordinary worker used 767 MiB more board memory than its planner estimate (rounded up). Projected free space for draft microbatches 512, 256 and 128 was 352, 529 and 595 MiB. We required 544 MiB before starting and sampled actual board use every quarter second. With target/draft microbatches 512/128 the worker loaded but reached the 512 MiB stop threshold at about 99k tokens. With 256/128 it reached about 156k. At that point it had already spent 158s on a prompt the ordinary worker finished in 130.49s. Neither run completed A or generated a token. We kept ordinary sparse prefill in production. See the [capacity measurements](results/full-bar-mtp.json) and the [ordinary full-window control](results/full-bar-control.json).

To repeat, use the same `GRAPH_LIB` and `mtp-fit` build as below. Set `FIT=$GRAPH_LIB/mtp-fit`, `BASELINE` to the ordinary run's private three-column `memory.tsv` (time, board bytes used, host KiB available), `CLIENT` to `bench/full-window.pl`, and `A` and `B` to the absolute paths of the two ledgers from `bench/long-chats.sh --prepare`. Export these variables and `LLAMA_URL`. Reserve the service and run `sh bench/rebar-trial.sh`. For the second arm set `TARGET_UB=256 DRAFT_UBATCHES=128 DRAFT_OVER_MIB=854`. Set `TOOL_CLIENT` to `bench/ticket-roundtrip.pl` and `TOOL_FIXTURE` to `bench/qwen-low-tool.request.json` to check a successful candidate's ticket round trip. The sampler stops an arm below 512 MiB of free VRAM or 3 GiB of available host RAM.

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
