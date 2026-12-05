# Try batched sparse prefill on RDNA3

This experiment is for Qwen4-35B-A3B on the RX 7800 XT. Qwen's indexer selects positions separately for each query. Stock Vulkan uses a dense, masked calculation on a 512-token microbatch. In the [fork at 670550e](https://github.com/lambda-symbolics/llama.cpp/tree/670550e67bb82ce444e2e461f027c6f77d848e1c), you can opt into the existing grouped-query gather at long depths. The gather reads the positions selected by the model. There is no change to the selection budget, weights, KV precision, full-attention layers or context length.

## Build and check the attention output

Use the Vulkan dependencies from [SETUP.md](SETUP.md). Build in a separate directory. Do not install this build over the service binary. Reserve the card before running the GPU tests or starting a worker. Finish compilation before timing.

```sh
git clone --single-branch -b rx7800xt-prefill https://github.com/lambda-symbolics/llama.cpp.git llama-sparse
cd llama-sparse
git checkout --detach 670550e67bb82ce444e2e461f027c6f77d848e1c
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_COMMON=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --parallel 4 --target llama-server test-backend-ops
export LD_LIBRARY_PATH="$PWD/build/bin"
unset GGML_VK_TRY_SPARSE_PREFILL GGML_VK_FA_SPARSE_DISABLE
build/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT -p 'n_kv_max=2051'
GGML_VK_TRY_SPARSE_PREFILL=1 build/bin/test-backend-ops test -b Vulkan0 \
  -o FLASH_ATTN_EXT -p 'n_kv_max=2051'
```

Require one matched case with `OK` in each run. The test compares Vulkan to the CPU reference with Q8_0 K/V, two KV heads, eight query heads per KV head, 33,280 KV positions and 16 distinct query rows. The mask has a bound of 2,051 finite positions per query. A zero-match filter is not a pass.

## Time the cold request

Use an empty slot on a freshly started worker for each arm. As `llama-svc`, point `MODEL` to the first Qwen AD-IQ2_XS shard. Run the following in the fork checkout with the build library path set as above:

```sh
GGML_VK_TRY_SPARSE_PREFILL=1 build/bin/llama-server \
  --device Vulkan0 -m "$MODEL" --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 18741 --no-webui --metrics \
  -c 176128 -np 1 -ngl 99 --fit off -fa on --load-mode mmap --lazy-mode on \
  -t 6 -b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU \
  --cache-ram 5120 --slot-prompt-similarity 0.90
```

From the setup repo, use `LLAMA_URL=http://127.0.0.1:18741 sh bench/long-chats.sh` on the same host, or through an SSH local forward to that port. The client needs SBCL, jq and curl. It checks the hashes of both generated ledgers and sends A, B, return to A, return to B. Compare `timings.prompt_ms` for the first request with zero cached tokens. Use `--prepare` to check the fixtures without contacting a worker.

For the control, stop the worker and restart with `GGML_VK_TRY_SPARSE_PREFILL` **unset**. A value of `0` still enables the experiment. After the trial, stop the loopback worker, start the usual s6 service and check the default model over WireGuard.
