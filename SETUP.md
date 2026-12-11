# Set up the inference host

The tested host has an RX 7800 XT (gfx1101, 16 GiB VRAM), a Ryzen 5 5500GT, 16 GiB system RAM and a local SSD. The server executable is from [llama.cpp at 1579b02](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0). The deployed engine libraries are from [b81a7a0](https://github.com/lambda-symbolics/llama.cpp/commit/b81a7a0), except for the Vulkan library from [cf13b52](https://github.com/lambda-symbolics/llama.cpp/commit/cf13b52). The deployed server implementation is from [692c855](https://github.com/lambda-symbolics/llama.cpp/tree/692c855ab47b1e690d7756c7d0ab4cd65dd32cc8).

The tested package versions are in [artix-packages.txt](configs/artix-packages.txt). This guide starts from Artix with s6 installed. Install `wireguard-tools` and `wireguard-s6`. Provision your tunnel with your own keys and peers. The packaged `wireguard` service reads `WG_INTERFACE` from `/etc/s6/config/wireguard.conf` and defaults to `wg0`. Its `wg-quick` configuration belongs in `/etc/wireguard/` on the host.

## Build the Vulkan server

Install the RADV driver, Vulkan loader and headers, shader compiler, GCC, Git, CMake and Ninja. Check `vulkaninfo --summary` for the discrete Radeon. From a clean checkout of llama.cpp:

```sh
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout --detach 1579b02545274244eb159d204218d8dfab37baf0
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_RPATH=/usr/local/lib -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_IS_DEV=OFF
cmake --build build --parallel 4
sudo cmake --install build
sudo ldconfig
/usr/local/bin/llama-cli --list-devices
```

## Install the weights

Start with [GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce). Keep [AtomicChat AD-IQ2_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/tree/0e9b4ef1e8e09de0072a0c64200ae88d24c500cb/split-ple/AD-IQ2_XS) for rollback. Both decoders use the same CPU-mapped Q4_0 n-gram shard from AtomicChat. The decoder runs on the GPU. Do not lock the entire n-gram table in RAM.

Run `sh fetch-models.sh /var/lib/llama/models` with an account that can write there. Allow at least 52 GB for both Qwen decoders, the shared table, and Inkling. The script checks [SHA256SUMS](SHA256SUMS) before renaming a partial download. It links the n-gram shard into the GSQ-RCO directory under the basename expected by the loader.

For [Swift](#switch-the-qwen-alias-to-swift), allow another 13.39 GB for the decoder. I used the same Q4_0 n-gram shard for all three decoders.

## Install the s6 services

Start with an Artix s6 host and a working WireGuard tunnel. The router has no application-level authentication. Restrict access to trusted peers. `192.0.2.1` is an example: substitute the host's WireGuard address in the router configurations and in `configs/s6/llama-srv/run`.

With the 5500GT driving the monitor, Mesa listed the iGPU as `Vulkan0` and the RX 7800 XT as `Vulkan1`. The unpinned Qwen worker and Niri were killed by the OOM killer during boot. Both router profiles now expose only the discrete card to the worker. Before starting a worker or running any standalone benchmark on this host, export `MESA_VK_DEVICE_SELECT='1002:747e!'` and check `llama-cli --list-devices`: the only device must be the RX 7800 XT. The PCI vendor/device ID is specific to this card family. Apply this setting to the inference process, not the desktop. After enabling Resizable BAR, the RX reported a 16 GiB BAR and 16,368 MiB CPU-visible VRAM.

With no monitor on the RX, the kernel tried to evict the model's VRAM during `amdgpu_pmops_runtime_suspend`. System RAM ran out. Selecting just the RX did not prevent that second failure. With PCI runtime suspend disabled for the RX, Qwen answered, then held the full window through a 50-second check with at least 13.4 GiB of RAM available. On a headless RX used for resident inference, install [the PCI rule](configs/99-llama-radeon-runtime.rules) under `/etc/udev/rules.d/` and run `udevadm control --reload`. It takes effect on device add/bind; to apply immediately, write `on` to the verified RX PCI device's `power/control`. This can increase idle power use. To undo, unload the model first, remove the rule, reload udev and write `auto` to the same attribute.
1. Create a system account `llama-svc` in the `render` and `video` groups. Give it read access to the models and ownership of `/var/lib/llama/home` and `/var/cache/llama` (mode 0750). Give the existing `s6log` account ownership of `/var/log/llama` (0750).
2. Install `configs/models-176128.ini` and `configs/models-cached-176128.ini` in `/etc/s6/config/llama-profiles/`. For initial bring-up install the address-adjusted `configs/router-stock-cached.conf` as `/etc/s6/config/llama-profiles/router-cached-176128.conf` and `/etc/s6/config/llama.conf`. Make the files root-owned and readable by the service account. Create `/var/lib/llama/benchmarks` for root-owned trial results and the GPU lock.
3. Copy the complete `configs/s6/llama-srv` and `configs/s6/llama-log` directories to `/etc/s6/adminsv/`. Preserve the executable modes on `run`. Check that the local dependencies are named `wireguard` and `udevadm`. Run the readiness notifier before dropping privileges. The HTTP probe and inference process run as `llama-svc`.
4. Review any other pending s6 changes before committing the service set. On the tested Artix frontend:

```sh
s6 repository sync
s6 set enable llama-srv llama-log
s6 set commit
s6 live install -K
s6 live start -t 900000 llama-srv llama-log
s6 live status llama-srv llama-log
s6-rc-db contents default | grep llama
```

The router preloads Qwen and allows one loaded model. The worker listens on an ephemeral loopback port. Use `ss -lntp` to verify that the router's only external listener is the WireGuard address on port 8080.

Install the [first sparse build](SPARSE-PREFILL.md) from the stock cached router, then the [faster prefill build](PREFILL-KERNELS.md) from the sparse router. For each, set `LLAMA_URL` to your WireGuard origin and run `sh deploy-sparse.sh /absolute/path/to/that/build/bin/libggml-vulkan.so.1` with the GPU reserved. For the second switch also export `PREFILL_BUILD=d4e7672`. Keep the stock library in place. To undo the second switch, use `router-sparse-176128.conf` with the rollback steps below.

From the faster prefill profile, install the [LRU prefix cache](PREFIX-CACHE.md). With the same tool-check files, set `CACHE_REV=692c855` and run `sh deploy-cache.sh /absolute/path/to/build/bin/libllama-server-impl.so`. The scripts check both model aliases and their windows, then reload Qwen. The checked-in `configs/llama.conf` is an earlier profile. See [the deployed profile](#add-majorana-and-deploy-compact-prefill) below.

After installing the LRU cache, install the routed and scoped FP16 Vulkan builds in that order. See [the qualification results and rollback profiles](PREFILL-KERNELS.md).

## Switch Qwen to GSQ-RCO

Start from the pooled 72017a5 router and the uncapped AtomicChat preset at batch and microbatch 512. Set `A` and `B` to the absolute paths of the qualified full-window fixtures and set `LLAMA_URL` to the WireGuard origin. As root on Artix, run:

```sh
sh deploy-gsq.sh configs/models-lru-176128.ini 896
```

The deployment installs the GSQ-RCO decoder and sets the Qwen batch and microbatch to 896. The default thinking budget is 768 tokens. At batch 896, both the cold prefill and the full cold request must take less than 100 seconds for the 172,016-token fixture. For rollback, use `atomic.ini` in the printed deployment directory. See the [batch results](results/qwen-gsq-prefill.md) and the [thinking budget checks](results/qwen-thinking-budget.md).

To roll back GSQ-RCO after a successful deployment, take `/var/lib/llama/benchmarks/gpu.lock` with `flock -n` and hold it through the verification. Check that the Qwen worker reports exactly one processing counter and one deferred counter, both zero, using `/metrics?model=qwen4-35b-a3b&autoload=false`. Stop `llama-srv`, install the saved `atomic.ini` as `/etc/s6/config/llama-profiles/models-lru-176128.ini` with mode 0644, and restart `llama-srv`. Keep the pooled router profile. Verify the AtomicChat decoder in the worker maps, then repeat the peer checks below and send a short Qwen chat.

To undo just the move from 768 to 896, use the same lock and idle check. Restore `before.ini` from the directory printed by the batch rollout. After restarting `llama-srv`, check for `--batch-size 768`, `--ubatch-size 768` and `--reasoning-budget 768` in the Qwen worker.

To remove the default reasoning budget without switching decoders, use the same lock and idle check. Remove `reasoning-budget = 768` from the `[qwen4-35b-a3b]` section of the preset. Restart `llama-srv` and repeat the peer checks below.

## Switch to radix top-k and F16 hyper-connection up

Start from the pooled `72017a5` router and the GSQ-RCO preset at 896 / 896. Reserve the service for the full check. As root on Artix, set `LLAMA_URL` to the WireGuard origin and `A` and `B` to the absolute paths of the qualified replay fixtures. Run:

```sh
sh deploy-radix-hc.sh deploy /absolute/path/to/libggml-vulkan.so.1
```

Use the qualified library from [c4e00d0](https://github.com/lambda-symbolics/llama.cpp/commit/c4e00d0917dc7b3cd79e81dd3f39d7b502388a64). The script checks the hashes of the library, the pooled profile, the preset and the replay inputs. It saves the previous router file as `before.conf` in the printed private directory. The model preset and cache library are unchanged. The two aliases share the new runtime library.

To restore the pooled profile, reserve the service and run the following command as root with the same `LLAMA_URL`:

```sh
sh deploy-radix-hc.sh rollback
```

Both commands take the GPU lock, verify that the loaded worker is idle before stopping the service, and verify the worker after the restart. The restart clears warm prompt state. If the deployment check fails while the server is busy, the next start uses the saved profile. Verify the live worker before assuming that the rollback took effect.

## Deploy the combined GSQ prefill changes

Start from the `c4e00d0` radix and F16 hyper-connection profile. On the tested host, use [deploy-combined.sh](deploy-combined.sh) with the qualified `cda4d15` library. Set `LLAMA_URL` to the WireGuard origin and `A` and `B` to the absolute paths of the qualified replay fixtures. Run as root beside the pinned `bench` files:

```sh
sh deploy-combined.sh deploy /absolute/path/to/libggml-vulkan.so.1
```

The `router-lru-gsq-combined-176128` profile changes the Vulkan library and enables the routed and dense F16 flags. The cache and model preset are unchanged. During the restart and live replay, reserve the service and run the script independently of the SSH connection. A restart clears warm prompt state.

To inspect the loaded worker without a restart, run `sh deploy-combined.sh verify` with the same `LLAMA_URL`. To restore `c4e00d0`, reserve the service and run `sh deploy-combined.sh rollback`. If the worker is busy, verify the live profile separately from the configuration file on disk.

## Add Majorana and deploy compact prefill

Reserve the service for both deployments. Run the scripts as root on the inference host.

1. Start from the combined `cda4d15` profile. Prepare and verify the Majorana Q2_K GGUF as described in the [conversion report](results/majorana-1.md). Set `LLAMA_URL` to the WireGuard origin and run `sh deploy-majorana.sh deploy SHA256`. Replace `SHA256` with the verified hash of the GGUF. This adds Majorana to the [two-model base preset](configs/models-lru-176128.ini) and installs `models-lru-majorana-176128.ini`.
2. Use the qualified `b81a7a0` engine libraries and the two qualified Qwen replay fixtures. Run `sh deploy-compact.sh deploy /absolute/path/to/libraries /absolute/path/to/A.json /absolute/path/to/B.json` with the same `LLAMA_URL`. This enables `LLAMA_TRY_COMPACT_QSA=1` and uses the same three-model preset. See the [live qualification](results/compact-prefill-live.md).

| Alias | Batch | Microbatch | Thinking budget (tokens) | K cache | V cache |
| --- | ---: | ---: | ---: | --- | --- |
| `qwen4-35b-a3b` | 896 | 896 | 768 | Q8_0 | Q8_0 |
| `inkling-2-mini` | 512 | 128 | 512 | Q8_0 | Q4_0 |
| `majorana-1` | 512 | 128 | 512 | Q8_0 | Q4_0 |

Each alias uses six threads and one 176,128-token slot. The [host prompt cache](PREFIX-CACHE.md) has a 12 GiB ceiling and a 4 GiB available-RAM target. Compact decode and MTP are off.

If the compact profile is active, run `sh deploy-compact.sh rollback` to restore `cda4d15` and keep all three aliases.

## Deploy paired row reuse

Start from the compact `b81a7a0` profile. Set `LLAMA_URL` to the WireGuard origin. As root, use the qualified `cf13b52` Vulkan library and the same Qwen replay fixtures as above:

```sh
sh deploy-qwen-reuse.sh preflight /absolute/path/to/libggml-vulkan.so.1 /absolute/path/to/A.json /absolute/path/to/B.json
sh deploy-qwen-reuse.sh deploy /absolute/path/to/libggml-vulkan.so.1 /absolute/path/to/A.json /absolute/path/to/B.json
```

Preflight stages the library and checks linkage without restarting the service. Reserve the service before running `deploy`. The script restarts the server and checks all three aliases. It requires the full Qwen replay to pass and cold engine prefill to take less than 90 s. See the [live measurements](results/qwen-paired-attention.md#deploy-paired-row-reuse).

Use `sh deploy-qwen-reuse.sh verify` to check the active profile without a restart. To restore the compact `b81a7a0` profile, reserve the service and run `sh deploy-qwen-reuse.sh rollback` with the same `LLAMA_URL`. The restart clears the prompt cache.

## Switch the Qwen alias to Swift

Start from paired row reuse. Keep the original decoder for rollback. Download [Swift GSQ-RCO IQ2_S](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/a8525bde2c99870b6a82ea348268cd88faad8403). Put `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` in `/var/lib/llama/models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S/`. In that directory, link `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf` to the Q4_0 n-gram shard used by the original decoder.

Reserve the service and set `LLAMA_URL` to the WireGuard origin. Run these commands as root:

```sh
sh deploy-qwen-reuse.sh swift-preflight /absolute/path/to/A.json /absolute/path/to/B.json
sh deploy-qwen-reuse.sh swift-deploy /absolute/path/to/A.json /absolute/path/to/B.json
sh deploy-qwen-reuse.sh swift-budget
sh deploy-qwen-reuse.sh swift-verify
```

During preflight, both shard hashes are checked before the Swift preset and router profile are installed. During deployment, all three aliases are tested. For Swift, I record cold prefill time without rolling back for latency alone. The memory limits and exact answer checks apply to both decoders.

I tested the initial Swift deployment at 768 thinking tokens per request. If you already run that profile, start at `swift-budget` to raise the default to 1,536. This step restarts the service and clears the prompt cache. Use `swift-verify` to check the active profile and worker without a restart.

To restore the original paired Qwen decoder, reserve the service and run `sh deploy-qwen-reuse.sh swift-rollback`. Check the restored worker with `sh deploy-qwen-reuse.sh verify`. Either switch clears the prompt cache.

## Connect from Autolith

Add [the provider forms](configs/autolith-init.lisp) to your Autolith `init.lisp` on each client. Replace `192.0.2.1` with the WireGuard address. Choose `artix/qwen4-35b-a3b`, `artix/inkling-2-mini` or `artix/majorana-1`. The local tests used low reasoning effort. If your client takes an OpenAI base URL instead of a completion endpoint, use `http://192.0.2.1:8080/v1` with your own address.

From a trusted peer, use the following checks after substituting the address:

```sh
u=http://192.0.2.1:8080
curl -fsS "$u/health"
curl -fsS "$u/v1/models?autoload=false"
curl -fsS "$u/props?model=qwen4-35b-a3b&autoload=false" | jq '{slots:.total_slots,context:.default_generation_settings.n_ctx}'
curl -fsS "$u/metrics?model=qwen4-35b-a3b&autoload=false" | grep -E '^llamacpp:requests_(processing|deferred) '
```

Expect one slot and a context of 176128. If Qwen is not loaded, use the currently loaded alias in the last two requests. With `autoload=false`, the requests do not load a model. A healthy router alone does not establish that the worker can answer a chat.

## Roll back a profile change

Use the rollback command for the active profile. If you need to roll back an earlier profile manually:

1. Reserve the service. Take `/var/lib/llama/benchmarks/gpu.lock` with `flock -n` and hold it through the verification.
2. Use `autoload=false` to confirm that exactly one alias is loaded. Check that the alias reports exactly one processing counter and one deferred counter. Both counters must be zero.
3. Stop `llama-srv` with `s6 live stop -t 60000 llama-srv`. Copy the chosen file from `/etc/s6/config/llama-profiles/` over `/etc/s6/config/llama.conf`. Use `router-prefill-176128.conf` to undo the LRU change without changing the Vulkan kernels. Use `router-cached-176128.conf` to restore stock Vulkan with the 512-token microbatch and host prompt cache.
4. Run `s6 live start -t 120000 llama-srv` and repeat the peer checks. The restart clears the prompt cache.
