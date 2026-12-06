# Set up the inference host

The tested host has an RX 7800 XT (gfx1101, 16 GiB VRAM), a Ryzen 5 5500GT, 16 GiB system RAM and a local SSD. The server executable is from [llama.cpp at 1579b02](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0). The deployed Vulkan library is from [23527db](https://github.com/lambda-symbolics/llama.cpp/commit/23527db). The server implementation is from [692c855](https://github.com/lambda-symbolics/llama.cpp/tree/692c855ab47b1e690d7756c7d0ab4cd65dd32cc8).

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

Use the filenames and parent directories in [the active preset](configs/models-lru-176128.ini). Download both Qwen files from `split-ple/AD-IQ2_XS/` in [AtomicChat/Qwen4-35B-A3B-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/tree/0e9b4ef1e8e09de0072a0c64200ae88d24c500cb/split-ple/AD-IQ2_XS). Keep them in the same directory and pass shard 1 to the server. The decoder runs on the GPU. The per-layer token embedding table (PLE) is memory-mapped on the host. Do not lock the entire table in RAM.

From this repository run `sh fetch-models.sh /var/lib/llama/models` with an account that can write there. Allow at least 38 GB for the two Qwen shards and the Inkling file. Compare the three files with [SHA256SUMS](SHA256SUMS). The downloader verifies these hashes before renaming a partial download. The [pinned Inkling file](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF/tree/1af1385313b9c9abf93ad7b69a29508575122390) is 13,631,727,584 bytes.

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

From the faster prefill profile, install the [LRU prefix cache](PREFIX-CACHE.md). With the same tool-check files, set `CACHE_REV=692c855` and run `sh deploy-cache.sh /absolute/path/to/build/bin/libllama-server-impl.so`. The scripts check both model aliases and their windows, then reload Qwen. The active settings are in `configs/llama.conf`.

After installing the LRU cache, install the routed and scoped FP16 Vulkan builds in that order. See [the qualification results and rollback profiles](PREFILL-KERNELS.md).

## Connect from Autolith

Add [the provider forms](configs/autolith-init.lisp) to your Autolith `init.lisp` on each client. Replace `192.0.2.1` there as well. Choose `artix/qwen4-35b-a3b` or `artix/inkling-2-mini`. The local tests used low reasoning effort. For clients that take an OpenAI base URL instead of a completion endpoint, use `http://192.0.2.1:8080/v1` with your own address.

From a trusted peer, use the following checks after substituting the address:

```sh
u=http://192.0.2.1:8080
curl -fsS "$u/health"
curl -fsS "$u/v1/models"
curl -fsS "$u/props?model=qwen4-35b-a3b&autoload=false" | jq '{slots:.total_slots,context:.default_generation_settings.n_ctx}'
curl -fsS "$u/metrics?model=qwen4-35b-a3b&autoload=false" | grep -E '^llamacpp:requests_(processing|deferred) '
```

Expect one slot and a context of 176128. `autoload=false` lets you inspect a loaded worker without evicting it for the other model. A healthy router alone does not establish that the worker can answer a chat.

## Roll back a profile change

Reserve the service and check that both request counters are zero. Stop `llama-srv` with `s6 live stop -t 60000 llama-srv`, copy the chosen file from `/etc/s6/config/llama-profiles/` over `/etc/s6/config/llama.conf`, and run `s6 live start -t 120000 llama-srv`. Use `router-prefill-176128.conf` to undo the LRU change without changing the Vulkan kernels, or `router-cached-176128.conf` to restore stock Vulkan with the 512-token microbatch and host prompt cache. Repeat the peer checks. Restarting clears warm conversation state.
