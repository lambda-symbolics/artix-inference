# Keep reusable prompt states in RAM

The host prefix cache lets you return to an earlier chat without evaluating the entire conversation again. Chats have no expiry time. A successful restore promotes the saved state. If the cache needs space, it drops the least recently used state first. The server protects the selected prefix while saving the chat that currently occupies the GPU slot.

## Memory and lifetime

Set `LLAMA_CACHE_RAM_RESERVE_MIB=4096` with the patched server on this 16 GiB Linux host. The server checks Linux `MemAvailable` before allocating a state and about once per second while idle. It can free older entries if another program needs RAM. The configured reserve is a target, not a reservation enforced by the kernel. An application can allocate memory between samples.

A positive `--cache-ram` also caps the total bytes charged to cached states. `--cache-ram -1` uses the reserve alone, and `--cache-ram 0` disables the host cache. Reserve mode sizes text states. The GPU slot can still hold the active chat separately. Changing models or restarting the worker discards the RAM cache. There is no disk spill.

## Install the patched server library

Build [the fork at 692c855](https://github.com/lambda-symbolics/llama.cpp/tree/692c855ab47b1e690d7756c7d0ab4cd65dd32cc8) with the server enabled and the same compiler, build flags and install RPATH as the base build in [SETUP.md](SETUP.md). Use a separate build directory. Pass only `libllama-server-impl.so` to `deploy-cache.sh` while the faster prefill profile is active. The script checks linkage with the existing server and Vulkan library before it switches profiles. It needs `LLAMA_URL`, `CACHE_REV`, `TOOL_CLIENT` and `TOOL_FIXTURE`, as in the prefill deployment. The new profile uses a 12 GiB cache ceiling and a 4 GiB available-RAM target for either model.

## Check two different limits

Use `bench/cache-lru.pl` with a fresh, reserved Qwen worker. The `retain` case returns to both A and B after opening five chats. The `evict` case uses a cap sized for three of these states. After returning to A, the client opens two more chats and checks that A still restores while B needs prefill. The full-window check in [PREFILL-KERNELS.md](PREFILL-KERNELS.md) separately exercises the 172k and 78k histories.

In the retention test, both chats needed 20 new tokens after a 30-second pause. With a 1,000 MiB cap, the more recently used A needed 20 new tokens and B needed 5,463. In the full-window test, each return needed 23 new tokens and the lowest sampled `MemAvailable` was 4.85 GiB. See [the timings](results/prefix-cache-lru.json).
