# Artix inference on the RX 7800 XT

Two people can use Qwen4-35B-A3B from separate Autolith conversations on a 16 GiB Radeon RX 7800 XT. The Artix s6 service accepts OpenAI-compatible requests over WireGuard. It runs one request at a time. Both users can use the full 176,128-token window on their respective turns.

On the deployed service, Qwen processed 172,016 uncached tokens in **1m 55s**. The previous sparse build took 2m 10s on the same full-BAR host. Tuned stock Vulkan took 3m 59s in the earlier hardware configuration. With the new LRU cache, returns to the 172k and 78k histories each required 23 new prompt tokens in an isolated trial. See the [prefill measurements](PREFILL-KERNELS.md) and [prefix cache settings](PREFIX-CACHE.md).

Use `artix/qwen4-35b-a3b` in Autolith. `artix/inkling-2-mini` is the alternate. Saved prompt states have no time limit. The cache drops older entries when it needs space. Switching models unloads the previous worker and discards its cache.

* [Machine specifications](HARDWARE.md): CPU, GPU, RAM, motherboard, PCIe link and model storage.
* [Setup and rollback](SETUP.md): engine revision, model sources, s6 definitions, client settings and health checks.
* [Measurements](MEASUREMENTS.md): cold prefill, alternating chats, tool use, backend comparisons and the limits of the tests.
* [Live service and tuning trials](TUNING.md): deployed router timings, memory use and follow-up experiments.
* [Active model preset](configs/models-lru-176128.ini) and [previous preset](configs/models-cached-176128.ini).
