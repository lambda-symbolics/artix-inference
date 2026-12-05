# Artix inference on the RX 7800 XT

Two people can use Qwen4-35B-A3B from separate Autolith conversations on a 16 GiB Radeon RX 7800 XT. The Artix s6 service accepts OpenAI-compatible requests over WireGuard. It runs one request at a time. Both users can use the full 176,128-token window on their respective turns.

On the deployed service, Qwen processed 172,016 uncached tokens in **1m 55s**. The previous sparse build took 2m 10s on the same full-BAR host. Tuned stock Vulkan took 3m 59s in the earlier hardware configuration. In an isolated trial of the deployed kernels, returning to the 172k and 78k chats took 1.33s and 1.09s including generation, with 23 new prompt tokens each. See the [prefill changes and measurements](PREFILL-KERNELS.md) and [original sparse implementation](SPARSE-PREFILL.md).

Use `artix/qwen4-35b-a3b` in Autolith. `artix/inkling-2-mini` is the alternate. Switching models unloads the previous worker and discards its in-memory prompt cache.

* [Machine specifications](HARDWARE.md): CPU, GPU, RAM, motherboard, PCIe link and model storage.
* [Setup and rollback](SETUP.md): engine revision, model sources, s6 definitions, client settings and health checks.
* [Measurements](MEASUREMENTS.md): cold prefill, alternating chats, tool use, backend comparisons and the limits of the tests.
* [Live service and tuning trials](TUNING.md): deployed router timings, memory use and follow-up experiments.
* [Active model preset](configs/models-cached-176128.ini) and [previous preset](configs/models-176128.ini).
