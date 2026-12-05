# Artix inference on the RX 7800 XT

Two people can use Qwen4-35B-A3B from separate Autolith conversations on a 16 GiB Radeon RX 7800 XT. The Artix s6 service accepts OpenAI-compatible requests over WireGuard. It runs one request at a time. Both users can use the full 176,128-token window on their respective turns.

On December 5, 2026, Qwen found a buried approval word in a 172,016-token prompt. Cold prefill took 3m 59s. After switching to a second chat of 78k tokens, returning to the first took 1.44s end to end. The second chat took 1.66s to resume. These were short answers to synthetic prompts.

Use `artix/qwen4-35b-a3b` in Autolith. `artix/inkling-2-mini` is the alternate. Switching models unloads the previous worker and discards its in-memory prompt cache.

* [Machine specifications](HARDWARE.md): CPU, GPU, RAM, motherboard, PCIe link and model storage.
* [Setup and rollback](SETUP.md): engine revision, model sources, s6 definitions, client settings and health checks.
* [Measurements](MEASUREMENTS.md): cold prefill, alternating chats, tool use, backend comparisons and the limits of the tests.
* [Active model preset](configs/models-cached-176128.ini) and [previous preset](configs/models-176128.ini).
