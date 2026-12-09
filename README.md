# Artix inference on the RX 7800 XT

Run Qwen, Inkling or Majorana from Autolith on a 16 GiB Radeon RX 7800 XT. The Artix s6 service accepts OpenAI-compatible requests over WireGuard. Each model has one 176,128-token slot. The service only loads one model at a time.

## What runs on Artix

Select `artix/qwen4-35b-a3b`, `artix/inkling-2-mini` or `artix/majorana-1` in Autolith. Switching models unloads the previous worker and clears the prompt cache. Saved prompt states use RAM and have no expiry time. The [LRU cache](PREFIX-CACHE.md) evicts the least recently used states first if it needs space.

The deployed Vulkan library is llama.cpp `cf13b52`. During the [live Qwen replay](results/qwen-paired-attention.md#deploy-paired-row-reuse), I measured **88.832 s** of prefill for 172,016 uncached tokens. The full request took 89.096 s over HTTP. Returning to either the 172k or the 78k chat required 23 new prompt tokens.

## Full-window trials

| Trial | Uncached tokens | Mean engine prefill, control to candidate |
| --- | ---: | ---: |
| [Qwen paired attention with row reuse](results/qwen-paired-attention.md#measure-reuse-in-qwen) | 172,016 | 90.308 s to **88.906 s** |
| [Majorana routed Q2_K reuse](results/majorana-prefill-profile.md#measure-combined-reuse-at-the-full-window) | 172,063 | 172.435 s to **168.167 s** |

I started four fresh workers for each comparison. The Majorana candidate has not been deployed.

## Docs

* [Setup and rollback](SETUP.md) includes the deployed settings, model sources and client setup.
* [Machine specifications](HARDWARE.md) cover the GPU, CPU, RAM and storage.
* [Measurements](MEASUREMENTS.md) cover earlier baselines, alternating chats and tool use.
* [Qwen tuning trials](TUNING.md) cover memory use and kernel experiments.
