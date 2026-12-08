# Build the Majorana-1 GGUF

I used the [Majorana-1 snapshot at `286650951c52`](https://huggingface.co/SyzygyResearch/Majorana-1/tree/286650951c520d657809d1893a1bcf5b47047413) and llama.cpp `cda4d15`. Run `fetch-majorana.sh` on the inference host if it can reach Hugging Face directly. Check that the host has enough free RAM and disk space before running `prepare-majorana.sh` there. I used CPU Torch 2.11.0, Transformers 4.57.6 and safetensors 0.8.0. I built `llama-quantize` from the same llama.cpp revision with the CPU backend.

I ran the upstream decoder with `--no-base`, so the conversion excludes the optional vision and MTP weights. The decoder wrote 28,444,573,432 bytes of safetensors. The F16 GGUF occupied 52,226,509,344 bytes. I quantized it to Q2_K without an importance matrix. The final GGUF is 10,863,738,528 bytes. Its SHA-256 is `7598094af4bc1e9e4b1ef9ddf76cbf9f2b466035eeaba04dddd6665855c9da41`. The quantizer reported 3.3300 bits per weight and used fallback types for 24 of 704 tensors. The upstream packed format and the local Q2_K use different quantization, so the upstream benchmark scores do not describe the GGUF.

## Compare cold prefill with Inkling

I used the RX 7800 XT with Vulkan `cda4d15` and server cache `692c855`. Both aliases used one 176,128-token slot, six threads, batch 512, microbatch 128, Q8_0 K, Q4_0 V and a 512-token reasoning cap. I sent the same synthetic retrieval task to each alias. I disabled prompt reuse and checked that the cached token count was zero.

| Uncached prompt | Inkling prefill | Majorana prefill | Inkling HTTP | Majorana HTTP |
| ---: | ---: | ---: | ---: | ---: |
| 32,825 tokens | 54.917 s | 52.554 s | 57.487 s | 54.231 s |
| 172,063 tokens | 467.314 s | 450.621 s | 471.899 s | 454.381 s |

Majorana took 4.3% less prefill time at 32,825 tokens and 3.6% less at 172,063 tokens in this run. Both aliases returned the expected word at both lengths and passed the exact ticket tool round trip. Across model switches and requests, the minimum sampled free VRAM was 975.2 MiB. The lowest MemAvailable samples for the Inkling and Majorana arms were 9.574 GiB and 9.536 GiB, respectively.

I verified one 176,128-token slot for all three aliases and registered `majorana-1` in Autolith. Qwen was loaded at the end of the run.
