# Compare Majorana prefill at microbatch 128 and 256

I ran Majorana-1 Q2_K on the RX 7800 XT with Vulkan `b81a7a0` and server cache `692c855`. Each arm used a fresh worker, one 176,128-token slot, batch 512, six threads, Q8_0 K, Q4_0 V and a 512-token reasoning budget. I ran the same exact ticket round trip before timing each arm. The synthetic retrieval started with zero cached tokens in all four arms.

| Arm | Microbatch | Engine prefill for 32,825 tokens (s) | HTTP (s) | Minimum free VRAM (MiB) | Minimum MemAvailable (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 128 | 51.729 | 53.399 | 3,449.500 | 13.302 |
| B1 | 256 | 42.282 | 44.119 | 3,274.410 | 13.180 |
| B2 | 256 | 42.250 | 44.084 | 3,274.410 | 13.173 |
| A2 | 128 | 51.884 | 53.552 | 3,449.500 | 13.267 |

Both 256 runs took less prefill time than both 128 runs. The mean fell from 51.806 s to 42.266 s, a reduction of 18.42%. The lowest free VRAM sample fell by 175.090 MiB. The four retrievals returned the expected answer and all four tickets passed.

I restored and verified the original service with microbatch 128. This test qualifies microbatch 256 for a full-window comparison. It does not measure decode at a fixed generation length.

## Compare at 172,063 tokens

I ran one fresh worker per width at the same settings. Both arms processed 172,063 uncached tokens, returned the expected answer and passed the ticket round trip. I measured decode separately with 128 copies of the same forced token. Both decode requests reused 172,059 prompt tokens and processed four new prompt tokens.

| Microbatch | Engine prefill (s) | Retrieval HTTP (s) | Fixed decode (tokens/s) | Minimum free VRAM (MiB) | Minimum MemAvailable (GiB) | Resource samples |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 440.197 | 443.636 | 40.784 | 3,449.496 | 13.216 | 1,800 |
| 256 | 383.553 | 387.218 | 40.725 | 3,274.410 | 13.082 | 1,576 |

Microbatch 256 took 56.644 s less engine prefill time, a reduction of 12.87%. Fixed decode throughput was 0.14% lower. Both measurements passed the gates of at least 10% less prefill time and at most 5% lower fixed decode throughput. The lowest free VRAM sample fell by 175.086 MiB. Both arms exceeded the floors of 512 MiB of free VRAM and 4 GiB of MemAvailable.

I verified that production had restarted with the prior Majorana alias, profile, libraries, flags and listener. I did not deploy microbatch 256.
