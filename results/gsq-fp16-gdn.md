# Check FP16 GDN on the RX 7800 XT

I tested the Vulkan FP16 V32 route from llama.cpp `3f2351d` against the CPU reference. The fixtures used state width 128, 16 Q/K heads, 32 V heads and one sequence. At both 896 and 1024 tokens I checked regular prefill, prefill with a mild decay gate, replay of four pending tokens and replay with `keep` set.

| Vulkan route | Tests passed | Largest output NMSE | Largest state NMSE |
| --- | ---: | ---: | ---: |
| Scan | 8/8 | 2.95 × 10⁻¹⁴ | 1.44 × 10⁻¹⁴ |
| FP16 without scaling | 2/8 | 2.35 × 10⁻⁷ | 1.79 × 10⁻⁷ |
| FP16 with scaling | 8/8 | 9.03 × 10⁻¹³ | 2.22 × 10⁻¹² |

I kept the existing NMSE limit of 10⁻⁷ and checked the output and final state separately against the same limit. The FP16 shader stores the low parts of the operands at 1024 times their original scale. It applies the inverse scale to the FP32 cross products and to the low part of the solved delta before updating the recurrent state. Both regular and replay FP16 pipelines ran at both widths. The two `keep` cases used scan in all three runs.

I verified that production returned to the original router after the test. This run measured accuracy and dispatch, not speed or full-model fit.

## Check continuation and measure component time

I used the fixtures from llama.cpp `02a0ccb`. I added one-token and 895-token fallback cases. At the two prefill widths I passed the returned state to a one-token update and compared the prefill and the update separately with the CPU reference. Both scan and scaled FP16 passed 12 of 12 cases at 10⁻⁷. The highest output and state NMSE for the one-token updates were 7.12 × 10⁻¹⁴ and 4.29 × 10⁻¹⁴, respectively, in the FP16 arm.

I timed the same library without tracing in scan, FP16, FP16, scan order. The table gives the range across the two runs of each route.

| Tokens | Operation | Scan (µs/run) | Scaled FP16 (µs/run) |
| ---: | --- | ---: | ---: |
| 896 | Regular | 461.37–463.47 | 1003.41–1034.77 |
| 896 | Replay | 477.60–477.68 | 992.33–1013.73 |
| 1024 | Regular | 542.95–543.72 | 1146.63–1159.26 |
| 1024 | Replay | 535.56–544.40 | 1153.99–1159.24 |

FP16 took about 2.1 to 2.2 times as long as scan. I verified the restoration of the production router and did not proceed to a full-model trial.
