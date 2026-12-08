# Test packed signs for routed IQ2_XXS

I compared llama.cpp `b81a7a0` with `9fc133f` on the RX 7800 XT. The change replaces four byte loads with two aligned halfword loads. I changed only the Vulkan library between arms.

I used `bench/routed-f16-check.cpp` at M=512, K=2048 and N=896 with eight selections from 256 experts per token. Both libraries ran the aligned subgroup IQ2_XXS pipeline with F16 and F32 activations. All 3,670,016 outputs were finite in each case. The relative RMS errors against the sampled CPU dot products were the same to the printed precision: 0.457% for balanced routing and 0.462% for skewed routing.

I timed the F16 route without tracing in control, packed, packed, control order. Each number is the median of 17 graph calls after three warmups.

| Arm | Balanced IQ2_XXS (ms) | Skewed IQ2_XXS (ms) | Balanced IQ3_S (ms) | Skewed IQ3_S (ms) |
| --- | ---: | ---: | ---: | ---: |
| Control 1 | 1.242 | 2.181 | 1.327 | 1.364 |
| Packed 1 | 2.145 | 2.158 | 2.277 | 2.328 |
| Packed 2 | 2.172 | 2.082 | 2.377 | 2.284 |
| Control 2 | 2.188 | 2.195 | 2.423 | 2.368 |

I included IQ3_S as a control because the patch does not change it. The variation in that control makes the small IQ2_XXS differences inconclusive. I restored production and did not run a full-model trial.