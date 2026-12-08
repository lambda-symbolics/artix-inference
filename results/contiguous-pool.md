# Compare contiguous pooled keys on Vulkan

I compared the strided and contiguous Q8_0 inputs to the BT1 scorer on the RX 7800 XT. I used [llama.cpp `bef1cec`](https://github.com/lambda-symbolics/llama.cpp/commit/bef1cec) and copied the quantized blocks in representative order. I kept the query, mask and scoring math fixed.

All six cases produced bitwise equal GPU scores and identical selected sets across gather, strided and contiguous inputs. The largest score NMSE against the FP32 CPU reference was 1.03e-7. The shuffled 43,009-key case differed from the CPU top-k set by one exchanged pair near the cutoff. The other five sets matched exactly.

| Layers | Pooled keys per layer | Strided (µs/layer) | Contiguous (µs/layer) | Time reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 43,008 | 154.720 | 137.480 | 11.1% |
| 16 | 43,008 | 90.692 | 78.010 | 14.0% |

I alternated the order of the layouts and took the median of 31 samples per layout. The 16 layers use separate buffer ranges, and the contiguous keys alone occupy 89.25 MiB. The measurement excludes packing and cache maintenance. It does not measure model decode throughput or VRAM savings.

I tested the direct Q8_0 backend path in [llama.cpp `e86b364`](https://github.com/lambda-symbolics/llama.cpp/commit/e86b364) on the RX 7800 XT. I compared 24 cases against the CPU reference with BT1 off and repeated them with BT1 on. Both runs passed. They covered F32 and Q8_0, 63 to 43,009 keys, and single, shared and per-stream masks. At 43,009 Q8_0 keys I verified a direct BT1 dispatch with the flag enabled and the BT8 fallback with the flag disabled. I did not stop production for these tests.

The next test is a model sidecar that derives the contiguous plane from the current cache. Check the representative mapping after partial pools, sequence edits and state restore before removing the old pooled columns. I restored the production router without changing the model cache layout.