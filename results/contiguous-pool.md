# Compare contiguous pooled keys on Vulkan

I compared the strided and contiguous Q8_0 inputs to the BT1 scorer on the RX 7800 XT. I used [llama.cpp `bef1cec`](https://github.com/lambda-symbolics/llama.cpp/commit/bef1cec) and copied the quantized blocks in representative order. I kept the query, mask and scoring math fixed.

All six cases produced bitwise equal GPU scores and identical selected sets across gather, strided and contiguous inputs. The largest score NMSE against the FP32 CPU reference was 1.03e-7. The shuffled 43,009-key case differed from the CPU top-k set by one exchanged pair near the cutoff. The other five sets matched exactly.

| Layers | Pooled keys per layer | Strided (µs/layer) | Contiguous (µs/layer) | Time reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 43,008 | 154.720 | 137.480 | 11.1% |
| 16 | 43,008 | 90.692 | 78.010 | 14.0% |

I alternated the order of the layouts and took the median of 31 samples per layout. The 16 layers use separate buffer ranges, and the contiguous keys alone occupy 89.25 MiB. The measurement excludes packing and cache maintenance. It does not measure model decode throughput or VRAM savings.

The next test is a model sidecar that derives the contiguous plane from the current cache. Check the representative mapping after partial pools, sequence edits and state restore before removing the old pooled columns. I restored the production router without changing the model cache layout.