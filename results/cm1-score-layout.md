# Measure the wave64 CM1 score layout

I tested the [layout probe](../bench/cm1-score-layout.comp) on the RX 7800 XT with RADV Mesa 26.3.1 and glslc 2026.4. The probe stages F16 query rows through shared memory and loads F16 key columns from a buffer. It accumulates eight 16×16×16 matrix products into each of two F32 panels. I compared the scores read from shared memory and the scores read from the fragments against exact CPU results.

I ran two processes and four dispatches per process. Each dispatch checked four workgroups of four wave64 subgroups. The two processes reported the same layout. For both panels, lane `l` owned four elements. Slot `s` held the element at row `l / 16 + 4 * s` and column `l % 16`. The map covered all 256 elements per panel without duplicates.

The [Vulkan specification](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_cooperative_matrix.html) leaves the layout to the implementation. I used `coopMatGetCoordinateEXT` to check the coordinates on this driver. I did not change the attention shader or measure performance in this probe.

## Reproduce the layout check

Run this from the repository root on the test host. The fixture requires a Vulkan 1.3 toolchain with cooperative matrix maintenance1 support.

```sh
flock -n -o /var/lib/llama/benchmarks/gpu.lock /bin/sh -eu <<'SH'
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
glslc --target-env=vulkan1.3 -O bench/cm1-score-layout.comp -o "$work/probe.spv"
spirv-val --target-env vulkan1.3 "$work/probe.spv"
c++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers \
    bench/cm1-score-layout.cpp -lvulkan -o "$work/probe"
MESA_SHADER_CACHE_DISABLE=true "$work/probe" "$work/probe.spv"
SH
```