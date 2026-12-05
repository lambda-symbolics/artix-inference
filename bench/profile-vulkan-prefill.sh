#!/bin/sh
# Run on an idle GPU with the model service stopped. Capture Vulkan operation timings.
set -eu
umask 077
if pgrep -x llama-server >/dev/null; then
    echo 'Stop the model service before profiling.' >&2
    exit 1
fi
model=${MODEL:-/var/lib/llama/models/Qwen4-35B-A3B-AD-IQ2_XS/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf}
out=$(mktemp -d "${TMPDIR:-/tmp}/qwen-vk-profile.XXXXXXXX")
printf 'Profile: %s\n' "$out"
# Compare bucket totals, not instrumented throughput, with this logger enabled.
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000 \
    timeout -k 10s 240s /usr/local/bin/llama-bench -m "$model" -dev Vulkan0 \
      -ngl 99 -fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU \
      -t 6 -b 512 -ub 512 -ctk q8_0 -ctv q8_0 \
      -p "${N_PROMPT:-32768}" -n 0 -r 1 --no-warmup -o json \
      >"$out/benchmark.json" 2>"$out/vulkan.log"
# Operation names include shape or fusion details. Sum the logged GPU microseconds by family.
awk '/^Vulkan Timings:/{inside=1; next} inside && / x .* us = .* us/{name=$0; sub(/:.*/,"",name); sub(/[( ].*/,"",name); t=$0;sub(/^.* us = /,"",t); if(name!="")sum[name]+=t+0} END{for(name in sum)printf "%.0f\t%s\n",sum[name],name}' "$out/vulkan.log" | sort -nr >"$out/gpu-us.tsv"
test -s "$out/gpu-us.tsv"
head -20 "$out/gpu-us.tsv"
