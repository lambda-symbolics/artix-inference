#!/bin/sh
# Measure single-token decode after untimed prefill. Run under the GPU lock.
set -eu
umask 077
export LC_ALL=C
out=${1:?private result directory}
depth=${2:?number of tokens to prefill}
mode=${3:-time}
model=${MODEL:-/var/lib/llama/models/Qwen4-35B-A3B-AD-IQ2_XS/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf}
lib=${VULKAN_LIB:-/usr/local/lib/llama-rdna3-712bcab}
case $depth in 4096|131072|172016) :;; *) exit 2;; esac
case $mode in
    time) set --; tokens=128;;
    profile) set -- GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1 GGML_VK_PERF_LOGGER_FREQUENCY=1; tokens=32;;
    *) exit 2;;
esac
if test "${TRACE_INDEXER_BT1:-0}" = 1; then
    set -- "$@" GGML_VK_TRACE_INDEXER_BT1=1
fi
if pgrep -u llama-svc -x llama-server; then
    exit 1
else
    test "$?" -eq 1
fi
mkdir "$out"
s6-setuidgid llama-svc test -r "$lib/libggml-vulkan.so.1"
s6-setuidgid llama-svc env LD_LIBRARY_PATH="$lib:/usr/local/lib" \
    ldd -r /usr/local/bin/llama-bench >"$out/loader.log"
grep -Fq "$lib/libggml-vulkan.so.1" "$out/loader.log"
if grep -E 'not found|undefined symbol' "$out/loader.log"; then exit 1; fi
card=
for pci in /sys/bus/pci/devices/*; do
    if test "$(cat "$pci/vendor")/$(cat "$pci/device")" = '0x1002/0x747e'; then
        test -z "$card"
        card=$pci
    fi
done
test -n "$card"
board=$(cat "$card/mem_info_vram_total")
bench=
cleanup() {
    if test -n "$bench"; then kill -TERM "$bench" 2>/dev/null || :; wait "$bench" || :; fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
cd /
timeout -k 10 360 s6-setuidgid llama-svc env -i PATH=/usr/local/bin:/usr/bin \
    LC_ALL=C MESA_VK_DEVICE_SELECT='1002:747e!' LD_LIBRARY_PATH="$lib:/usr/local/lib" \
    XDG_CACHE_HOME=/var/cache/llama HOME=/var/lib/llama/home \
    GGML_VK_TRY_SPARSE_PREFILL=1 GGML_VK_TRY_EARLY_QSA=1 GGML_VK_TRY_INDEXER_BT32=1 "$@" \
    GGML_VK_TRY_INDEXER_BT1="${INDEXER_BT1:-0}" GGML_VK_TRY_DENSE_K_F16="${TRY_DENSE_K_F16:-0}" \
    /usr/local/bin/llama-bench -m "$model" -dev Vulkan0 -ngl 99 -fa on -lm mmap -lzm on \
    -ot per_layer_token_embd=CPU -t 6 -b 512 -ub 512 -ctk q8_0 -ctv q8_0 \
    -p 0 -n "$tokens" -d "$depth" -r 1 --no-warmup --progress -v -o json \
    >"$out/benchmark.json" 2>"$out/vulkan.log" 9>&- &
bench=$!
while kill -0 "$bench" 2>/dev/null; do
    used=$(cat "$card/mem_info_vram_used")
    avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
    printf '%s %s\n' "$((board - used))" "$avail" >>"$out/resources"
    if test "$((board - used))" -lt 536870912 || test "$avail" -lt 3145728; then
        printf '%s\n' 'Resource floor crossed.' >"$out/abort"
        exit 1
    fi
    sleep .25
done
wait "$bench"
bench=
awk 'NR==1||$1<vr{vr=$1} NR==1||$2<ram{ram=$2} END{if(!NR)exit 1;print "min free VRAM bytes / min available KiB",vr,ram}' "$out/resources"
perl -MJSON::PP -e '
    my ($path, $depth, $tokens) = @ARGV;
    open my $f, "<", $path or die $!;
    my $rows = decode_json(do { local $/; <$f> });
    die "expected one decode timing\n" unless @$rows == 1;
    my $r = $rows->[0];
    die "wrong timed interval\n" unless $r->{n_depth} == $depth && $r->{n_prompt} == 0 && $r->{n_gen} == $tokens && $r->{avg_ts} > 0;
    print encode_json({map {$_ => $r->{$_}} qw(n_depth n_prompt n_gen avg_ts avg_ns)}), "\n";
' "$out/benchmark.json" "$depth" "$tokens"
if test "$mode" = profile; then
    awk '/llama-bench: benchmark .*generation run /{decode=1;next}
         decode && / x .* us = .* us/{name=$0; sub(/:.*/,"",name); elapsed=$0; sub(/^.* us = /,"",elapsed); sum[name]+=elapsed+0}
         END{for(name in sum)printf "%.2f\t%s\n",sum[name],name}' "$out/vulkan.log" | sort -nr >"$out/decode-gpu-us.tsv"
    test -s "$out/decode-gpu-us.tsv"
    head -15 "$out/decode-gpu-us.tsv"
fi
