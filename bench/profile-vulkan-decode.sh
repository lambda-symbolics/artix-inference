#!/bin/sh
# Measure single-token decode after untimed prefill of synthetic token IDs.
set -eu
umask 077
export LC_ALL=C
out=${1:?private result directory}
depth=${2:?number of tokens to prefill}
mode=${3:-time}
model=${MODEL:-/var/lib/llama/models/Qwen4-35B-A3B-AD-IQ2_XS/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf}
lib=${VULKAN_LIB:-/usr/local/lib/llama-rdna3-712bcab}
bench_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case ${GSQ:-0} in
    0) width=512; ram_floor=3145728 ;;
    1) width=896; ram_floor=4194304
       model=${MODEL:-/var/lib/llama/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}
       lib=${VULKAN_LIB:-/usr/local/lib/llama-rdna3-cda4d15}
       test "$depth" = 172016 ;;
    *) exit 2 ;;
esac
case $depth in 4096|131072|172016) :;; *) exit 2;; esac
case $mode in
    time) set --; tokens=128;;
    profile) set -- GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1 GGML_VK_PERF_LOGGER_FREQUENCY=1; tokens=32;;
    *) exit 2;;
esac
if test "${TRACE_INDEXER_BT1:-0}" = 1; then
    set -- "$@" GGML_VK_TRACE_INDEXER_BT1=1
fi
if test "${GSQ:-0}" = 1; then
    set -- "$@" GGML_VK_TRY_INDEXER_POOL_CELLS=1 GGML_VK_TRY_INDEXER_BT1=1 GGML_VK_TRY_DENSE_K_F16=1 \
        GGML_VK_TRY_POOL_TOPK_RADIX=1 GGML_VK_TRY_HC_UP_F16=1 GGML_VK_TRY_GSQ_ROUTED_F16=1 GGML_VK_TRY_GSQ_DENSE_896_F16=1
    if test "$mode" = profile; then set -- "$@" GGML_VK_TRACE_INDEXER_BT1=1; fi
else
    set -- "$@" GGML_VK_TRY_INDEXER_BT1="${INDEXER_BT1:-0}" GGML_VK_TRY_DENSE_K_F16="${TRY_DENSE_K_F16:-0}"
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
    /usr/local/bin/llama-bench -m "$model" -dev Vulkan0 -ngl 99 -fa on -lm mmap -lzm on \
    -ot per_layer_token_embd=CPU -t 6 -b "$width" -ub "$width" -ctk q8_0 -ctv q8_0 \
    -p 0 -n "$tokens" -d "$depth" -r 1 --no-warmup --progress -v -o json \
    >"$out/benchmark.json" 2>"$out/vulkan.log" 9>&- &
bench=$!
worker=
map_deadline=$(($(date +%s) + 10))
while kill -0 "$bench" 2>/dev/null; do
    used=$(cat "$card/mem_info_vram_used")
    avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
    printf '%s %s\n' "$((board - used))" "$avail" >>"$out/resources"
    if test "$((board - used))" -lt 536870912 || test "$avail" -lt "$ram_floor"; then
        printf '%s\n' 'Resource floor crossed.' >"$out/abort"
        exit 1
    fi
    if test "${GSQ:-0}" = 1 && test -z "$worker"; then
        candidate=$(ps -u llama-svc -o pid=,comm= | awk '$2=="llama-bench"{n++;p=$1} END{if(n==1)print p}')
        if test -n "$candidate" && awk -v vk="$lib/libggml-vulkan.so.1" -v m="$model" \
            '$NF==vk{v=1} $NF==m{w=1} END{exit !(v&&w)}' "/proc/$candidate/maps" 2>/dev/null; then
            worker=$candidate
        elif test "$(date +%s)" -ge "$map_deadline"; then
            echo 'Could not verify the Vulkan library and GSQ model mappings.' >&2
            exit 1
        fi
    fi
    sleep .25
done
wait "$bench"
bench=
if test "${GSQ:-0}" = 1; then test -n "$worker"; fi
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
    awk '/llama-bench: benchmark .*: generation run /{decode++;next} decode==1{print} END{if(decode!=1)exit 1}' \
        "$out/vulkan.log" >"$out/decode.log"
    if test "${GSQ:-0}" = 1; then
        awk '/^ggml_vulkan: decode indexer pipeline=lightning_indexer_bt1_pooled_q8_0 K=q8_0 keys=[0-9]+ stride=[0-9]+ BT=1$/ {
            split($6, k, "="); split($7, s, "="); if (k[2] >= 32768 && s[2] > 0) {print; n++}
        } END{exit n!=1}' "$out/decode.log"
    fi
    awk -f "$bench_dir/sum-vulkan-prefill.awk" "$out/decode.log" >"$out/decode-gpu-us.unsorted"
    sort -nr "$out/decode-gpu-us.unsorted" >"$out/decode-gpu-us.tsv"
    head -15 "$out/decode-gpu-us.tsv"
fi
