#!/bin/sh
# Activate a qualified indexer build and check both router aliases.
set -eu
umask 077
: "${LLAMA_URL:?WireGuard origin}" "${TOOL_CLIENT:?ticket-roundtrip.pl}" "${TOOL_FIXTURE:?ticket request}"
src=${1:?path to the qualified libggml-vulkan.so.1}
variant=${2:-bt1}
case ${PLAN_ONLY:-0} in 0|1) :;; *) exit 2;; esac
b=/var/lib/llama/benchmarks
p=/etc/s6/config/llama-profiles
conf=/etc/s6/config/llama.conf
case $variant in
    bt1)
        from=$p/router-lru-dense-f16-176128.conf
        to=$p/router-lru-indexer-bt1-176128.conf
        old=/usr/local/lib/llama-rdna3-23527db
        lib=/usr/local/lib/llama-rdna3-2d4b4f7
        sha=76df3a388dd36edefdc404481ff7ff3b43d8ce3c7cf45f36330cd689a1cd9df1
        flag=GGML_VK_TRY_INDEXER_BT1=1
        ;;
    pooled)
        from=$p/router-lru-indexer-bt1-176128.conf
        to=$p/router-lru-indexer-pooled-176128.conf
        old=/usr/local/lib/llama-rdna3-2d4b4f7
        lib=/usr/local/lib/llama-rdna3-72017a5
        sha=26f16377e547856c6135332d1d4fa7f7620b2ca0b25588d216b418edf5894169
        flag=GGML_VK_TRY_INDEXER_POOL_CELLS=1
        ;;
    *) exit 2;;
esac
cache=/usr/local/lib/llama-cache-692c855
m=qwen4-35b-a3b

exec 9>"$b/gpu.lock"
flock -n 9
d=$(mktemp -d "$b/deploy-indexer-$variant.XXXXXXXX")
echo "$d"
printf '%s  %s\n' "$sha" "$src" | sha256sum -c -
cmp -s "$conf" "$from"
test -r "$TOOL_CLIENT" && test -r "$TOOL_FIXTURE"

idle() {
    curl --noproxy '*' -fsS --max-time 5 "$LLAMA_URL/metrics?model=$m&autoload=false" >"$d/metrics" &&
        awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{seen[$1]++;if($2!=0)bad=1}END{if(bad||seen["llamacpp:requests_processing"]!=1||seen["llamacpp:requests_deferred"]!=1)exit 1}' "$d/metrics"
}
activate() {
    install -m 644 "$1" "$conf.next" && mv -f "$conf.next" "$conf"
}
probe() {
    curl --noproxy '*' -fsS --max-time 120 -H 'Content-Type: application/json' \
        --data "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with just the word maple.\"}],\"temperature\":0,\"reasoning_effort\":\"low\",\"max_tokens\":192}" \
        "$LLAMA_URL/v1/chat/completions" >"$d/$1.reply"
    perl -MJSON::PP -0777 -ne '$c=decode_json($_)->{choices}[0];die unless $c->{finish_reason} eq "stop" && $c->{message}{content}=~/^\s*maple[.\s]*$/i' "$d/$1.reply"
}
check_worker() {
    curl --noproxy '*' -fsS --max-time 5 "$LLAMA_URL/props?model=$1&autoload=false" >"$d/props"
    perl -MJSON::PP -0777 -ne '$p=decode_json($_);die unless $p->{default_generation_settings}{n_ctx}==176128 && $p->{total_slots}==1' "$d/props"
    worker=$(pgrep -u llama-svc -P "$(s6-svstat -o pid /run/service/llama-srv)" -x llama-server)
    grep -Fq "$2/libggml-vulkan.so.1" "/proc/$worker/maps"
    grep -Fq "$cache/libllama-server-impl.so" "/proc/$worker/maps"
    tr '\000' '\n' <"/proc/$worker/environ" | grep -E '^(GGML_VK_TRY_[A-Z0-9_]+|MESA_VK_DEVICE_SELECT|LLAMA_CACHE_RAM_RESERVE_MIB)=' >"$d/worker.flags"
    for common_flag in 'MESA_VK_DEVICE_SELECT=1002:747e!' LLAMA_CACHE_RAM_RESERVE_MIB=4096 GGML_VK_TRY_SPARSE_PREFILL=1 GGML_VK_TRY_EARLY_QSA=1 GGML_VK_TRY_INDEXER_BT32=1 GGML_VK_TRY_DENSE_K_F16=1; do
        grep -Fxq "$common_flag" "$d/worker.flags"
    done
    if test "$variant" = pooled || test "$2" = "$lib"; then
        grep -Fxq GGML_VK_TRY_INDEXER_BT1=1 "$d/worker.flags"
    fi
    if test "$2" = "$lib"; then
        grep -Fxq "$flag" "$d/worker.flags"
    fi
    if test "$variant" != pooled || test "$2" != "$lib"; then
        if grep -q '^GGML_VK_TRY_INDEXER_POOL_CELLS=' "$d/worker.flags"; then return 1; fi
    fi
    tr '\000' '\n' <"/proc/$worker/cmdline" | grep -Fxq 12288
}
rollback() {
    rc=$?
    trap - EXIT INT TERM HUP
    printf 'Restoring %s.\n' "${from##*/}" >&2
    s6 live stop -t 60000 llama-srv && activate "$from" && s6 live start -t 120000 llama-srv || exit 1
    for i in $(seq 1 60); do
        if idle 2>/dev/null; then
            cmp -s "$conf" "$from"
            check_worker "$m" "$old"
            exit "$rc"
        fi
        sleep 1
    done
    exit 1
}

idle
check_worker "$m" "$old"
awk -v old="LD_LIBRARY_PATH=$cache:$old " -v new="LD_LIBRARY_PATH=$cache:$lib $flag " '
    index($0, old) {pos=index($0, old); $0=substr($0,1,pos-1) new substr($0,pos+length(old)); n++}
    {print}
    END{if(n!=1)exit 1}
' "$from" >"$d/candidate.conf"
if test "$variant" = pooled; then grep -Fq ' GGML_VK_TRY_INDEXER_BT1=1 ' "$d/candidate.conf"; fi
if test "${PLAN_ONLY:-0}" = 1; then
    printf 'Prepared %s.\n' "$d/candidate.conf"
    exit 0
fi
install -d -m 755 "$lib"
if test -e "$lib/libggml-vulkan.so.1"; then
    cmp "$src" "$lib/libggml-vulkan.so.1"
else
    install -m 644 "$src" "$lib/libggml-vulkan.so.1"
fi
s6-setuidgid llama-svc env LD_LIBRARY_PATH="$cache:$lib" ldd -r /usr/local/bin/llama-server >"$d/libs" 2>&1
if grep -E 'undefined symbol|not found' "$d/libs"; then exit 1; fi
grep -Fq "$lib/libggml-vulkan.so.1" "$d/libs"
grep -Fq "$cache/libllama-server-impl.so" "$d/libs"
if test -e "$to"; then cmp "$d/candidate.conf" "$to"; else install -m 644 "$d/candidate.conf" "$to"; fi
idle
trap rollback EXIT
trap 'exit 1' INT TERM HUP
s6 live stop -t 60000 llama-srv
activate "$to"
s6 live start -t 120000 llama-srv
for alias in "$m" inkling-2-mini "$m"; do
    probe "$alias"
    check_worker "$alias" "$lib"
done
(cd "$d"; timeout -k 5 60 perl "$TOOL_CLIENT" "$TOOL_FIXTURE" >ticket.json)
idle
wg_ip=${LLAMA_URL#http://}; wg_ip=${wg_ip%:8080}
ss -H -ltn 'sport = :8080' | awk -v wg="$wg_ip:8080" '$4==wg{n++;next} $4!="127.0.0.1:8080"&&$4!="[::1]:8080"{bad=1} END{if(bad||n!=1)exit 1}'
trap - EXIT INT TERM HUP
echo 'Both 176,128-token aliases and the ticket round trip passed.'
