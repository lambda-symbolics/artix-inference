#!/bin/sh
# Switch the LRU router to the qualified routed IQ2 library.
set -eu
umask 077
: "${LLAMA_URL:?WireGuard origin}" "${TOOL_CLIENT:?ticket-roundtrip.pl}" "${TOOL_FIXTURE:?ticket request}"
src=${1:?path to the qualified libggml-vulkan.so.1}
b=/var/lib/llama/benchmarks
p=/etc/s6/config/llama-profiles
conf=/etc/s6/config/llama.conf
from=$p/router-lru-176128.conf
to=$p/router-lru-routed-176128.conf
old=/usr/local/lib/llama-rdna3-d4e7672
lib=/usr/local/lib/llama-rdna3-712bcab
cache=/usr/local/lib/llama-cache-692c855
m=qwen4-35b-a3b

exec 9>"$b/gpu.lock"
flock -n 9
d=$(mktemp -d "$b/deploy-routed.XXXXXXXX")
printf 'Evidence: %s\n' "$d"
printf '%s  %s\n' 7a966ff52fd7e1ef94ef94c528a418cfcc4d0007aadb6ef82dd0ec737b1e3442 "$src" | sha256sum -c -
cmp -s "$conf" "$from"
grep -Fq "LD_LIBRARY_PATH=$cache:$old " "$from"
test -r "$TOOL_CLIENT" && test -r "$TOOL_FIXTURE"

idle() {
    curl --noproxy '*' -fsS --max-time 5 "$LLAMA_URL/metrics?model=$m&autoload=false" >"$d/metrics" &&
        awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{if($2!=0)exit 1;n++}END{if(n!=2)exit 1}' "$d/metrics"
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
    curl --noproxy '*' -fsS --max-time 5 "$LLAMA_URL/props?model=$1&autoload=false" |
        perl -MJSON::PP -0777 -ne '$p=decode_json($_);die unless $p->{default_generation_settings}{n_ctx}==176128 && $p->{total_slots}==1'
    worker=$(pgrep -u llama-svc -P "$(s6-svstat -o pid /run/service/llama-srv)" -x llama-server)
    grep -Fq "$2/libggml-vulkan.so.1" "/proc/$worker/maps"
    grep -Fq "$cache/libllama-server-impl.so" "/proc/$worker/maps"
    tr '\000' '\n' <"/proc/$worker/environ" >"$d/env-flags"
    for flag in 'MESA_VK_DEVICE_SELECT=1002:747e!' LLAMA_CACHE_RAM_RESERVE_MIB=4096 GGML_VK_TRY_EARLY_QSA=1 GGML_VK_TRY_INDEXER_BT32=1; do
        grep -Fxq "$flag" "$d/env-flags"
    done
    tr '\000' '\n' <"/proc/$worker/cmdline" | grep -Fxq 12288
}
rollback() {
    rc=$?
    trap - EXIT INT TERM HUP
    printf 'Restoring the previous LRU profile.\n' >&2
    s6 live stop -t 60000 llama-srv && activate "$from" && s6 live start -t 120000 llama-srv || exit 1
    for i in $(seq 1 60); do
        if idle 2>/dev/null; then check_worker "$m" "$old" || exit 1; exit "$rc"; fi
        sleep 1
    done
    exit 1
}

idle
install -d -m 755 "$lib"
if test -e "$lib/libggml-vulkan.so.1"; then cmp "$src" "$lib/libggml-vulkan.so.1"; else install -m 755 "$src" "$lib/libggml-vulkan.so.1"; fi
env LD_LIBRARY_PATH="$cache:$lib" ldd -r /usr/local/bin/llama-server >"$d/libs" 2>&1
if grep -E 'undefined symbol|not found' "$d/libs"; then exit 1; fi
grep -Fq "$lib/libggml-vulkan.so.1" "$d/libs"
grep -Fq "$cache/libllama-server-impl.so" "$d/libs"
sed "s|LD_LIBRARY_PATH=$cache:$old |LD_LIBRARY_PATH=$cache:$lib |" "$from" >"$d/routed.conf"
if test -e "$to"; then cmp "$d/routed.conf" "$to"; else install -m 644 "$d/routed.conf" "$to"; fi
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
trap - EXIT INT TERM HUP
printf 'Both 176,128-token aliases and the ticket round trip passed.\n'
