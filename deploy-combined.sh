#!/bin/sh
set -eu
umask 077
export LC_ALL=C
: "${LLAMA_URL:?Set the WireGuard origin}"
case $LLAMA_URL in http://*:8080) ;; *) exit 2 ;; esac
export LLAMA_URL
unset COUNT_BACKEND_SAMPLING
wg=${LLAMA_URL#http://}
action=${1:?Use deploy, rollback or verify}
case $action in
    deploy) test "$#" -eq 2; src=$2; : "${A:?Set the A request path}" "${B:?Set the B request path}" ;;
    rollback|verify) test "$#" -eq 1 ;;
    *) exit 2 ;;
esac
bench=$(CDPATH= cd -- "$(dirname -- "$0")/bench" && pwd)
b=/var/lib/llama/benchmarks
p=/etc/s6/config/llama-profiles
conf=/etc/s6/config/llama.conf
preset=$p/models-lru-176128.ini
from=$p/router-lru-radix-hc-176128.conf
to=$p/router-lru-gsq-combined-176128.conf
old=/usr/local/lib/llama-rdna3-c4e00d0
lib=/usr/local/lib/llama-rdna3-cda4d15
cache=/usr/local/lib/llama-cache-692c855
service=/run/service/llama-srv
qwen=qwen4-35b-a3b
ink=inkling-2-mini
qwen_model=/var/lib/llama/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
ink_model=/var/lib/llama/models/Inkling-2-Mini-Q3_K_M/Inkling-2-Mini-Q3_K_M.gguf
old_sha=7a505630d61193cfe0197d1f9d0f49ee1152385932b499db2a23dd69e1308a18
new_sha=d933024c681f596df69b3445c9aa14baa6795167b3a71c68720a6e131540417a
preset_sha=d9642bf9bd7e632fd908bfc4af2564509348bd8f6140bf702efe07ca48fe3c55
from_sha=c3f7fdafe19654916fb3ec8f548ca2fedc9ce1640af602c57029bf0183c848ee
to_sha=f0736eb0621517288a2b7c9e91548bd2a30b511ebac1705ef96ed60a78b89cc4

exec 9>"$b/gpu.lock"
flock -n 9
d=$(mktemp -d "$b/deploy-combined.XXXXXXXX")
printf 'Evidence: %s\n' "$d"
sampler=
next=
get() { curl -q --noproxy '*' -fsS --max-time 4 "$LLAMA_URL/$1" 9>&-; }
post() { curl -q --noproxy '*' -fsS --max-time "$1" -H 'Content-Type: application/json' --data "$2" "$LLAMA_URL/$3" 9>&-; }
sha() { printf '%s  %s\n' "$1" "$2" | sha256sum -c 9>&-; }
idle() {
    get "metrics?model=$1&autoload=false" >"$d/metrics" &&
    awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred" {n[$1]++; if ($2!="0") bad=1}
        END {exit (bad || n["llamacpp:requests_processing"]!=1 || n["llamacpp:requests_deferred"]!=1)}' "$d/metrics"
}
loaded_alias() {
    get 'v1/models?autoload=false' >"$d/models.json" &&
    loaded=$(perl -MJSON::PP -0777 -ne '
        my @all=@{decode_json($_)->{data}};
        die unless join(" ",sort map { $_->{id} } @all) eq "inkling-2-mini qwen4-35b-a3b";
        my @a=grep { $_->{status}{value} eq "loaded" } @all;
        die unless @a==1; print $a[0]{id};' "$d/models.json")
}
idle_loaded() { loaded_alias && idle "$loaded"; }
check_worker() {
    alias=$1; path=$2
    if test "$alias" = "$qwen"; then model=$qwen_model; batch=896; ub=896; budget=768; kv=q8_0
    else model=$ink_model; batch=512; ub=128; budget=512; kv=q4_0; fi
    get "props?model=$alias&autoload=false" >"$d/$alias.props" &&
    perl -MJSON::PP -0777 -ne 'my $j=decode_json($_); die unless $j->{default_generation_settings}{n_ctx}==176128 && $j->{total_slots}==1' "$d/$alias.props" &&
    worker=$(pgrep -u llama-svc -P "$(s6-svstat -o pid "$service")" -x llama-server) &&
    awk -v vk="$path/libggml-vulkan.so.1" -v cache="$cache/libllama-server-impl.so" -v model="$model" '
        $NF==vk{v=1} $NF==cache{c=1} $NF==model{m=1} END{exit !(v&&c&&m)}' "/proc/$worker/maps" &&
    tr '\000' '\n' <"/proc/$worker/cmdline" >"$d/$alias.args" &&
    awk -v b="$batch" -v u="$ub" -v r="$budget" -v v="$kv" '
        p=="--batch-size"{ba=$0} p=="--ubatch-size"{ub=$0} p=="--reasoning-budget"{rb=$0}
        p=="--cache-type-k"{kk=$0} p=="--cache-type-v"{vv=$0} p=="--cache-ram"{ram=$0}
        p=="--fit"{fit=$0} p=="--threads"{threads=$0} p=="--slot-prompt-similarity"{sim=$0} {p=$0}
        END{exit !(ba==b&&ub==u&&rb==r&&kk=="q8_0"&&vv==v&&fit=="off"&&ram==12288&&threads==6&&(r!=768||sim==0.90))}' "$d/$alias.args" &&
    tr '\000' '\n' <"/proc/$worker/environ" | awk -v test_build="$([ "$path" = "$lib" ] && echo 1 || echo 0)" '
        {seen[$0]++; if ($0 ~ /^GGML_VK_TRY_GSQ_(ROUTED_F16|DENSE_896_F16)=/) flags++}
        /^(LLAMA_TRY_COMPACT_QSA|GGML_VK_TRY_(QWEN_)?IQ2_MMID_BN16)=/{other++}
        END {exit !(seen["GGML_VK_TRY_SPARSE_PREFILL=1"]==1 && seen["GGML_VK_TRY_EARLY_QSA=1"]==1 &&
            seen["GGML_VK_TRY_INDEXER_BT32=1"]==1 && seen["GGML_VK_TRY_INDEXER_BT1=1"]==1 &&
            seen["GGML_VK_TRY_INDEXER_POOL_CELLS=1"]==1 && seen["GGML_VK_TRY_DENSE_K_F16=1"]==1 &&
            seen["GGML_VK_TRY_POOL_TOPK_RADIX=1"]==1 && seen["GGML_VK_TRY_HC_UP_F16=1"]==1 &&
            seen["LLAMA_CACHE_RAM_RESERVE_MIB=4096"]==1 && !other && flags==2*test_build &&
            seen["GGML_VK_TRY_GSQ_ROUTED_F16=1"]==test_build && seen["GGML_VK_TRY_GSQ_DENSE_896_F16=1"]==test_build)}'
}
ready() {
    wait_alias=$1; wait_lib=$2
    end=$(($(date +%s)+100))
    while test "$(date +%s)" -lt "$end"; do
        if idle "$wait_alias" 2>/dev/null; then check_worker "$wait_alias" "$wait_lib"; return $?; fi
        sleep 1
    done
    return 1
}
listener() {
    ss -H -ltn 'sport = :8080' | awk -v wg="$wg" '$4==wg{n++;next} $4!="127.0.0.1:8080" && $4!="[::1]:8080"{bad=1} END{exit (bad||n!=1)}'
}
activate() {
    next=$(mktemp "${conf}.XXXXXXXX") &&
    install -m 644 "$1" "$next" && mv -fT "$next" "$conf" && next=
}
stop_service() {
    idle_loaded || return 1
    s6 live stop -t 60000 llama-srv 9>&- || return 1
    for i in $(seq 1 40); do
        if ! pgrep -u llama-svc -x llama-server >/dev/null; then return 0; fi
        sleep 1
    done
    echo 'A llama-svc process is still running.' >&2
    return 1
}
stop_sampler() {
    if test -n "$sampler"; then kill "$sampler" 2>/dev/null || :; wait "$sampler" 2>/dev/null || :; sampler=; fi
}
restore() {
    rc=$?
    trap - EXIT INT TERM HUP
    stop_sampler
    if test -n "$next"; then rm -f -- "$next"; fi
    if test "$rc" -eq 0; then rc=1; fi
    if cmp -s "$conf" "$d/before.conf" && listener && loaded_alias && check_worker "$loaded" "$previous_lib"; then
        echo 'The previous profile is still live.' >&2
        exit "$rc"
    fi
    echo 'Verification failed. Restoring the previous router profile.' >&2
    if test "$(s6-svstat -o up "$service")" = true; then
        end=$(($(date +%s)+35))
        until idle_loaded 2>/dev/null; do
            if test "$(date +%s)" -ge "$end"; then break; fi
            sleep 1
        done
        if ! stop_service; then
            activate "$d/before.conf" && echo 'Restored the file for the next start. I could not verify a live rollback.' >&2
            exit 1
        fi
    elif pgrep -u llama-svc -x llama-server >/dev/null; then
        activate "$d/before.conf" && echo 'Restored the file for the next start. A llama-svc process is still running.' >&2
        exit 1
    fi
    activate "$d/before.conf" && s6 live start -t 120000 llama-srv 9>&- &&
        ready "$qwen" "$previous_lib" && listener && cmp -s "$conf" "$d/before.conf" || exit 1
    echo 'Verified the restored worker.' >&2
    exit "$rc"
}

sha "$from_sha" "$from"
sha "$preset_sha" "$preset"
sha "$old_sha" "$old/libggml-vulkan.so.1"
sha 621f74a1018c54c5c1c7eac59e2bde7ae540641c5c2de3bc59ddc84f359515a1 "$cache/libllama-server-impl.so"
awk -v old="LD_LIBRARY_PATH=$cache:$old " -v new="LD_LIBRARY_PATH=$cache:$lib GGML_VK_TRY_GSQ_ROUTED_F16=1 GGML_VK_TRY_GSQ_DENSE_896_F16=1 " '
    /^ENVIRONMENT=/ && (i=index($0, old)) { $0=substr($0,1,i-1) new substr($0,i+length(old)); n++ }
    {print} END{exit (n!=1)}' "$from" >"$d/candidate.conf"
sha "$to_sha" "$d/candidate.conf"
if test "$action" = deploy; then
    cmp "$conf" "$from"
    previous_lib=$old; target=$to; target_lib=$lib
    sha "$new_sha" "$src"
    sha 85b86e2f1afb3fc19276642564f4d0e8150e772953b92daab2722265d8a24c77 "$A"
    sha f00cdb5d9cc2f0174f592cadf54c8f1593ab5886a88e51c856e2053bad2d37a7 "$B"
    sha 2625ef62772e55c73ea7a1a57d9b3ae2e352d08060bb1a421219cfff4c2e7352 "$bench/full-window.pl"
    sha 41d7e1c8818723f6f9d9d85a6be5f31f2e97ab428542b5efe6f375fbeb133de1 "$bench/ticket-roundtrip.pl"
    sha 1a5d9fd8583448dc76e241e370fb1c5231a4dcf21cca57c24ba8308c8e379833 "$bench/qwen-low-tool.request.json"
    sha 0c8ab81958b024afe02bb01ed1e49a95f033d8e2765c494fb724a7f54393482f "$bench/check-full-window.pl"
    perl -c "$bench/full-window.pl" 9>&-
    perl -c "$bench/ticket-roundtrip.pl" 9>&-
    perl -c "$bench/check-full-window.pl" 9>&-
    install -d -m 755 "$lib"
    if test -e "$lib/libggml-vulkan.so.1"; then cmp "$src" "$lib/libggml-vulkan.so.1"
    else install -m 755 "$src" "$lib/libggml-vulkan.so.1"; fi
    sha "$new_sha" "$lib/libggml-vulkan.so.1"
    s6-setuidgid llama-svc env LD_LIBRARY_PATH="$cache:$lib" ldd -r /usr/local/bin/llama-server >"$d/ldd" 2>&1 9>&-
    awk -v v="$lib/libggml-vulkan.so.1" -v c="$cache/libllama-server-impl.so" '
        /not found|undefined symbol/{bad=1} $3==v{a++} $3==c{b++} END{exit (bad||a!=1||b!=1)}' "$d/ldd"
    if test -e "$to"; then cmp "$d/candidate.conf" "$to"; else install -m 644 "$d/candidate.conf" "$to"; fi
    card=
    for pci in /sys/bus/pci/devices/*; do
        if test "$(cat "$pci/vendor")/$(cat "$pci/device")" = '0x1002/0x747e'; then test -z "$card"; card=$pci; fi
    done
    test -n "$card"
    board=$(cat "$card/mem_info_vram_total")
else
    cmp "$conf" "$to"
    cmp "$d/candidate.conf" "$to"
    sha "$new_sha" "$lib/libggml-vulkan.so.1"
    previous_lib=$lib; target=$from; target_lib=$old
fi
listener
loaded_alias
check_worker "$loaded" "$previous_lib"
if test "$action" = verify; then
    printf 'Verified the live %s profile and %s worker.\n' "${to##*/}" "$loaded"
    exit 0
fi
cp "$conf" "$d/before.conf"
trap restore EXIT
trap 'exit 1' INT TERM HUP
stop_service
activate "$target"
s6 live start -t 120000 llama-srv 9>&-
ready "$qwen" "$target_lib"

if test "$action" = deploy; then
    idle "$qwen"
    post 120 '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Reply with just the word maple."}],"temperature":0,"reasoning_effort":"low","max_tokens":192}' v1/chat/completions >"$d/inkling.probe"
    perl -MJSON::PP -0777 -ne 'my $c=decode_json($_)->{choices}[0]; die unless $c->{finish_reason} eq "stop" && $c->{message}{content}=~/^\s*maple[.\s]*$/i' "$d/inkling.probe"
    check_worker "$ink" "$lib"
    echo 'Verified Inkling completion and mapped libraries.'
    idle "$ink"
    post 120 '{"model":"qwen4-35b-a3b"}' models/load >"$d/load.json"
    perl -MJSON::PP -0777 -ne 'die unless decode_json($_)->{success}' "$d/load.json"
    ready "$qwen" "$lib"
    (
        while :; do
            used=$(cat "$card/mem_info_vram_used")
            avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
            printf '%s %s\n' "$((board-used))" "$avail"
            if test "$((board-used))" -lt 536870912 || test "$avail" -lt 4194304; then
                touch "$d/abort"
                exit 1
            fi
            sleep .25
        done
    ) >"$d/resources" 9>&- & sampler=$!
    (cd "$d"; timeout -k 5 650 perl "$bench/full-window.pl" "$A" "$B" >results.jsonl) 9>&-
    test ! -e "$d/abort"
    (cd "$d"; timeout -k 5 60 perl "$bench/ticket-roundtrip.pl" "$bench/qwen-low-tool.request.json" >tool.json) 9>&-
    stop_sampler
    perl "$bench/check-full-window.pl" "$d" 9>&-
    awk 'NR==1||$1<v{v=$1} NR==1||$2<r{r=$2} END{if(!NR||v<536870912||r<4194304)exit 1; printf "Minimum free VRAM: %.3f MiB. Minimum MemAvailable: %.3f GiB. Samples: %d.\n",v/1048576,r/1048576,NR}' "$d/resources"
    perl -MJSON::PP -ne 'my $r=decode_json($_); if ($r->{id} eq "A1") {printf "Cold prefill: %.6f s. Cold request: %.6f s.\n",$r->{timings}{prompt_ms}/1000,$r->{wall_s}; die "The cold prefill or request took at least 100 seconds.\n" unless $r->{timings}{prompt_ms}<100000 && $r->{wall_s}<100}' "$d/results.jsonl"
fi
listener
ready "$qwen" "$target_lib"
cmp "$conf" "$target"
sha "$preset_sha" "$preset"
trap - EXIT INT TERM HUP
printf 'Verified the live %s profile.\n' "${target##*/}"
