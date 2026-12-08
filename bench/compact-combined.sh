#!/bin/sh
set -eu
umask 077
export LC_ALL=C
unset COUNT_BACKEND_SAMPLING
bench=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
stack=${1:?Set the candidate build/bin path}
: "${LLAMA_URL:?Set the WireGuard origin}" "${A:?Set the A fixture path}" "${B:?Set the B fixture path}"
: "${MANIFEST:?Set the candidate SHA256 manifest}"
suite=${2:-pair}
case $suite in pair|wide|mtp) ;; *) exit 2 ;; esac
root=/var/lib/llama/benchmarks
profile=/etc/s6/config/llama-profiles/router-lru-gsq-combined-176128.conf
conf=/etc/s6/config/llama.conf
service=/run/service/llama-srv
alias=qwen4-35b-a3b
model=/var/lib/llama/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
cache=/usr/local/lib/llama-cache-692c855
live_vk=/usr/local/lib/llama-rdna3-cda4d15/libggml-vulkan.so.1
port=18741
trial=http://127.0.0.1:$port
card=
srv=
sampler=
stopped=0
exec 9>"$root/gpu.lock"
flock -n 9
d=$(mktemp -d "$root/compact-combined.XXXXXXXX")
printf 'Evidence: %s\n' "$d"

get() { curl -q --noproxy '*' -fsS --max-time 4 "$1" 9>&-; }
sha() { printf '%s  %s\n' "$1" "$2" | sha256sum -c 9>&-; }
idle() {
    get "$1/metrics?model=$alias&autoload=false" >"$d/metrics" &&
    awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred" {n[$1]++; bad=bad||$2!="0"}
         END{exit (bad || n["llamacpp:requests_processing"]!=1 || n["llamacpp:requests_deferred"]!=1)}' "$d/metrics"
}
worker() {
    pid=$(pgrep -u llama-svc -P "$(s6-svstat -o pid "$service")" -x llama-server) &&
    awk -v vk="$live_vk" -v cache="$cache/libllama-server-impl.so" -v model="$model" '
        $NF==vk{v=1} $NF==cache{c=1} $NF==model{m=1} END{exit !(v&&c&&m)}' "/proc/$pid/maps"
}
live() {
    cmp -s "$conf" "$profile" && worker &&
    get "$LLAMA_URL/props?model=$alias&autoload=false" | perl -MJSON::PP -0777 -ne '
        my $j=decode_json($_); die unless $j->{total_slots}==1 && $j->{default_generation_settings}{n_ctx}==176128; $ok=1; END{exit !$ok}' &&
    ss -H -ltn 'sport = :8080' | awk -v wg="${LLAMA_URL#http://}" '$4==wg{n++;next} $4!="127.0.0.1:8080" && $4!="[::1]:8080"{bad=1} END{exit (bad||n!=1)}'
}
stop_child() {
    kill -TERM "$1" 2>/dev/null || :
    for i in $(seq 1 50); do kill -0 "$1" 2>/dev/null || break; sleep .1; done
    if kill -0 "$1" 2>/dev/null; then kill -KILL "$1"; fi
    wait "$1" 2>/dev/null || :
}
clean() {
    rc=$?
    trap - EXIT INT TERM HUP
    if test -n "$sampler"; then stop_child "$sampler"; fi
    if test -n "$srv"; then stop_child "$srv"; fi
    if test "$stopped" = 1; then
        s6 live start -t 120000 llama-srv 9>&- || exit 1
        for i in $(seq 1 90); do
            if live 2>/dev/null; then echo 'Verified the restored production worker.'; exit "$rc"; fi
            sleep 1
        done
        exit 1
    fi
    exit "$rc"
}

sha f0736eb0621517288a2b7c9e91548bd2a30b511ebac1705ef96ed60a78b89cc4 "$profile"
sha d9642bf9bd7e632fd908bfc4af2564509348bd8f6140bf702efe07ca48fe3c55 /etc/s6/config/llama-profiles/models-lru-176128.ini
sha 621f74a1018c54c5c1c7eac59e2bde7ae540641c5c2de3bc59ddc84f359515a1 "$cache/libllama-server-impl.so"
sha 85b86e2f1afb3fc19276642564f4d0e8150e772953b92daab2722265d8a24c77 "$A"
sha f00cdb5d9cc2f0174f592cadf54c8f1593ab5886a88e51c856e2053bad2d37a7 "$B"
sha 2625ef62772e55c73ea7a1a57d9b3ae2e352d08060bb1a421219cfff4c2e7352 "$bench/full-window.pl"
sha 41d7e1c8818723f6f9d9d85a6be5f31f2e97ab428542b5efe6f375fbeb133de1 "$bench/ticket-roundtrip.pl"
sha 1a5d9fd8583448dc76e241e370fb1c5231a4dcf21cca57c24ba8308c8e379833 "$bench/qwen-low-tool.request.json"
sha 0c8ab81958b024afe02bb01ed1e49a95f033d8e2765c494fb724a7f54393482f "$bench/check-full-window.pl"
sha256sum -c "$MANIFEST" 9>&-
for pci in /sys/bus/pci/devices/*; do
    if test "$(cat "$pci/vendor")/$(cat "$pci/device")" = '0x1002/0x747e'; then test -z "$card"; card=$pci; fi
done
test -n "$card"
board=$(cat "$card/mem_info_vram_total")
test -z "$(ss -H -ltn "sport = :$port")"
s6-setuidgid llama-svc env LD_LIBRARY_PATH="$cache:$stack" ldd -r /usr/local/bin/llama-server >"$d/ldd" 2>&1 9>&-
awk -v v="$stack/libggml-vulkan.so.1" -v l="$stack/libllama.so.1" -v c="$cache/libllama-server-impl.so" '
    /not found|undefined symbol/{bad=1} $3==v{a++} $3==l{b++} $3==c{cc++} END{exit (bad||a!=1||b!=1||cc!=1)}' "$d/ldd"
trial_env() {
    exec s6-setuidgid llama-svc env -i PATH=/usr/local/bin:/usr/bin HOME=/var/lib/llama/home XDG_CACHE_HOME=/var/cache/llama LC_ALL=C \
        MESA_VK_DEVICE_SELECT='1002:747e!' LD_LIBRARY_PATH="$cache:$stack" LLAMA_CACHE_RAM_RESERVE_MIB=4096 \
        GGML_VK_TRY_SPARSE_PREFILL=1 GGML_VK_TRY_EARLY_QSA=1 GGML_VK_TRY_INDEXER_BT32=1 GGML_VK_TRY_INDEXER_BT1=1 GGML_VK_TRY_INDEXER_POOL_CELLS=1 \
        GGML_VK_TRY_DENSE_K_F16=1 GGML_VK_TRY_POOL_TOPK_RADIX=1 GGML_VK_TRY_HC_UP_F16=1 GGML_VK_TRY_GSQ_ROUTED_F16=1 GGML_VK_TRY_GSQ_DENSE_896_F16=1 "$@"
}
fit() {
    width=$1
    set -- --device Vulkan0 -m "$model" -c 176128 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -b "$width" -ub "$width" -t 6 -tb 6
    if test "$suite" = mtp; then
        estim=$(dirname -- "$MANIFEST")/retry/mtp-fit
        test -x "$estim"
        (trial_env LLAMA_TRY_COMPACT_QSA=1 timeout -k 5 120 "$estim" "$@" -np 1 --fit off \
            --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-ubatch 512) >"$d/fit-$width.log" 2>&1 9>&-
        mib=$(awk -F= '$1=="combined_bytes"&&$2>0{n++;v=int(($2+1048575)/1048576)} END{if(n!=1)exit 1;print v}' "$d/fit-$width.log")
    else
        (trial_env LLAMA_TRY_COMPACT_QSA=1 timeout -k 5 120 "$stack/llama-fit-params" -fitp on "$@") >"$d/fit-$width.log" 2>&1 9>&-
        mib=$(awk '$1=="Vulkan0" && $2~/^[0-9]+$/ && $3~/^[0-9]+$/ && $4~/^[0-9]+$/{n++;v=$2+$3+$4} END{if(n!=1||v<=0)exit 1;print v}' "$d/fit-$width.log")
    fi
    printf '%s\n' "$mib" >"$d/fit-$width.mib"
    free=$((board/1048576-mib-767))
    printf '%s: planner %s MiB, projected free %s MiB after 767 MiB allowance.\n' "$width" "$mib" "$free"
    if test "$free" -ge 544; then : >"$d/fit-$width.ok"; fi
}
case $suite in
    wide) for width in 896 960 1024; do fit "$width"; done; test -f "$d/fit-896.ok" ;;
    mtp) fit 896; test -f "$d/fit-896.ok" || exit 3 ;;
esac
live
trap clean EXIT
trap 'exit 1' INT TERM HUP
get "$LLAMA_URL/v1/models?autoload=false" >"$d/models.json"
perl -MJSON::PP -0777 -ne 'my @a=grep { $_->{status}{value} eq "loaded" } @{decode_json($_)->{data}};
    die unless @a==1 && $a[0]{id} eq "qwen4-35b-a3b"' "$d/models.json" 9>&-
idle "$LLAMA_URL"
stopped=1
s6 live stop -t 60000 llama-srv 9>&-
for i in $(seq 1 40); do pgrep -u llama-svc -x llama-server >/dev/null || break; sleep 1; done
! pgrep -u llama-svc -x llama-server >/dev/null

for fixture in test-qsa-top-k-rows test-qsa-query-rows; do
    for backend in CPU Vulkan0; do
        MESA_VK_DEVICE_SELECT='1002:747e!' LD_LIBRARY_PATH="$stack" timeout -k 5 100 "$(dirname -- "$MANIFEST")/retry/$fixture" "$backend" >"$d/$fixture.$backend.log" 2>&1 9>&-
    done
done
printf '%s\n' 'The compact selection and attention fixtures passed on CPU and Vulkan.'

run() {
    name=$1; mode=$2; width=$3
    a=$d/$name
    mkdir "$a"
    set --
    case $mode in
        off) ;;
        on) set -- LLAMA_TRY_COMPACT_QSA=1 ;;
        trace) set -- LLAMA_TRY_COMPACT_QSA=1 GGML_VK_TRACE_QUERY_ROWS=1 GGML_VK_TRACE_GSQ_ROUTED_F16=1 GGML_VK_TRACE_GSQ_DENSE_896_F16=1 GGML_VK_TRACE_HC_UP=1 ;;
    esac
    set -- "$@" /usr/local/bin/llama-server -m "$model" --alias "$alias" --host 127.0.0.1 --port "$port" --no-webui --metrics -np 1 --fit off \
        --load-mode mmap --lazy-mode on -c 176128 --device Vulkan0 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU \
        -t 6 -tb 6 -b "$width" -ub "$width" --reasoning-budget 768 --cache-ram 12288 --slot-prompt-similarity 0.90 --ctx-checkpoints 32 --checkpoint-min-step 8192 \
        --temp 0.8 --top-p 0.95 --top-k 20 --presence-penalty 0.5 --repeat-penalty 1.0
    if test "$suite" = mtp; then
        set -- "$@" --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-ubatch 512
    fi
    (cd /; trial_env "$@") >"$a/server.log" 2>&1 9>&- & srv=$!
    (
        while :; do
            used=$(cat "$card/mem_info_vram_used")
            avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
            printf '%s %s\n' "$((board-used))" "$avail"
            if test "$((board-used))" -lt 536870912 || test "$avail" -lt 4194304; then
                touch "$a/abort"
                kill -TERM "$srv"
                exit 1
            fi
            sleep .25
        done
    ) >"$a/resources" 9>&- & sampler=$!
    i=0
    until get "$trial/health" >/dev/null 2>&1; do i=$((i+1)); kill -0 "$srv" && test "$i" -le 90 || return 1; sleep 1; done
    for lib in libggml-base.so.1 libggml-cpu.so.1 libggml-vulkan.so.1 libggml.so.1 libllama.so.1 libllama-common.so.1; do
        path=$(realpath "$stack/$lib")
        awk -v p="$path" '$NF==p{seen=1} END{exit !seen}' "/proc/$srv/maps"
    done
    awk -v c="$cache/libllama-server-impl.so" -v m="$model" '$NF==c{x=1} $NF==m{y=1} END{exit !(x&&y)}' "/proc/$srv/maps"
    (cd "$a"; LLAMA_URL=$trial timeout -k 5 650 perl "$bench/full-window.pl" "$A" "$B" >results.jsonl) 9>&-
    test ! -e "$a/abort"
    (cd "$a"; LLAMA_URL=$trial timeout -k 5 60 perl "$bench/ticket-roundtrip.pl" "$bench/qwen-low-tool.request.json" >tool.json) 9>&-
    stop_child "$sampler"; sampler=
    perl "$bench/check-full-window.pl" "$a" 9>&-
    test ! -e "$a/abort"
    if test "$suite" = mtp; then
        perl -MJSON::PP -ne 'my $j=decode_json($_); $p+=$j->{timings}{draft_n}//0; $a+=$j->{timings}{draft_n_accepted}//0; END { die "No draft acceptance\n" unless $a && $p >= $a; print "Accepted $a of $p draft tokens.\n" }' "$a/results.jsonl" 9>&-
    fi
    awk -v name="$name" 'NR==1||$1<v{v=$1} NR==1||$2<r{r=$2} END{if(!NR||v<536870912||r<4194304)exit 1; printf "%s: %.3f MiB free VRAM, %.3f GiB MemAvailable, %d samples.\n",name,v/1048576,r/1048576,NR}' "$a/resources"
    if test "$mode" = trace; then
        awk -v q="queries=$width" '/^Vulkan QSA rows:/{n++; if ($4~/^kv=17[0-9][0-9][0-9][0-9]$/&&$5==q)deep++} END{print "Compact dispatches, including at full width and depth:",n+0,deep+0;exit !deep}' "$a/server.log"
        if test "$width" -gt 896; then
            grep -q "^Vulkan pooled radix: queries=$width " "$a/server.log"
            grep -Eq "GSQ dense .* B=f16 .* n=$width " "$a/server.log"
            grep -Eq "GSQ routed .* B=f16 .* tokens=$width$" "$a/server.log"
            grep -Eq "HC up .* B=f16 .* n=$width " "$a/server.log"
        fi
    fi
    perl -MJSON::PP -ne 'my $j=decode_json($_); if ($j->{id} eq "A1") {printf "Cold prefill %.6f s, request %.6f s.\n",$j->{timings}{prompt_ms}/1000,$j->{wall_s}}' "$a/results.jsonl"
    idle "$trial"
    stop_child "$srv"; srv=
}

case $suite in
    pair) run route trace 896; run control off 896; run compact on 896 ;;
    wide)
        run compact-896 on 896
        baseline_free=$(awk 'NR==1||$1<v{v=$1} END{if(!NR)exit 1;print int(v/1048576)}' "$d/compact-896/resources")
        baseline_plan=$(cat "$d/fit-896.mib")
        for width in 960 1024; do
            plan=$(cat "$d/fit-$width.mib")
            # Apply the change in planned allocations to the measured control and leave 128 MiB for error.
            projected=$((baseline_free - (plan - baseline_plan) - 128))
            printf '%s: projected free VRAM based on the 896 sample and planner delta: %s MiB.\n' "$width" "$projected"
            if test -f "$d/fit-$width.ok" || test "$projected" -ge 544; then
                run "route-$width" trace "$width"
                run "compact-$width" on "$width"
            else
                printf 'Skipped %s because neither projection left 544 MiB free.\n' "$width"
            fi
        done ;;
    mtp) run compact-mtp on 896 ;;
esac
