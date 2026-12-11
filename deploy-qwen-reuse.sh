#!/bin/sh
set -eu
umask 077
export LC_ALL=C
: "${LLAMA_URL:?Set the WireGuard origin}"
export LLAMA_URL
case $LLAMA_URL in http://*:8080) ;; *) exit 2 ;; esac
action=${1:?Specify a rollout action}
decoder=base
case $action in
    swift-*) decoder=swift; action=${action#swift-} ;;
esac
case $action in
    preflight|deploy)
        if test "$decoder" = swift; then
            test "$#" -eq 3; A=$2; B=$3
        else
            test "$#" -eq 4; binary=$2; A=$3; B=$4
        fi ;;
    budget) test "$decoder" = swift && test "$#" -eq 1 || exit 2 ;;
    rollback|verify) test "$#" -eq 1 ;;
    *) exit 2 ;;
esac
bench=$(CDPATH= cd -- "$(dirname -- "$0")/bench" && pwd)
b=/var/lib/llama/benchmarks
p=/etc/s6/config/llama-profiles
conf=/etc/s6/config/llama.conf
base=$p/router-lru-gsq-compact-176128.conf
profile=$p/router-lru-gsq-paired-reuse-176128.conf
preset=$p/models-lru-majorana-176128.ini
core=/usr/local/lib/llama-rdna3-b81a7a0
cache=/usr/local/lib/llama-cache-692c855
paired=/usr/local/lib/llama-rdna3-cf13b52
service=/run/service/llama-srv
qwen=qwen4-35b-a3b
core_path=$cache:$core
paired_path=$cache:$paired:$core
paired_sha=000f0386f9c3f033eb18354dc8c825e91d3f5bf08b71ce0c3a0d47fb62d64073
swift_preset=$p/models-lru-swift-176128.ini
swift_profile=$p/router-lru-swift-paired-reuse-176128.conf
models=/var/lib/llama/models
tier=Qwen4-35B-A3B-GSQ-RCO-IQ2_S
swift=$models/Swift-$tier/Swift-$tier
original=$models/$tier/$tier

exec 9<>"$b/gpu.lock"
flock -n 9
d=$(mktemp -d "$b/qwen-paired-rollout.XXXXXXXX")
printf 'Evidence: %s\n' "$d"
sha() { printf '%s  %s\n' "$1" "$2" | sha256sum --status -c 9>&-; }
get() { curl -q --noproxy '*' -fsS --max-time 4 "$LLAMA_URL/$1" 9>&-; }
loaded_alias() {
    get 'v1/models?autoload=false' >"$d/models.json" &&
    loaded=$(perl -MJSON::PP -0777 -ne 'my @d=@{decode_json($_)->{data}};
        die unless join(" ",sort map {$_->{id}} @d) eq "inkling-2-mini majorana-1 qwen4-35b-a3b";
        my @a=grep {$_->{status}{value} eq "loaded"} @d; die unless @a==1; print $a[0]{id}' "$d/models.json") && test -n "$loaded"
}
idle() {
    loaded_alias && get "metrics?model=$loaded&autoload=false" >"$d/metrics" &&
    awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred" {n[$1]++; bad=bad||NF!=2||$2!~/^0$/}
         END{exit (bad||n["llamacpp:requests_processing"]!=1||n["llamacpp:requests_deferred"]!=1)}' "$d/metrics"
}
worker() {
    mode=$1 owner=$2
    case $owner in
        "$qwen") model=Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf; batch=896; micro=896; cap=768; value=q8_0 ;;
        inkling-2-mini) model=Inkling-2-Mini-Q3_K_M.gguf; batch=512; micro=128; cap=512; value=q4_0 ;;
        majorana-1) model=Majorana-1-Q2_K.gguf; batch=512; micro=128; cap=512; value=q4_0 ;;
        *) return 1 ;;
    esac
    case $mode in
        paired|swift|swift1536) vk=$paired; lib_path=$paired_path; expected=$d/paired.env
            if test "$mode" != paired && test "$owner" = "$qwen"; then
                model=Swift-$model
                if test "$mode" = swift1536; then cap=1536; fi
            fi ;;
        core) vk=$core; lib_path=$core_path; expected=$d/core.env ;;
        *) return 1 ;;
    esac
    loaded_alias && test "$loaded" = "$owner" &&
    ss -H -ltn 'sport = :8080' | awk -v wg="${LLAMA_URL#http://}" '$4==wg{n++;next} $4!="127.0.0.1:8080" && $4!="[::1]:8080"{bad=1} END{exit (bad||n!=1)}' || return 1
    get health | perl -MJSON::PP -0777 -ne 'exit !((decode_json($_)->{status} // q{}) eq q{ok})' 9>&- &&
    get "props?model=$owner&autoload=false" >"$d/props.json" &&
    perl -MJSON::PP -0777 -ne 'my $j=decode_json($_); $ok=$j->{total_slots}==1 && $j->{default_generation_settings}{n_ctx}==176128; END{exit !$ok}' "$d/props.json" 9>&- || return 1
    supervisor=$(s6-svstat -o pid "$service") &&
    pid=$(pgrep -u llama-svc -P "$supervisor" -x llama-server) &&
    awk -v v="$vk/libggml-vulkan.so.1" -v core="$core/" -v c="$cache/libllama-server-impl.so" -v f="/$model" '
        $NF==v{x=1} $NF==c{y=1} index($NF,"/var/lib/llama/models/")==1 && substr($NF,length($NF)-length(f)+1)==f{w=1}
        index($NF,core)==1 && $NF!=core "libggml-vulkan.so.1"{libs[$NF]=1}
        $NF ~ /\/libggml-vulkan\.so(\.[0-9]+)*$/ && $NF!=v{bad=1}
        END{exit !(x&&y&&w&&length(libs)==6&&!bad)}' "/proc/$pid/maps" &&
    tr '\000' '\n' <"/proc/$pid/cmdline" | awk -v a="$batch" -v b="$micro" -v r="$cap" -v v="$value" '
        p=="--batch-size"{ba=$0} p=="--ubatch-size"{ub=$0} p=="--reasoning-budget"{cap=$0} p=="--threads"{t=$0}
        p=="--cache-type-k"{k=$0} p=="--cache-type-v"{val=$0} p=="--cache-ram"{ram=$0}
        {p=$0} END{exit !(a==ba&&b==ub&&r==cap&&t==6&&k=="q8_0"&&v==val&&ram==12288)}' || return 1
    tr '\000' '\n' <"/proc/$pid/environ" | awk -v ld="LD_LIBRARY_PATH=$lib_path" '
        /^(GGML_VK_(TRY_|TRACE_|PERF_LOGGER)|LLAMA_(TRY_|CACHE_RAM_RESERVE_MIB=|ARG_(SPEC|DRAFT))|MESA_VK_DEVICE_SELECT=)/{print}
        $0==ld{n++} END{exit n!=1}' >"$d/worker.env" &&
    sort -o "$d/worker.env" "$d/worker.env" && cmp -s "$expected" "$d/worker.env"
}
wait_worker() {
    for i in $(seq 1 90); do
        if worker "$1" "$2" 2>/dev/null && idle && test "$loaded" = "$2"; then return 0; fi
        test ! -e "$d/abort" || return 1
        sleep 1
    done
    return 1
}
stop() {
    idle && s6 live stop -t 60000 llama-srv 9>&- || return 1
    for i in $(seq 1 40); do
        if ! pgrep -u llama-svc -x llama-server >/dev/null; then return 0; fi
        sleep 1
    done
    return 1
}
activate() {
    tmp=$(mktemp "${conf}.XXXXXXXX") && install -m 644 "$1" "$tmp" && mv -fT "$tmp" "$conf"
}
sampler= request=
stop_task() { kill -TERM "$1" 2>/dev/null || :; wait "$1" 2>/dev/null || :; }
checked_request() {
    limit=$1; shift
    test ! -e "$d/abort" && kill -0 "$sampler" 2>/dev/null || return 1
    timeout -k 5 "$limit" "$@" 9>&- & request=$!
    while kill -0 "$request" 2>/dev/null; do
        if test -e "$d/abort" || ! kill -0 "$sampler" 2>/dev/null; then return 1; fi
        sleep .25
    done
    rc=0; wait "$request" || rc=$?; request=
    test "$rc" -eq 0 && test ! -e "$d/abort" && kill -0 "$sampler"
}
load_alias() {
    curl -q --noproxy '*' -fsS --max-time 120 -H 'Content-Type: application/json' \
        --data "{\"model\":\"$1\"}" "$LLAMA_URL/models/load" 9>&- >"$d/load.json" &&
    perl -MJSON::PP -0777 -ne 'exit !decode_json($_)->{success}' "$d/load.json" 9>&-
}
restore() {
    status=$?
    trap - EXIT INT TERM HUP
    if test -n "$request"; then stop_task "$request"; fi
    if test -n "$sampler"; then stop_task "$sampler"; fi
    test "$status" -ne 0 || status=1
    if cmp -s "$conf" "$before" && worker "$previous" "$initial"; then exit "$status"; fi
    if test "$(s6-svstat -o up "$service")" = true; then
        for i in $(seq 1 35); do if idle 2>/dev/null; then break; fi; sleep 1; done
        if ! stop; then
            activate "$before" && echo 'Restored the profile for the next start. The live rollback could not be verified.' >&2
            exit 1
        fi
    elif pgrep -u llama-svc -x llama-server >/dev/null; then
        activate "$before" && echo 'Restored the profile for the next start. A llama-svc process is still running.' >&2
        exit 1
    fi
    # The abort marker belongs to the failed rollout, not to restoration.
    if test -e "$d/abort"; then mv "$d/abort" "$d/rollout-abort"; fi
    activate "$before" && s6 live start -t 120000 llama-srv 9>&- && wait_worker "$previous" "$qwen" || exit 1
    if test "$initial" != "$qwen"; then
        idle && load_alias "$initial" && wait_worker "$previous" "$initial" || exit 1
    fi
    echo 'Verified the restored production router.' >&2
    exit "$status"
}

sha d43224eb3d782dc3fbc8254ac0870766422a611ae158a2bd732f1ecb66d56fc3 "$base"
sha cf38daa89c28db093543e8b7c18b5512ce9df8ccb81e154b593329ec274840c9 "$preset"
sha 8451a1c62fc04b43b23ebf2f82231aa73c2b60962f6bb79ae9baec750aa0e05c "$core/libggml-vulkan.so.1"
sha 621f74a1018c54c5c1c7eac59e2bde7ae540641c5c2de3bc59ddc84f359515a1 "$cache/libllama-server-impl.so"
awk -v old="LD_LIBRARY_PATH=$core_path " -v new="LD_LIBRARY_PATH=$paired_path GGML_VK_TRY_PAIRED_QSA=1 GGML_VK_TRY_QSA_REUSE_PAIRED_ROWS=1 " '
    /^ENVIRONMENT=/ && (i=index($0,old)){ $0=substr($0,1,i-1) new substr($0,i+length(old)); n++ }
    {print} END{exit n!=1}' "$base" >"$d/router.conf"
profile_env() {
    awk '/^ENVIRONMENT="/ {sub(/^ENVIRONMENT="/,""); sub(/"$/,""); n=split($0,a," ");
        for(i=1;i<=n;i++) if(a[i]!~/^LD_LIBRARY_PATH=/) print a[i]}' "$1" | sort
}
profile_env "$base" >"$d/core.env"
profile_env "$d/router.conf" >"$d/paired.env"

if test "$decoder" = swift; then
    cmp -s "$profile" "$d/router.conf"
    binary=$paired/libggml-vulkan.so.1
    sha "$paired_sha" "$binary"
    awk -v old="$original" -v new="$swift" '
        $0=="model = "old"-00001-of-00002.gguf" {$0="model = "new"-00001-of-00002.gguf"; n++}
        {print} END{exit n!=1}' "$preset" >"$d/swift.ini"
    awk -v old="--models-preset $preset " -v new="--models-preset $swift_preset " '
        /^OPTIONS=/ && (i=index($0,old)){ $0=substr($0,1,i-1) new substr($0,i+length(old)); n++ }
        {print} END{exit n!=1}' "$profile" >"$d/swift.conf"
    if test "$action" = preflight; then
        cmp -s "$conf" "$profile"
        sha ede972df797c4b04be5bda5da2061659e2cd2254f02fdad20a13bde3e605c351 "$swift-00001-of-00002.gguf"
        sha 864fccf96080ea16aad8d15b85bab4fdae8a193b28ff44f6907bf6b3f1f1fae2 "$swift-00002-of-00002.gguf"
        if test ! -e "$swift_preset"; then install -m 644 "$d/swift.ini" "$swift_preset"; fi
        if test ! -e "$swift_profile"; then install -m 644 "$d/swift.conf" "$swift_profile"; fi
    fi
    cmp -s "$swift_preset" "$d/swift.ini"
    cmp -s "$swift_profile" "$d/swift.conf"
    swift_mode=swift
    budget_preset=$p/models-lru-swift-1536.ini
    budget_profile=$p/router-lru-swift-1536.conf
    if test "$action" = budget || cmp -s "$conf" "$budget_profile"; then
        awk '/^\[/ {qwen=($0=="[qwen4-35b-a3b]")}
            qwen && $0=="reasoning-budget = 768" {$0="reasoning-budget = 1536"; n++}
            {print} END{exit n!=1}' "$swift_preset" >"$d/budget.ini"
        awk -v old="--models-preset $swift_preset " -v new="--models-preset $budget_preset " '
            /^OPTIONS=/ && (i=index($0,old)){ $0=substr($0,1,i-1) new substr($0,i+length(old)); n++ }
            {print} END{exit n!=1}' "$swift_profile" >"$d/budget.conf"
        if test "$action" = budget; then
            cmp -s "$conf" "$swift_profile"
            if test ! -e "$budget_preset"; then install -m 644 "$d/budget.ini" "$budget_preset"; fi
            if test ! -e "$budget_profile"; then install -m 644 "$d/budget.conf" "$budget_profile"; fi
        else
            swift_mode=swift1536
            swift_profile=$budget_profile
        fi
        cmp -s "$budget_preset" "$d/budget.ini"
        cmp -s "$budget_profile" "$d/budget.conf"
    fi
    if test "$action" != rollback; then
        test "$swift-00002-of-00002.gguf" -ef "$original-00002-of-00002.gguf"
        for part in 00001 00002; do s6-setuidgid llama-svc test -r "$swift-$part-of-00002.gguf" 9>&-; done
    fi
    case $action in
        deploy) sha ede972df797c4b04be5bda5da2061659e2cd2254f02fdad20a13bde3e605c351 "$swift-00001-of-00002.gguf" ;;
        rollback) sha 69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3 "$original-00001-of-00002.gguf" ;;
        verify)
            cmp -s "$conf" "$swift_profile"
            idle && worker "$swift_mode" "$loaded" && idle || exit 1
            printf 'Verified the Swift profile and one idle %s worker.\n' "$loaded"
            exit 0 ;;
    esac
fi

case $action in
    verify)
        cmp -s "$profile" "$d/router.conf" && cmp -s "$conf" "$profile" &&
        sha "$paired_sha" "$paired/libggml-vulkan.so.1" && idle &&
        worker paired "$loaded" && idle || exit 1
        printf 'Verified paired reuse and one idle %s worker.\n' "$loaded"
        exit 0 ;;
    preflight|deploy)
        before=$base target=$profile previous=core next=paired
        if test "$decoder" = swift; then before=$profile target=$swift_profile previous=paired next=swift; fi
        cmp -s "$conf" "$before"
        sha "$paired_sha" "$binary"
        sha 85b86e2f1afb3fc19276642564f4d0e8150e772953b92daab2722265d8a24c77 "$A"
        sha f00cdb5d9cc2f0174f592cadf54c8f1593ab5886a88e51c856e2053bad2d37a7 "$B"
        sha 2625ef62772e55c73ea7a1a57d9b3ae2e352d08060bb1a421219cfff4c2e7352 "$bench/full-window.pl"
        sha 0c8ab81958b024afe02bb01ed1e49a95f033d8e2765c494fb724a7f54393482f "$bench/check-full-window.pl"
        sha 4949dee20c8fe345fc744cbdaf210ec188b802e3ab3ad5d86b1aa7cebb748304 "$bench/inkling-prefill.pl"
        sha 41d7e1c8818723f6f9d9d85a6be5f31f2e97ab428542b5efe6f375fbeb133de1 "$bench/ticket-roundtrip.pl"
        sha 1a5d9fd8583448dc76e241e370fb1c5231a4dcf21cca57c24ba8308c8e379833 "$bench/qwen-low-tool.request.json"
        for f in full-window check-full-window inkling-prefill ticket-roundtrip; do perl -c "$bench/$f.pl" 9>&-; done
        if test "$decoder" = base; then install -d -m 755 "$paired"; fi
        if test ! -e "$paired/libggml-vulkan.so.1"; then
            tmp=$(mktemp "$paired/.vulkan.XXXXXXXX")
            install -m 755 "$binary" "$tmp" && sha "$paired_sha" "$tmp" && mv -fT "$tmp" "$paired/libggml-vulkan.so.1" || exit 1
        fi
        sha "$paired_sha" "$paired/libggml-vulkan.so.1"
        s6-setuidgid llama-svc env LD_LIBRARY_PATH="$paired_path" ldd -r /usr/local/bin/llama-server 9>&- >"$d/ldd" 2>&1
        awk -v v="$paired/libggml-vulkan.so.1" -v c="$cache/libllama-server-impl.so" -v p="$core/" '
            /not found|undefined symbol/{bad=1} $3==v{x++} $3==c{y++} index($3,p)==1{n++}
            END{exit (bad||x!=1||y!=1||n!=6)}' "$d/ldd"
        if test -e "$profile"; then cmp -s "$profile" "$d/router.conf"; else install -m 644 "$d/router.conf" "$profile"; fi
        ;;
    budget) before=$swift_profile target=$budget_profile previous=swift next=swift1536 ;;
    rollback)
        before=$profile target=$base previous=paired next=core
        if test "$decoder" = swift; then before=$swift_profile target=$profile previous=$swift_mode next=paired; fi
        cmp -s "$conf" "$before" && cmp -s "$profile" "$d/router.conf" || exit 1
        sha "$paired_sha" "$paired/libggml-vulkan.so.1" ;;
esac
case $action in
    preflight|deploy|budget)
        card=
        for dev in /sys/bus/pci/devices/*; do
            if test "$(cat "$dev/vendor") $(cat "$dev/device")" = '0x1002 0x747e'; then test -z "$card"; card=$dev; fi
        done
        board=$(cat "${card:?RX 7800 XT not found}/mem_info_vram_total")
        used=$(cat "$card/mem_info_vram_used")
        avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
        test "$((board-used))" -ge 536870912 && test "$avail" -ge 4194304 || exit 1 ;;
esac
idle
initial=$loaded
worker "$previous" "$initial"
if test "$action" = preflight; then
    printf 'Verified the candidate linkage, inputs and one idle %s worker.\n' "$initial"
    exit 0
fi
trap restore EXIT
trap 'exit 1' INT TERM HUP
stop
activate "$target"
if test "$action" = deploy || test "$action" = budget; then
    (
        while :; do
            used=$(cat "$card/mem_info_vram_used")
            avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
            printf '%s %s\n' "$((board-used))" "$avail"
            if test "$((board-used))" -lt 536870912 || test "$avail" -lt 4194304; then touch "$d/abort"; exit 1; fi
            sleep .25
        done
    ) >"$d/resources" 9>&- & sampler=$!
fi
s6 live start -t 120000 llama-srv 9>&-
wait_worker "$next" "$qwen"
if test "$action" = deploy; then
    for alias in inkling-2-mini majorana-1 "$qwen"; do
        idle && test "$loaded" != "$alias" || exit 1
        checked_request 125 /bin/sh -c 'curl -q --noproxy "*" -fsS --max-time 120 -H "Content-Type: application/json" --data "{\"model\":\"$1\"}" "$LLAMA_URL/models/load"' sh "$alias" >"$d/load.json"
        perl -MJSON::PP -0777 -ne 'exit !decode_json($_)->{success}' "$d/load.json"
        wait_worker "$next" "$alias"
        if test "$alias" != "$qwen"; then
            checked_request 650 perl "$bench/inkling-prefill.pl" "$alias" 32768 >"$d/$alias.timing"
            MODEL="$alias" perl -MJSON::PP -0777 -ne 'my $j=decode_json($_); $j->{model}=$ENV{MODEL}; print encode_json($j)' "$bench/qwen-low-tool.request.json" >"$d/$alias.tool.request" 9>&-
            checked_request 100 perl "$bench/ticket-roundtrip.pl" "$d/$alias.tool.request" >"$d/$alias.tool"
            printf '%s: exact cold retrieval and ticket passed.\n' "$alias"
        fi
    done
    cd "$d"
    checked_request 650 perl "$bench/full-window.pl" "$A" "$B" >results.jsonl
    checked_request 100 perl "$bench/ticket-roundtrip.pl" "$bench/qwen-low-tool.request.json" >tool.json
    perl "$bench/check-full-window.pl" "$d" 9>&-
    stop_task "$sampler"; sampler=
    test ! -e "$d/abort"
    awk 'NF!=2||$1!~/^[0-9]+$/||$2!~/^[0-9]+$/{bad=1} NR==1||$1<v{v=$1} NR==1||$2<r{r=$2}
         END{if(bad||NR<10||v<536870912||r<4194304)exit 1; printf "%.3f MiB free VRAM, %.3f GiB MemAvailable.\n",v/1048576,r/1048576}' resources
    ROLLOUT_DECODER=$decoder perl -MJSON::PP -ne 'my $j=decode_json($_); my $t=$j->{timings};
        die unless $t->{prompt_ms}>0 && $j->{wall_s}>0;
        printf "%s: %d new, %.6f s prefill, %.6f s HTTP\n",$j->{id},$t->{prompt_n},$t->{prompt_ms}/1000,$j->{wall_s};
          die "Cold prefill did not meet 90 seconds\n" if $.==1 && $t->{prompt_ms}>=90000 && $ENV{ROLLOUT_DECODER} ne "swift"' results.jsonl
elif test "$initial" != "$qwen"; then
    idle && load_alias "$initial" && wait_worker "$next" "$initial" || exit 1
fi
if test "$action" = budget; then
    kill -0 "$sampler"
    stop_task "$sampler"; sampler=
    test ! -e "$d/abort"
    awk 'NF!=2 || $1<536870912 || $2<4194304 {bad=1} END{exit (bad || !NR)}' "$d/resources"
fi
cmp -s "$conf" "$target"
idle && worker "$next" "$loaded" && idle || exit 1
trap - EXIT INT TERM HUP
printf 'Verified %s and one idle %s worker.\n' "${target##*/}" "$loaded"