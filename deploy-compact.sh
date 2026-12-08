#!/bin/sh
set -eu
umask 077
export LC_ALL=C
: "${LLAMA_URL:?Set the WireGuard origin}"
export LLAMA_URL
case $LLAMA_URL in http://*:8080) ;; *) exit 2 ;; esac
action=${1:?Use deploy or rollback}
case $action in
    deploy) test "$#" -eq 4; stack=$2; A=$3; B=$4 ;;
    rollback) test "$#" -eq 1 ;;
    *) exit 2 ;;
esac
bench=$(CDPATH= cd -- "$(dirname -- "$0")/bench" && pwd)
b=/var/lib/llama/benchmarks
p=/etc/s6/config/llama-profiles
conf=/etc/s6/config/llama.conf
base=$p/router-lru-gsq-majorana-176128.conf
profile=$p/router-lru-gsq-compact-176128.conf
preset=$p/models-lru-majorana-176128.ini
old=/usr/local/lib/llama-rdna3-cda4d15
lib=/usr/local/lib/llama-rdna3-b81a7a0
cache=/usr/local/lib/llama-cache-692c855
service=/run/service/llama-srv
qwen=qwen4-35b-a3b

exec 9>"$b/gpu.lock"
flock -n 9
d=$(mktemp -d "$b/deploy-compact.XXXXXXXX")
printf 'Evidence: %s\n' "$d"
get() { curl -q --noproxy '*' -fsS --max-time 4 "$LLAMA_URL/$1" 9>&-; }
sha() { printf '%s  %s\n' "$1" "$2" | sha256sum -c 9>&-; }
listener() {
    ss -H -ltn 'sport = :8080' | awk -v wg="${LLAMA_URL#http://}" '$4==wg{n++;next} $4!="127.0.0.1:8080" && $4!="[::1]:8080"{bad=1} END{exit (bad||n!=1)}'
}
loaded_alias() {
    get 'v1/models?autoload=false' >"$d/models.json" &&
    loaded=$(perl -MJSON::PP -0777 -ne 'my @d=@{decode_json($_)->{data}};
        die unless join(" ",sort map {$_->{id}} @d) eq "inkling-2-mini majorana-1 qwen4-35b-a3b";
        my @a=grep {$_->{status}{value} eq "loaded"} @d; die unless @a==1; print $a[0]{id}' "$d/models.json") && test -n "$loaded"
}
idle() {
    loaded_alias && get "metrics?model=$loaded&autoload=false" >"$d/metrics" &&
    awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred" {n[$1]++; bad=bad||$2!="0"}
        END{exit (bad||n["llamacpp:requests_processing"]!=1||n["llamacpp:requests_deferred"]!=1)}' "$d/metrics"
}
worker() {
    path=$1
    model_alias=$2
    case $model_alias in
        "$qwen")
            model=Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
            batch=896; micro=896; cap=768; value=q8_0 ;;
        inkling-2-mini)
            model=Inkling-2-Mini-Q3_K_M.gguf
            batch=512; micro=128; cap=512; value=q4_0 ;;
        majorana-1)
            model=Majorana-1-Q2_K.gguf
            batch=512; micro=128; cap=512; value=q4_0 ;;
        *) return 1 ;;
    esac
    loaded_alias && test "$loaded" = "$model_alias" && listener &&
    get "props?model=$model_alias&autoload=false" >"$d/$model_alias.props" &&
    perl -MJSON::PP -0777 -ne 'my $j=decode_json($_); $ok=$j->{total_slots}==1 && $j->{default_generation_settings}{n_ctx}==176128; END{exit !$ok}' "$d/$model_alias.props" &&
    pid=$(pgrep -u llama-svc -P "$(s6-svstat -o pid "$service")" -x llama-server) &&
    awk -v v="$path/libggml-vulkan.so.1" -v c="$cache/libllama-server-impl.so" -v m="/var/lib/llama/models/" -v f="/$model" '
        $NF==v{x=1} $NF==c{y=1} index($NF,m)==1 && substr($NF,length($NF)-length(f)+1)==f{w=1} END{exit !(x&&y&&w)}' "/proc/$pid/maps" &&
    tr '\000' '\n' <"/proc/$pid/cmdline" >"$d/argv" &&
    awk -v a="$batch" -v b="$micro" -v r="$cap" -v v="$value" '
        p=="--batch-size"{ba=$0} p=="--ubatch-size"{ub=$0} p=="--reasoning-budget"{cap=$0} p=="--threads"{t=$0}
        p=="--cache-type-k"{k=$0} p=="--cache-type-v"{val=$0} {p=$0} END{exit !(a==ba&&b==ub&&r==cap&&t==6&&k=="q8_0"&&v==val)}' "$d/argv" &&
    tr '\000' '\n' <"/proc/$pid/environ" >"$d/environ" || return 1
    if test "$path" = "$lib"; then
        awk -v p="$lib/" '$NF~"^"p{n[$NF]=1} END{exit length(n)!=7}' "/proc/$pid/maps" &&
        awk '$0=="LLAMA_TRY_COMPACT_QSA=1"{n++} END{exit n!=1}' "$d/environ"
    else
        awk '/^LLAMA_TRY_COMPACT_QSA=/{bad=1} END{exit bad}' "$d/environ"
    fi
}
ready() {
    for i in $(seq 1 90); do if worker "$1" "$qwen" 2>/dev/null; then return 0; fi; sleep 1; done
    return 1
}
stop() {
    idle && s6 live stop -t 60000 llama-srv 9>&- || return 1
    for i in $(seq 1 40); do if ! pgrep -u llama-svc -x llama-server >/dev/null; then return 0; fi; sleep 1; done
    return 1
}
activate() {
    tmp=$(mktemp "${conf}.XXXXXXXX") && install -m 644 "$1" "$tmp" && mv -fT "$tmp" "$conf"
}
sampler=
request=
stop_request() {
    if test -n "$request"; then kill -TERM "$request" 2>/dev/null || :; wait "$request" 2>/dev/null || :; request=; fi
}
checked_request() {
    limit=$1; shift
    test ! -e "$d/abort" && kill -0 "$sampler" || return 1
    timeout -k 5 "$limit" "$@" 9>&- & request=$!
    while kill -0 "$request" 2>/dev/null; do
        if test -e "$d/abort" || ! kill -0 "$sampler" 2>/dev/null; then stop_request; return 1; fi
        sleep .25
    done
    if wait "$request"; then rc=0; else rc=$?; fi
    request=
    test "$rc" -eq 0 && test ! -e "$d/abort" && kill -0 "$sampler"
}
switch_to() {
    idle && test "$loaded" != "$1" || return 1
    checked_request 125 curl -q --noproxy '*' -fsS --max-time 120 -H 'Content-Type: application/json' \
        --data "{\"model\":\"$1\"}" "$LLAMA_URL/models/load" >"$d/$1.load" || return 1
    perl -MJSON::PP -0777 -ne '$ok=decode_json($_)->{success}; END{exit !$ok}' "$d/$1.load" || return 1
    until_at=$(($(date +%s)+90))
    while test "$(date +%s)" -lt "$until_at"; do
        test ! -e "$d/abort" && kill -0 "$sampler" 2>/dev/null || return 1
        if worker "$next" "$1" 2>/dev/null && idle 2>/dev/null && test "$loaded" = "$1"; then return 0; fi
        sleep 1
    done
    printf '%s did not become ready after the load request.\n' "$1" >&2
    return 1
}
stop_sampler() {
    if test -n "$sampler"; then kill -TERM "$sampler" 2>/dev/null || :; wait "$sampler" 2>/dev/null || :; sampler=; fi
}
restore() {
    rc=$?
    trap - EXIT INT TERM HUP
    stop_request
    stop_sampler
    if test "$rc" -eq 0; then rc=1; fi
    if cmp -s "$conf" "$before" && worker "$previous" "$qwen"; then exit "$rc"; fi
    if test "$(s6-svstat -o up "$service")" = true; then
        end=$(($(date +%s)+35))
        until idle 2>/dev/null; do if test "$(date +%s)" -ge "$end"; then break; fi; sleep 1; done
        if ! stop; then activate "$before" && echo 'Restored the profile for the next start. The live rollback could not be verified.' >&2; exit 1; fi
    elif pgrep -u llama-svc -x llama-server >/dev/null; then
        activate "$before" && echo 'Restored the profile for the next start. A llama-svc process is still running.' >&2
        exit 1
    fi
    activate "$before" && s6 live start -t 120000 llama-srv 9>&- && ready "$previous" || exit 1
    echo 'Verified the restored production router.' >&2
    exit "$rc"
}

sha d933024c681f596df69b3445c9aa14baa6795167b3a71c68720a6e131540417a "$old/libggml-vulkan.so.1"
sha 621f74a1018c54c5c1c7eac59e2bde7ae540641c5c2de3bc59ddc84f359515a1 "$cache/libllama-server-impl.so"
s8=/etc/s6/config/llama-profiles/router-lru-gsq-combined-176128.conf
sha f0736eb0621517288a2b7c9e91548bd2a30b511ebac1705ef96ed60a78b89cc4 "$s8"
awk '{sub(/\/models-lru-176128\.ini /,"/models-lru-majorana-176128.ini "); print}' "$s8" >"$d/base.conf"
cmp "$d/base.conf" "$base"
sha d9642bf9bd7e632fd908bfc4af2564509348bd8f6140bf702efe07ca48fe3c55 "$p/models-lru-176128.ini"
cp "$p/models-lru-176128.ini" "$d/preset"
cat >>"$d/preset" <<'PRESET'

[majorana-1]
reasoning-budget = 512
model = /var/lib/llama/models/Majorana-1-Q2_K/Majorana-1-Q2_K.gguf
cache-type-v = q4_0
PRESET
cmp "$d/preset" "$preset"
awk -v old="LD_LIBRARY_PATH=$cache:$old " -v new="LD_LIBRARY_PATH=$cache:$lib LLAMA_TRY_COMPACT_QSA=1 " '
    /^ENVIRONMENT=/ && (i=index($0,old)){ $0=substr($0,1,i-1) new substr($0,i+length(old)); n++ }
    {print} END{exit n!=1}' "$base" >"$d/router.conf"

if test "$action" = deploy; then
    before=$base; target=$profile; previous=$old; next=$lib
    cmp "$conf" "$before"
    sha 85b86e2f1afb3fc19276642564f4d0e8150e772953b92daab2722265d8a24c77 "$A"
    sha f00cdb5d9cc2f0174f592cadf54c8f1593ab5886a88e51c856e2053bad2d37a7 "$B"
    sha 2625ef62772e55c73ea7a1a57d9b3ae2e352d08060bb1a421219cfff4c2e7352 "$bench/full-window.pl"
    sha 41d7e1c8818723f6f9d9d85a6be5f31f2e97ab428542b5efe6f375fbeb133de1 "$bench/ticket-roundtrip.pl"
    sha 1a5d9fd8583448dc76e241e370fb1c5231a4dcf21cca57c24ba8308c8e379833 "$bench/qwen-low-tool.request.json"
    sha 0c8ab81958b024afe02bb01ed1e49a95f033d8e2765c494fb724a7f54393482f "$bench/check-full-window.pl"
    install -d -m 755 "$lib"
    while read -r hash file; do
        sha "$hash" "$stack/$file"
        if test -e "$lib/$file"; then cmp "$stack/$file" "$lib/$file"; else install -m 755 "$stack/$file" "$lib/$file"; fi
        sha "$hash" "$lib/$file"
    done <<'LIBS'
3f57ae57ec01489916d4d4f037e0ba0bfea4c911bd972f23136a3d6831a8c3a3 libggml-base.so.1
3e1342f12d71262cbdcca4c2fec5ff963234b45aca2837730621abe34a7dd760 libggml-cpu.so.1
8451a1c62fc04b43b23ebf2f82231aa73c2b60962f6bb79ae9baec750aa0e05c libggml-vulkan.so.1
97c05510c4b87ea737aeaecd4612a88332e74a4335d67efc8c296986f4ca95b1 libggml.so.1
dda33ed43b4b450fdeef6e7242ca0b9413599db8e73cc0c685bdf01351cee87d libllama.so.1
c2c0d0caeb2dd18b1129d23bac676142fd7061273b6bc4ca16df318d6a839a95 libllama-common.so.1
21c9918fb4e2f5d58debae6deade26faf7a63813bf880c04d2d0a16300681ee5 libmtmd.so.1
LIBS
    s6-setuidgid llama-svc env LD_LIBRARY_PATH="$cache:$lib" ldd -r /usr/local/bin/llama-server >"$d/ldd" 2>&1 9>&-
    awk -v p="$lib/" -v c="$cache/libllama-server-impl.so" '
        /not found|undefined symbol/{bad=1} $3==c{x++} index($3,p)==1{n++} END{exit (bad||x!=1||n!=7)}' "$d/ldd"
    if test -e "$profile"; then cmp "$d/router.conf" "$profile"; else install -m 644 "$d/router.conf" "$profile"; fi
    card=
    for dev in /sys/bus/pci/devices/*; do
        if test "$(cat "$dev/vendor")/$(cat "$dev/device")" = '0x1002/0x747e'; then test -z "$card"; card=$dev; fi
    done
    board=$(cat "${card:?RX 7800 XT not found}/mem_info_vram_total")
else
    before=$profile; target=$base; previous=$lib; next=$old
    cmp "$conf" "$before"
    cmp "$d/router.conf" "$profile"
fi
worker "$previous" "$qwen"
trap restore EXIT
trap 'exit 1' INT TERM HUP
stop
activate "$target"
if test "$action" = deploy; then
    (
        set -e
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
ready "$next"

if test "$action" = deploy; then
    test ! -e "$d/abort" && kill -0 "$sampler" || exit 1
    for alias in inkling-2-mini majorana-1; do
        switch_to "$alias"
        checked_request 650 perl "$bench/inkling-prefill.pl" "$alias" 32768 >"$d/$alias.timing"
        MODEL="$alias" perl -MJSON::PP -0777 -ne 'my $j=decode_json($_); $j->{model}=$ENV{MODEL}; print encode_json($j)' \
            "$bench/qwen-low-tool.request.json" >"$d/$alias.tool.request" 9>&-
        checked_request 100 perl "$bench/ticket-roundtrip.pl" "$d/$alias.tool.request" >"$d/$alias.tool"
        cat "$d/$alias.timing"
        printf '%s: exact ticket round trip.\n' "$alias"
    done
    switch_to "$qwen"
    cd "$d"
    checked_request 650 perl "$bench/full-window.pl" "$A" "$B" >results.jsonl
    checked_request 100 perl "$bench/ticket-roundtrip.pl" "$bench/qwen-low-tool.request.json" >tool.json
    stop_sampler
    perl "$bench/check-full-window.pl" "$d" 9>&-
    awk 'NR==1||$1<v{v=$1} NR==1||$2<r{r=$2} END{if(NR<10||v<536870912||r<4194304)exit 1; printf "%.3f MiB free VRAM, %.3f GiB MemAvailable, %d samples.\n",v/1048576,r/1048576,NR}' "$d/resources"
    perl -MJSON::PP -ne 'my $j=decode_json($_); if($j->{id} eq "A1"){printf "Cold prefill %.6f s, request %.6f s.\n",$j->{timings}{prompt_ms}/1000,$j->{wall_s}; die unless $j->{wall_s}<100}' "$d/results.jsonl"
fi
worker "$next" "$qwen"
idle
cmp "$conf" "$target"
cmp "$d/preset" "$preset"
trap - EXIT INT TERM HUP
printf 'Verified the live %s profile.\n' "${target##*/}"
