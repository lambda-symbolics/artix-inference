#!/bin/sh
set -eu
umask 077
export LC_ALL=C
: "${LLAMA_URL:?Set the WireGuard origin}"
export LLAMA_URL
case $LLAMA_URL in http://*:8080) ;; *) exit 2 ;; esac
action=${1:?Use deploy or rollback}
case $action in
    deploy) test "$#" -eq 2; model_sha=$2; test "${#model_sha}" -eq 64; case $model_sha in *[!0-9a-f]*) exit 2 ;; esac ;;
    rollback) test "$#" -eq 1 ;;
    *) exit 2 ;;
esac
bench=$(CDPATH= cd -- "$(dirname -- "$0")/bench" && pwd)
b=/var/lib/llama/benchmarks
p=/etc/s6/config/llama-profiles
conf=/etc/s6/config/llama.conf
base=$p/router-lru-gsq-combined-176128.conf
profile=$p/router-lru-gsq-majorana-176128.conf
preset=$p/models-lru-176128.ini
candidate=$p/models-lru-majorana-176128.ini
model=/var/lib/llama/models/Majorana-1-Q2_K/Majorana-1-Q2_K.gguf
qwen=qwen4-35b-a3b
ink=inkling-2-mini
majorana=majorana-1
service=/run/service/llama-srv
vk=/usr/local/lib/llama-rdna3-cda4d15/libggml-vulkan.so.1
cache=/usr/local/lib/llama-cache-692c855/libllama-server-impl.so

exec 9>"$b/gpu.lock"
flock -n 9
d=$(mktemp -d "$b/deploy-majorana.XXXXXXXX")
printf 'Evidence: %s\n' "$d"
get() { curl -q --noproxy '*' -fsS --max-time 4 "$LLAMA_URL/$1" 9>&-; }
post() { curl -q --noproxy '*' -fsS --max-time "$1" -H 'Content-Type: application/json' --data "$2" "$LLAMA_URL/$3" 9>&-; }
sha() { printf '%s  %s\n' "$1" "$2" | sha256sum -c 9>&-; }
listener() {
    ss -H -ltn 'sport = :8080' | awk -v wg="${LLAMA_URL#http://}" '$4==wg{n++;next} $4!="127.0.0.1:8080" && $4!="[::1]:8080"{bad=1} END{exit (bad||n!=1)}'
}
aliases() {
    get 'v1/models?autoload=false' | WANT="$1" perl -MJSON::PP -0777 -ne '
        die unless join(" ",sort map { $_->{id} } @{decode_json($_)->{data}}) eq $ENV{WANT}; $ok=1; END{exit !$ok}'
}
idle_loaded() {
    get 'v1/models?autoload=false' >"$d/models.json" &&
    loaded=$(perl -MJSON::PP -0777 -ne 'my @a=grep { $_->{status}{value} eq "loaded" } @{decode_json($_)->{data}};
        die unless @a==1 && $a[0]{id}=~/\A(?:qwen4-35b-a3b|inkling-2-mini|majorana-1)\z/; print $a[0]{id}' "$d/models.json") &&
    get "metrics?model=$loaded&autoload=false" >"$d/metrics" &&
    awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred" {n[$1]++; bad=bad||$2!="0"}
        END {exit (bad || n["llamacpp:requests_processing"]!=1 || n["llamacpp:requests_deferred"]!=1)}' "$d/metrics"
}
worker() {
    alias=$1
    get "props?model=$alias&autoload=false" >"$d/$alias.props" &&
    perl -MJSON::PP -0777 -ne 'my $j=decode_json($_); die unless $j->{total_slots}==1 && $j->{default_generation_settings}{n_ctx}==176128; $ok=1; END{exit !$ok}' "$d/$alias.props" &&
    pid=$(pgrep -u llama-svc -P "$(s6-svstat -o pid "$service")" -x llama-server) &&
    awk -v vk="$vk" -v cache="$cache" -v m="$2" '$NF==vk{v=1} $NF==cache{c=1} $NF==m{w=1} END{exit !(v&&c&&w)}' "/proc/$pid/maps" &&
    tr '\000' '\n' <"/proc/$pid/cmdline" >"$d/$alias.argv" &&
    case $alias in
        "$qwen") batch=896; micro=896; budget=768; v=q8_0 ;;
        *) batch=512; micro=128; budget=512; v=q4_0 ;;
    esac &&
    awk -v b="$batch" -v u="$micro" -v r="$budget" -v v="$v" '
        prev=="--batch-size"{b_ok=($0==b)} prev=="--ubatch-size"{u_ok=($0==u)}
        prev=="--reasoning-budget"{r_ok=($0==r)} prev=="--threads"{t_ok=($0==6)}
        prev=="--cache-type-k"{k_ok=($0=="q8_0")} prev=="--cache-type-v"{v_ok=($0==v)}
        {prev=$0} END{exit !(b_ok&&u_ok&&r_ok&&t_ok&&k_ok&&v_ok)}' "$d/$alias.argv"
}
qwen_worker() {
    worker "$qwen" /var/lib/llama/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
}
ink_worker() {
    worker "$ink" /var/lib/llama/models/Inkling-2-Mini-Q3_K_M/Inkling-2-Mini-Q3_K_M.gguf
}
ready_qwen() {
    for i in $(seq 1 90); do
        if qwen_worker 2>/dev/null; then return 0; fi
        sleep 1
    done
    return 1
}
stop() {
    idle_loaded || return 1
    s6 live stop -t 60000 llama-srv 9>&- || return 1
    for i in $(seq 1 40); do
        if ! pgrep -u llama-svc -x llama-server >/dev/null; then return 0; fi
        sleep 1
    done
    return 1
}
activate() {
    tmp=$(mktemp "${conf}.XXXXXXXX") &&
    install -m 644 "$1" "$tmp" && mv -fT "$tmp" "$conf"
}
sampler=
request=
stop_request() {
    if test -n "$request"; then kill -TERM "$request" 2>/dev/null || :; wait "$request" 2>/dev/null || :; request=; fi
}
checked_request() {
    limit=$1; shift
    test ! -e "$d/$alias.abort" && kill -0 "$sampler" || return 1
    timeout -k 5 "$limit" "$@" 9>&- & request=$!
    while kill -0 "$request" 2>/dev/null; do
        if test -e "$d/$alias.abort" || ! kill -0 "$sampler" 2>/dev/null; then
            stop_request
            return 1
        fi
        sleep .25
    done
    if wait "$request"; then rc=0; else rc=$?; fi
    request=
    test "$rc" -eq 0 && test ! -e "$d/$alias.abort" && kill -0 "$sampler"
}
await_loaded() {
    want=$1; shift
    until_at=$(($(date +%s)+90))
    while test "$(date +%s)" -lt "$until_at"; do
        if test -n "$sampler"; then
            test ! -e "$d/$alias.abort" && kill -0 "$sampler" 2>/dev/null || return 1
        fi
        if idle_loaded 2>/dev/null && test "$loaded" = "$want" && "$@" 2>/dev/null; then return 0; fi
        sleep 1
    done
    printf '%s did not become ready after the load request.\n' "$want" >&2
    return 1
}
stop_sampler() {
    if test -n "$sampler"; then kill "$sampler" 2>/dev/null || :; wait "$sampler" 2>/dev/null || :; sampler=; fi
}
restore() {
    rc=$?
    trap - EXIT INT TERM HUP
    stop_request
    stop_sampler
    if test "$rc" -eq 0; then rc=1; fi
    if cmp -s "$conf" "$before" && listener && aliases "$previous" && ready_qwen; then exit "$rc"; fi
    if test "$(s6-svstat -o up "$service")" = true; then
        end=$(($(date +%s)+35))
        until idle_loaded 2>/dev/null; do if test "$(date +%s)" -ge "$end"; then break; fi; sleep 1; done
        if ! stop; then
            activate "$before" && echo 'Restored the profile for the next start. The live rollback could not be verified.' >&2
            exit 1
        fi
    elif pgrep -u llama-svc -x llama-server >/dev/null; then
        activate "$before" && echo 'Restored the profile for the next start. A llama-svc process is still running.' >&2
        exit 1
    fi
    activate "$before" && s6 live start -t 120000 llama-srv 9>&- && ready_qwen && listener && aliases "$previous" || exit 1
    echo 'Verified the restored production router.' >&2
    exit "$rc"
}

sha f0736eb0621517288a2b7c9e91548bd2a30b511ebac1705ef96ed60a78b89cc4 "$base"
sha d9642bf9bd7e632fd908bfc4af2564509348bd8f6140bf702efe07ca48fe3c55 "$preset"
sha d933024c681f596df69b3445c9aa14baa6795167b3a71c68720a6e131540417a "$vk"
sha 621f74a1018c54c5c1c7eac59e2bde7ae540641c5c2de3bc59ddc84f359515a1 "$cache"
sed 's@/models-lru-176128\.ini @/models-lru-majorana-176128.ini @' "$base" >"$d/router.conf"
if cmp -s "$base" "$d/router.conf"; then exit 1; fi
cp "$preset" "$d/models.ini"
cat >>"$d/models.ini" <<'PRESET'

[majorana-1]
reasoning-budget = 512
model = /var/lib/llama/models/Majorana-1-Q2_K/Majorana-1-Q2_K.gguf
cache-type-v = q4_0
PRESET
old='inkling-2-mini qwen4-35b-a3b'
new='inkling-2-mini majorana-1 qwen4-35b-a3b'
listener
if test "$action" = deploy; then
    before=$base; target=$profile; previous=$old; expected=$new
    cmp "$conf" "$before"
    s6-setuidgid llama-svc test -r "$model" 9>&-
    sha "$model_sha" "$model"
    perl -c "$bench/inkling-prefill.pl" 9>&-
    perl -c "$bench/ticket-roundtrip.pl" 9>&-
    test -s "$bench/qwen-low-tool.request.json"
    card=
    for pci in /sys/bus/pci/devices/*; do
        if test "$(cat "$pci/vendor")/$(cat "$pci/device")" = '0x1002/0x747e'; then test -z "$card"; card=$pci; fi
    done
    board=$(cat "${card:?RX 7800 XT not found}/mem_info_vram_total")
    if test -f "$candidate"; then cmp "$d/models.ini" "$candidate"; else install -m 644 "$d/models.ini" "$candidate"; fi
    if test -f "$profile"; then cmp "$d/router.conf" "$profile"; else install -m 644 "$d/router.conf" "$profile"; fi
else
    before=$profile; target=$base; previous=$new; expected=$old
    cmp "$conf" "$before"
    cmp "$d/router.conf" "$profile"
    cmp "$d/models.ini" "$candidate"
fi
aliases "$previous"
trap restore EXIT
trap 'exit 1' INT TERM HUP
stop
activate "$target"
s6 live start -t 120000 llama-srv 9>&-
ready_qwen
listener
aliases "$expected"

if test "$action" = deploy; then
    for alias in "$ink" "$majorana"; do
        idle_loaded
        loading=$d/$alias.load
        (
            set -e
            while :; do
                used=$(cat "$card/mem_info_vram_used")
                avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
                printf '%s %s\n' "$((board-used))" "$avail"
                if test "$((board-used))" -lt 536870912 || test "$avail" -lt 4194304; then touch "$d/$alias.abort"; exit 1; fi
                sleep .25
            done
        ) >"$d/$alias.resources" 9>&- & sampler=$!
        checked_request 125 curl -q --noproxy '*' -fsS --max-time 120 -H 'Content-Type: application/json' \
            --data "{\"model\":\"$alias\"}" "$LLAMA_URL/models/load" >"$loading" 2>"$loading.stderr"
        perl -MJSON::PP -0777 -ne 'die unless decode_json($_)->{success}; $ok=1; END{exit !$ok}' "$loading"
        case $alias in
            "$ink") await_loaded "$ink" ink_worker ;;
            *) await_loaded "$majorana" worker "$majorana" "$model" ;;
        esac
        for tokens in 32768 172016; do
            checked_request 650 perl "$bench/inkling-prefill.pl" "$alias" "$tokens" >"$d/$alias.$tokens.timing" 2>"$d/$alias.$tokens.stderr"
            cat "$d/$alias.$tokens.timing"
        done
        MODEL="$alias" perl -MJSON::PP -0777 -ne 'my $j=decode_json($_); $j->{model}=$ENV{MODEL}; print encode_json($j)' \
            "$bench/qwen-low-tool.request.json" >"$d/$alias.tool.request" 9>&-
        checked_request 100 perl "$bench/ticket-roundtrip.pl" "$d/$alias.tool.request" >"$d/$alias.tool" 2>"$d/$alias.tool.stderr"
        printf '%s: exact ticket round trip.\n' "$alias"
        stop_sampler
        test ! -e "$d/$alias.abort"
        awk -v a="$alias" 'NR==1||$1<v{v=$1} NR==1||$2<r{r=$2} END{if(NR<10||v<536870912||r<4194304)exit 1; printf "%s: %.3f MiB free VRAM, %.3f GiB MemAvailable, %d samples.\n",a,v/1048576,r/1048576,NR}' "$d/$alias.resources"
    done
    idle_loaded
    post 120 '{"model":"qwen4-35b-a3b"}' models/load >"$d/qwen.load"
    perl -MJSON::PP -0777 -ne 'die unless decode_json($_)->{success}' "$d/qwen.load"
    await_loaded "$qwen" qwen_worker
fi
listener
aliases "$expected"
cmp "$conf" "$target"
trap - EXIT INT TERM HUP
printf 'Verified the live %s profile.\n' "${target##*/}"
