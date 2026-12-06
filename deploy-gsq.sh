#!/bin/sh
# Switch the pooled router to a qualified GSQ-RCO preset.
set -eu
umask 077
: "${LLAMA_URL:?WireGuard origin}" "${A:?absolute A.json path}" "${B:?absolute B.json path}"
candidate=$(realpath "${1:?qualified preset}")
batch=${2:?qualified Qwen batch size}
case $batch in 512|640|768|896) ;; *) exit 2 ;; esac
bench=$(CDPATH= cd -- "$(dirname -- "$0")/bench" && pwd)
case $LLAMA_URL in http://*:8080) ;; *) exit 2 ;; esac
wg=${LLAMA_URL#http://}
b=/var/lib/llama/benchmarks
p=/etc/s6/config/llama-profiles
conf=/etc/s6/config/llama.conf
preset=$p/models-lru-176128.ini
profile=$p/router-lru-indexer-pooled-176128.conf
service=/run/service/llama-srv
vk=/usr/local/lib/llama-rdna3-72017a5/libggml-vulkan.so.1
cache=/usr/local/lib/llama-cache-692c855/libllama-server-impl.so
m=qwen4-35b-a3b
old=/var/lib/llama/models/Qwen4-35B-A3B-AD-IQ2_XS/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf
new=/var/lib/llama/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
inkling=/var/lib/llama/models/Inkling-2-Mini-Q3_K_M/Inkling-2-Mini-Q3_K_M.gguf
exec 9>"$b/gpu.lock"
flock -n 9
d=$(mktemp -d "$b/deploy-gsq.XXXXXXXX")
echo "$d"
cmp -s "$conf" "$profile"
cp "$preset" "$d/atomic.ini"
cp "$candidate" "$d/gsq.ini"
awk -v old="$old" -v new="$new" -v batch="$batch" '
    /^\[/ {q=$0=="[qwen4-35b-a3b]"}
    q && /^\[/ {print; print "reasoning-budget = 768"; next}
    q && $0=="model = "old {$0="model = "new; model++}
    q && $0=="ubatch-size = 512" {
        if (batch != 512) print "batch-size = "batch
        $0="ubatch-size = "batch; ub++
    }
    {print}
    END {exit !(model==1 && ub==1)}' "$d/atomic.ini" >"$d/expected.ini"
cmp "$d/expected.ini" "$d/gsq.ini"
test "${new%00001-of-00002.gguf}00002-of-00002.gguf" -ef "${old%00001-of-00002.gguf}00002-of-00002.gguf"
s6-setuidgid llama-svc test -r "$new" 9>&-
sha256sum -c 9>&- <<EOF
69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3  $new
26f16377e547856c6135332d1d4fa7f7620b2ca0b25588d216b418edf5894169  $vk
621f74a1018c54c5c1c7eac59e2bde7ae540641c5c2de3bc59ddc84f359515a1  $cache
85b86e2f1afb3fc19276642564f4d0e8150e772953b92daab2722265d8a24c77  $A
f00cdb5d9cc2f0174f592cadf54c8f1593ab5886a88e51c856e2053bad2d37a7  $B
2625ef62772e55c73ea7a1a57d9b3ae2e352d08060bb1a421219cfff4c2e7352  $bench/full-window.pl
41d7e1c8818723f6f9d9d85a6be5f31f2e97ab428542b5efe6f375fbeb133de1  $bench/ticket-roundtrip.pl
1a5d9fd8583448dc76e241e370fb1c5231a4dcf21cca57c24ba8308c8e379833  $bench/qwen-low-tool.request.json
EOF
perl -c "$bench/full-window.pl"
perl -c "$bench/ticket-roundtrip.pl"
test -r "$bench/qwen-low-tool.request.json"
card=
for f in /sys/bus/pci/devices/*; do
    if test "$(cat "$f/vendor")/$(cat "$f/device")" = '0x1002/0x747e'; then test -z "$card"; card=$f; fi
done
test -n "$card"
board=$(cat "$card/mem_info_vram_total")
sampler=

get() { curl --noproxy '*' -fsS --max-time 5 "$LLAMA_URL/$1" 9>&-; }
idle() {
    get "metrics?model=$m&autoload=false" >"$d/metrics" &&
    awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{seen[$1]++;if($2!="0")bad=1} END{exit (bad || seen["llamacpp:requests_processing"]!=1 || seen["llamacpp:requests_deferred"]!=1)}' "$d/metrics"
}
check_worker() {
    get "props?model=$1&autoload=false" >"$d/props.json" &&
    MODEL_ALIAS=$1 perl -MJSON::PP -0777 -ne '
        my $j=decode_json($_); my $s=$j->{default_generation_settings}; my $p=$s->{params};
        die unless $s->{n_ctx}==176128 && $j->{total_slots}==1;
        if($ENV{MODEL_ALIAS} eq q(qwen4-35b-a3b)) {
            die unless abs($p->{temperature}-.8)<1e-5 && abs($p->{top_p}-.95)<1e-5 && $p->{top_k}==20 && $p->{presence_penalty}==.5 && $p->{repeat_penalty}==1;
        }' "$d/props.json" &&
    worker=$(pgrep -u llama-svc -P "$(s6-svstat -o pid "$service")" -x llama-server) &&
    awk -v vk="$vk" -v cache="$cache" -v model="$2" '$NF==vk{v=1} $NF==cache{c=1} $NF==model{m=1} END{exit !(v&&c&&m)}' "/proc/$worker/maps" &&
    tr '\000' '\n' <"/proc/$worker/cmdline" >"$d/$1.args" &&
    awk -v b="$3" -v u="$4" -v v="$5" -v budget="${6:-}" '
        p=="--batch-size"||p=="-b" {batch=$0}
        p=="--ubatch-size"||p=="-ub" {ub=$0}
        p=="--cache-type-k"||p=="-ctk" {k=$0}
        p=="--cache-type-v"||p=="-ctv" {val=$0}
        p=="--reasoning-budget" {reasoning=$0}
        {p=$0}
        END {exit !(batch==b && ub==u && k=="q8_0" && val==v && (budget=="" || reasoning==budget))}' "$d/$1.args"
}
ready() {
    for i in $(seq 1 60); do
        if idle 2>/dev/null; then check_worker "$m" "$1" "$2" "$2" q8_0 "${3:-}"; return $?; fi
        sleep 1
    done
    return 1
}
probe() {
    curl --noproxy '*' -fsS --max-time 120 -H 'Content-Type: application/json' --data \
        "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with just the word maple.\"}],\"temperature\":0,\"reasoning_effort\":\"low\",\"max_tokens\":192}" \
        "$LLAMA_URL/v1/chat/completions" >"$d/$1.probe" 9>&-
    perl -MJSON::PP -0777 -ne 'my $c=decode_json($_)->{choices}[0]; die unless $c->{finish_reason} eq "stop" && $c->{message}{content}=~/^\s*maple[.\s]*$/i' "$d/$1.probe"
}
activate() {
    install -m 644 "$1" "$preset.next" && mv -f "$preset.next" "$preset"
}
stop_sampler() {
    if test -n "$sampler"; then kill "$sampler" 2>/dev/null || :; wait "$sampler" 2>/dev/null || :; sampler=; fi
}
rollback() {
    rc=$?
    trap - EXIT INT TERM HUP
    stop_sampler
    if test "$(s6-svstat -o up "$service")" = true; then
        for i in $(seq 1 15); do if idle 2>/dev/null; then break; fi; sleep 1; done
        idle && s6 live stop -t 60000 llama-srv 9>&- || { echo 'Rollback needs a verified idle worker.' >&2; exit 1; }
    fi
    activate "$d/atomic.ini" && s6 live start -t 120000 llama-srv 9>&- &&
        ready "$old" 512 && cmp -s "$preset" "$d/atomic.ini" && cmp -s "$conf" "$profile" || { echo 'Could not verify the AtomicChat rollback.' >&2; exit 1; }
    echo 'Verified the restored AtomicChat worker.'
    exit "$rc"
}

idle
check_worker "$m" "$old" 512 512 q8_0
idle
trap rollback EXIT
trap 'exit 1' INT TERM HUP
s6 live stop -t 60000 llama-srv 9>&-
activate "$d/gsq.ini"
s6 live start -t 120000 llama-srv 9>&-
ready "$new" "$batch" 768
probe inkling-2-mini
check_worker inkling-2-mini "$inkling" 512 128 q4_0 512
probe "$m"
ready "$new" "$batch" 768
# Start the replay with a fresh Qwen slot after the two model checks.
idle
s6 live stop -t 60000 llama-srv 9>&-
s6 live start -t 120000 llama-srv 9>&-
ready "$new" "$batch" 768
(
    while :; do
        used=$(cat "$card/mem_info_vram_used")
        avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo)
        printf '%s %s\n' "$((board-used))" "$avail"
        if test "$((board-used))" -lt 536870912 || test "$avail" -lt 3145728; then
            touch "$d/abort"
            kill -TERM "$worker" 2>/dev/null || :
            exit 1
        fi
        sleep .25
    done
) >"$d/resources" 9>&- & sampler=$!
export LLAMA_URL
(cd "$d"; timeout -k 5 650 perl "$bench/full-window.pl" "$A" "$B" >results.jsonl) 9>&-
(cd "$d"; timeout -k 5 60 perl "$bench/ticket-roundtrip.pl" "$bench/qwen-low-tool.request.json" >tool.json) 9>&-
stop_sampler
test ! -e "$d/abort"
perl -MJSON::PP -ne '
    my @ids=qw(A1 B1 A2 B2 A-count); my @new=(172016,78176,23,23); my @cached=(0,13);
    my $i=$.-1; my $r=decode_json($_); my $t=$r->{timings};
    die unless defined $ids[$i] && $r->{id} eq $ids[$i] && $r->{correct} && $r->{stop} eq q(stop);
    die unless (!defined $new[$i] || $t->{prompt_n}==$new[$i]) && (!defined $cached[$i] || $t->{cache_n}==$cached[$i]);
    END {die unless $.==5}' "$d/results.jsonl"
if test "$batch" = 896; then
    perl -MJSON::PP -ne '
        my $r=decode_json($_);
        my $ms=$r->{timings}{prompt_ms}; my $wall=$r->{wall_s};
        exit !(defined($ms) && defined($wall) && $ms<100000 && $wall<100);
    ' "$d/results.jsonl" || { echo 'The cold prefill or request took at least 100 seconds.' >&2; exit 1; }
fi
awk 'NR==1||$1<v{v=$1} NR==1||$2<r{r=$2} END{if(!NR||v<536870912||r<4194304)exit 1; printf "Minimum free VRAM bytes / MemAvailable KiB: %.0f %d\n",v,r}' "$d/resources"
ss -H -ltn 'sport = :8080' | awk -v wg="$wg" '$4==wg{n++;next} $4!="127.0.0.1:8080" && $4!="[::1]:8080"{bad=1} END{exit (bad||n!=1)}'
ready "$new" "$batch" 768
cmp -s "$preset" "$d/gsq.ini"
cmp -s "$conf" "$profile"
cat "$d/results.jsonl" "$d/tool.json"
trap - EXIT INT TERM HUP
echo 'Verified GSQ-RCO on the live Qwen alias.'