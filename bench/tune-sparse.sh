#!/bin/sh
# Run one isolated trial on the deployed Artix host. Requires the live slot to be reserved.
# Set MODE to plan, cache, prefill, full, trace, profile or decode. Set LLAMA_URL to the active WireGuard router.
set -eu
umask 077
b=/var/lib/llama/benchmarks
u=${LLAMA_URL:?set the existing router origin}; m=qwen4-35b-a3b
lib=${VULKAN_LIB:-/usr/local/lib/llama-rdna3-670550e}
model=${MODEL:-/var/lib/llama/models/Qwen4-35B-A3B-AD-IQ2_XS/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf}
port=18741; ep=http://127.0.0.1:$port; mode=${MODE:?}; ub=${UB:-512}; batch=${BATCH:-512}; tb=${TB:-6}
d=$(mktemp -d "$b/tune-sparse-XXXXXXXX"); cd "$d"; echo "$d ($mode, batch=$batch/$ub, threads-batch=$tb)"
exec 9>"$b/gpu.lock"; flock -n 9
verify_graph=${VERIFY_GRAPH_LIB:-0}
case $verify_graph in 0|1) ;; *) exit 2 ;; esac
case ${COMPACT_QSA:-0} in
    0) unset LLAMA_TRY_COMPACT_QSA ;;
    1)
        case $mode in full|plan|trace) ;; *) exit 2 ;; esac
        verify_graph=1
        export LLAMA_TRY_COMPACT_QSA=1
        ;;
    *) exit 2 ;;
esac
if test "$verify_graph" = 1; then
    s6-setuidgid llama-svc test -r "$lib/libllama.so.1" 9>&-
fi
case ${TRACE_COMPACT_QSA:-0} in 0|1) ;; *) exit 2 ;; esac
case ${PREFILL_GPU_PROFILE:-0} in
    0) profile_env= ;;
    1)
        test "$mode" = prefill
        profile_env='GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000'
        ;;
    *) exit 2 ;;
esac
s6-setuidgid llama-svc test -r "$lib/libggml-vulkan.so.1" 9>&-
p=/etc/s6/config/llama-profiles
known=
for conf in router-sparse-176128 router-prefill-176128 router-lru-176128 \
    router-lru-routed-176128 router-lru-dense-f16-176128 router-lru-indexer-bt1-176128 \
    router-lru-indexer-pooled-176128 router-lru-radix-hc-176128; do
    if cmp -s /etc/s6/config/llama.conf "$p/$conf.conf"; then
        known=$conf
        break
    fi
done
test -n "$known" || { echo 'Unrecognized live router profile' >&2; exit 1; }
export MESA_VK_DEVICE_SELECT='1002:747e!'
s6-setuidgid llama-svc env LD_LIBRARY_PATH="$lib" llama-cli --list-devices > devices 2>&1
awk '/^  Vulkan[0-9]+:/{n++; if ($0 !~ /RX 7800 XT/) exit 1} END{if (n != 1) exit 1}' devices
card=; for pci in /sys/bus/pci/devices/*; do if test "$(cat "$pci/vendor")/$(cat "$pci/device")" = '0x1002/0x747e'; then test -z "$card"; card=$pci; fi; done; test -n "$card"
profile=${POWER_PROFILE:-default}; restore_power=; case $profile in default) :;; compute) test "$(cat "$card/power_dpm_force_performance_level")" = auto; grep -Eq '^ *0 +BOOTUP_DEFAULT\*:' "$card/pp_power_profile_mode"; grep -Eq '^ *5 +COMPUTE +:' "$card/pp_power_profile_mode";; *) exit 2;; esac
idle(){ curl -q --noproxy '*' -fsS --max-time 5 "$u/metrics?model=$m&autoload=false" > metrics 9>&- && awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{seen[$1]++;if($2!="0")bad=1}END{if(bad||seen["llamacpp:requests_processing"]!=1||seen["llamacpp:requests_deferred"]!=1)exit 1}' metrics; }; idle
case $mode in plan) :;; prefill|trace) : "${REQUEST:?give an absolute path to the benchmark JSON}"; test -r "$REQUEST";; full) for f in "${CLIENT:?full-window.pl}" "${A:?A.json}" "${B:?B.json}"; do test -r "$f"; done;; cache|decode) test -r "${CLIENT:?path to the benchmark client}";; profile) test -r "${PROFILE:?path to profile-vulkan-prefill.sh}";; *) exit 2;; esac
set -- --device Vulkan0 -m "$model" -c 176128 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -t 6 -tb "$tb" -b "$batch" -ub "$ub"
if test "$mode" = plan || test "$mode" = prefill || test "$mode" = full || test "$mode" = trace; then
    env LD_LIBRARY_PATH="$lib" GGML_VK_TRY_SPARSE_PREFILL=1 llama-fit-params -fitp on "$@" > fit.log 2>&1
    cat fit.log
    # Include observed non-planner use on top of the estimate. Enforce a 512 MiB reserve.
    estimate=$(awk '$1=="Vulkan0"{print $2+$3+$4}' fit.log); test -n "$estimate"
    test "$mode" != plan || exit 0
    if test $((estimate+${EXTRA_MIB:?measured non-planner allowance}+512)) -gt $(( $(cat "$card/mem_info_vram_total")/1048576 )); then echo 'Skip: projected board headroom below 512 MiB'; exit 0; fi
fi
test -z "$(ss -H -ltn "sport = :$port")"; srv=; sampler=
stop_child(){ kill -TERM "$1" 2>/dev/null || :; for i in $(seq 1 50); do kill -0 "$1" 2>/dev/null || break; sleep .1; done; kill -KILL "$1" 2>/dev/null || :; wait "$1" 2>/dev/null || :; }
idle
cleanup(){ rc=$?; trap - EXIT INT TERM HUP; if test -n "$sampler"; then stop_child "$sampler"; fi; if test -n "$srv"; then stop_child "$srv"; fi; if test -n "$restore_power"; then echo 0 >"$card/pp_power_profile_mode" || rc=1; echo auto >"$card/power_dpm_force_performance_level" || rc=1; grep -Eq '^ *0 +BOOTUP_DEFAULT\*:' "$card/pp_power_profile_mode" || rc=1; test "$(cat "$card/power_dpm_force_performance_level")" = auto || rc=1; fi; s6 live start -t 120000 llama-srv; for i in $(seq 1 90); do if idle; then echo 'Restored sparse Qwen'; exit "$rc"; fi; sleep 1; done; exit 1; }; trap cleanup EXIT; trap 'exit 1' HUP TERM INT
s6 live stop -t 60000 llama-srv 9>&-; for i in $(seq 1 40); do pgrep -u llama-svc -x llama-server >/dev/null || break; sleep 1; done; if pgrep -u llama-svc -x llama-server >/dev/null; then exit 1; fi
if test "$profile" = compute; then restore_power=1; echo manual >"$card/power_dpm_force_performance_level"; echo 5 >"$card/pp_power_profile_mode"; grep -Eq '^ *5 +COMPUTE\*:' "$card/pp_power_profile_mode"; fi
cat "$card/pp_power_profile_mode" >power.profile; cat "$card/power_dpm_force_performance_level" >power.dpm; hw=$(echo "$card"/hwmon/hwmon*); cat "$hw/power1_cap" >power.cap
if test "$mode" = profile; then cd /; s6-setuidgid llama-svc env LD_LIBRARY_PATH="$lib" GGML_VK_TRY_SPARSE_PREFILL=1 N_PROMPT="${N_PROMPT:?}" XDG_CACHE_HOME=/var/cache/llama HOME=/var/lib/llama/home sh "$PROFILE"; exit; fi
if test "$mode" = decode; then
    # Bound draft memory. This arm measures generation at short context, not 172k prefill.
    set -- --device Vulkan0 -m "$model" -c 8192 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -t 6 -tb 6 -b 512 -ub 512
    case ${MTP:-0} in 0) :;; 1) set -- "$@" --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0;; *) exit 2;; esac
fi
if test -n "${REASONING_BUDGET:-}"; then
    case $REASONING_BUDGET in *[!0-9]*) exit 2 ;; esac
    set -- "$@" --reasoning-budget "$REASONING_BUDGET"
fi
worker_lib=$lib
if test "$mode" = decode && test -n "${GRAPH_LIB:-}"; then
    test -r "$GRAPH_LIB/libllama.so.1"; worker_lib=$GRAPH_LIB:$lib
fi
case ${QSA_MODE:-base} in base) extra=;; early) extra=GGML_VK_TRY_EARLY_QSA=1;; direct) extra=GGML_VK_TRY_DIRECT_QSA=1;; *) exit 2;; esac
if test "${COMPACT_QSA:-0}" = 1; then extra="$extra LLAMA_TRY_COMPACT_QSA=1"; fi
if test "${TRACE_COMPACT_QSA:-0}" = 1; then extra="$extra GGML_VK_TRACE_QUERY_ROWS=1"; fi
case ${INDEXER_BT32:-0} in 0) :;; 1) extra="$extra GGML_VK_TRY_INDEXER_BT32=1";; *) exit 2;; esac
case ${INDEXER_BT1:-0} in 0) :;; 1) extra="$extra GGML_VK_TRY_INDEXER_BT1=1";; *) exit 2;; esac
case ${INDEXER_POOL_CELLS:-0} in 0) :;; 1) test "${INDEXER_BT1:-0}" = 1; extra="$extra GGML_VK_TRY_INDEXER_POOL_CELLS=1";; *) exit 2;; esac
case ${TRACE_INDEXER_BT1:-0} in 0) :;; 1) extra="$extra GGML_VK_TRACE_INDEXER_BT1=1";; *) exit 2;; esac
case ${EXPERT_BN16:-0} in 0) :;; 1) extra="$extra GGML_VK_TRY_IQ2_MMID_BN16=1";; *) exit 2;; esac
case ${QWEN_EXPERT_BN16:-0} in 0) :;; 1) extra="$extra GGML_VK_TRY_QWEN_IQ2_MMID_BN16=1";; *) exit 2;; esac
case ${TRACE_QWEN_MMID:-0} in 0) :;; 1) extra="$extra GGML_VK_TRACE_QWEN_MMID=1";; *) exit 2;; esac
case ${TRACE_DENSE_K:-0} in 0) :;; 1) extra="$extra GGML_VK_TRACE_DENSE_K=1";; *) exit 2;; esac
case ${TRY_DENSE_K_F16:-0} in 0) :;; 1) extra="$extra GGML_VK_TRY_DENSE_K_F16=1";; *) exit 2;; esac
case ${HC_UP_F16:-0} in 0) :;; 1) extra="$extra GGML_VK_TRY_HC_UP_F16=1";; *) exit 2;; esac
case ${TRACE_HC_UP:-0} in 0) :;; 1) extra="$extra GGML_VK_TRACE_HC_UP=1";; *) exit 2;; esac
case ${POOL_TOPK_RADIX:-0} in 0) :;; 1) extra="$extra GGML_VK_TRY_POOL_TOPK_RADIX=1";; *) exit 2;; esac
case ${TRACE_POOL_TOPK:-0} in 0) :;; 1) test "$mode" = trace; extra="$extra GGML_VK_PIPELINE_STATS=topk";; *) exit 2;; esac
if test -n "${CACHE_LIB:-}"; then
    test -r "$CACHE_LIB/libllama-server-impl.so"; worker_lib=$CACHE_LIB:$worker_lib
    case ${RESERVE_MIB:?} in ''|*[!0-9]*) exit 2;; esac; test "$RESERVE_MIB" -gt 0
    extra="$extra LLAMA_CACHE_RAM_RESERVE_MIB=$RESERVE_MIB"
fi
if test "$mode" = cache; then set -- "$@" -lv "${VERBOSITY:-3}"; fi
cd /; s6-setuidgid llama-svc env -i MESA_VK_DEVICE_SELECT="$MESA_VK_DEVICE_SELECT" HOME=/var/lib/llama/home XDG_CACHE_HOME=/var/cache/llama PATH=/usr/local/bin:/usr/bin LD_LIBRARY_PATH="$worker_lib" GGML_VK_TRY_SPARSE_PREFILL=1 $extra $profile_env /usr/local/bin/llama-server "$@" --alias "$m" --host 127.0.0.1 --port "$port" --no-webui --metrics -np 1 --fit off --load-mode mmap --lazy-mode on --cache-ram "${CACHE_MIB:-5120}" --slot-prompt-similarity "${SIM:-0.90}" --ctx-checkpoints "${CHECKPOINTS:-32}" --checkpoint-min-step "${SPACING:-8192}" >"$d/server.log" 2>&1 9>&- & srv=$!; cd "$d"
i=0; until curl -fs --max-time 2 "$ep/health" >/dev/null; do i=$((i+1)); kill -0 "$srv" && test "$i" -le 90 || { tail -12 server.log; exit 1; }; sleep 1; done
vk=$(realpath "$lib/libggml-vulkan.so.1")
awk -v path="$vk" '$NF==path{found=1} END{exit !found}' "/proc/$srv/maps"
if test "$verify_graph" = 1; then
    graph=$(realpath "$lib/libllama.so.1")
    awk -v path="$graph" '$NF==path{found=1} END{exit !found}' "/proc/$srv/maps"
fi
if test "$mode" = decode && test -n "${GRAPH_LIB:-}"; then grep -Fq "$GRAPH_LIB/libllama.so.1" /proc/$srv/maps; fi
if test -n "${CACHE_LIB:-}"; then grep -Fq "$CACHE_LIB/libllama-server-impl.so" /proc/$srv/maps; fi
(while kill -0 "$srv" 2>/dev/null; do used=$(cat "$card/mem_info_vram_used"); avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo); printf '%s %s %s %s\n' "$used" "$avail" "$(cat "$hw/power1_average" 2>/dev/null || echo NA)" "$(cat "$hw/temp1_input")"; if test "$avail" -lt 3145728 || test $(( $(cat "$card/mem_info_vram_total")-used )) -lt 536870912; then echo 'Resource guard' >abort; kill -TERM "$srv"; break; fi; sleep .25; done) >resources 9>&- & sampler=$!
if test "$mode" = cache; then LLAMA_URL="$ep" timeout -k 5 240 perl "$CLIENT" "${CACHE_CASE:-retain}" >cache.jsonl; cat cache.jsonl
elif test "$mode" = decode; then LLAMA_URL="$ep" timeout -k 5 90 perl "$CLIENT" >decode.jsonl; cat decode.jsonl
elif test "$mode" = full; then LLAMA_URL="$ep" timeout -k 5 650 perl "$CLIENT" "$A" "$B" >results.jsonl 9>&-; cat results.jsonl; if test -n "${TOOL_CLIENT:-}"; then LLAMA_URL="$ep" timeout -k 5 60 perl "$TOOL_CLIENT" "${TOOL_FIXTURE:?}" >tool.json 9>&-; cat tool.json; fi
elif test "$mode" = trace; then
    curl -fsS --noproxy '*' --max-time 60 -H 'Content-Type: application/json' --data-binary "@$REQUEST" -o response.json "$ep/v1/chat/completions" 9>&-
    perl -MJSON::PP -0777 -ne 'my $v=decode_json($_)->{timings}; die unless $v->{cache_n}==0 && $v->{prompt_n}>=10000 && $v->{predicted_n}==1; print encode_json($v),"\n"' response.json
else
    curl -fsS --noproxy '*' --max-time 250 -H 'Content-Type: application/json' --data-binary "@$REQUEST" -w '%{time_total}\n' -o response.json "$ep/v1/chat/completions" >wall
    perl -MJSON::PP -0777 -ne '$j=decode_json($_);$v=$j->{timings};$c=$j->{choices}[0];print encode_json({answer=>$c->{message}{content},timings=>$v}),"\n";die unless $v->{cache_n}==0 && $v->{prompt_n}==$ENV{TOKENS} && lc($c->{message}{content}) eq $ENV{WORD} && $c->{finish_reason} eq "stop"' response.json
fi
awk 'NR==1||$1>hi{hi=$1}NR==1||$2<lo{lo=$2}END{print "max board bytes / min available KiB",hi,lo}' resources
