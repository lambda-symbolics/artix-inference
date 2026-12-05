#!/bin/sh
# Run one depth-one MTP trial after measuring a fresh non-speculative worker.
# Baseline samples: UNIX time, total RX VRAM used (bytes), MemAvailable (KiB).
set -eu
export LC_ALL=C MESA_VK_DEVICE_SELECT='1002:747e!' GGML_VK_TRY_SPARSE_PREFILL=1
umask 077
: "${LLAMA_URL:?WireGuard origin}" "${GRAPH_LIB:?isolated corrected libllama directory}" "${FIT:?mtp-fit binary}" "${BASELINE:?baseline memory.tsv}" "${CLIENT:?full-window.pl}" "${A:?A.json}" "${B:?B.json}"
base=/var/lib/llama/benchmarks
m=qwen4-35b-a3b; u=$LLAMA_URL; ep=http://127.0.0.1:18741
model=${MODEL:-/var/lib/llama/models/Qwen4-35B-A3B-AD-IQ2_XS/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf}
lib=/usr/local/lib/llama-rdna3-670550e
export LD_LIBRARY_PATH="$GRAPH_LIB:$lib:/usr/local/lib"
exec 9>"$base/gpu.lock"; flock -n 9
d=$(mktemp -d "$base/rebar-mtp-XXXXXXXX"); cd "$d"; echo "$d"
for f in "$CLIENT" "$A" "$B" "$BASELINE" "$GRAPH_LIB/libllama.so.1"; do test -r "$f"; done
cmp /etc/s6/config/llama.conf /etc/s6/config/llama-profiles/router-sparse-176128.conf
idle(){ curl -fs --max-time 4 --noproxy '*' "$u/metrics?model=$m&autoload=false" >metrics && awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{if ($2!=0) exit 1;n++}END{if(n!=2)exit 1}' metrics; }; idle
test -z "$(ss -H -ltn 'sport = :18741')"
s6-setuidgid llama-svc env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" /usr/local/bin/llama-cli --list-devices >devices 2>&1
awk '/^  Vulkan[0-9]+:/{n++;if ($0 !~ /RX 7800 XT/)exit 1}END{if(n!=1)exit 1}' devices
set -- /sys/bus/pci/devices/*; dev=; for pci do if test "$(cat "$pci/vendor")/$(cat "$pci/device")" = 0x1002/0x747e; then test -z "$dev"; dev=$pci; fi; done
test -n "$dev"; test "$(cat "$dev/power/control")" = on; total=$(cat "$dev/mem_info_vram_total"); test "$(cat "$dev/mem_info_vis_vram_total")" = "$total"
target_ub=${TARGET_UB:-512}; case $target_ub in 512|256|128) ;; *) exit 2;; esac
set -- --device Vulkan0 -m "$model" -c 176128 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -b 512 -ub "$target_ub" -t 6 -tb 6 --fit off
# Subtract the ordinary single-context estimate from the observed board peak, rounding up.
llama-fit-params -fitp on --device Vulkan0 -m "$model" -c 176128 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU -b 512 -ub 512 -t 6 >base-fit 2>&1
base_mib=$(awk '$1=="Vulkan0"{print $2+$3+$4}' base-fit); test -n "$base_mib"
peak=$(awk 'NF==3 && $2>hi{hi=$2}END{if(hi==0)exit 1;printf "%.0f\n",hi}' "$BASELINE")
over=$(((peak+1048575)/1048576-base_mib)); test "$over" -ge 0
# Use the larger measured overhead after a guarded draft run, if supplied.
if test "${DRAFT_OVER_MIB:-0}" -gt "$over"; then over=$DRAFT_OVER_MIB; fi
set -- "$@" --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0
# The control uses target ubatch 512. The tight-memory retry uses target 256, draft 128.
selected=; for ub in ${DRAFT_UBATCHES:-512 256 128}; do
    case $ub in 512|256|128|64) ;; *) exit 2;; esac
    "$FIT" "$@" --spec-draft-n-ubatch "$ub" >"fit-$ub.out" 2>"fit-$ub.err"
    bytes=$(awk -F= '$1=="combined_bytes"{print $2}' "fit-$ub.out"); test -n "$bytes"
    free_mib=$(((total-bytes)/1048576-over)); printf '%s %s %s %s\n' "$ub" "$bytes" "$over" "$free_mib" >>projections
    if test "$free_mib" -ge 544; then selected=$ub; break; fi
done
cat projections; test -n "$selected" || { echo 'No draft arm passes reserve + 32 MiB sampling allowance'; exit 3; }
idle; w=; sp=
stop_child(){ kill -TERM "$1" 2>/dev/null || :; for i in $(seq 1 50); do kill -0 "$1" 2>/dev/null || break; sleep .1; done; kill -KILL "$1" 2>/dev/null || :; wait "$1" 2>/dev/null || :; }
cleanup(){ rc=$?; trap - EXIT INT TERM HUP; if test -n "$sp"; then stop_child "$sp"; fi; if test -n "$w"; then stop_child "$w"; fi; unset LD_LIBRARY_PATH; s6 live start -t 120000 llama-srv; for i in $(seq 1 60); do if idle; then echo 'Restored production Qwen'; exit "$rc"; fi; sleep 1; done; exit 1; }; trap cleanup EXIT; trap 'exit 1' INT TERM HUP
s6 live stop -t 60000 llama-srv; for i in $(seq 1 30); do pgrep -u llama-svc -x llama-server >/dev/null || break; sleep 1; done; if pgrep -u llama-svc -x llama-server >/dev/null; then exit 1; fi
cd /; s6-setuidgid llama-svc env -i HOME=/var/lib/llama/home XDG_CACHE_HOME=/var/cache/llama PATH=/usr/local/bin:/usr/bin MESA_VK_DEVICE_SELECT="$MESA_VK_DEVICE_SELECT" GGML_VK_TRY_SPARSE_PREFILL=1 LD_LIBRARY_PATH="$LD_LIBRARY_PATH" /usr/local/bin/llama-server "$@" --spec-draft-n-ubatch "$selected" --alias "$m" --host 127.0.0.1 --port 18741 --metrics --no-webui --load-mode mmap --lazy-mode on --cache-ram 5120 --slot-prompt-similarity 0.90 >"$d/server.log" 2>&1 9>&- & w=$!; cd "$d"
(while kill -0 "$w" 2>/dev/null; do used=$(cat "$dev/mem_info_vram_used"); avail=$(awk '$1=="MemAvailable:"{print $2}' /proc/meminfo); printf '%s %s %s\n' "$(date +%s.%N)" "$used" "$avail"; if test "$avail" -lt 3145728 || test $((total-used)) -lt 536870912; then echo 'Resource guard' >abort; kill -TERM "$w"; break; fi; sleep .25; done) >memory.tsv 9>&- & sp=$!
for i in $(seq 1 60); do if curl -fs --max-time 2 "$ep/health" >/dev/null; then break; fi; kill -0 "$w"; sleep 1; done
curl -fs --max-time 2 "$ep/props" >props; perl -MJSON::PP -0777 -ne '$p=decode_json($_);die unless $p->{total_slots}==1 && $p->{default_generation_settings}{n_ctx}==176128' props
grep -Fq "$GRAPH_LIB/libllama.so.1" /proc/$w/maps; grep -Fq "$lib/libggml-vulkan.so.1" /proc/$w/maps
LLAMA_URL="$ep" timeout -k 5 680 perl "$CLIENT" "$A" "$B" >results.jsonl || { cat results.jsonl; tail -12 server.log; exit 1; }
cat results.jsonl
if test -n "${TOOL_CLIENT:-}"; then LLAMA_URL="$ep" timeout -k 5 60 perl "$TOOL_CLIENT" "${TOOL_FIXTURE:?}" >tool.json; cat tool.json; fi
awk 'NR==1||$2>h{h=$2}NR==1||$3<l{l=$3}END{print "peak board bytes/min host available KiB",h,l}' memory.tsv
