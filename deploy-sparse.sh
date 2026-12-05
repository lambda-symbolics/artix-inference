#!/bin/sh
# Switch an idle, already configured Artix router to the tested Vulkan library.
# Usage: LLAMA_URL=http://<wg-address>:8080 sh deploy-sparse.sh /absolute/path/to/libggml-vulkan.so.1
set -eu
umask 077
u=${LLAMA_URL:?set the existing WireGuard router origin}
src=${1:?supply the fork library built against the installed 1579b025 engine}
pin='MESA_VK_DEVICE_SELECT=1002:747e!'
case ${PREFILL_BUILD:-670550e} in
  670550e) rev=670550e; from=router-cached-176128; to=router-sparse-176128; oldenv=$pin; extra=;;
  d4e7672) rev=d4e7672; from=router-sparse-176128; to=router-prefill-176128; oldenv="$pin LD_LIBRARY_PATH=/usr/local/lib/llama-rdna3-670550e GGML_VK_TRY_SPARSE_PREFILL=1"; extra=' GGML_VK_TRY_EARLY_QSA=1 GGML_VK_TRY_INDEXER_BT32=1';;
  *) echo 'Unknown prefill build' >&2; exit 2;;
esac
lib=/usr/local/lib/llama-rdna3-$rev
conf=/etc/s6/config/llama.conf
p=/etc/s6/config/llama-profiles
b=/var/lib/llama/benchmarks
exec 9>"$b/gpu.lock"; flock -n 9
d=$(mktemp -d "$b/deploy-sparse-XXXXXXXX")
cd "$d"
printf 'Evidence: %s\n' "$d"
m=qwen4-35b-a3b
idle(){ curl --noproxy '*' -fsS --max-time 10 "$u/metrics?model=$m&autoload=false" > metrics && awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{if($2!=0)exit 1;n++}END{if(n!=2)exit 1}' metrics; }
probe(){ curl --noproxy '*' -fsS --max-time 120 -H 'Content-Type: application/json' --data "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with just the word maple.\"}],\"temperature\":0,\"reasoning_effort\":\"low\",\"max_tokens\":192}" "$u/v1/chat/completions" > "$1.reply"; perl -MJSON::PP -0777 -ne '$c=decode_json($_)->{choices}[0];die "wrong response" unless $c->{finish_reason} eq "stop" && $c->{message}{content}=~/^\s*maple[.\s]*$/i' "$1.reply"; }
activate(){ install -m 644 "$1" "$conf.next" && mv -f "$conf.next" "$conf"; }
idle
cmp "$conf" "$p/$from.conf"
grep -Fxq "ENVIRONMENT=\"$oldenv\"" "$conf"
install -d -m 755 "$lib"
if test -e "$lib/libggml-vulkan.so.1"; then cmp "$src" "$lib/libggml-vulkan.so.1"; else install -m 755 "$src" "$lib/libggml-vulkan.so.1"; fi
env LD_LIBRARY_PATH="$lib" ldd /usr/local/bin/llama-server > ldd.txt
grep -Fq "$lib/libggml-vulkan.so.1" ldd.txt
s6-setuidgid llama-svc env "$pin" LD_LIBRARY_PATH="$lib" /usr/local/bin/llama-cli --list-devices > devices 2>&1
awk '/^  Vulkan[0-9]+:/{n++; if ($0 !~ /RX 7800 XT/) exit 1} END{if (n != 1) exit 1}' devices
sed "s|^ENVIRONMENT=.*$|ENVIRONMENT=\"$pin LD_LIBRARY_PATH=$lib GGML_VK_TRY_SPARSE_PREFILL=1$extra\"|" "$conf" > sparse.conf
install -m 644 sparse.conf "$p/$to.conf"
rollback(){ trap - EXIT INT TERM HUP; echo "Restoring $from" >&2; s6 live stop -t 60000 llama-srv && activate "$p/$from.conf" && s6 live start -t 120000 llama-srv && probe "$m" && idle; }
idle
trap rollback EXIT; trap 'exit 1' INT TERM HUP
s6 live stop -t 60000 llama-srv
activate "$p/$to.conf"
s6 live start -t 120000 llama-srv
window(){ curl --noproxy '*' -fsS --max-time 10 "$u/props?model=$1&autoload=false" | perl -MJSON::PP -0777 -ne '$p=decode_json($_);die unless $p->{default_generation_settings}{n_ctx}==176128 && $p->{total_slots}==1'; }
probe "$m"; probe inkling-2-mini; window inkling-2-mini; probe "$m"; window "$m"
w=$(pgrep -u llama-svc -P "$(s6-svstat -o pid /run/service/llama-srv)" -x llama-server)
grep -Fq "$lib/libggml-vulkan.so.1" "/proc/$w/maps"
tr '\000' '\n' <"/proc/$w/environ" | grep -Fxq GGML_VK_TRY_SPARSE_PREFILL=1
for flag in $extra; do tr '\000' '\n' <"/proc/$w/environ" | grep -Fxq "$flag"; done
if test -n "${TOOL_CLIENT:-}"; then LLAMA_URL="$u" timeout -k 5 60 perl "$TOOL_CLIENT" "${TOOL_FIXTURE:?}" >tool.json; fi
idle
trap - EXIT INT TERM HUP
printf 'Sparse router active. Both model checks passed.\n'
