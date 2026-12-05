#!/bin/sh
# Switch an idle router to the tested server cache implementation and keep the previous profile.
set -eu
umask 077
: "${LLAMA_URL:?WireGuard origin}" "${CACHE_REV:?engine revision}" "${TOOL_CLIENT:?ticket-roundtrip.pl}" "${TOOL_FIXTURE:?ticket request}"
src=${1:?path to qualified libllama-server-impl.so}; u=$LLAMA_URL; m=qwen4-35b-a3b
case $CACHE_REV in *[!0-9a-f]*|'') exit 2;; esac
b=/var/lib/llama/benchmarks; p=/etc/s6/config/llama-profiles; conf=/etc/s6/config/llama.conf
exec 9>"$b/gpu.lock"; flock -n 9
d=$(mktemp -d "$b/deploy-cache-XXXXXXXX"); cd "$d"; echo "$d"
from=router-prefill-176128; vk=/usr/local/lib/llama-rdna3-d4e7672
cmp "$conf" "$p/$from.conf"; test -r "$src"; test -r "$vk/libggml-vulkan.so.1"; impl=/usr/local/lib/llama-cache-$CACHE_REV
idle(){ curl -fsS --noproxy '*' --max-time 5 "$u/metrics?model=$m&autoload=false" >metrics && awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{if($2!=0)exit 1;n++}END{if(n!=2)exit 1}' metrics; }; idle
stage(){ if test -e "$2"; then cmp "$1" "$2"; else install -m "$3" "$1" "$2"; fi; }
install -d -m755 "$impl"; stage "$src" "$impl/libllama-server-impl.so" 755
env LD_LIBRARY_PATH="$impl:$vk" ldd -r /usr/local/bin/llama-server >libs; if grep -F 'undefined symbol' libs; then exit 1; fi
grep -Fq "$impl/libllama-server-impl.so" libs; grep -Fq "$vk/libggml-vulkan.so.1" libs
old=$p/models-cached-176128.ini; new=$p/models-lru-176128.ini
# With 15 GiB usable on this machine, the 4 GiB reserve binds before the 12 GiB ceiling.
grep -Fxq 'cache-ram = 0' "$old"; grep -Fxq 'cache-ram = 5120' "$old"
sed -e 's/^cache-ram = 0$/cache-ram = 12288/' -e 's/^cache-ram = 5120$/cache-ram = 12288/' "$old" >lru.ini
stage lru.ini "$new" 644
grep -Fq "LD_LIBRARY_PATH=$vk " "$conf"; grep -Fq -- "--models-preset $old " "$conf"
sed -e "s|LD_LIBRARY_PATH=$vk |LD_LIBRARY_PATH=$impl:$vk LLAMA_CACHE_RAM_RESERVE_MIB=4096 |" -e "s|--models-preset $old |--models-preset $new |" "$conf" >lru.conf
stage lru.conf "$p/router-lru-176128.conf" 644
activate(){ install -m644 "$1" "$conf.next" && mv -f "$conf.next" "$conf"; }
probe(){ curl -fsS --noproxy '*' --max-time 120 -H 'Content-Type: application/json' --data "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with just the word maple.\"}],\"temperature\":0,\"reasoning_effort\":\"low\",\"max_tokens\":192}" "$u/v1/chat/completions" >reply; perl -MJSON::PP -0777 -ne '$c=decode_json($_)->{choices}[0];die unless $c->{finish_reason} eq "stop" && $c->{message}{content}=~/^\s*maple[.\s]*$/i' reply; }
check_worker(){ curl -fsS --noproxy '*' --max-time 5 "$u/props?model=$1&autoload=false" | perl -MJSON::PP -0777 -ne '$p=decode_json($_);die unless $p->{default_generation_settings}{n_ctx}==176128 && $p->{total_slots}==1'; w=$(pgrep -u llama-svc -P "$(s6-svstat -o pid /run/service/llama-srv)" -x llama-server); grep -Fq "$impl/libllama-server-impl.so" /proc/$w/maps; grep -Fq "$vk/libggml-vulkan.so.1" /proc/$w/maps; tr '\000' '\n' </proc/$w/environ | grep -Fxq LLAMA_CACHE_RAM_RESERVE_MIB=4096; tr '\000' '\n' </proc/$w/cmdline | grep -Fxq 12288; }
rollback(){ trap - EXIT INT TERM HUP; echo "Restoring $from" >&2; s6 live stop -t 60000 llama-srv && activate "$p/$from.conf" && s6 live start -t 120000 llama-srv && probe "$m" && idle; }
idle; trap rollback EXIT; trap 'exit 1' INT TERM HUP
s6 live stop -t 60000 llama-srv; activate "$p/router-lru-176128.conf"; s6 live start -t 120000 llama-srv
probe "$m"; check_worker "$m"; probe inkling-2-mini; check_worker inkling-2-mini; probe "$m"; check_worker "$m"
LLAMA_URL="$u" timeout -k 5 60 perl "$TOOL_CLIENT" "$TOOL_FIXTURE" >ticket.json; idle
trap - EXIT INT TERM HUP; echo 'Both workers passed. Qwen is loaded.'
