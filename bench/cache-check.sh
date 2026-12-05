#!/bin/sh
# Measure two chats with identical tools and a long common system prefix.
set -eu
umask 077
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
run=$(mktemp -d "${TMPDIR:-/tmp}/shared-prefix.XXXXXXXX")
cd "$run"
url=${LLAMA_URL:?set LLAMA_URL to the WireGuard origin without /v1}
model=qwen4-35b-a3b
idle() {
    curl --noproxy '*' -fsS --max-time 8 "$url/metrics?model=$model&autoload=false" > metrics
    awk '$1=="llamacpp:requests_processing"||$1=="llamacpp:requests_deferred"{if($2!=0)exit 1;n++}END{if(n!=2)exit 1}' metrics
}
submit() {
    idle
    curl --noproxy '*' -fsS --max-time 90 -H 'Content-Type: application/json' --data-binary "@$1.json" -o "$1.reply" -w '%{time_total}\n' "$url/v1/chat/completions" > "$1.wall"
    jq -c --arg test "$1" --arg wall "$(cat "$1.wall")" '{test:$test,wall_s:($wall|tonumber),answer:.choices[0].message.content,stop:.choices[0].finish_reason,prompt:.usage.prompt_tokens,cached:.timings.cache_n,new:.timings.prompt_n}' "$1.reply"
}
for pair in A:maple B:willow; do
    id=${pair%:*}
    word=${pair#*:}
    jq --arg word "$word" --arg n "$id" '.messages=[{role:"system",content:("Each user has a separate ledger. Answer the user directly without tools.\n" + ([range(0;450)|"Common catalogue entry \(.) is available."]|join("\n")))},{role:"user",content:("My marker is " + $word + ".\n" + ([range(0;135)|"Private " + $n + " entry \(.) filed."]|join("\n")) + "\nRepeat my marker. Reply with one word.")}]' "$dir/qwen-low-tool.request.json" > "$id.json"
    submit "$id"
    jq --slurpfile reply "$id.reply" '.messages += [$reply[0].choices[0].message,{role:"user",content:"What is my marker? Reply with one word."}]' "$id.json" > "$id-return.json"
done
submit A-return
submit B-return
jq -ne --slurpfile a A-return.reply --slurpfile b B-return.reply 'def ok($r;$w): ($r.choices[0].message.content|ascii_downcase|test("^\\s*"+$w+"[.\\s]*$")) and $r.choices[0].finish_reason=="stop" and ($r.timings.cache_n > $r.usage.prompt_tokens*0.95); ok($a[0];"maple") and ok($b[0];"willow")'
printf 'Evidence: %s\n' "$run"
