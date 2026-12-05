#!/bin/sh
# Run only against a fresh worker reserved for this benchmark.
set -eu
umask 077
bench=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
run=$(mktemp -d "${TMPDIR:-/tmp}/long-chats.XXXXXXXX")
cd "$run"
printf 'Evidence: %s\n' "$run"
sbcl --script "$bench/make-long-prompts.lisp" > A.txt
jq -Rs '{model:"qwen4-35b-a3b",messages:[{role:"user",content:.}],temperature:0,reasoning_effort:"low",max_tokens:192}' A.txt > A.json
jq '.messages[0].content |= ((split("\n")|.[0:3380]|join("\n"))|gsub("cedar";"spruce")|gsub("amberlark";"bluejay")|"Review B, separate ledger.\n"+.+"\nReply with only the approval word for build spruce.")' A.json > B.json
sha256sum -c <<'HASHES'
85b86e2f1afb3fc19276642564f4d0e8150e772953b92daab2722265d8a24c77  A.json
f00cdb5d9cc2f0174f592cadf54c8f1593ab5886a88e51c856e2053bad2d37a7  B.json
HASHES
case ${1:-} in --prepare) exit 0;; '') :;; *) echo 'Usage: long-chats.sh [--prepare]' >&2; exit 2;; esac
url=${LLAMA_URL:?set LLAMA_URL to the reserved worker origin}
for id in A B A-return B-return; do
    case $id in A*) word=amberlark;; B*) word=bluejay;; esac
    curl --noproxy '*' -fsS --max-time 500 -H 'Content-Type: application/json' \
        --data-binary "@$id.json" -o "$id.reply" -w '%{time_total}\n' \
        "$url/v1/chat/completions" > "$id.wall"
    jq -ce --arg id "$id" --arg word "$word" --argjson wall "$(cat "$id.wall")" '
        select(.choices[0].finish_reason == "stop" and (.choices[0].message.content|ascii_downcase|test("^\\s*"+$word+"[.\\s]*$"))) |
        select($id != "A" or (.timings.cache_n == 0 and .timings.prompt_n == 172016)) |
        select($id != "B" or .usage.prompt_tokens == 78189) |
        select(($id|endswith("-return")|not) or .timings.cache_n > 0.95 * .usage.prompt_tokens) |
        {id:$id,answer:.choices[0].message.content,wall_s:$wall,total:.usage.prompt_tokens,timings}' "$id.reply"
    case $id in A|B)
        jq --slurpfile r "$id.reply" '.messages += [$r[0].choices[0].message,{role:"user",content:"What was our approval word? Reply with that word alone."}]' "$id.json" > "$id-return.json";;
    esac
done
