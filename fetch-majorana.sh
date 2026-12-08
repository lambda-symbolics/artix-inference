#!/bin/sh
set -eu
umask 077
export LC_ALL=C
work=${1:?Set a work directory}
repo=SyzygyResearch/Majorana-1
rev=286650951c520d657809d1893a1bcf5b47047413
mkdir -p "$work/packed-source"
cd "$work"
curl -q -fsS --retry 3 --max-time 45 "https://huggingface.co/api/models/$repo/revision/$rev?blobs=true" -o metadata.json.part
test "$(jq -r .sha metadata.json.part)" = "$rev"
mv metadata.json.part metadata.json
jq -er '.siblings[]
    | select((.rfilename | startswith("packed/")) or (.rfilename | test("^(extras\\.safetensors|decode\\.py|.*\\.json|chat_template\\.jinja|README\\.md)$")))
    | [.rfilename, .size, (.lfs.sha256 // "-")] | @tsv' metadata.json > downloads.tsv
test "$(wc -l < downloads.tsv)" -eq 41
while IFS="$(printf '\t')" read -r name size hash; do
    case $name in ''|*..*|/*|*[!0-9A-Za-z._/-]*) exit 2 ;; esac
    target=packed-source/$name
    mkdir -p "$(dirname -- "$target")"
    if ! test -f "$target"; then
        partial=$target.part
        if ! test -f "$partial" || test "$(stat -c %s "$partial")" != "$size"; then
            curl -q -fLsS --retry 4 --max-time 900 -C - "https://huggingface.co/$repo/resolve/$rev/$name" -o "$partial"
        fi
        test "$(stat -c %s "$partial")" = "$size"
        if test "$hash" != -; then printf '%s  %s\n' "$hash" "$partial" | sha256sum -c; fi
        mv "$partial" "$target"
    else
        test "$(stat -c %s "$target")" = "$size"
        if test "$hash" != -; then printf '%s  %s\n' "$hash" "$target" | sha256sum -c; fi
    fi
done <downloads.tsv
printf 'Verified %s files.\n' "$(wc -l < downloads.tsv)"
