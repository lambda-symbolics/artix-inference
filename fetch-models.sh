#!/bin/sh
# Download the three model files at the tested revisions. Resume interrupted downloads.
set -eu
sums=$(realpath "$(dirname "$0")/SHA256SUMS")
root=${1:?usage: fetch-models.sh MODEL_DIRECTORY}
mkdir -p "$root"
cd "$root"
while read -r hash path; do
    case $path in
        Qwen4-*/*) base=https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/0e9b4ef1e8e09de0072a0c64200ae88d24c500cb/split-ple/AD-IQ2_XS ;;
        Inkling-*/*) base=https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF/resolve/1af1385313b9c9abf93ad7b69a29508575122390 ;;
        *) exit 1 ;;
    esac
    mkdir -p "${path%/*}"
    if test -f "$path"; then
        printf '%s  %s\n' "$hash" "$path" | sha256sum -c -
    else
        curl --fail --location --retry 4 --continue-at - --output "$path.part" "$base/${path##*/}"
        printf '%s  %s\n' "$hash" "$path.part" | sha256sum -c -
        mv "$path.part" "$path"
    fi
done < "$sums"
