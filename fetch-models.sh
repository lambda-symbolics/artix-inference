#!/bin/sh
# Fetch the pinned models and share the Qwen n-gram shard.
set -eu
sums=$(realpath "$(dirname "$0")/SHA256SUMS")
root=${1:?usage: fetch-models.sh MODEL_DIRECTORY}
mkdir -p "$root"
cd "$root"
while read -r hash path; do
    case $path in
        Qwen4-35B-A3B-GSQ-RCO-IQ2_S/*-00002-of-00002.gguf)
            if ! test -e "$path"; then
                table=Qwen4-35B-A3B-AD-IQ2_XS/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00002-of-00002.gguf
                printf '%s  %s\n' "$hash" "$table" | sha256sum -c -
                mkdir -p "${path%/*}"
                ln -s "../$table" "$path"
            fi
            printf '%s  %s\n' "$hash" "$path" | sha256sum -c -
            continue
            ;;
        Qwen4-35B-A3B-GSQ-RCO-IQ2_S/*) base=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce ;;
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
