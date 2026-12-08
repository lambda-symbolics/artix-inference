#!/bin/sh
set -eu
umask 077
export LC_ALL=C

work=${1:?Set an absolute work directory}
source=${2:?Set the llama.cpp checkout path}
python=${3:?Set the CPU Torch Python executable}
quantize=${4:?Set the llama-quantize executable}
for path in "$work" "$source" "$python" "$quantize"; do
    case $path in /*) ;; *) exit 2 ;; esac
done
revision=286650951c520d657809d1893a1bcf5b47047413
engine=cda4d15718bf9437a8638127033455b6d39812e6
test "$(git -C "$source" rev-parse HEAD)" = "$engine"
packed=$work/packed-source
materialized=$work/materialized
file=$work/Majorana-1-Q2_K.gguf

test "$(jq -r .sha "$work/metadata.json")" = "$revision"
printf '%s  %s\n' e9e7011f55f2b5be6238f67688a9aaaa4dc7afa4a7c7bee2616f3c5008a48fe9 "$packed/decode.py" | sha256sum -c
while IFS="$(printf '\t')" read -r name size hash; do
    test "$(stat -c %s "$packed/$name")" = "$size"
    if test "$hash" != -; then printf '%s  %s\n' "$hash" "$packed/$name" | sha256sum -c; fi
done <"$work/downloads.tsv"

export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
test ! -e "$file"
mkdir "$materialized"
"$python" "$packed/decode.py" materialize --packed-dir "$packed" --out "$materialized" --device cpu --no-base
test -s "$materialized/model.safetensors.index.json"
cd "$source"
"$python" convert_hf_to_gguf.py "$materialized" --outtype f16 --outfile "$work/Majorana-1-F16.gguf"
# Use a quantization that does not require an importance matrix.
"$quantize" --max-buffer-size 1024 "$work/Majorana-1-F16.gguf" "$file.part" Q2_K 6
mv "$file.part" "$file"
sha256sum "$file"
stat -c '%s bytes' "$file"
