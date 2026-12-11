#!/bin/sh
# Feed one generated function to SBCL on standard input.
set -eu
case ${1-} in
    duplicates) name=REPEATED ;;
    cache) name=CACHED ;;
    runs) name=RUNS ;;
    *) exit 2 ;;
esac
bench=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ulimit -c 0
ulimit -t 3
ulimit -v 1048576
ulimit -n 64
exec timeout -k 1 5 bwrap --unshare-all --unshare-user --disable-userns \
    --die-with-parent --new-session --uid 65534 --gid 65534 --cap-drop ALL \
    --clearenv --setenv LANG C.UTF-8 --ro-bind /usr/lib /usr/lib \
    --symlink usr/lib /lib --symlink usr/lib /lib64 \
    --ro-bind /usr/bin/sbcl /usr/bin/sbcl --dev /dev --proc /proc \
    --ro-bind "$bench/qwen-swift.lisp" /check.lisp \
    /usr/bin/sbcl --dynamic-space-size 128 --script /check.lisp "$name"
