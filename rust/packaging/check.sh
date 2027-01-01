#!/bin/sh
# Check a built program: its window opens, and it transcribes a recording in English.
#
#   packaging/check.sh <tx> <window program> <recording> <word in it>...
#   packaging/check.sh tx tx-gui speech.wav meeting tomorrow
#
# Downloads the smallest Whisper model and the speaker models, if they are not there.
set -eu
[ $# -ge 4 ] || { echo "usage: $0 <tx> <window program> <recording> <word>..." >&2; exit 2; }
tx=$1 window=$2 recording=$3
shift 3
fail() { echo "FAILED: $*" >&2; exit 1; }

"$tx" --version
shown=$("$window" --smoke-test 2>&1) || fail "the window: $shown"
case $shown in *"smoke test ok"*) echo "window ok" ;; *) fail "the window: $shown" ;; esac

text=$("$tx" transcribe -m tiny -l en --no-save-session "$recording") || fail "transcribing"
echo "$text"
for word in "$@"; do
    echo "$text" | grep -qiF "$word" || fail "'$word' was not recognised"
done
echo "check ok"
