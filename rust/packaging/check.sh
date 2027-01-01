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
# On GitHub also as an annotation, which can be read without logging in
fail() {
    echo "FAILED: $*" >&2
    [ -z "${GITHUB_ACTIONS:-}" ] || printf '::error::%s\n' "$(printf %s "$*" | tr '\n' '|')"
    exit 1
}

version=$("$tx" --version 2>&1) || fail "starting: $version"
echo "$version"
shown=$("$window" --smoke-test 2>&1) || fail "the window: $shown"
case $shown in *"smoke test ok"*) echo "window ok" ;; *) fail "the window: $shown" ;; esac

log=$(mktemp)
text=$("$tx" transcribe -m tiny -l en --no-save-session "$recording" 2> "$log") || fail "transcribing: $(tail -n 5 "$log")"
rm "$log"
echo "$text"
for word in "$@"; do
    echo "$text" | grep -qiF "$word" || fail "'$word' was not recognised in: $text"
done
echo "check ok"
