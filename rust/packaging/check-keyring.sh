#!/bin/sh
# Check that voiceprints are encrypted with a key in this system's keyring, and that the
# Python app finds the key there and the other way round. Only for throwaway systems: it
# changes the user's settings, known people and keyring.
#
#   packaging/check-keyring.sh <tx> <python with the package keyring>
set -eu
[ "${CI:-}" = true ] || { echo "only for the workflow: it changes settings and the keyring" >&2; exit 2; }
tx=$1 python=$2
fail() { echo "::error::$*"; exit 1; }
case $(uname) in
    Linux) settings=$HOME/.config/transcribe ;;
    Darwin) settings="$HOME/Library/Application Support/transcribe" ;;
    *) settings=$(cygpath "$LOCALAPPDATA")/transcribe/transcribe ;;
esac
work=$(mktemp -d)
# A keyring that asks the user something would wait for ever: nobody is there
soon() {
    # macOS has no program timeout
    if [ "$(uname)" = Darwin ]; then perl -e 'alarm 60; exec @ARGV or die' "$@"; else timeout 60 "$@"; fi
}
if [ "$(uname)" = Darwin ]; then
    # One whose password is known. macOS asks the user before another program than the one
    # that stored a key gets it, so here the system's own program stands in for Python
    security create-keychain -p check "$work/check.keychain"
    security set-keychain-settings "$work/check.keychain"
    security unlock-keychain -p check "$work/check.keychain"
    security list-keychains -d user -s "$work/check.keychain"
    security default-keychain -d user -s "$work/check.keychain"
fi
mkdir -p "$settings"
printf '[speakers]\nencrypt_voiceprints = true\n' > "$settings/config.toml"
cat > "$work/in.json" <<'END'
{"format": "transcribe-voiceprints/1", "persons": [{"name": "Anna", "consent_at": "2027-01-01T00:00:00+00:00", "notes": "",
 "voiceprints": [{"model_id": "m", "dim": 2, "vector": "AACAPwAAAD8=", "duration_s": 5.0, "channel_type": "wideband", "created_at": ""}]}]}
END
# Each run is a program of its own, so the key has to come from the keyring
round_trip() {
    for step in "import $work/in.json" "export $work/$1.json"; do
        # shellcheck disable=SC2086 # two words
        said=$(soon "$tx" speakers --db "$work/$1.sqlite" $step 2>&1) || fail "$1, $step: $(echo "$said" | tr '\n' '|')"
    done
    grep -q 'AACAPwAAAD8=' "$work/$1.json" || fail "the voiceprint came back different"
    if grep -aq gAAAA "$work/$1.sqlite"; then echo "$1: encrypted, and read back"; else fail "not encrypted"; fi
}
round_trip ours
if [ "$(uname)" = Darwin ]; then
    soon security find-generic-password -s transcribe -a voiceprint-key > /dev/null || fail "the Python app would not find the key"
    soon security delete-generic-password -s transcribe -a voiceprint-key > /dev/null
    soon security add-generic-password -A -s transcribe -a voiceprint-key -w AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8=
    program=$(codesign -dvvv "$tx" 2>&1 | sed -n 's/^CDHash=//p')
    soon security set-generic-password-partition-list -S "apple-tool:,apple:,cdhash:$program" -s transcribe -k check "$work/check.keychain" > /dev/null
else
    key=$("$python" -c "import keyring; print(keyring.get_password('transcribe', 'voiceprint-key') or '')" | tr -d '\r')
    [ ${#key} = 44 ] || fail "the Python app would not find the key"
    "$python" -c "
import base64, keyring
keyring.delete_password('transcribe', 'voiceprint-key')
keyring.set_password('transcribe', 'voiceprint-key', base64.urlsafe_b64encode(bytes(range(32))).decode())"
fi
if soon "$tx" speakers --db "$work/ours.sqlite" export "$work/no.json" 2> /dev/null; then fail "the key that the Python app stored is not used"; fi
round_trip theirs
echo "keyring ok"
