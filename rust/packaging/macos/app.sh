#!/bin/sh
# Build Transcribe.app for this Mac's processor and put it into a ZIP file.
#
#   packaging/macos/app.sh [out-dir]          (default: target/package)
#
# With MACOS_CERT_P12 set it is signed and notarized, which needs the variables listed in
# ../packaging/macos/sign_and_notarize.sh. Otherwise it only gets the signature without an
# identity that Apple's processors insist on.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p "${1:-target/package}" target/package
out=$(cd "${1:-target/package}" && pwd)
version=$(packaging/version.sh)
export MACOSX_DEPLOYMENT_TARGET=13.0
export GGML_NATIVE=OFF CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/portable}"
cargo build --release --locked --features gui --bin tx
# Records single applications
helper=../helpers/macos-audiotap
$helper/build.sh
python3 packaging/licenses.py target/package/THIRD-PARTY.txt

app=target/package/Transcribe.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$CARGO_TARGET_DIR/release/tx" "$app/Contents/MacOS/Transcribe"
# The same program for the command line. It tells by its name what it is to be.
ln -s Transcribe "$app/Contents/MacOS/tx"
cp "$helper/.build/apple/Products/Release/transcribe-audiotap" "$app/Contents/MacOS/"
cp assets/transcribe.icns target/package/THIRD-PARTY.txt ../LICENSE "$app/Contents/Resources/"
sed -e "s/@SHORT@/${version%%+*}/" -e "s/@MACOS@/$MACOSX_DEPLOYMENT_TARGET/" packaging/macos/Info.plist > "$app/Contents/Info.plist"

# What is inside comes first
sign() {
    for part in "$app/Contents/MacOS/transcribe-audiotap" "$app"; do
        codesign --force --options runtime --entitlements packaging/macos/entitlements.plist "$@" "$part"
    done
}
if [ -n "${MACOS_CERT_P12:-}" ]; then
    keychain=$PWD/target/package/build.keychain
    certificate=target/package/certificate.p12
    trap 'rm -f "$certificate"; security delete-keychain "$keychain" 2>/dev/null || true' EXIT
    printf %s "$MACOS_CERT_P12" | base64 --decode > "$certificate"
    security create-keychain -p build "$keychain"
    security unlock-keychain -p build "$keychain"
    security list-keychains -d user -s "$keychain" login.keychain
    security import "$certificate" -k "$keychain" -P "$MACOS_CERT_PASSWORD" -T /usr/bin/codesign
    security set-key-partition-list -S apple-tool:,apple: -s -k build "$keychain" > /dev/null
    sign --timestamp --sign "$MACOS_SIGN_IDENTITY"
    ditto -c -k --keepParent "$app" target/package/notarize.zip
    xcrun notarytool submit target/package/notarize.zip --wait \
        --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD"
    xcrun stapler staple "$app"
else
    sign --sign -
fi
codesign --verify --strict "$app"
zip=$out/transcribe-$version-macos-$(uname -m).zip
rm -f "$zip"
ditto -c -k --keepParent "$app" "$zip"
echo "$zip"
