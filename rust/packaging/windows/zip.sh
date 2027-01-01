#!/bin/sh
# Build the ZIP file for Windows, in Git's bash on Windows.
#
#   packaging/windows/zip.sh [out-dir]        (default: target/package)
#
# Needs Visual Studio's C++ tools, CMake, LLVM (libclang) and Python.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p "${1:-target/package}" target/package
out=$(cd "${1:-target/package}" && pwd)
version=$(packaging/version.sh)
# The bundled bindings of whisper-rs are for Linux; taken back afterwards
cp .cargo/config.toml target/package/config.toml
trap 'cp target/package/config.toml .cargo/config.toml' EXIT
sed -i '/^WHISPER_DONT_GENERATE_BINDINGS/d' .cargo/config.toml
export GGML_NATIVE=OFF CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/portable}"
cargo build --release --locked --features gui --bins
python packaging/licenses.py target/package/THIRD-PARTY.txt

name=transcribe-$version-windows-x64
work=target/package/$name
rm -rf "$work"
mkdir "$work"
cp "$CARGO_TARGET_DIR/release/tx.exe" "$work/"
cp "$CARGO_TARGET_DIR/release/tx-gui.exe" "$work/Transcribe.exe"
cp target/package/THIRD-PARTY.txt "$work/"
cp ../LICENSE "$work/LICENSE.txt"
sed "s/@VERSION@/$version/" packaging/windows/README.txt > "$work/README.txt"
(cd target/package && rm -f "$out/$name.zip" && 7z a -tzip -mx=9 -bso0 -bsp0 "$out/$name.zip" "$name")
echo "$out/$name.zip"
