#!/bin/sh
# Build the Debian package for this computer's architecture.
#
#   packaging/linux/deb.sh [out-dir]          (default: target/package)
#
# It runs on this distribution's version and newer ones. Needs cargo-deb, dpkg-dev, python3
# and what README.md lists for a build with the window.
set -eu
cd "$(dirname "$0")/../.."
out=${1:-target/package}
version=$(packaging/version.sh)
# For other processors than this one, too. Kept apart from the developer's own builds: the
# build of whisper.cpp does not notice that this changed.
export GGML_NATIVE=OFF CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/portable}"
mkdir -p "$out" target/package
python3 packaging/licenses.py target/package/THIRD-PARTY.txt
cargo build --release --locked --features gui --bin tx
tx=$CARGO_TARGET_DIR/release/tx
for shell in bash zsh fish; do "$tx" completion $shell > target/package/tx.$shell; done
cat > target/package/changelog <<END
transcribe ($version) unstable; urgency=medium

  * See https://github.com/linuxrrze/audio-transcribe/commits/rust.

 -- $(sed -n 's/^maintainer = "\(.*\)"$/\1/p' Cargo.toml)  $(git log -1 --format=%cD)
END
deb=$out/transcribe_${version}_$(dpkg --print-architecture).deb
cargo deb --locked --no-build --deb-version "$version" --output "$deb"
# cargo-deb only warns when it cannot find out which libraries the program needs
dpkg-deb --field "$deb" Depends | grep -q 'libc6 (>= ' ||
    { rm "$deb"; echo "error: the package would not name the libraries it needs" >&2; exit 1; }
echo "$deb"
