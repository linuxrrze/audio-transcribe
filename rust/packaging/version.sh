#!/bin/sh
# Print the version of a package: that of Cargo.toml for the commit of a release tag
# (which must match it), otherwise with the number of commits, such as 0.2.0+123.
set -eu
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
case ${GITHUB_REF:-} in
    refs/tags/*)
        [ "${GITHUB_REF#refs/tags/}" = "v$version" ] ||
            { echo "the tag ${GITHUB_REF#refs/tags/} does not match version $version" >&2; exit 1; }
        echo "$version" ;;
    *) echo "$version+$(git rev-list --count HEAD)" ;;
esac
