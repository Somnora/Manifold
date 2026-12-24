#!/usr/bin/env bash
# Build OpenSSL for the `cryptography` package on an Intel Mac.
#
#   ./scripts/build-openssl.sh <folder>        (its headers and libraries go there)
#
# The makers of `cryptography` publish no build for Intel Macs since version
# 49, so uv compiles it on the build machine. It would take Homebrew's OpenSSL,
# which is made for the macOS of that machine and does not run on an older one.
# This one is made for the oldest macOS that tauri.conf.json promises, and it
# becomes a part of `cryptography` instead of a library beside it.
#
# The version is the one inside the builds for the other platforms.
# backend/tests/test_openssl_version.py fails when that one changes.
set -euo pipefail
version=4.0.3
sha256=325b5c806167c13b40b1ffeadfe0248197c00eccc4cf123ec1e28d2d2fd216d9
folder="$1"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
curl -fsSL --retry 3 -o "$work/openssl.tar.gz" \
    "https://github.com/openssl/openssl/releases/download/openssl-$version/openssl-$version.tar.gz"
echo "$sha256  $work/openssl.tar.gz" | shasum -a 256 -c - >/dev/null
tar -xzf "$work/openssl.tar.gz" -C "$work"
cd "$work/openssl-$version"

export MACOSX_DEPLOYMENT_TARGET=12.0
# --openssldir is where the finished app looks for a configuration. It has to
# be a place that only an administrator can write to.
./Configure "darwin64-$(uname -m)-cc" --prefix="$folder" --libdir=lib \
    --openssldir=/opt/pyca/cryptography/openssl \
    no-shared no-module no-apps no-docs no-tests >/dev/null 2>"$work/said" ||
    { cat "$work/said" >&2; exit 1; }
make -s -j"$(sysctl -n hw.ncpu)" build_libs >/dev/null
make -s install_dev >/dev/null 2>"$work/said" || { cat "$work/said" >&2; exit 1; }
echo "==> built OpenSSL $version in $folder"
