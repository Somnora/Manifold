#!/usr/bin/env bash
# Build the desktop backend: static-export the dashboard, then freeze
# backend + assets into a PyInstaller ONEDIR tree (backend/dist/
# manifold-backend/). Onedir, not onefile: onefile re-extracts 87MB per
# spawn and macOS re-assesses every fresh extraction, which put
# multi-second tails (three 30s-deadline misses in 20 spawns under load)
# on the MCP handshake and leaked _MEI dirs on every non-graceful exit.
# Onedir loads in place: no extraction, no re-assessment, nothing to leak.
# Numbers in DECISIONS.md (phase 106); packaging in scripts/stage-sidecar.sh.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> dashboard static export"
cd "$repo/dashboard"
npm ci --no-fund --no-audit
npm run build            # next.config.ts has output: "export" -> out/

echo "==> pyinstaller freeze"
cd "$repo/backend"
if [ "$(uname -sm)" = "Darwin x86_64" ]; then
    # `cryptography` is compiled here, with an OpenSSL that runs on the oldest
    # macOS the app promises (build-openssl.sh says why). Without the cleaning,
    # uv takes a build from its cache whatever OpenSSL that one was made with.
    "$repo/scripts/build-openssl.sh" "$repo/backend/build/openssl"
    export OPENSSL_DIR="$repo/backend/build/openssl" OPENSSL_STATIC=1
    export MACOSX_DEPLOYMENT_TARGET=12.0
    uv cache clean cryptography
    uv sync --dev --reinstall-package cryptography
fi
uv sync --dev
SEP=":"; [ "${OS:-}" = "Windows_NT" ] && SEP=";"
# asyncssh loads its parts by name since 2.25, which PyInstaller does not see: the
# packed backend then ends at its start.
uv run pyinstaller --noconfirm --clean --onedir --name manifold-backend \
  --collect-submodules asyncssh \
  --add-data "../dashboard/out${SEP}ui" \
  --add-data "../templates${SEP}templates" \
  --add-data "../sidecar${SEP}sidecar" \
  --add-data "../config.yaml${SEP}." \
  --add-data "../docs/manifold-skill.md${SEP}docs" \
  desktop.py
echo "==> built backend/dist/manifold-backend/ (onedir)"
