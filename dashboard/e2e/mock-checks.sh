#!/usr/bin/env bash
# The browser checks that share one demo backend (zero spend), in one order.
#
#   cd dashboard && npm run build && npm i --no-save playwright@1.62
#   e2e/mock-checks.sh                      # all, the way GitHub runs them
#   e2e/mock-checks.sh follow questions     # only these
#
# PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
# PORT is where the backend listens (8123).
# SLOW=1200 lets each answer come up to 1.2 seconds late (support/slow.mjs).
#
# One backend for all of them, as in real use: what a check leaves behind (a
# machine that runs, a job) is there for the next. Run one by one, two checks
# passed on a Mac that failed on GitHub. A check that fails does not keep the
# others from running, and all that failed are named at the end.
set -u
cd "$(dirname "$0")/.."
port=${PORT:-8123}
[ -z "${SLOW:-}" ] || export NODE_OPTIONS="--import \"$PWD/e2e/support/slow.mjs\""
checks=(
  harness-workbench
  refused-termination
  home-folder
  silent-cloud
  session-switch
  late-answers
  not-loaded
  questions
  follow
  own-model
  storage-files
  first-visit
  readable
  long-texts
)
[ $# -gt 0 ] && checks=("$@")

[ -f out/index.html ] || { echo "no pages in dashboard/out: npm run build first" >&2; exit 1; }
if curl -s -o /dev/null "http://127.0.0.1:$port/"; then
  echo "something answers on port $port already; choose another with PORT=" >&2
  exit 1
fi

data=$(mktemp -d)
log=$data/backend.log
(cd ../backend && MANIFOLD_DATA_DIR=$data MANIFOLD_MOCK=1 MANIFOLD_NO_BREADCRUMB=1 \
  MANIFOLD_PORT=$port exec uv run uvicorn app.main:create_default_app --factory \
  --host 127.0.0.1 --port "$port" > "$log" 2>&1) &
backend=$!
trap 'kill "$backend" 2>/dev/null; wait "$backend" 2>/dev/null' EXIT

up=""
for _ in $(seq 1 60); do
  kill -0 "$backend" 2>/dev/null || break
  curl -sf -o /dev/null "http://127.0.0.1:$port/health" && { up=1; break; }
  sleep 1
done
if [ -z "$up" ]; then
  echo "the backend never came up; its log:" >&2
  tail -30 "$log" >&2
  exit 1
fi

failed=()
for check in "${checks[@]}"; do
  echo "== $check"
  BASE=http://127.0.0.1:$port node "e2e/$check.mjs" || failed+=("$check")
done
if [ ${#failed[@]} -gt 0 ]; then
  echo
  echo "FAILED: ${failed[*]}" >&2
  echo "the end of the backend's log ($log):" >&2
  tail -15 "$log" >&2
  exit 1
fi
echo
echo "all ${#checks[@]} passed"
# Its data are of no use to anybody now; after a failure they stay, with the log.
kill "$backend"; wait "$backend" 2>/dev/null
rm -rf "$data"
