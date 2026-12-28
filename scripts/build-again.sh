#!/usr/bin/env bash
# build-again.sh <run id>
#
# A release needs three installers. GitHub gives up a job for which it finds no
# machine within a quarter of an hour, and then nothing is published, although
# nothing is wrong (v0.3.5, no Apple Silicon Mac free). This starts such jobs
# again, up to three times. What was built stays, and a job that ran and failed
# is never started again: that one needs a person.
set -euo pipefail

run="$1"
repo="${GITHUB_REPOSITORY:?}"

for try in 1 2 3 4; do
  # A job that got no machine has no runner and not one step. When a person
  # cancels the run, the run itself is "cancelled" and not a "failure".
  said="$(gh api "repos/$repo/actions/runs/$run" --jq .conclusion)"
  waited="$(gh api "repos/$repo/actions/runs/$run/jobs?per_page=100" --jq '
    [.jobs[] | select(.conclusion != "success" and .conclusion != "skipped")]
    | if length > 0 and all(.conclusion == "cancelled" and (.runner_id // 0) == 0
                            and (.steps | length) == 0)
      then map(.name) | join(", ") else "" end')"
  if [ "$said" != failure ] || [ -z "$waited" ]; then
    echo "The run ended with '$said', and not for want of a machine: nothing to start again."
    exit 0
  fi
  if [ "$try" = 4 ]; then
    echo "GitHub had no machine four times for: $waited. Start it again later:"
    echo "gh run rerun $run --failed"
    exit 1
  fi
  echo "No machine was free for: $waited. Starting it again ($try of 3)."
  gh run rerun "$run" --failed --repo "$repo"
  sleep "${WAIT_SECONDS:-60}"
  while [ "$(gh api "repos/$repo/actions/runs/$run" --jq .status)" != completed ]; do
    sleep "${WAIT_SECONDS:-60}"
  done
done
