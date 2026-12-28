#!/usr/bin/env bash
# Refuse a release of a commit whose checks are not green.
#
# On the commit itself: `ci-ok` and one nightly run started by hand succeeded, the latter with its
# tests on Snowflake and BigQuery, which the scheduled run leaves out; and no other check or commit
# status is unfinished or failed. Dependabot's own runs do not count: they look for new versions.
# FORCE=true skips all this for a prerelease, never for a stable version.
#
# Environment: VERSION and SHA; GITHUB_REPOSITORY (else the checkout's); FORCE; RUN_URL, the address
# of the workflow run that asks, whose own unfinished jobs do not count. From a checkout:
#
#   VERSION=1.0.0 SHA="$(git rev-parse origin/main)" scripts/release_gate.sh
# shellcheck disable=SC2016  # Backticks in the messages are literal.
set -euo pipefail

: "${VERSION:?VERSION is required}"
: "${SHA:?SHA is required}"
repo=${GITHUB_REPOSITORY:-'{owner}/{repo}'}

if [ "${FORCE:-false}" = true ]; then
  if [[ $VERSION =~ (a|b|rc|\.dev)[0-9]+ ]]; then
    echo "::warning::force skipped the release gate for prerelease $VERSION on $SHA"
    exit 0
  fi
  echo "::error::force is for prereleases; the checks of stable version $VERSION must be green"
  exit 1
fi

runs=$(gh api --paginate --slurp \
  "repos/${repo}/commits/${SHA}/check-runs?per_page=100&filter=latest" \
  | jq --arg run_url "${RUN_URL:-}" \
    '[.[].check_runs[] | select(.name != "Dependabot") | select(($run_url != "" and .app.slug == "github-actions" and
      ((.details_url // "") | startswith($run_url))) | not)]')

if ! printf '%s' "$runs" | jq -e --arg sha "$SHA" \
  'any(.[]; .name == "ci-ok" and .app.slug == "github-actions" and
    .head_sha == $sha and .status == "completed" and .conclusion == "success")' >/dev/null; then
  echo "::error::ci-ok must finish successfully on $SHA before release"
  exit 1
fi

bad=$(printf '%s' "$runs" | jq -r \
  '.[] | select(.status != "completed" or
    (.conclusion != "success" and .conclusion != "neutral" and .conclusion != "skipped")) | .name')
if [ -n "$bad" ]; then
  echo "::error::these checks are unfinished or did not pass on $SHA:"
  printf '%s\n' "$bad"
  echo '::error::if a warehouse was down, run its jobs again: `gh run rerun <run id> --failed`'
  exit 1
fi

nightlies=$(gh api --paginate --slurp \
  "repos/${repo}/actions/workflows/nightly.yml/runs?head_sha=${SHA}&status=completed&per_page=100" \
  | jq -c --arg sha "$SHA" '[.[].workflow_runs[] | select(.head_sha == $sha
      and .event == "workflow_dispatch" and .conclusion == "success") | .id]')
if ! printf '%s' "$runs" | jq -e --argjson nightlies "$nightlies" \
  '. as $checks | any($nightlies[]; "/actions/runs/\(.)/" as $run
    | all("warehouses / Snowflake", "warehouses / BigQuery"; . as $name
      | any($checks[]; .name == $name and .conclusion == "success"
        and ((.details_url // "") | contains($run)))))' >/dev/null; then
  echo "::error::release needs a green nightly run on $SHA that was started by hand"
  echo '::error::only such a run tests on Snowflake and BigQuery; the scheduled one does not count'
  echo '::error::start one while main is at this commit: `gh workflow run nightly.yml --ref main`'
  exit 1
fi

# Statuses are another API than check runs. A commit without any is fine.
bad=$(gh api --paginate --slurp "repos/${repo}/commits/${SHA}/status?per_page=100" \
  | jq -r '.[].statuses[] | select(.state != "success") | .context')
if [ -n "$bad" ]; then
  echo "::error::these commit statuses are not successful on $SHA:"
  printf '%s\n' "$bad"
  exit 1
fi
echo "$VERSION: every check on $SHA is green"
