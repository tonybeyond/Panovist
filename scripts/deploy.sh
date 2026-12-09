#!/usr/bin/env bash
# Deploy the checked-out branch on this Docker host: wait for green CI, pull, build, restart, check.
#
#   scripts/deploy.sh             deploy the tip of origin/<current branch>
#   scripts/deploy.sh --skip-ci   same, without asking GitHub whether the tests passed
#
# Run it from a git clone of the repository, next to .env. Needs git, docker compose, curl and python3.
# Exit codes: 0 deployed and checked, 2 usage or setup, 3 CI not green, 4 container not healthy, 5 pages do not render.
set -euo pipefail

SERVICE=panovist
skip_ci=0
for arg in "$@"; do
  case "$arg" in
    --skip-ci) skip_ci=1 ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "deploy: unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.."
for tool in git docker curl python3; do
  command -v "$tool" >/dev/null || { echo "deploy: $tool is missing" >&2; exit 2; }
done
[ -f .env ] || { echo "deploy: no .env in $(pwd)" >&2; exit 2; }
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "deploy: tracked files were changed by hand here; commit or discard them first" >&2
  exit 2
fi

branch=$(git rev-parse --abbrev-ref HEAD)
git fetch -q origin "$branch"
previous=$(git rev-parse HEAD)
target=$(git rev-parse "origin/$branch")
echo "deploy: ${previous:0:7} -> ${target:0:7} ($branch)"

if [ "$skip_ci" -eq 0 ]; then
  repo=$(git remote get-url origin | sed -E 's#^(https://github\.com/|git@github\.com:|ssh://git@(ssh\.)?github\.com(:[0-9]+)?/)##; s#\.git$##')
  case "$repo" in
    */*/*|*:*|"") echo "deploy: origin is not a GitHub repository; use --skip-ci" >&2; exit 2 ;;
  esac
  runs=$(curl -fsS -m 20 -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$repo/commits/$target/check-runs") \
    || { echo "deploy: GitHub did not answer; retry, or use --skip-ci" >&2; exit 3; }
  verdict=$(printf '%s' "$runs" | python3 -c '
import json, sys
runs = json.load(sys.stdin).get("check_runs", [])
if not runs:
    print("none")
elif any(r.get("status") != "completed" for r in runs):
    print("running")
elif all(r.get("conclusion") in ("success", "skipped", "neutral") for r in runs):
    print("green")
else:
    print("red")
')
  case "$verdict" in
    green) echo "deploy: CI is green" ;;
    running) echo "deploy: CI is still running for ${target:0:7}; retry in a minute" >&2; exit 3 ;;
    none) echo "deploy: no CI run for ${target:0:7} yet; retry in a minute, or use --skip-ci" >&2; exit 3 ;;
    *) echo "deploy: CI failed for ${target:0:7}; nothing was deployed" >&2; exit 3 ;;
  esac
fi

git merge -q --ff-only "origin/$branch"
docker compose build -q
docker compose up -d

container=$(docker compose ps -q "$SERVICE")
state=starting
for _ in $(seq 1 60); do
  state=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$container")
  case "$state" in healthy|unhealthy|exited|dead) break ;; esac
  sleep 2
done
if [ "$state" != healthy ]; then
  echo "deploy: container is $state; last lines of its log:" >&2
  docker logs --tail 30 "$container" >&2 || true
  echo "deploy: to go back: git reset --hard $previous && docker compose build -q && docker compose up -d" >&2
  exit 4
fi

if ! docker compose exec -T "$SERVICE" panovist check; then
  echo "deploy: a page does not render" >&2
  echo "deploy: to go back: git reset --hard $previous && docker compose build -q && docker compose up -d" >&2
  exit 5
fi
echo "deploy: ${target:0:7} is running and its pages render"
