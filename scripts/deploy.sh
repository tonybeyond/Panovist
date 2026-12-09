#!/usr/bin/env bash
# Deploy the checked-out branch on this Docker host: wait for green CI, pull, build, restart, check.
#
#   scripts/deploy.sh                    deploy the tip of origin/<current branch>
#   scripts/deploy.sh --skip-ci          same, without asking GitHub whether the tests passed
#   scripts/deploy.sh --rollback         restart on the previous image, without rebuilding
#   scripts/deploy.sh --rollback <sha>   restart on the image of that commit
#   scripts/deploy.sh --list             list the images kept for a rollback
#
# Every deployed image is also tagged with its short commit; the last KEEP (3) are kept for a rollback.
# A rollback changes the running image only: the files of the clone stay where they are.
# Run it from a git clone of the repository, next to .env. Needs git, docker compose, curl and python3.
# Exit codes: 0 done and checked, 2 usage or setup, 3 CI not green, 4 container not healthy, 5 pages do not render.
set -euo pipefail

SERVICE=panovist
KEEP=3
mode=deploy
skip_ci=0
wanted=""
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-ci) skip_ci=1 ;;
    --list) mode=list ;;
    --rollback)
      mode=rollback
      if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then wanted=$2; shift; fi
      ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "deploy: unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

cd "$(dirname "$0")/.."
for tool in git docker curl python3; do
  command -v "$tool" >/dev/null || { echo "deploy: $tool is missing" >&2; exit 2; }
done
[ -f .env ] || { echo "deploy: no .env in $(pwd)" >&2; exit 2; }

image=$(docker compose config --images | head -n 1)
name=${image%:*}
[ -n "$name" ] && [ "$name" != "$image" ] || { echo "deploy: cannot read the image name from compose" >&2; exit 2; }

# Tags of this image that are short commits, newest image first.
kept() {
  docker image ls --format '{{.Tag}}' "$name" | grep -E '^[0-9a-f]{7,12}$' || true
}

# The commit the running container was built from, or nothing.
running() {
  local id
  id=$(docker compose ps -q "$SERVICE" 2>/dev/null || true)
  [ -n "$id" ] || return 0
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$id" | sed -n 's/^PANOVIST_COMMIT=//p' | head -n 1
}

# Wait for the container, then render the pages; $1 is what to do when it fails.
settle() {
  local container state=starting
  container=$(docker compose ps -q "$SERVICE")
  for _ in $(seq 1 60); do
    state=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$container")
    case "$state" in healthy|unhealthy|exited|dead) break ;; esac
    sleep 2
  done
  if [ "$state" != healthy ]; then
    echo "deploy: container is $state; last lines of its log:" >&2
    docker logs --tail 30 "$container" >&2 || true
    echo "deploy: $1" >&2
    exit 4
  fi
  if ! docker compose exec -T "$SERVICE" panovist check; then
    echo "deploy: a page does not render" >&2
    echo "deploy: $1" >&2
    exit 5
  fi
}

if [ "$mode" = list ]; then
  now=$(running)
  for tag in $(kept); do
    if [ "$tag" = "$now" ]; then echo "$tag (running)"; else echo "$tag"; fi
  done
  exit 0
fi

if [ "$mode" = rollback ]; then
  now=$(running)
  if [ -z "$wanted" ]; then
    for tag in $(kept); do
      if [ "$tag" != "$now" ]; then wanted=$tag; break; fi
    done
    [ -n "$wanted" ] || { echo "deploy: no earlier image is kept; nothing to go back to" >&2; exit 2; }
  fi
  case "$wanted" in
    *[!0-9a-f]*|"") echo "deploy: not a commit: $wanted" >&2; exit 2 ;;
  esac
  wanted=$(printf '%s' "$wanted" | cut -c1-7)
  docker image inspect "$name:$wanted" >/dev/null 2>&1 \
    || { echo "deploy: no image $name:$wanted; see --list" >&2; exit 2; }
  echo "deploy: rollback ${now:-unknown} -> $wanted (image only)"
  docker tag "$name:$wanted" "$image"
  docker compose up -d --no-build
  settle "the image $name:${now:-?} is still there: scripts/deploy.sh --rollback ${now:-<sha>}"
  echo "deploy: $wanted is running and its pages render; the next plain deploy returns to the branch tip"
  exit 0
fi

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "deploy: tracked files were changed by hand here; commit or discard them first" >&2
  exit 2
fi

branch=$(git rev-parse --abbrev-ref HEAD)
git fetch -q origin "$branch"
previous=$(git rev-parse HEAD)
target=$(git rev-parse "origin/$branch")
short=${target:0:7}
echo "deploy: ${previous:0:7} -> $short ($branch)"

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
    running) echo "deploy: CI is still running for $short; retry in a minute" >&2; exit 3 ;;
    none) echo "deploy: no CI run for $short yet; retry in a minute, or use --skip-ci" >&2; exit 3 ;;
    *) echo "deploy: CI failed for $short; nothing was deployed" >&2; exit 3 ;;
  esac
fi

# An image built before commits were recorded carries no tag: name it after the commit it was built from,
# so that the first deployment made with this script can be rolled back too.
if [ -z "$(running)" ] && docker image inspect "$image" >/dev/null 2>&1 \
  && ! docker image inspect "$name:${previous:0:7}" >/dev/null 2>&1; then
  docker tag "$image" "$name:${previous:0:7}"
fi

git merge -q --ff-only "origin/$branch"
export PANOVIST_COMMIT=$short
docker compose build -q
docker tag "$image" "$name:$short"
docker compose up -d
settle "to go back: scripts/deploy.sh --rollback"

now=$(running)
if [ "$now" != "$short" ]; then
  echo "deploy: the container reports commit '${now:-none}', not $short" >&2
  exit 5
fi

# Keep the newest KEEP commit images; older tags go, their layers with them once nothing else uses them.
count=0
for tag in $(kept); do
  count=$((count + 1))
  if [ "$count" -gt "$KEEP" ] && [ "$tag" != "$short" ]; then
    docker image rm "$name:$tag" >/dev/null && echo "deploy: dropped old image $name:$tag"
  fi
done
echo "deploy: $short is running and its pages render"
