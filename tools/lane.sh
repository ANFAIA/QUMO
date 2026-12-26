#!/usr/bin/env bash
# Create a worktree and branch for one work lane, from a freshly fetched origin/main.
#
#   tools/lane.sh <lane> <slug>
#
# Lanes: prs issues sota research examples docs benchmarks web
# Result: .worktrees/<lane>-<slug> on branch <prefix>/<YYYY-MM-DD>-<slug>
# See "Work lanes" in AGENTS.md.
set -euo pipefail

usage() {
  echo "usage: tools/lane.sh <prs|issues|sota|research|examples|docs|benchmarks|web> <slug>" >&2
  exit 2
}

[ $# -eq 2 ] || usage
lane=$1
slug=$2

case "$slug" in
  *[!a-z0-9-]* | -* | "") echo "lane.sh: slug must be lowercase letters, digits and '-'" >&2; exit 2 ;;
esac

# PRs reviews other branches and never starts one of its own: detached head on main.
case "$lane" in
  prs)        prefix="" ;;
  issues)     prefix="fix" ;;
  sota)       prefix="weekly" ;;
  research)   prefix="research" ;;
  examples)   prefix="examples" ;;
  docs)       prefix="docs" ;;
  benchmarks) prefix="bench" ;;
  web)        prefix="web" ;;
  *) usage ;;
esac

root=$(git rev-parse --path-format=absolute --git-common-dir)
root=$(dirname "$root")
dir="$root/.worktrees/$lane-$slug"
[ ! -e "$dir" ] || { echo "lane.sh: $dir already exists" >&2; exit 1; }

git -C "$root" fetch --quiet origin main

if [ -z "$prefix" ]; then
  git -C "$root" worktree add --detach "$dir" origin/main
else
  branch="$prefix/$(date +%Y-%m-%d)-$slug"
  git -C "$root" worktree add -b "$branch" "$dir" origin/main
fi

# Reuse the toolchain of the main checkout when it exists, so the lane builds
# with the Mojo version the Makefile pins. Never copy or create a second one.
for v in .venv bench/.venv; do
  if [ -d "$root/$v" ] && [ ! -e "$dir/$v" ]; then
    ln -s "$root/$v" "$dir/$v"
  fi
done

echo "lane '$lane' ready: $dir"
echo "next: cd $dir && read the skill for this lane (AGENTS.md, \"Work lanes\")"
