#!/usr/bin/env bash
# scripts/worktree.sh <name> [base]: a git worktree on branch wt/<name>, sharing the photos, envs and heavy work/ folder.
set -euo pipefail
root=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
name=$1; base=${2:-usable-room-and-composition}; wt="$root/.claude/worktrees/$name"
[ -d "$wt" ] || git -C "$root" worktree add -b "wt/$name" "$wt" "$base" 2>/dev/null || git -C "$root" worktree add "$wt" "wt/$name"
for p in envs third_party work .venv data/room1/images; do
  [ -e "$root/$p" ] || continue
  [ -e "$wt/$p" ] || { mkdir -p "$(dirname "$wt/$p")"; ln -s "$root/$p" "$wt/$p"; }
done
echo "$wt"
