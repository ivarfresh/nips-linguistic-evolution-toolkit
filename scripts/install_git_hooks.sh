#!/bin/sh
# Copy the repository's git hooks into this clone (covers all its worktrees).
set -eu
cd "$(dirname "$0")/.."
target="$(git rev-parse --git-path hooks)/pre-push"
if [ -e "$target" ] && ! grep -q check_safeguards "$target"; then
    echo "$target already exists and is not ours; not overwriting it." >&2
    exit 1
fi
mkdir -p "$(dirname "$target")"
cp scripts/hooks/pre-push "$target"
chmod +x "$target"
echo "Installed $target"
