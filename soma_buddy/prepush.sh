#!/usr/bin/env bash
# Checks to run before every push: ruff format, then ruff format --check and ruff check at uv.lock's ruff, then the
# soma_buddy tests. With --ops FILE (an ops/launch.yaml about to be pushed), also checks that its ref is already on
# origin's ft-gemma, since the launch workflow refuses a ref that is not.
#
# soma_buddy/prepush.sh [--ops /path/to/ops/launch.yaml]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

ruff_version=$(python3 .github/scripts/locked_version.py ruff)
ruff() { uvx --quiet "ruff@${ruff_version}" "$@"; }

ruff format .
ruff format --check .
ruff check .
python3 -m pytest -q -p no:cacheprovider soma_buddy/tests

if [[ "${1:-}" == "--ops" ]]; then
    ref=$(sed -n 's/^ref: *\([0-9a-f]\{40\}\) *$/\1/p' "$2")
    [[ -n "$ref" ]] || { echo "prepush: no full commit on a ref: line of $2" >&2; exit 1; }
    tip=$(git ls-remote origin refs/heads/ft-gemma | cut -f1)
    git fetch -q origin ft-gemma
    if [[ "$ref" != "$tip" ]] && ! git merge-base --is-ancestor "$ref" FETCH_HEAD 2>/dev/null; then
        echo "prepush: $ref is not on origin's ft-gemma (tip $tip); push ft-gemma first" >&2
        exit 1
    fi
    echo "prepush: launch ref $ref is on origin's ft-gemma (tip $tip)"
fi
echo "prepush: ok"
