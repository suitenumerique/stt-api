#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: ${0##*/} <new-version>" >&2
    exit 1
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

previous_version=$(uv version --short)
printf 'Previous version: %s\n' "$previous_version"

# Re-lock the project with the new version without changing the local environment.
exec uv version --no-sync -- "$1"
