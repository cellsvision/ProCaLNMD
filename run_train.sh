#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash run_train.sh [config.json]'
    echo 'Defaults to config.local.json next to this script.'
}

if (( $# > 1 )); then
    usage >&2
    exit 2
fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config="${1:-$repo_dir/config.local.json}"
if [[ ! -f "$config" ]]; then
    printf 'Configuration file not found: %s\n' "$config" >&2
    echo 'Copy config.example.json to config.local.json, then set your data and output paths.' >&2
    exit 2
fi

python_bin=python3
if [[ -z ${VIRTUAL_ENV:-} && -z ${CONDA_PREFIX:-} && -x "$repo_dir/.venv/bin/python" ]]; then
    python_bin="$repo_dir/.venv/bin/python"
fi
exec "$python_bin" "$repo_dir/train.py" --config "$config"
