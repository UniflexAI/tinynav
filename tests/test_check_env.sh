#!/usr/bin/env bash
# Exercise the Docker checks without a daemon, GPU or host configuration changes.
set -euo pipefail

script="$(cd "$(dirname "$0")/.." && pwd)/scripts/check_env.sh"
docker() {
    [[ $1 == info && $ACCESS == yes ]] || return 1
    echo "Runtimes: runc $GPU"
}
groups() { echo "$MEMBERSHIP"; }
git-lfs() { :; }
uname() { echo x86_64; }
export -f docker groups git-lfs uname

check() {
    local status=0 output
    output=$(ACCESS="$1" MEMBERSHIP="$2" GPU="$3" bash "$script" 2>&1) || status=$?
    if [[ $status != "$4" || $output != *"$5"* ]]; then
        printf 'Failed case %s (exit %s)\n%s\n' "$*" "$status" "$output" >&2
        exit 1
    fi
}

check yes users nvidia 0 'Git LFS is installed'
check yes docker nvidia 0 'Git LFS is installed'
check no users nvidia 1 'socket permissions'
check no docker nvidia 1 'Docker is not running'
check yes users runc 1 'NVIDIA runtime is NOT available'
