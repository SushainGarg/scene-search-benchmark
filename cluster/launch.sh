#!/usr/bin/env bash
set -euo pipefail

usage="usage: cluster/launch.sh <local|k8s|slurm> <name> <workers> <script.py> [-- <hydra overrides>]"
backend=${1:?$usage}
name=${2:?$usage}
workers=${3:?$usage}
script=${4:?$usage}
shift 4
[ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")

case $backend in
  local)
    if [ "$workers" = 1 ] && [ -z "${GPUS:-}" ]; then
      cd "$root" && exec python "experiments/$script" "$@"
    fi
    SCRIPT=experiments/$script LOG_DIR=${LOG_DIR:-$root/logs/$name/$(date +%Y-%m-%d_%H-%M-%S)} exec "$root/scripts/annotate_ranks.sh" "$workers" -- "$@" ;;
  k8s) exec "$here/k8s/submit.sh" "$name" "$workers" "$script" -- "$@" ;;
  slurm) exec "$here/slurm/submit.sh" "$name" "$workers" "$script" -- "$@" ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
