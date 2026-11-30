#!/usr/bin/env bash
set -euo pipefail

usage="usage: [VENV=.venv] [SETUP='module load cuda'] [SLURM_OPTS='--partition=gpu --time=08:00:00'] cluster/slurm/submit.sh <job-name> <workers> <script.py> [-- <hydra overrides>]"
name=${1:?$usage}
workers=${2:?$usage}
script=${3:?$usage}
shift 3
[ "${1:-}" = "--" ] && shift
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p logs/slurm
export WORLD_SIZE=$workers VENV=${VENV:-$root/.venv}
# shellcheck disable=SC2086
sbatch --job-name "ss-$name" --array "0-$((workers - 1))" --export ALL ${SLURM_OPTS:-} cluster/slurm/job.sbatch "$script" "$@"
echo "follow:  squeue -u $USER -n ss-$name;  logs: $root/logs/slurm/ss-$name-*.out"
