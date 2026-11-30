#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export RANK=${SLURM_ARRAY_TASK_ID:-0} WORLD_SIZE=${WORLD_SIZE:-1}
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
[ -n "${SETUP:-}" ] && eval "$SETUP"
script=$1
shift
python "experiments/$script" "$@" hydra.run.dir="logs/slurm/$SLURM_JOB_NAME/rank$RANK"
