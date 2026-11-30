#!/usr/bin/env bash
set -euo pipefail

usage="usage: [K8S_PROFILE=<name>] IMAGE=<image> cluster/k8s/submit.sh <job-name> <workers> <script.py> [-- <hydra overrides>]"
here=$(cd "$(dirname "$0")" && pwd)
[ -n "${K8S_PROFILE:-}" ] && source "$here/$K8S_PROFILE.env"
: "${IMAGE:?$usage}"
JOB_NAME=${1:?$usage}
WORKERS=${2:?$usage}
SCRIPT=${3:?$usage}
shift 3
[ "${1:-}" = "--" ] && shift
ARGS=""
[ $# -gt 0 ] && ARGS=$(printf '%q ' "$@")
export IMAGE JOB_NAME WORKERS SCRIPT ARGS
export NAMESPACE=${NAMESPACE:-default}
export PVC=${PVC:-scene-search-data}
export MOUNT=${MOUNT:-/mnt/data}
export ARTIFACTS=${ARTIFACTS:-$MOUNT/scene_search/artifacts}
export DATASETS=${DATASETS:-$MOUNT/scene_search/datasets}
export MODELS_ROOT=${MODELS_ROOT:-$MOUNT/models}
export SITE=${SITE:-public}
export HALF_DTYPE=${HALF_DTYPE:-bfloat16}
export MEMORY=${MEMORY:-64Gi}
export HF_OFFLINE=${HF_OFFLINE:-1}
export VLLM_HOST=${VLLM_HOST:-localhost}
export RUNTIME_CLASS=${RUNTIME_CLASS:-}
export PULL_SECRETS=${PULL_SECRETS:-[]}
export NODE_SELECTOR=${NODE_SELECTOR:-"{}"}

kubectl -n "$NAMESPACE" delete job "ss-$JOB_NAME" --ignore-not-found
envsubst '${IMAGE} ${JOB_NAME} ${WORKERS} ${SCRIPT} ${ARGS} ${NAMESPACE} ${PVC} ${MOUNT} ${ARTIFACTS} ${DATASETS} ${MODELS_ROOT} ${SITE} ${HALF_DTYPE} ${MEMORY} ${HF_OFFLINE} ${VLLM_HOST} ${RUNTIME_CLASS} ${PULL_SECRETS} ${NODE_SELECTOR}' < "$here/job.yaml" | kubectl apply -f -
echo "follow:  kubectl -n $NAMESPACE get pods -l job=ss-$JOB_NAME -o wide -w"
