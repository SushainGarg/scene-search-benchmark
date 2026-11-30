# Usage (bash, from embedding_analysis/):  K8S_PROFILE=<name> TAG=<image tag> source cluster/k8s/helpers.sh

SS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -n "${K8S_PROFILE:-}" ] && source "$SS_ROOT/cluster/k8s/$K8S_PROFILE.env"
export K8S_PROFILE NAMESPACE=${NAMESPACE:-default} W=${W:-4}
if [ -n "${REPO:-}" ] && [ -n "${TAG:-}" ]; then
  IMAGE=$REPO:$TAG IMAGE_T5=$REPO:$TAG-t5 IMAGE_T451=$REPO:$TAG-t451
fi

jname() { echo "$1" | tr '_.' '--'; }
ecr() {
  [ -n "${REGISTRY:-}" ] || return 0
  local token; token=$(aws ecr get-login-password --region "${AWS_REGION:?}") || { echo "ECR login failed: run aws sso login" >&2; return 1; }
  kubectl -n "$NAMESPACE" delete secret ecr-cred --ignore-not-found >/dev/null
  kubectl -n "$NAMESPACE" create secret docker-registry ecr-cred --docker-server="$REGISTRY" --docker-username=AWS --docker-password="$token" >/dev/null
}
SS_JOBS=()
sub() { local img=$1 name=$2 workers=$3 script=$4; shift 4; IMAGE=$img "$SS_ROOT/cluster/k8s/submit.sh" "$name" "$workers" "$script" -- "$@" && SS_JOBS+=("$name"); }
waitjob() { until kubectl -n "$NAMESPACE" get job "ss-$1" -o jsonpath='{.status.conditions[*].type}' 2>/dev/null | grep -qE 'Complete|Failed'; do sleep 60; done; kubectl -n "$NAMESPACE" get job "ss-$1"; }
jlog() { kubectl -n "$NAMESPACE" logs -l "job=ss-$1" --tail=-1 --prefix | grep -iE "newly initialized|error|traceback|written|wrote|done" | tail -20; }
submit() { ecr || return 1; sub "$@"; waitjob "$2"; jlog "$2"; }
waitall() { local j; for j in "${@:-${SS_JOBS[@]}}"; do waitjob "$j"; jlog "$j"; done; [ $# -gt 0 ] || SS_JOBS=(); }
ingest_set() { local img=$1 ds=$2 m; shift 2; for m in "$@"; do submit "$img" "$(jname "$m-$ds")" "$W" ingest.py source=dataset dataset="$ds" "ingest_models=[$m]"; done; }
ingest_all() { ingest_set "$IMAGE" "$1" qwen3_vl_embedding qwen3_vl_embedding_8b; ingest_set "$IMAGE_T5" "$1" jina_v5_omni_small ovis_vl_embedding_2b embeddinggemma2; ingest_set "$IMAGE_T451" "$1" gve_3b gve_7b; }
clips_set() { local img=$1 m; shift; for m in "$@"; do submit "$img" "$(jname "clips-$m")" "$W" ingest_clips.py dataset=nuscenes "ingest_models=[$m]"; done; }
axes_set() { local img=$1 ds=$2 m; shift 2; ecr || return 1; for m in "$@"; do sub "$img" "$(jname "axes-$m")" 1 axes.py dataset="$ds" "models=[$m]" 'stages=[methods,failure,structure]' 'structure.methods=[tsne]' "out_dir=${ARTIFACTS:-/mnt/data/scene_search/artifacts}/axes/$ds/$m"; done; }
alljobs() { kubectl -n "$NAMESPACE" get jobs -l app=scene-search; }
cleanjobs() { kubectl -n "$NAMESPACE" delete jobs -l app=scene-search; }
echo "NAMESPACE=$NAMESPACE IMAGE=${IMAGE:-unset}; functions: submit sub waitjob waitall jlog ecr jname ingest_set ingest_all clips_set axes_set alljobs cleanjobs"
