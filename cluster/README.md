# Running jobs: local, Kubernetes or Slurm

Every pipeline script (`ingest.py`, `ingest_clips.py`, `run.py`, `analyze.py`, `annotate.py`, `axes.py`, `motion_axes.py`, `visualize.py`, ...) runs the same way on every backend. Nothing here is required: without a cluster, run the scripts directly (`python experiments/<script>.py ...`) or through `launch.sh local`.

```bash
cluster/launch.sh <local|k8s|slurm> <name> <workers> <script.py> -- <hydra overrides>
```

`workers` is the number of ranks. Each rank gets `RANK` / `WORLD_SIZE` and processes its share (ingestion, annotation); scripts that do not split work (`run.py`, `axes.py`) use 1.

| Backend | What it does | Needs |
|---|---|---|
| `local` | 1 worker: runs the script here. N workers: N processes (`GPUS=0,1` pins them round-robin), logs in `logs/<name>/<time>/rank<r>.log` | Nothing |
| `k8s` | An Indexed Job (`k8s/job.yaml`), one GPU per worker, data on a shared PVC | `kubectl`, `envsubst`, an image built from `docker/Dockerfile` |
| `slurm` | A job array (`slurm/job.sbatch`), one GPU per task, logs in `logs/slurm/` | `sbatch`, this repo and its venv on the cluster's shared file system |

Examples:
```bash
cluster/launch.sh local axes-clip 1 axes.py -- site=public site.artifacts_root=$ART site.datasets_root=$DATA dataset=bdd100k 'models=[clip_b32]'
GPUS=0,1 cluster/launch.sh local ingest-bdd 4 ingest.py -- site=public site.artifacts_root=$ART site.datasets_root=$DATA source=dataset dataset=bdd100k 'ingest_models=[clip_b32,siglip2_base]'
SLURM_OPTS='--partition=gpu --time=08:00:00' cluster/launch.sh slurm axes-qwen8b 1 axes.py -- site=public site.artifacts_root=$ART site.datasets_root=$DATA dataset=bdd100k 'models=[qwen3_vl_embedding_8b]'
IMAGE=<registry>/<repo>:<tag> cluster/launch.sh k8s ingest-bdd 4 ingest.py -- source=dataset dataset=bdd100k 'ingest_models=[qwen3_vl_embedding]'
```

## Kubernetes

`k8s/submit.sh` fills `k8s/job.yaml` from environment variables, deletes a previous job of the same name and applies it. The pod runs `python experiments/<script> site=$SITE site.artifacts_root=$ARTIFACTS site.datasets_root=$DATASETS ++site.models_root=$MODELS_ROOT store=npy <overrides>`.

| Variable | Default | Meaning |
|---|---|---|
| `IMAGE` | required | Image built from `docker/Dockerfile` (`--build-arg TRANSFORMERS=... ST=...` for the transformers 5 / 4.51 variants, see `docs/models.md`) |
| `NAMESPACE` | `default` | Namespace |
| `PVC`, `MOUNT` | `scene-search-data`, `/mnt/data` | Shared volume and where it is mounted |
| `ARTIFACTS`, `DATASETS`, `MODELS_ROOT` | `$MOUNT/scene_search/artifacts`, `.../datasets`, `$MOUNT/models` | Paths inside the pod |
| `SITE` | `public` | Site config |
| `NODE_SELECTOR`, `PULL_SECRETS`, `RUNTIME_CLASS` | `{}`, `[]`, unset | Scheduling, registry credentials, GPU runtime class (e.g. `nvidia` on K3s) |
| `MEMORY`, `HALF_DTYPE`, `HF_OFFLINE`, `VLLM_HOST` | `64Gi`, `bfloat16`, `1`, `localhost` | Memory limit, half precision, offline Hugging Face, vLLM host for backends |

A profile file `k8s/<name>.env` sets these for one cluster; select it with `K8S_PROFILE=<name>`. `helpers.sh` adds shell functions for long campaigns:

```bash
export K8S_PROFILE=<name> TAG=<image tag> W=4; source cluster/k8s/helpers.sh
submit $IMAGE run-acdc 1 run.py -m dataset=acdc 'model=clip_b32,siglip2_base' '~hydra.callbacks.analytics'   # submit, wait, show log summary
SS_JOBS=(); axes_set $IMAGE_T5 bdd100k jina_v5_omni_small embeddinggemma2; sub $IMAGE motion 1 motion_axes.py; waitall   # parallel
ingest_set $IMAGE bdd100k qwen3_vl_embedding; clips_set $IMAGE qwen3_vl_embedding; alljobs; cleanjobs
```

Pods write to the shared volume as root: run `sudo chown -R $USER: <folder>` before editing their output elsewhere, and pass `'~hydra.callbacks.analytics'` to `run.py -m` so analytics and figures are built afterwards with `analyze.py` / `visualize.py`.

## Slurm

`slurm/submit.sh` submits `slurm/job.sbatch` as an array of `workers` tasks from the repo root. Each task activates `$VENV` (default `.venv`), runs `$SETUP` if set (e.g. `module load cuda/12.4`) and runs the script with `RANK` = array index. Resources default to 1 GPU, 8 CPUs, 64 GB, 4 h; change them with `SLURM_OPTS` (passed to `sbatch`, overriding the `#SBATCH` lines).
