# Scene Search Benchmark

An evaluation suite for scene search over driving data. Given a description ("rainy night in the city", "a road with no cars"), it measures how well a model finds the matching frames, clips or scenes, whether it can say that nothing matches, and what that costs. It covers embedding models, multimodal embedders, VLMs and LLMs under one config-driven protocol.

- **Datasets:** BDD100K, ACDC, nuScenes, Mapillary Vistas, any image list, plus private data through an adapter, all mapped to one shared vocabulary.
- **Tasks:** text → frame / clip retrieval at several difficulty levels, null queries (abstention), zero-shot classification, image → text, camera → LiDAR, near-duplicate and embedding-space analysis.
- **Statistics:** ranx metrics, bootstrap CIs, paired significance, random / oracle / shortcut-prior rows, sequence-grouped scoring, model agreement, a documented composite score, latency and memory.
- **VLM / LLM tooling:** image and video annotation (captions, structured tags, boxes, events), caption-then-retrieve, LLM query decomposition, vLLM or local serving.

## Install

```bash
uv sync                                                # core (local .npy store, no tracking)
uv sync --extra mllm --extra vlm --extra video         # multimodal embedders, VLM clients, video decoding
uv sync --all-extras                                   # also Qdrant, ClearML, S3, pycocotools
```

Python ≥ 3.12. `uv sync` removes extras you do not list, so always pass the full set.

## Quick start

Run from this folder. Set `site.artifacts_root` and `site.datasets_root` (or edit `conf/site/public.yaml`).

```bash
S="site=public site.artifacts_root=$ART site.datasets_root=$DATA site.weights.clip_b32=openai/clip-vit-base-patch32"
python experiments/prepare.py $S adapter=nuscenes                                                    # labels → metadata table
python experiments/ingest.py  $S source=dataset dataset=nuscenes 'ingest_models=[clip_b32,random]'   # images → embeddings
python experiments/run.py -m  $S dataset=nuscenes model=clip_b32,random 'task=[easy,medium,hard,medium_null,easy_grouped,zero_shot,dedup]'
cat $ART/similarity/nuscenes/leaderboard.md                                                         # written when the sweep ends
```

Every script is a [Hydra](https://hydra.cc) app: override any value with `key=value`, swap a config with `group=option`, print the composed config with `--cfg job`.

| Script | Does |
|---|---|
| `experiments/prepare.py` | Dataset labels → `metadata.csv.gz` in the shared vocabulary |
| `experiments/ingest.py`, `ingest_clips.py` | Frames / clips → one vector collection per model |
| `experiments/clip_labels.py` | Video ground truth from two captioners' annotations and ego pose |
| `experiments/run.py` | Runs the selected tasks for one model (or a sweep with `-m`) |
| `experiments/analyze.py` | Reports, leaderboard and composite over all saved results |
| `experiments/annotate.py`, `export_annotations.py` | VLM + LLM annotation of images and videos; export for voxel or CSV |
| `experiments/serve.py`, `smoke_backend.py` | Print / run a vLLM server command; smoke-test a backend |

## Documentation

Start with [`docs/handover.md`](docs/handover.md).

| Page | Content |
|---|---|
| [`handover.md`](docs/handover.md) | Project context, current state, known issues, next steps |
| [`running.md`](docs/running.md) | Every command, outputs, verification checklist, troubleshooting |
| [`architecture.md`](docs/architecture.md), [`sequence.md`](docs/sequence.md), [`class_diagram.md`](docs/class_diagram.md) | How the code is organised and how it runs |
| [`datasets.md`](docs/datasets.md) | Adapters, shared vocabulary, views, clips |
| [`tasks.md`](docs/tasks.md) | Task catalogue and task spec |
| [`evaluation.md`](docs/evaluation.md) | Every metric, abstention, composite score |
| [`models.md`](docs/models.md) | Embedders, VLM / LLM backends, detector, serving |
| [`annotation.md`](docs/annotation.md) | Prompt sets, schemas, image and video annotation |
| [`extending_benchmark.md`](docs/extending_benchmark.md) | Adding models, datasets, tasks, metrics, backends |
| [`similarity_artefacts.md`](docs/similarity_artefacts.md), [`clearml_integration.md`](docs/clearml_integration.md), [`research_ideas.md`](docs/research_ideas.md) | Analyzer outputs, tracking, research background |

## Tests

```bash
uv run pytest tests -q
uv run --with ruff ruff check --select E9,F63,F7,F82 src experiments tests
```

## License

Apache License 2.0. See LICENSE.
