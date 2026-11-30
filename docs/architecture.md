# Architecture

How the code is organised, how data flows through it, and why it is built this way. Read the README first for the project context, and [`sequence.md`](sequence.md) for step-by-step flows.

---

## Table of Contents

- [Design principles](#design-principles)
- [The four programs](#the-four-programs)
- [Package map](#package-map)
- [Configuration](#configuration)
- [Core data model](#core-data-model)
- [Task engine](#task-engine)
- [Retrievers](#retrievers)
- [Evaluation and analytics](#evaluation-and-analytics)
- [Embeddings: encoders, stores, index](#embeddings-encoders-stores-index)
- [Inference and annotation](#inference-and-annotation)
- [Profiling and tracking](#profiling-and-tracking)
- [Data contracts](#data-contracts)
- [Legacy and unused code](#legacy-and-unused-code)

---

## Design principles

1. **Config decides, code executes.** Datasets, tasks, models, backends, prompts and schemas are YAML. Adding a model, split or direction is a config file, not a code change.
2. **Open vocabularies.** Modality (`camera`, `lidar`, `video`, `text`, …) and granularity (`frame`, `clip`, `scene`) are plain strings. A new modality needs an encoder and a loader; the types never change.
3. **One item type.** A frame, a clip, a scene or a LiDAR sweep is an `Item` with time bounds, a parent and sensor references.
4. **Relationships are data.** A `DatasetGraph` of typed edges (`aligned`, `parent`, `contains`) is built from metadata rows, which gives exact cross-modal and cross-granularity ground truth.
5. **Standard formats on disk.** BEIR-style `queries.jsonl`, TREC `qrels.tsv` and `.trec` runs, scored with [ranx](https://github.com/AmenRa/ranx). Outsiders can check our numbers without our code.
6. **Retrieval never calls a VLM.** Embedders produce vectors; VLM / LLM / detector backends only produce files (annotations, decompositions) that retrieval reads. This keeps cost and provenance explicit.
7. **Optional infrastructure.** Qdrant, ClearML, S3 and vLLM are extras. The default public path is local `.npy` embeddings, no tracking, local images.
8. **Every number has a sanity reference.** Random and oracle rows, a metadata-prior shortcut, bootstrap CIs, Holm-corrected significance, sequence-grouped scoring.

---

## The four programs

```mermaid
flowchart LR
    raw[(Raw dataset<br/>labels + images)] -->|prepare.py<br/>adapter + taxonomy| meta[(metadata.csv.gz)]
    meta -->|ingest.py / ingest_clips.py<br/>encoders| store[(Vector store<br/>npy or Qdrant)]
    meta --> run
    store -->|run.py<br/>tasks| results[(results_root<br/>pkl, json, trec, qrels)]
    results -->|analyze.py| board[(leaderboard.md<br/>composite.csv, plots)]
    meta -->|annotate.py<br/>VLM + LLM + detector| ann[(annotations<br/>jsonl)]
    ann -->|from: annotations| run
    ann -->|export_annotations.py| voxel[(voxel / CSV)]
    llm[[LLM backend]] -.->|decomposition cache| run
```

| Program | Config | Reads | Writes |
|---|---|---|---|
| `prepare.py` | `conf/prepare.yaml` | Raw labels via an adapter | `metadata.csv.gz`, `taxonomy_report.json` |
| `ingest.py` | `conf/ingest.yaml` | Images (S3, local folder or prepared table) | One collection per (model, dataset, view) |
| `ingest_clips.py` | `conf/ingest_clips.yaml` | Frames grouped into clips | Clip collections |
| `clip_labels.py` | `conf/clip_labels.yaml` | Video annotations of two captioners, ego pose | `clip_labels.jsonl` (video ground truth), `clip_label_report.json` |
| `run.py` | `conf/config.yaml` | Metadata, collections, annotations, decomposition cache | Results per task group, latency, graph |
| `analyze.py` | `conf/analyze.yaml` | All `*_benchmark/` results | Analytics, leaderboard, composite |
| `annotate.py` | `conf/annotate.yaml` | Images or videos | Annotation records (images, chunks, events) |
| `export_annotations.py` | `conf/export.yaml` | Annotation records | Voxel JSONL, flat CSV |
| `serve.py`, `smoke_backend.py` | `conf/serve.yaml`, `conf/smoke.yaml` | Backend configs | A `vllm serve` command; smoke outputs |

---

## Package map

`src/factor_pipeline/`:

| Package | Role | Key files |
|---|---|---|
| `core/` | Data model, builders, tasks, retrievers, evaluators | `types.py`, `builders.py`, `tasks.py`, `retrieval.py`, `evaluation.py`, `taxonomy.py`, `loaders.py`, `clips.py`, `decompose.py` |
| `adapters/` | Raw dataset → metadata table | `base.py` (registry, `parse_many`, `count_row`, `keep_present`), one file per dataset |
| `encoders/` | Embedders with one output contract | `base.py` (`BaseEncoder`, `_contract`), `clip.py`, `dinov3.py`, `hf.py`, `st.py`, `cosmos.py`, `baselines.py` |
| `storage/` | Vector stores | `base.py` (`VectorStore`), `npy.py`, `qdrant.py` |
| `data_adapter/`, `data/`, `ingestion/` | Reading vectors and images | `qdrant_source.py` (vectors from **any** store), `image_data.py`, `s3_image_data.py`, `image_iter.py`, `ingestion/discovery/{corpus,filesystem,s3}.py` |
| `similarity/` | FAISS index and neighbourhood analyzers | `backends/faiss.py` (`FaissBackend`), `analyzers/*`, `models.py` (result dataclasses) |
| `benchmark/` | Query text and result containers | `templates.py` (`PROMPT_TEMPLATES`, `QUERY_TEMPLATES`, `COUNT_TEMPLATES`), `query_builder.py`, `models.py` (`BenchmarkRun`), `constants.py` |
| `metrics/` | Metric classes used by evaluators and analyzers | `classification.py`, `similarity_metrics.py`, `embedding.py`, `diversity.py`, `aggregation.py`, `retrieval.py` (reference only) |
| `analytics/` | Cross-model reports | `report.py` (`run_all`, `AnalyticsCallback`), `leaderboard.py`, `composite.py`, `retrieval.py`, `classification.py`, `bias.py`, `plots.py` |
| `inference/` | VLM / LLM / detector backends | `base.py` (`VLM`, `Detector`, JSON-schema parse), `openai_api.py`, `hf_local.py`, `hf_detect.py` |
| `annotation/` | Annotation pipeline pieces | `schemas.py`, `structure.py`, `envelope.py`, `video.py`, `export.py` |
| `visualization/` | Galleries and plots | `similarity/faiss_query_similarity.py`, `faiss_generic_similarity.py`, `visual_registry.py`, `structure_plots.py`, `utils.py` |
| `tracking/` | ClearML wrapper | `experiment.py` (`ExperimentTracker`), `impl.py` (`log_retrieval`, …) |
| `profiling.py` | Timers and latency report | `timer`, `timed`, `report`, `fingerprint` |
| `clustering/`, `factorization/`, `manifolds/` | Abstract bases for factor analysis | Not used by the benchmark ([legacy](#legacy-and-unused-code)) |

Other folders: `conf/` (all configs), `experiments/` (entry points), `scripts/` (`export_public.sh`, `setup_clearml.py`, `migrate_special_queries.py`), `notebooks/`, `tests/`, `docs/`.

---

## Configuration

Hydra composes one config per program from groups in `conf/`:

| Group | Files | Selects |
|---|---|---|
| `site` | `public` | Paths, weights, default store, tracking, sweep list (`# @package _global_`) |
| `dataset` | `bdd100k`, `acdc`, `nuscenes`, `mapillary`, `manifest` | Views, relations, clips, metadata path |
| `adapter`, `taxonomy` | per dataset | Raw → table (`prepare.py`) |
| `task` | one file per task | What `run.py` runs (list) |
| `model` | one file per embedder | `name`, `encoders` per modality, optional legacy `collections` |
| `store` | `npy`, `qdrant` | Vector store (`_target_`) |
| `source` | `dataset`, `local`, `s3` | Image discovery + loader for ingestion |
| `backend` | one file per VLM / LLM / detector | `name`, `client` (`_target_`), `serve` (vLLM server) |
| `prompts`, `schema` | prompt sets, output schemas | Annotation and decomposition |
| `decomposer` | `default` | LLM query decomposition |
| `composite` | `default` | Composite-score metrics and settings |
| `device` | `auto`, `cpu` | `cpu` hides GPUs for the job |

Conventions:

- `???` = must be set. `${oc.select:site.weights.x,'hf/id'}` = local path if set, Hugging Face id otherwise.
- Encoders and backends are built with `hydra.utils.instantiate` from `_target_`, so a new class is usable from config without registration.
- Sub-configs loaded by name inside a program (`ingest_models`, `decomposer.backend`, `ingest_clips`) are merged with `site` so their `${site.…}` references resolve.
- `results_root` = `${site.artifacts_root}/${dataset.results_dir}`.

---

## Core data model

`core/types.py` (plain dataclasses):

```mermaid
classDiagram
    class Dataset { graph: DatasetGraph; corpora: dict~view, Corpus~; metadata: DataFrame }
    class DatasetGraph { views; edges[(src, dst, kind)][id] -> set(id); add(); neighbours(); to_jsonl() }
    class View { name; modality; granularity; id_col; uri_col; uri_template; generated; parts }
    class Corpus { view; items; ids; get(); filter(spec); meta: DataFrame }
    class Item { item_id; granularity; t_start; t_end; parent_id; sources: dict~modality, SensorRef~; meta }
    class SensorRef { modality; uri; sensor; fmt; t_start; t_end }
    class Query { query_id; view; content; meta }
    class QuerySet { list~Query~; to_jsonl(); from_jsonl() }
    class Qrels { qid -> item -> grade; base_rate(); lift(); to_tsv() }
    class Run { qid -> [(item, score)]; lift(); to_trec() }
    Dataset --> DatasetGraph
    Dataset --> Corpus
    Corpus --> View
    Corpus --> Item
    Item --> SensorRef
    QuerySet --> Query
```

- `builders.dataset_from_config(cfg)` builds a `Dataset` from the metadata table: one `Corpus` per stored view, graph edges from `relations`, and clips from `clips:` (`core/clips.py`).
- `Qrels.lift` / `Run.lift` map items to their parents through graph edges (best grade / best score per parent). That is how `group_by: sequence` works, and how frame labels would be lifted to scenes.
- `apply_filter(df, spec)` is the single filter implementation (AND across fields, lists, `{min, max}`).

---

## Task engine

```mermaid
flowchart TB
    spec[task YAML] --> build_task
    build_task -->|type| T{RetrievalTask<br/>ClassificationTask<br/>NeighbourhoodTask}
    T --> ctx[TaskContext]
    ctx -->|encoder(modality)| enc[cached encoders]
    ctx -->|index(view)| idx[cached FAISS index per view]
    ctx -->|decomposer()| dec[QueryDecomposer, lazy]
    T --> q[build_corpus / build_queries / build_qrels]
    T --> r[Retriever]
    T --> e[Evaluator]
    e --> out[dict: retrieval, knn, queries, qrels, run, analysis]
```

- `TaskContext` (`core/tasks.py`) is shared by all tasks in a run: it builds each encoder once (keyed by its config), loads each view's collection into a FAISS index once, and builds the decomposer only if a task needs it.
- `source_index`: a stored view → its collection index; a generated view (class labels, captions) → embedded now and indexed in memory.
- `MissingEncoder` (also raised for a missing collection) makes `run.py` skip the task with `[SKIP]`.
- `run.py` merges task outputs by `group` into one `BenchmarkRun` per group, tracks it, and saves it ([files](tasks.md#result-groups-and-files)). Groups whose tasks have `track: video` are saved under `results_root/video/`, which `analyze.py` treats as a separate benchmark with its own leaderboard and composite.

---

## Retrievers

`core/retrieval.py`:

| Retriever | How it scores | Used by |
|---|---|---|
| `DenseRetriever` | Embeds queries (`embed_queries`: text encoder with prompt templates, stored item vectors for query by example, or the modality encoder) and searches the FAISS index. Excludes the query item from its own results | Default |
| `DecomposedRetriever` | Decomposes each query into clauses (LLM, cached), embeds each distinct clause once, turns cosine scores into rank percentiles, negated clauses use 1 − percentile, frame score = min (or product) over clauses | `retriever: decomposed` |
| `PriorRetriever` | Σ log frequency of the item's values for the queried fields; knows which fields are asked, not the values | Shortcut baseline on every filter task |

Prompt templates (`benchmark/templates.py` `PROMPT_TEMPLATES`) are averaged in embedding space when `templated: true`.

Planned retriever kinds: VLM reranker, program retriever over track functions (T4), hybrid exact-filter + semantic, multi-vector.

---

## Evaluation and analytics

- `RetrievalEvaluator` (`core/evaluation.py`): per-query ranx metrics @1…@k, MRR, mAP, optional deep metrics, base rate, total relevant, and abstention fields (`top1_score`, calibration `half`, threshold `tau`, set precision / recall / F1). Emits `QueryBenchmarkResult` (`similarity/models.py`).
- `ClassificationEvaluator`: accuracy, balanced accuracy, macro precision / F1, per-class accuracy, confusions, bias.
- Neighbourhood analyzers (`similarity/analyzers/`): duplicates, duplicate groups, hubness, neighbourhood metrics, structural insights.
- `analytics/leaderboard.py`: per benchmark, answerable-query quality with bootstrap CIs, significance vs best (Wilcoxon + Holm), random / oracle / prior rows, abstention columns from the report half, model agreement, base-rate buckets.
- `analytics/composite.py`: one weighted score per model (option B: discriminative power × uniqueness, equal group budgets).

All metric definitions: [`evaluation.md`](evaluation.md).

---

## Embeddings: encoders, stores, index

**Encoder contract** (`encoders/base.py`): `encode_txt(list[str])` and `encode_img(ImageBatch)` return float32, L2-normalised `(N, D)` numpy arrays. `BaseEncoder.__init_subclass__` wraps every subclass's methods with `_contract`, so subclasses may return torch tensors. `encode(modality, data)` dispatches by modality; `modalities` lists what an encoder accepts; `embedding_dim` is read from the model output.

| Encoder | Models |
|---|---|
| `ClipEncoder`, `SigLipEncoder`, `SigLiPEncoderBase` | CLIP, SigLIP2 |
| `DinoEncoder`, `DinoClipImageEncoder` | DINOv3-txt, DINOv3 → CLIP adapter |
| `HFEncoder` | Any Hugging Face dual encoder with `get_text_features` / `get_image_features` |
| `STEncoder` | sentence-transformers multimodal embedders (Qwen3-VL-Embedding, GME, Jina v4) |
| `CosmosEmbedEncoder` | Cosmos-Embed1 (text, image as repeated frame, 8-frame video) |
| `RandomEncoder` | Seeded Gaussian vectors (sanity baseline) |

**Stores** (`storage/`): `VectorStore` with `create_collection`, `exists`, `upsert`, `scroll`, `delete`, `count`, `vector_dim`. `NpyVectorStore` (append-only shards + `meta.json`; reads keep the latest vector per id) and `QdrantVectorStore` (upsert by id). `QdrantEmbeddingSource` reads batches from **either** store.

**Index** (`similarity/backends/faiss.py`): `FaissBackend` (flat or IVF, cosine or L2), `fit` from batches, `search`, `neighborhood`, `clone`, id and path buffers.

---

## Inference and annotation

- `VLM.generate(images, prompt, schema=None) -> list[str]`: `images=None` means text only (an LLM); an item may be a list of frames (a clip). With a JSON schema the output parses or is `null`. Per-item `latency_ms`.
- `Detector.detect(images, classes)` → boxes per image.
- Clients: `OpenAICompatibleVLM` (vLLM or any OpenAI-compatible server; `guided_json` / `response_format`, `extra_body`, completion mode), `HFVLM` (local transformers, batched, one schema retry), `HFDetector` (Grounding DINO).
- `annotation/`: schemas (YAML → JSON schema), structuring (all captioners' answers + detections → one schema object via the instruct LLM), video (decode, resample, windows, dedup, merge), envelopes (resumable per-rank JSONL), export.

Details: [`models.md`](models.md), [`annotation.md`](annotation.md).

---

## Profiling and tracking

- `profiling.py`: `timer(name)` / `timed(name)` synchronise CUDA around timed regions; `report()` gives p50 / p95 / p99 per name, peak GPU memory and a hardware fingerprint (GPU, CUDA, torch, faiss, git commit and dirty flag). `run.py` writes `latency/<model>_<version>.json` with the latency probe and every task stage.
- `tracking/`: `ExperimentTracker` is a ClearML wrapper whose calls become no-ops when ClearML is missing, unreachable or `site.tracking=false`. `run.py` logs config, retrieval / classification / bias metrics, structure summary, latency and the `BenchmarkRun` artifact per group (the README).

---

## Data contracts

**Collection payload** (one per vector): `path` (URI), `dataset_id` (= `item_id`), `view`, `granularity`, `modality`; clip collections add `pooling`, `video_id`, `t_start`, `t_end`.

**Collection name**: `<model.name>__<dataset.name>__<view>`.

**`QueryBenchmarkResult`** (per query): `query`, `query_fields`, `meta_constraints`, `retrieved_ids`, `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `true_counts`, `false_counts`, `reciprocal_rank`, `average_precision`, `matches`, `full_distances`, `base_rate`, `total_relevant`, `extra` (deep metrics, `top1_score`, `null`, `half`, `tau`, `accept`, set metrics).

**`BenchmarkRun`**: `model_name`, `retrieval`, `classification`, `bias`, `knn`, `analysis`, `latency`.

**Annotation records**: [`annotation.md`](annotation.md#image-mode).

---

## Legacy and unused code

| Code | Status |
|---|---|
| `ingestion/pipeline.py` `ImageEmbeddingIngestionPipeline`, `ingestion/staging/` | Superseded by `experiments/ingest.py` (single pass, many models). Kept for its tests |
| `clustering/`, `factorization/`, `manifolds/` (+ `factorization/factor.py`) | Abstract bases for factor analysis (PCA / UMAP / HDBSCAN); not used by the benchmark |
| `metrics/retrieval.py` | Four reference implementations that pin ranx in `tests/test_core_eval.py` |
| `metrics/diversity.py` | Result-list diversity metrics, available but not wired into tasks |
| `data/npydir_lazyLoader.py`, `data_adapter/npydir_data.py` | Old `.npy` directory reader |
