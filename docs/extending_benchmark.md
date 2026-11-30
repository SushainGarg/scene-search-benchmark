# Extending the benchmark

Recipes for every common extension, most of which are config only. Each recipe lists the files to touch, a minimal example, and how to check it works. Code conventions for this repo: small diffs, no comments, no new abstractions unless two call sites need them, `_target_` instantiation over registries where possible.

**Related:** [`architecture.md`](architecture.md), [`tasks.md`](tasks.md), [`datasets.md`](datasets.md), [`models.md`](models.md), [`annotation.md`](annotation.md).

---

## Table of Contents

| Extension | Code? | Section |
|---|---|---|
| A model whose class already exists | no | [Add an embedder](#add-an-embedder) |
| A new kind of embedder | one class | [Add an encoder class](#add-an-encoder-class) |
| A new split, direction or relevance on existing data | no | [Add a task](#add-a-task) |
| A dataset | adapter + configs | [Add a dataset](#add-a-dataset) |
| A query source or relevance rule | `core/builders.py` | [Add a query source or relevance rule](#add-a-query-source-or-relevance-rule) |
| A task type | `core/tasks.py` | [Add a task type](#add-a-task-type) |
| A retriever | `core/retrieval.py` | [Add a retriever](#add-a-retriever) |
| A metric in the leaderboard / composite | evaluator or `KINDS` | [Add a metric](#add-a-metric) |
| A neighbourhood analyzer | one class | [Add an analyzer](#add-an-analyzer) |
| A VLM / LLM / detector | config, or one class | [Add an inference backend](#add-an-inference-backend) |
| A prompt set or output schema | no | [Add a prompt set or schema](#add-a-prompt-set-or-schema) |
| A modality (LiDAR, CAN, …) | loader + encoder | [Add a modality](#add-a-modality) |
| A vector store | one class | [Add a vector store](#add-a-vector-store) |
| A plot | one function | [Add a plot](#add-a-plot) |

---

## Add an embedder

One YAML in `conf/model/`. The file name is what you pass as `model=` / `ingest_models=[…]`; `name` is used in collection names and results.

```yaml
# conf/model/siglip2_so400m.yaml
name: siglip2-so400m
encoders:
  text:
    _target_: factor_pipeline.encoders.hf.HFEncoder
    backbone_weights: "${oc.select:site.weights.siglip2_so400m,'google/siglip2-so400m-patch14-384'}"
    text_kwargs: {padding: max_length, max_length: 64}
  camera: ${.text}
```

- Any Hugging Face dual encoder with `get_text_features` / `get_image_features` works with `HFEncoder`. sentence-transformers multimodal models use `STEncoder` ([options](models.md#embedders)).
- `encoders` is keyed by modality. A model without a `camera` encoder is skipped for frame ingestion. Add `video:` for native clip embedding.
- Add the weight key to both site files (`???`) so it can be set to a local path.

Check: `ingest.py … 'ingest_models=[siglip2_so400m]'`, look at `meta.json` for the dimension, then `run.py model=siglip2_so400m 'task=[easy]'`. It should be well above `random` and similar to published zero-shot ranges.

---

## Add an encoder class

`src/factor_pipeline/encoders/<name>.py`, subclass of `BaseEncoder`:

```python
class MyEncoder(BaseEncoder):

    modalities = ("text", "camera")

    def load_model(self, **kwargs):
        self.model = ...

    def encode_txt(self, data):
        return self.model.text(list(data))

    def encode_img(self, data):
        return self.model.image(data.images)
```

- `encode_txt` / `encode_img` may return torch tensors or arrays. `BaseEncoder.__init_subclass__` wraps them, so the output is always float32, `(N, D)`, L2-normalised.
- For other modalities override `encode(modality, data)` (see `CosmosEmbedEncoder` for `video`). If you add a helper that returns vectors, decorate it with `_contract`.
- `embedding_dim` defaults to the width of `encode_txt(["a"])`. Override it if the model has no text tower.

---

## Add a task

A YAML in `conf/task/`; spec reference in [`tasks.md`](tasks.md#spec-reference). Check with `run.py 'task=[<name>]'` and look at `<name>_queries.jsonl` / `<name>_qrels.tsv` in the result folder before trusting metrics. Add it to the composite only if it measures something the existing entries do not.

---

## Add a dataset

Adapter, taxonomy map, adapter config, dataset config: [`datasets.md`](datasets.md#adding-a-dataset).

---

## Add a query source or relevance rule

Both live in `core/builders.py`.

- **Query source**: a new `if source == "<name>":` branch in `build_queries` returning a `QuerySet` of `Query(query_id, view, content, meta)`. Put a `filter` in `meta` if the `filter` rule should score it, and a `split` if the leaderboard should treat it as `null`.
- **Relevance rule**: a new `elif rule == "<name>":` branch in `build_qrels` producing the relevant `ids` for each query. Graph-based rules use `dataset.graph.neighbours(item, src_view, dst_view, kind)`.

Document the new keys in [`tasks.md`](tasks.md).

---

## Add a task type

```python
@register_task("moment")
class MomentTask:

    def __init__(self, name, spec):
        self.name, self.spec = name, spec

    def run(self, ctx):
        ...
        return {"retrieval": results, "queries": queries, "qrels": qrels, "run": run, "analysis": {...}}
```

The returned keys that `run.py` understands: `retrieval`, `classification`, `bias`, `knn`, `analysis` (merged into the `BenchmarkRun`) and `queries`, `qrels`, `run` (written as files). Use `ctx.encoder(modality)`, `ctx.index(view)` and `ctx.decomposer()` instead of building models yourself, and raise `MissingEncoder` when a precondition is missing so the task is skipped cleanly.

---

## Add a retriever

A class in `core/retrieval.py` with `retrieve(queries, k)` returning `(Run, knn)`, where `knn` is a list of `QuerySearchResult` (used for galleries; may be empty). Select it from `RetrievalTask.run` on a spec key, as `retriever: decomposed` does. Everything downstream (lift, qrels, evaluator, prior, leaderboard) then works unchanged. Scores must be "higher is better" for abstention to make sense.

---

## Add a metric

- **Per query, retrieval**: add it to `extra` in `RetrievalEvaluator.evaluate` (`core/evaluation.py`). ranx metric names can simply be added to `self.metrics` / `self.deep`.
- **Leaderboard column**: add it in `_model_row` in `analytics/leaderboard.py` (answerable queries only, unless it is an abstention metric).
- **Composite**: add an extractor to `KINDS` in `analytics/composite.py` (`kind -> (run, half) -> (per-sample values, aggregate fn)`), then an entry `{kind, benchmark, group, direction}` in `conf/composite/default.yaml`. Only metrics with a clear "better" direction belong there.
- **Before adding**, check the removed-metrics table in [`evaluation.md`](evaluation.md#removed-metrics-and-their-replacements): many metrics are fixed transforms of ones already reported.

Metric classes in `metrics/` implement `Metric.compute(data) -> dict` (`metrics/base.py`).

---

## Add an analyzer

```python
class MyAnalyzer(SimilarityAnalyzer):

    output_key = "my_key"

    def run(self, config):
        nn = config["nn"]
        return {...}
```

Register it in `ANALYZERS` (`core/tasks.py`) and list it in a neighbourhood task: `MyAnalyzer: {init: {...}, inputs: [duplicates], threshold: 0.1}`. `init` goes to the constructor (after the index), `inputs` pulls earlier outputs into `config`, the remaining keys are run config. If plots or the structure summary should use it, add it to `StructuralInsightsAnalyzer` inputs. Output keys and shapes are documented in [`similarity_artefacts.md`](similarity_artefacts.md).

---

## Add an inference backend

Any model vLLM serves: copy a `conf/backend/*_vllm.yaml`, change `name`, `client.model`, `serve.model_path` and the parallelism. Any `AutoModelForImageTextToText` model: copy `qwen3_vl_8b_local.yaml`. A different API or runtime: a class implementing `VLM.generate(images, prompt, schema=None) -> list[str]` (set `self.latency_ms` per item) or `Detector.detect(images, classes)` in `inference/`, then a backend config pointing `client._target_` at it. Check with `smoke_backend.py backend=<file>`.

---

## Add a prompt set or schema

- `conf/prompts/<id>.yaml`: `id`, `version`, `modality`, `context`, `prompts: [{id, text}]`, `structure.instructions`.
- `conf/schema/<id>.yaml`: `id`, `version`, `fields` (types `enum`, `multi`, `integer`, `number`, `string`, `list`).
- Select with `prompts=<id> schema=<id>`. Bump `version` on every change; it is part of the output path and every record.

Details and field types: [`annotation.md`](annotation.md).

---

## Add a modality

1. A loader: `@register_loader("lidar") def load_lidar(ref): ...` in `core/loaders.py` (or any imported module) returning the raw data for a `SensorRef`.
2. An encoder whose `modalities` includes it and whose `encode(modality, data)` handles it.
3. A view with that `modality` in the dataset config, plus relations to other views.
4. Ingestion: a `source` config with `modality: <name>` (discovery + loader), or a dedicated script like `ingest_clips.py` when items are composed of several raw files.

Tasks then work in any direction from config (e.g. `cam_to_lidar.yaml`).

---

## Add a vector store

Subclass `VectorStore` (`storage/base.py`): `create_collection`, `collection_info`, `vector_dim`, `count`, `upsert`, `delete`, `exists`, `scroll`. Add `conf/store/<name>.yaml` with `_target_`. `QdrantEmbeddingSource` reads from any store through `scroll`.

---

## Add a plot

Plots for galleries and dedup analysis register on `registry` in `visualization/similarity/visual_registry.py`:

```python
@registry.add_plot(name="My plot", requirements=["overlap", "knn"])
def my_plot(ctx):
    ...
```

The plot runs only when all its required artefact keys exist ([`similarity_artefacts.md`](similarity_artefacts.md)). Cross-model analytics plots live in `analytics/plots.py` and are called from `analytics/{retrieval,classification,bias}.py`.

---

## Before you merge

- `uv run pytest tests -q` and `uv run --with ruff ruff check --select E9,F63,F7,F82 src experiments tests`.
- `run.py --cfg job` composes with your new config.
- A run with `random` still gives Lift ≈ 1 and AUROC ≈ 0.5.
- New internal paths or hosts stay out of `src/`, `conf/` and `README.md`, or `scripts/export_public.sh` fails its leak check.
- Update the matching doc page.
