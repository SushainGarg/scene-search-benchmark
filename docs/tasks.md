# Tasks: what the benchmark runs

A **task** is one YAML file in `conf/task/`. It says which data is indexed (the *source*), what drives the search (the *queries* or *classes*), how ground truth is decided (the *relevance rule*), and how results are scored. Direction, modality and granularity are config choices, not code paths: text→image, image→text, image→LiDAR and text→clip are all the same `RetrievalTask` with different specs.

**Related:** [`architecture.md`](architecture.md) (how tasks are executed), [`evaluation.md`](evaluation.md) (what the metrics mean), [`datasets.md`](datasets.md) (views and fields), the README (commands).

---

## Table of Contents

- [Task catalogue](#task-catalogue)
- [Task types](#task-types)
- [Spec reference](#spec-reference)
- [Query sources](#query-sources)
- [Relevance rules](#relevance-rules)
- [Result groups and files](#result-groups-and-files)
- [Recipes](#recipes)

---

## Task catalogue

Select with `'task=[easy,medium]'`. Public datasets normally use `[easy, medium, hard, easy_grouped, zero_shot, dedup]`.

### Frame retrieval (text → camera frame)

| Task | Queries | What it tests |
|---|---|---|
| `easy` | One per value of `weather`, `scene`, `lighting`, `traffic_density` | Single attributes. Also runs prompt sensitivity (one run per prompt template) |
| `medium` | Every pair of values from two of those fields with ≥ 20 matching frames | Compositions ("rainy and night") |
| `hard` | Object presence, absence and "at least 3" for each count field, ≥ 20 matches | Counting and negation ("a road with no cars") |
| `easy_grouped`, `medium_grouped`, `hard_grouped` | As above | Same, but run and qrels are lifted to sequences: a sequence counts once. Removes the boost from near-identical adjacent frames |
| `medium_null`, `hard_null` | As `medium` / `hard` plus queries with **zero** matches | Abstention: can the model tell "nothing matches"? |
| `special` | `notebooks/special_queries_canonical.csv` (~264 queries, 82 with ground truth) | Free-text queries across a taxonomy (infrastructure, hazards, VRUs, compositional, negation, temporal…). Queries without a filter, or filtering on a field the dataset lacks or never annotates, only produce galleries |
| `*_decomposed` (`medium`, `hard`, `special`, `medium_null`) | As the base task | Same queries through `DecomposedRetriever`: an LLM splits the query into clauses, frames must satisfy all of them |

### Frame retrieval, query set v2 (natural language; BDD100K, ACDC)

Queries from `conf/queries/frame_v2.yaml`: one natural phrase per label value (e.g. "a road in the rain", "a busy city street", "a road at night"), three paraphrases each, and a fragment per value for composing pairs ("a highway" + "at night" → "a highway at night"). `condense: true` judges each query only on frames whose queried labels are known: frames with a missing label (BDD "undefined", ACDC test-split counts, ACDC night frames for weather) are removed from that query's ranking and from its base rate, instead of counting as non-relevant.

| Task | Queries | Tests |
|---|---|---|
| `easy_v2` | One primary phrase per value of weather, scene, lighting (≥ 20 frames). Traffic density is left out of v2: its bins (≤ 2, 3–8, > 8 road users) do not match how people use "heavy traffic" and every model was near chance; `hard_v2` covers counts with explicit numbers | Single attributes, with prompt sensitivity |
| `easy_v2_paraphrase` | All three paraphrases per value (ids `field=value~i`) | Robustness to wording: compare AP across the paraphrases of one concept |
| `easy_v2_grouped` | As `easy_v2`, lifted to sequences | ACDC: frames of one recording count once (BDD100K has one frame per sequence) |
| `medium_v2`, `medium_null_v2` | Composed pairs (≥ 20 frames); `_null` adds pairs with no matching frame | Composition; abstention when null pairs exist |
| `hard_v2`, `hard_null_v2` | Count queries (absence, presence, ≥ 3), condensed | Counting and negation on datasets whose counts come from boxes in the image |
| `zero_shot_v2` (group `semantic_v2`) | Each frame classified into the primary phrases of a field; fields with fewer than two classes skipped. `calibrate: true` subtracts each class text's mean similarity over the corpus before the argmax, so a class text that sits close to every image (e.g. Qwen3-VL-Embedding's "night") does not absorb most predictions | Zero-shot classification with natural class texts |

`variant: ensemble` (all splits except `easy_v2_paraphrase`): each query, and each zero-shot class, is the normalised mean embedding of all its wordings (three phrases per value; for compositions every combination of the three fragments per value), the standard prompt ensemble for CLIP-style models. Single phrasings swung AP by up to 0.98 across paraphrases of one weather value on BDD100K, so single-phrase weather results were not trustworthy. `easy_v2_paraphrase` keeps the separate phrasings as the robustness diagnostic. The stored `query` text is the first wording.

| Task | Queries | Tests |
|---|---|---|
| `compose3_v2` | Weather × scene × lighting triples (≥ 20 frames), BDD100K only (ACDC has no scene field) | Composition of three attributes; more queries for separating the top models |
| `medium_null_v2` (`null_order: 3`) | Adds every weather × scene × lighting triple with no matching frame as a null query. All three labels are known for the condensed frames, so "no match" is real | Enough null queries for abstention (≥ 10 in the report half) |

Composite for these splits: `conf/composite/frame_v2.yaml` (`python experiments/analyze.py ... composite=frame_v2`). Its `pool` list adds a **pooled significance** section to the leaderboard: per-query AP of every answerable query in `easy_v2`, `medium_v2`, `compose3_v2`, `hard_v2` and `special`, paired across models (Wilcoxon, Holm over all model pairs), with `p_vs_next` for each pair of neighbouring models. This is the test to use for separating the top models; single splits have too few queries.

### Other directions and granularities

| Task | Source → query | What it tests |
|---|---|---|
| `zero_shot` (type `classification`) | Text class prompts ← each frame | Zero-shot classification of every frame into each field's values. Results join the `semantic` group |
| `image_to_text` | Weather text labels ← 500 sampled frames | Reverse direction: does the right weather label come first? |
| `cam_to_lidar` | LiDAR sweeps ← 500 sampled camera frames | Cross-modal retrieval of the aligned sweep. Skipped until a model has a `lidar` encoder |
| `dedup` (type `neighbourhood`) | Frame → frame kNN | Near duplicates, hubness, space geometry ([`similarity_artefacts.md`](similarity_artefacts.md)) |

### Video track (`track: video`, separate leaderboard under `results_root/video/`)

| Task | Retrieved unit ← query | What it tests |
|---|---|---|
| `video_static`, `video_counts` | 8 s clips ← static attribute / count text | Clip embeddings on static content; ground truth from frame labels |
| `video_static_bestframe` | Frames lifted to clips (best frame) ← same | Frame-model baseline for the above |
| `video_motion` | Clips ← agent / environment-change text (`conf/queries/video_v1.yaml`) | Other road users and events; ground truth = labels both captioners agree on |
| `video_motion_pose` | Clips ← ego manoeuvre text | Ego motion; ground truth from nuScenes ego pose only |
| `video_motion_bestframe` | Frames lifted to clips ← motion text | Can a single frame answer the motion query? |
| `video_motion_scene` | Scenes ← motion text | Whole-scene retrieval |
| `video_moment` | Clips merged into spans ← motion text | Moment retrieval (temporal IoU metrics) |
| `video_pairs_pose` (type `classification`) | Clip → one of two opposite texts | Left/right and accelerate/brake pair accuracy, pose ground truth |
| `video_pairs` (type `classification`) | Same, VLM ground truth | Diagnostic only, not in the video composite |
| `caption_clip_easy`, `caption_event_easy`, `caption_video_motion_pose` | VLM captions of clips / events ← text | Caption-then-retrieve |

Details, ground truth and metrics: [`evaluation.md`](evaluation.md#video-track).

---

## Task types

| `type` | Class (`core/tasks.py`) | Returns |
|---|---|---|
| `retrieval` | `RetrievalTask` | Per-query `QueryBenchmarkResult`s, kNN for galleries, queries, qrels, TREC run, `analysis` (prior, prompt sensitivity, decomposition) |
| `classification` | `ClassificationTask` | `SemanticClassificationResult` and `SemanticBiasResult` per field |
| `neighbourhood` | `NeighbourhoodTask` | `analysis` dict from the configured analyzers |

New types are registered with `@register_task("<type>")` ([`extending_benchmark.md`](extending_benchmark.md#add-a-task-type)).

---

## Spec reference

Each file holds one task keyed by its name:

```yaml
medium_null:                       # task name = result file prefix
  type: retrieval
  group: medium_null               # optional: result folder <group>_benchmark (default = task name)
  source: camera_frame             # indexed side: a view name, or a query-source spec (see below)
  query: {view: text, from: combinations, fields: [weather, scene, lighting, traffic_density], order: 2, min_support: 20, include_null: true}
  relevance: {rule: filter}
  k: 24                            # depth kept for galleries
  eval_k: 8                        # metrics @1…@eval_k
  deep_k: 1000                     # also map@1000, recall@1000, r-precision; retrieval depth = max(k, deep_k)
  templated: true                  # text queries averaged over PROMPT_TEMPLATES; false = raw text; a list = these templates
  group_by: sequence               # optional: lift run and qrels to this view through graph edges
  group_kind: parent               # optional: edge kind for group_by (contains = frame → clip, best frame)
  prompt_sensitivity: true         # optional: rerun per template, store mAP per template and std
  retriever: decomposed            # optional: dense (default) | decomposed
  combine: min                     # decomposed only: min | product
  track: frame                     # frame (default) | video: video results go to results_root/video/
  restrict: {vlm_labelled: [true]} # optional: evaluate only units matching this filter (run, qrels and base rate)
  moment: false                    # optional: add moment-retrieval metrics (clip units)
  prior: true                      # optional: run the metadata-prior shortcut baseline
```

| Key | Types | Meaning |
|---|---|---|
| `source` | all | View name of a **stored** view (read from the model's collection), or a spec `{view, from, …}` for a **generated** view (texts built and embedded at run time, e.g. class labels, captions) |
| `query` | retrieval | Query-source spec. `view: text` = text queries; any stored view = query by example |
| `classes` | classification | Query-source spec for the classes; `from: unique` with `fields` gives one class per value |
| `relevance` | retrieval | Relevance rule (below) |
| `faiss` | neighbourhood | Overrides of the global `faiss:` block for this task's index (e.g. `metric: l2`) |
| `analyzers` | neighbourhood | Ordered map `ClassName: {init: {...}, inputs: [...], expand: bool, ...run config}`. `inputs` passes earlier analyzers' outputs, `expand` merges a dict output into the top-level analysis |

---

## Query sources

Implemented in `core/builders.py` `build_queries`. Every query has `query_id`, `view`, `content` (text, or an item id for query-by-example) and `meta` (`filter`, `split`, `fields`, …).

| `from` | Parameters | Produces |
|---|---|---|
| `metadata_fields` | `fields`, `split` | One query per observed value of each field, text from `SemanticQueryBuilderV1`, filter `{field: [value]}`, split `easy` |
| `combinations` | `fields`, `order` (2), `min_support`, `include_null`, `split` | Value tuples from `groupby(fields).size()` with ≥ `min_support` items, text joined with "and", split `medium`. With `include_null`, also every never-observed tuple from the product of observed values, split `null` |
| `counts` | `fields`, `kinds` (`presence`, `absence`, `at_least`), `at_least`, `min_support`, `include_null` | Count queries from `COUNT_TEMPLATES`: "a road with no cars" `{n_car: {max: 0}}`, "three or more pedestrians" `{n_pedestrian: {min: 3}}`. Split `hard`, or `null` for zero-support queries when `include_null` |
| `csv` | `path`, `filter_rename` | One query per row: `query_id`, `query`, optional `category`, `query_type`, `difficulty`, `gt_source`, `meta` (JSON filter) |
| `unique` | `fields` | One templated label per value (used for classes and `image_to_text`) |
| `explicit` | `field`, `labels`, or `fields: {field: {label: text}}` | Given labels; the `fields` form sets each class text explicitly and allows several fields (pair tasks) |
| `templates` | `path`, `fields`, `corpus`, `min_support`, `include_null`, `split` | One query per (field, value) from a query-text file (`conf/queries/video_v1.yaml`, keyed by the field without its `vlm_` / `pose_` prefix), filter `{field: [value]}`, support counted on `corpus` (e.g. `clip`) |
| `sample` | `n`, `seed` | `n` random item ids of a stored view (query by example) |
| `all` | | Every item id of a view |
| `jsonl` | `path` | A frozen `queries.jsonl` written by an earlier run |
| `annotations` | `path`, `level` (`chunks` or `events`) | Caption corpus from stage 3 video annotation files: text = summary plus structured fields (`caption_text`), meta `video_id`, `t_start`, `t_end`, `members` (events) |

Any source can read another corpus's metadata with `corpus: <view>` (e.g. clip labels). Filters use `apply_filter` (`core/types.py`): AND across fields, `isin` for lists, `{min, max}` for counts; a cell holding a list (clip labels) matches when it contains any requested value. Queries on fields the scored corpus lacks or never annotates are left out of the metrics.

---

## Relevance rules

Implemented in `core/builders.py` `build_qrels`. Binary relevance (1) for now; graded relevance is planned (T4).

| `rule` | Parameters | An item is relevant when |
|---|---|---|
| `filter` | | It matches the query's `meta.filter` (queries without a filter get no qrels: galleries only) |
| `filter` + `via` | `via` (frame view), `clip_view`, `kind` | Any frame of the clip (`contains` edges) matches the filter; for event captions, any member chunk does |
| `filter` + `corpus` | `corpus` (view) | It matches the filter in that corpus's metadata (e.g. clip labels while the index holds frames or captions); qrels are not lifted and are limited to the retrievable units |
| `aligned` | `kind` (default `aligned`) | It is a graph neighbour of the query item (e.g. the LiDAR sweep of the same sample) |
| `attribute_match` | `field` | It has the same value of `field` as the query item |
| `qrels_file` | `path` | Listed in a TREC qrels file |

The query item itself is never relevant to itself when query and source are the same view.

---

## Result groups and files

Tasks are grouped by `group` (default: task name). One `BenchmarkRun` per group and model is written to `$results_root/<group>_benchmark/`:

| File | Content |
|---|---|
| `<model>_<version>.pkl` / `.json` | `BenchmarkRun`: `retrieval` (per-query results), `classification`, `bias`, `knn`, `analysis`, `latency` |
| `<task>_queries.jsonl`, `<task>_qrels.tsv` | The exact queries and ground truth used (BEIR / TREC format) |
| `<model>_<version>_<task>.trec` | The run in TREC format, scoreable with any TREC tool |
| `<model>_<version>_structure.{json,md}` + plots | Dedup task only |
| `<model>_<version>/`, `<model>_<version>_analysis/` | Galleries and plots when `visualize=true` |

`queries.jsonl` and `qrels.tsv` freeze a split: `query: {from: jsonl, path: …}` and `relevance: {rule: qrels_file, path: …}` rerun exactly the same benchmark later.

---

## Recipes

**A new split on existing fields** (e.g. triples):

```yaml
medium3:
  type: retrieval
  source: camera_frame
  query: {view: text, from: combinations, fields: [weather, scene, lighting], order: 3, min_support: 10}
  relevance: {rule: filter}
  k: 24
  eval_k: 8
  deep_k: 1000
```

**Query by example within a view** (frame → similar frames with the same scene):

```yaml
frame_to_frame_scene:
  type: retrieval
  source: camera_frame
  query: {view: camera_frame, from: sample, n: 500, seed: 0}
  relevance: {rule: attribute_match, field: scene}
  k: 24
  eval_k: 8
```

**Freeze a split for a release:** run once, then point a copy of the task at the written files:

```yaml
easy_v1:
  type: retrieval
  source: camera_frame
  query: {view: text, from: jsonl, path: /releases/v1/easy_queries.jsonl}
  relevance: {rule: qrels_file, path: /releases/v1/easy_qrels.tsv}
```

**Add a task to the composite score:** add `{kind, benchmark: <group>, group, direction}` to `conf/composite/default.yaml` ([`evaluation.md`](evaluation.md#composite-score)).
