# Evaluation Metrics Reference

Every metric the benchmark reports, what it tells you, where it is computed, and which ones were removed as duplicates.

---

## Table of Contents

- [Where metrics are computed](#where-metrics-are-computed)
- [Metric catalogue](#metric-catalogue)
- [Null queries and abstention](#null-queries-and-abstention)
- [Composite score](#composite-score)
- [Decomposed retrieval](#decomposed-retrieval)
- [Video track](#video-track)
- [Removed metrics and their replacements](#removed-metrics-and-their-replacements)
- [Metric interface](#metric-interface)
- [Detecting representation collapse](#detecting-representation-collapse)

---

## Where metrics are computed

| Layer | File | Computes |
|---|---|---|
| Retrieval evaluator | `core/evaluation.py` `RetrievalEvaluator` | Per-query ranking metrics through [ranx](https://github.com/AmenRa/ranx) (TREC-compatible), base rate, total relevant, abstention fields |
| Classification evaluator | `core/evaluation.py` `ClassificationEvaluator` | Zero-shot accuracy, macro precision / F1, balanced accuracy, per-class accuracy, confusions |
| Neighbourhood analyzers | `similarity/analyzers/*` (the `dedup` task) | Neighbourhood structure, space geometry, hubness, duplicates |
| Leaderboard | `analytics/leaderboard.py` | Aggregates with bootstrap CIs, significance, sanity rows, shortcut prior, model agreement, base-rate buckets |
| Composite | `analytics/composite.py` | One weighted score per model (option B) |
| Metric package | `metrics/*` | Building blocks used by the layers above |

Benchmark numbers come from ranx. `metrics/retrieval.py` keeps four reference implementations (`PrecisionAtK`, `RecallAtK`, `NDCGAtK`, `ReciprocalRank`) only so `tests/test_core_eval.py` can pin ranx against them.

---

## Metric catalogue

"Composite" says whether the metric enters the composite score and in which direction (↑ higher is better, ↓ lower is better). Metrics without a "better" direction are diagnostics only.

### Ranking quality

| Metric | Computed in | What it tells you | Composite |
|---|---|---|---|
| P@k (k = 1…8) | ranx | Share of relevant items in the first k results: what a user sees on the first screen | via nDCG / mAP |
| R@k | ranx | Share of all relevant items found in the first k. Capped at k/R, so near 0 whenever a query has many relevant items; kept in the results, not shown in reports (use recall@1000 and R-precision) | no |
| nDCG@k | ranx | Ranking quality with a position discount; the BEIR / MTEB headline metric | ↑ (easy) |
| MRR | ranx | How far down the first relevant result is; the IR standard for "first hit" | no (rank aggregation only) |
| mAP@8 | evaluator (`average_precision`) | Precision at each relevant item in the top 8, divided by **min(R, 8)** (R = relevant items). ranx and `trec_eval` divide by R, which caps AP@k at k/R and makes it ≈ 0 for queries with thousands of relevant frames; the evaluator overrides it | ↑ (easy, medium, hard, grouped, special) |
| mAP@1000, recall@1000 | mAP: evaluator, divided by min(R, 1000); recall: ranx (`extra`) | Whether the model finds *all* matches deep in the ranking (data mining needs sets, not one screen) | mAP@1000 ↑ (easy) |
| R-precision | ranx (`extra`) | Precision at rank R (R = number of relevant items); the fairest single number for rare queries. Recorded (with recall@1000) only for queries with R ≤ `deep_k`: beyond that the stored ranking cannot reach rank R | ↑ (easy) |
| Lift@8 = P@8 / base rate (median over queries) | leaderboard | Quality relative to chance; comparable across queries of very different rarity | ↑ (hard) |
| Base-rate buckets (rare < 1%, medium 1–10%, common > 10%) | leaderboard | Whether a model only works on frequent attributes | no |

### Abstention (null queries)

| Metric | Computed in | What it tells you | Composite |
|---|---|---|---|
| `top1_score` per query | evaluator (`extra`) | Confidence the model gives its best match | input |
| AUROC (answerable vs null) | leaderboard / composite | Whether the top-1 score can tell "something matches" from "nothing matches"; 0.5 = cannot | ↑ (medium_null, hard_null) |
| FPR@95 | leaderboard / composite | Share of null queries still answered when the threshold keeps 95% of answerable ones | ↓ |
| recall@τ | leaderboard | Sanity check: should be ≈ 0.95 on the report half. Abstention columns are replaced by a note when the split has no null queries or fewer than 20 queries to fit τ | no |
| set precision / recall / F1 at `set_tau` | evaluator (`extra`) | Quality of the thresholded result *set*, as used for data mining. Every answerable query is scored over the **whole corpus** (a full-depth search); one global threshold `set_tau` is fitted on the calibration half to maximise mean set F1 and applied to all queries. Separate from the abstention τ, which only decides whether to answer. Shown when ≥ 20 queries fit `set_tau`. **`set_gain`** = (F1 − F1_all) / (1 − F1_all), with F1_all = 2b / (1 + b) the F1 of returning every frame (b = base rate): 0 = no better than returning everything, 1 = perfect set; raw set F1 rewards "keep everything" when base rates are high. **`set_gain*`** is the same with each query's best cut-off (oracle), i.e. how separable the relevant frames are; the gap to `set_gain` is the loss from one global threshold. Set metrics are reported but have composite weight 0: one raw-score threshold across base rates of 0.04%–99% mostly measures score calibration across queries | set gain ↑ |

### Sanity, robustness and statistics

| Metric | Computed in | What it tells you | Composite |
|---|---|---|---|
| Random (expected), Oracle (ceiling) rows | leaderboard | Floor and ceiling for P@8 and Lift on each split | no |
| Metadata prior (shortcut) row + flag | `PriorRetriever`, leaderboard | Whether a split is solvable from label frequencies alone | no |
| Prompt-sensitivity std | `RetrievalTask` | How much mAP moves when only the prompt template changes | no |
| Frame-level vs sequence-grouped | `*_grouped` tasks | How much of a score comes from near-identical adjacent frames | grouped mAP ↑ |
| Bootstrap 95% CI | `BootstrapConfidenceInterval` | Uncertainty of every aggregate | no |
| Wilcoxon vs best, Holm-corrected | `StatisticalSignificance`, leaderboard | Whether a model is really different from the best one | no |
| Average rank | `CrossRunComparison` | Rank aggregation over mAP, P@8, MRR (MTEB style) | no |
| Model agreement (top-8 Jaccard / RBO) and agreement AUROC | leaderboard | Whether models retrieve the same frames, and whether they agree less on null queries | no |

### Zero-shot classification

| Metric | Computed in | What it tells you | Composite |
|---|---|---|---|
| Accuracy | `Accuracy` | Overall share correct; inflated by frequent classes | no |
| Balanced accuracy | evaluator (mean of supported per-class accuracies) | Accuracy with every class weighted equally; the standard for imbalanced zero-shot | ↑ |
| Macro precision | `Precision` | Whether predicted labels can be trusted, per class | no |
| Macro F1 | `F1Score` | Balance of precision and recall per class | no |
| Per-class accuracy, confusion matrix, prediction distribution, top confusions | `PerClassAccuracy`, `ConfusionMatrix`, `PredictionDistribution`, `TopConfusions` | Which classes fail and what they are mistaken for; bias toward frequent classes | no |
| Top-k accuracy, class imbalance ratio | `TopKAccuracy`, `ClassImbalanceRatio` | Available, not computed by default | no |

### Neighbourhood structure (dedup task)

| Metric | Computed in | What it tells you | Composite |
|---|---|---|---|
| Mutual NN | `MutualNNMetric` | Share of neighbour relations that are reciprocal; one-way relations make duplicate decisions unreliable | no |
| Neighbourhood Jaccard overlap | `NeighborhoodOverlap` | Whether an item and its neighbours share neighbours (local coherence) | no |
| Rank symmetry | `RankSymmetry` | Whether i ranks j where j ranks i | ↑ |
| kNN stability | `KnnStability` | Overlap of two kNN computations (e.g. two encoders or index types) | no |
| NN distance stats | `DistanceStats` | Distance scale; diagnostic only | no |

### Space geometry

| Metric | Computed in | What it tells you | Composite |
|---|---|---|---|
| Anisotropy (mean random-pair cosine) | `StructuralInsightsAnalyzer` | Whether embeddings sit in a narrow cone, which flattens contrast for every query | ↓ |
| Isotropy, effective dimension, top-10 variance share | `IsotropyScore` | How many directions the space actually uses | no |
| Local intrinsic dimensionality (mean, median) | `LocalIntrinsicDimensionality` | Local manifold complexity; no "better" direction | no |

### Hubness and duplicates

| Metric | Computed in | What it tells you | Composite |
|---|---|---|---|
| k-occurrence skewness | `HubnessAnalyzer` | Whether a few frames flood every neighbour list (Radovanović et al.) | ↓ |
| Gini, hub fraction, anti-hub fraction, max k-occurrence | `HubnessAnalyzer` | Concentration of neighbour slots; how many frames are never retrieved | no |
| Duplicate fraction, duplicate groups, removable fraction | `DuplicateAnalyzer`, `DuplicateGroupAnalyzer` | How much of the corpus is redundant under this model | no |

### Result-list diversity (available, not wired into tasks)

`CatalogCoverage`, `IntraListDiversity`, `RedundancyScore`, `SemanticDiversity`, `QueryCoverageConsistency`, `PositionalBias` (`metrics/diversity.py`). Kept for the diversity-aware retrieval track; each measures a different property of result lists.

### Cost

Latency percentiles (`LatencyMetrics`), peak GPU memory and index size per model, written to `latency/*.json` and the leaderboard.

---

## Null queries and abstention

`medium_null` and `hard_null` add queries that match **no** frame (attribute pairs that never co-occur, count filters with zero matches), tagged `split: null`.

- Null queries are excluded from every quality metric (mAP, P@8, buckets, significance), so `medium_null` mAP equals `medium` mAP.
- Each query is assigned to a calibration half by a hash of its id. The threshold τ is the 5th percentile of top-1 scores of answerable queries in half 0 (95% recall target). All abstention metrics are reported on half 1, so τ is never fitted on the queries it is judged on.

---

## Composite score

`analytics/composite.py`, configured in `conf/composite/default.yaml`, appended to `leaderboard.md` and written to `composite.csv` / `composite_weights.json`.

**What goes in.** Only metrics with a known "better" direction (marked ↑ / ↓ above), each listed as `(kind, benchmark, group, direction)`. Groups: `ranking`, `abstention`, `zero_shot`, `structure`. Missing benchmarks are skipped.

**How each metric is scaled.** Per metric, values are z-scored across models (lower-is-better metrics are sign-flipped), so scale differences between metrics do not decide the weights.

**How the weights are set (option B).**

1. **Discriminative power** (the IR meta-evaluation idea from Sakai): for each pair of models, bootstrap the metric on the calibration half; the pair is separated when the 95% interval of the difference excludes 0. Discriminative power = share of separated pairs.
2. **Uniqueness**: 1 − mean |Spearman ρ| with the other metrics of the same group across models (needs ≥ 3 models; otherwise 1). A metric the others already predict gets little weight.
3. Within a group, weight ∝ discriminative power × uniqueness. Embedding-structure metrics (anisotropy, hubness, rank symmetry) have group weight 0 by default: a random embedding is perfectly "healthy" on them, so they are reported but not scored. A group whose metrics all have zero discriminative power gets **zero** weight (it cannot separate the models); if no metric separates them, no composite is reported. Each group gets an equal budget (`group_weights` overrides), so no group dominates by having more metrics. Abstention metrics enter only for splits with at least 10 null queries in the half being scored (the leaderboard shows them only with ≥ 10 nulls in the report half), and abstention and set metrics only when at least 20 queries fitted their threshold (the same rule the leaderboard uses to show them).
4. Weights are written to `composite_weights.json`. Set `weights_file` to that path to freeze them for a release.

**What is reported.** Composite = weighted mean of z-scores on the report half, with a bootstrap 95% CI, the number of metrics covered, and `rank_stability`: the share of Dirichlet-perturbed weight vectors (concentration 50) under which the model keeps its rank.

**Caveats.**

- Option B measures how *informative* a metric is, not how much it matters to a use case. Replace it with weights fitted to an external target (pooled human judgements, mining-track positives) once those exist, or set `group_weights` to stated priorities.
- With few models, uniqueness correlations are noisy; read `rank_stability` before trusting small composite gaps.
- Structure and zero-shot metrics have no query halves; they use all samples for both fitting and reporting.

---

## Decomposed retrieval

Single-vector embeddings handle composite queries poorly ("rainy night bus with no pedestrians"): per-object directions do not compose into one query vector, and negation is near chance. The `*_decomposed` tasks (`medium`, `hard`, `special`, `medium_null`) test a retriever that avoids this:

1. **Decompose.** An instruction-tuned LLM (`conf/decomposer/default.yaml`, backend `nemotron3_nano_30b_a3b_vllm`, override with `decomposer.backend=<backend file>`) splits each query into clauses with the `query_v1` schema: a short visual phrase, an axis, and whether it is negated. Each query text is decomposed once and cached in `<results_root>/decomposition/<backend>__query_v1@1__v<version>.jsonl`, reused by every model and run. Bump `decomposer.version` after changing the instructions.
2. **Score each clause.** Every distinct clause is embedded once (with the task's prompt templates) and scored against all corpus vectors by cosine; scores become rank percentiles in [0, 1]. A negated clause uses 1 − percentile.
3. **Soft intersection.** A frame's score is its weakest clause (`combine: min`; `product` is the alternative). Ranking metrics, abstention and set metrics then apply unchanged; because the score is a percentile, the abstention threshold turns "no frame satisfies every clause" into an empty answer.

The clauses used per query are stored in each run's `analysis.decomposition`. Decomposed benchmarks get their own leaderboard sections next to the dense ones; they are not added to the composite score, since they are a retriever variant of the same models.

---

## Video track

The benchmark has two tracks that are never mixed: **frame** (the unit retrieved is a frame) and **video** (the unit is an 8 s clip or a whole scene). Every task with `track: video` writes to `results_root/video/`, which gets its own `leaderboard.md`, analytics and composite score (`conf/composite/video.yaml`). Frame results and the frame composite are unchanged.

### Clips

A dataset opts in with a `clips:` block (`conf/dataset/nuscenes.yaml`): frames are grouped by `sequence_col`, ordered by `time_col`, resampled to `fps` and cut into `chunk_s` windows every `stride_s` (1 FPS, 8 s, 4 s stride). These are the same windows the video annotator uses, so clip ids `<sequence>#<n>` equal annotation chunk keys, vector ids in every clip collection and ids in runs and qrels. Graph edges: frame → clip (`contains`), clip → sequence (`parent`). Clip vectors come from `experiments/ingest_clips.py`: native video encoders (Cosmos-Embed1) embed the 8 frames; image models store the mean of their frame vectors. The video annotator samples the same windows more densely (4 FPS from the nuScenes camera sweeps); windows are cut by time, so chunk ids still equal clip ids.

### Ground truth for video queries

Static attributes (weather, scene, counts) come from frame labels: a clip is relevant if any of its frames matches (`relevance: {rule: filter, via: camera_frame}`).

Motion and events come from the **frozen clip labels** written by `experiments/clip_labels.py` (`clips.labels` in the dataset config, merged into clip metadata):

| Column | Source | Content |
|---|---|---|
| `vlm_agent` (`actor:action`), `vlm_env_change` | Video annotation by **two captioners from different families** (Qwen3-VL, Gemma 4), structured by Nemotron (for now Qwen3-VL-30B, see `annotation.md`) | A label counts only if both captioners' records contain it (intersection); single-value fields (`vlm_event_type`, `vlm_risk`) only if both agree |
| `vlm_ego_action` | same | Written and reported against pose, but **not used as ground truth**: the pilot below showed the captioners cannot see ego motion reliably |
| `vlm_labelled` | | Both captioners annotated the clip. Motion tasks are evaluated on labelled clips only (`restrict`) |
| `pose_ego_action` | nuScenes ego pose of the member frames | **The only ego-motion ground truth.** `stopped` (max speed < 0.5 m/s), `accelerating` / `braking` (mean change of speed between clip halves beyond ±0.5 m/s²), `turning_left` / `turning_right` (heading change beyond ±30°). Programmatic and independent of any model |
| `pair_<source>_<a>_vs_<b>` | either | `a` or `b` when exactly one of the pair holds, for left/right and accelerate/brake tests |

`clip_label_report.json` next to the labels gives, per value, how often each captioner and the agreement produced it, Cohen's κ between captioners, and the precision / recall of each captioner's ego labels against the pose labels. **Read it before trusting `video_motion` numbers**: it is the measured reliability of the model-made ground truth (research question RQ2).

**Video folders without labels** (`video_files` adapter): the same construction with the captioners as the only source. Agreed `vlm_agent` / `vlm_env_change` labels give `video_motion`, `video_motion_bestframe`, `video_motion_scene` and `video_moment`; there is no pose, frame-label or ego-motion ground truth, so those tasks do not apply. Commands in the README.

### Pilot result: 40 clips, nuScenes mini

First full run of the ground-truth pipeline: nuScenes v1.0-mini (10 scenes, 40 clips of 8 s), prompts `scene_video_v3@1` and schema `driving_event_v3@1` at **1 FPS from keyframes**, captioners Qwen3-VL-30B-A3B and Gemma-4-31B, both structured by Qwen3-VL-30B-A3B, `max_tokens` 1536 / 2048, `dedup.enabled=false`. All 40 clips were labelled by both captioners; 0 null records in either run.

Ego labels against pose (`vs_pose` in `clip_label_report.json`; each cell: clips labelled by the captioner, clips labelled by pose, precision, recall):

| Ego motion | Qwen3-VL-30B | Gemma-4-31B | Agreed (both) |
|---|---|---|---|
| `stopped` | 9, 9, 0.56, 0.56 | 5, 9, 0.80, 0.44 | 4, 9, 0.75, 0.33 |
| `accelerating` | 2, 6, 0.00, 0.00 | 0, 6, –, 0.00 | 0, 6, –, 0.00 |
| `braking` | 0, 4, –, 0.00 | 0, 4, –, 0.00 | 0, 4, –, 0.00 |
| `turning_left` | 0, 6, –, 0.00 | 3, 6, 0.67, 0.33 | 0, 6, –, 0.00 |
| `turning_right` | 0, 3, –, 0.00 | 0, 3, –, 0.00 | 0, 3, –, 0.00 |

Agreement between the captioners (Cohen's κ, `kappa` in the report):

- **Ego action:** `steady` 0.48, `stopped` 0.49, `accelerating` 0.00, `turning_left` 0.00.
- **Agents, κ ≥ 0.5:** `bicycle:crossing` 0.79, `bus:turning_across` 0.79, `pedestrian:crossing` 0.55, `bus:parked` 1.00 (one clip).
- **Agents, κ 0.35–0.5:** `truck:parked` 0.48, `car:turning_across` 0.45, `van:cut_in` 0.36.
- **Agents, κ < 0.2:** `car:cut_in` 0.19, `car:following` −0.04, `car:overtaking` −0.03, `car:pulling_out` −0.09; every other agent label 0.00.
- **Environment:** `roadworks` 0.49, `approach_crossing` 0.39, `approach_junction` 0.35, `road_type_change` 0.12, `approach_roundabout` / `enter_tunnel` / `lighting_change` 0.00.

Pose labels per clip (clips without a label: no threshold crossed):

| Scene | #0 | #1 | #2 | #3 |
|---|---|---|---|---|
| scene-0061 | braking | turning_left | turning_left | – |
| scene-0103 | – | braking | accelerating | accelerating |
| scene-0553 | stopped | stopped | stopped | stopped |
| scene-0655 | – | – | – | – |
| scene-0757 | braking | braking | stopped | stopped |
| scene-0796 | – | – | – | – |
| scene-0916 | turning_right | turning_right | turning_right | turning_left |
| scene-1077 | accelerating, turning_left | – | – | – |
| scene-1094 | turning_left | accelerating, turning_left | accelerating | accelerating |
| scene-1100 | stopped | stopped | – | stopped |

Agreed VLM ego labels were `steady` on 28 clips, `stopped` on 4 (scene-0553 #0–#2, scene-0757 #0) and empty on 8.

What it showed:

1. **The pose labels are right, including the left/right sign.** Gemma's `turning_left` matches pose on 2 of 3 clips (scene-0916 #3 among them), and an earlier Qwen run called scene-0916 #0 a right turn, matching pose.
2. **VLMs do not see ego motion at 1 FPS.** Both captioners default to "steady"; speed changes are never detected and turns rarely. This matches published findings on VLM ego-motion. Consequence: **ego-motion ground truth comes from pose only** (`video_motion_pose`, `video_pairs_pose`); `vlm_ego_action` was removed from the query fields of `video_motion`, `video_motion_bestframe`, `video_motion_scene` and `video_moment`, and the VLM pair task `video_pairs` is kept as a diagnostic outside the video composite.
3. **Some agent and environment labels are usable**, the unreliable ones are mostly `car:*` actions. Ten scenes are far too few for stable κ (a label seen in one or two clips gets 0 or 1 by chance); repeat on nuScenes trainval before choosing which labels to trust.
4. **Changes made after the pilot:** annotation at 4 FPS from the camera sweeps (`video.fps`, `video.sweeps_col`), prompt `scene_video_v3@2` (frame-rate neutral wording), schema `driving_event_v3@2` (a definition per agent action, `ego_timeline` up to 24 entries). Re-run and compare `vs_pose` to see whether denser frames help the captioners.

**Circularity.** Captions and video embedders from the same family (Qwen3-VL captions vs Qwen3-VL-Embedding or GVE) share biases; agreement with a second family and the pose check limit this but do not remove it. Caption-then-retrieve is scored against pose ground truth only (`caption_video_motion_pose`), because captions scored against labels derived from the same captions would be trivially high.

### Sub-benchmarks

| Task | Retrieved unit | Ground truth | What it tells you |
|---|---|---|---|
| `video_static`, `video_counts` | clip | frame labels | Whether clip embeddings keep static content |
| `video_static_bestframe` | clip (best frame) | frame labels | Frame-model baseline: frame search, each clip scored by its best frame |
| `video_motion` | clip | agreed VLM labels | Other road users' actions, environment changes |
| `video_motion_pose` | clip | ego pose | Ego manoeuvres (the only ego-motion task) |
| `video_motion_bestframe` | clip (best frame) | agreed VLM labels | Whether motion queries need temporal information at all |
| `video_motion_scene` | scene | agreed VLM labels, lifted | Whole-scene retrieval; removes the inflation from 50%-overlapping clips |
| `video_moment` | clip → merged span | spans of agreed VLM labels | Moment retrieval in a corpus of videos |
| `video_pairs_pose` | clip classification | pose pair columns | Left vs right turn, accelerate vs brake |
| `video_pairs` | clip classification | VLM pair columns | Diagnostic only, not in the composite (VLM ego labels are unreliable) |
| `caption_clip_easy`, `caption_event_easy`, `caption_video_motion_pose` | caption of a clip / event | frame labels / pose | Caption-then-retrieve |

**Does a video embedding carry extra information?** Compare, on the same queries and qrels: a video model on `video_motion` against image models on `video_motion` (mean of frame vectors) and on `video_motion_bestframe` (best single frame). If the best-frame baseline matches the video model, the queries are answerable from appearance and do not test motion. On `video_static` all three should be close.

### Metrics

- **Ranking metrics** (mAP, P@k, nDCG, MRR, deep metrics, abstention) apply unchanged with the clip as the unit. Base rates count clips, or scenes for `video_motion_scene`. Neighbouring clips overlap by 50%, so a single event makes several adjacent clips relevant; read `video_motion_scene` next to `video_motion`.
- **Moment retrieval** (`moment: true`, `core/evaluation.py` `moment_metrics`), in the style of video-corpus moment retrieval: ground-truth spans are maximal runs of relevant clips in a video; a ranked clip's predicted span is that clip merged with its neighbours also in the top 50. `moment_r@{1,5,10}_iou{0.3,0.5,0.7}` = share of queries with a top-k prediction in the right video reaching that temporal IoU; `moment_miou@1` = mean IoU of the top prediction. Fixed 8 s windows cap achievable IoU for short events; compare models, not absolute values.
- **Pair accuracy**: classification of each clip with exactly one label of the pair into the two query texts. Balanced accuracy = pair accuracy; chance is 0.5. Shown in the leaderboard's Classification section and in the video composite.
- **Video composite** (`conf/composite/video.yaml`): groups `motion` (mAP of `video_motion`, `video_motion_pose`, `video_motion_scene`), `direction` (pair balanced accuracy of `video_pairs_pose`), `moment` (R@1 at IoU 0.5), `static` (mAP of `video_static`, `video_counts`); same option-B weighting as the frame composite.

---

## Removed metrics and their replacements

Removed because they duplicate another metric with no extra information. The survivor is the one most used in the literature or already used by the pipeline.

| Removed | Replaced by | Reason |
|---|---|---|
| `metrics/embedding.py`: `MutualNearestNeighbors`, `NeighborhoodOverlap`, `RankSymmetry`, `NeighborhoodConsistency`, `KNNStability`, `DistanceStatistics` | `metrics/similarity_metrics.py` versions | Same definitions; the survivors are the O(N·k) versions the dedup task uses (the removed ones built N×N matrices) |
| Aliases `MutualNNMetric = MutualNearestNeighbors`, `NeighborhoodOverlapMteric` | `MutualNNMetric`, `NeighborhoodOverlap` | Alias layer no longer needed; typo fixed |
| `similarity_metrics.py`: `PrecisionAtK`, `AveragePrecision`, `RecallAtK`, `HitRateAtK`, `ReciprocalRank` | ranx | Unused copies; that `AveragePrecision` actually computed recall |
| `metrics/retrieval.py`: `HitRateAtK`, `AveragePrecision`, `RPrecision`, `F1AtK` | ranx (`hit_rate`, `map`, `r-precision`, `f1`) | ranx already computes them |
| `FalloutAtK` | none | ≈ 0 on corpora of this size; unused |
| `ExpectedReciprocalRank` | none | Needs graded relevance, which the benchmark does not have yet |
| Hit rate@k (evaluator, analytics, plots, ClearML `H@k`) | MRR | Per query, hit@k = [RR ≥ 1/k]: fully determined by the reciprocal rank |
| Classification macro recall | Balanced accuracy | Balanced accuracy is macro recall over classes with support |
| Neighbourhood consistency (I/k) | Neighbourhood Jaccard overlap (I/(2k − I)) | Both are fixed transforms of the same intersection count; structure rule threshold converted 0.3 → 0.18 |
| `DistanceStatisticsAnalyzer` | `DistanceStats` (`distance_stats`) | Same NN-distance statistics, computed twice in `dedup` |
| `EmbeddingSpread` (mean centroid distance) | Anisotropy (mean random-pair cosine) | For unit vectors both are functions of the mean vector's length |
| `diversity.py`: `HubnessScore`, `GiniCoefficient` | `HubnessAnalyzer` (skewness, Gini) | Same quantities, unused copies |
| `aggregation.py`: `MeanAveragePrecision`, `MeanReciprocalRank`, `PerKAggregator`, `FieldMacroAggregator`, `WeightedAggregator`, `aggregate_benchmark_results`; `analytics.retrieval.field_macro_score` | Leaderboard aggregates, composite | Plain means or duplicate aggregations, unused |
| `metrics.base.Agg_Metric` | `analytics/composite.py` | Unused weighted-mean base class |
| `evaluation/` package (`Evaluator`, `FMC_Evaluator`, `SimilarityEvaluator`), `ProjectionDiffanalyzer`, empty `outliers.py` / `uniqueness.py` | Inline dict in `SimilarityMetricsAnalyzer` | Leftover scaffolding |

Old result pickles still load: removed fields such as `hit_rate_at_k` and `recall` are simply ignored, and readers use `getattr` for `balanced_accuracy`.

---

## Metric interface

All metric classes in `metrics/` implement `Metric.compute(data) -> dict` (`metrics/base.py`).

```python
from factor_pipeline.metrics import IsotropyScore, LocalIntrinsicDimensionality, MutualNNMetric

iso = IsotropyScore().compute({"embeddings": embeddings})
lid = LocalIntrinsicDimensionality().compute({"distances": knn_distances})
mnn = MutualNNMetric().compute({"neighbors": knn_indices})
```

In practice, run the `dedup` task: `StructuralInsightsAnalyzer` collects these into `<stem>_structure.json` / `.md` with insights and flagged items.

---

## Detecting representation collapse

| Metric | Healthy range | Warning | Critical |
|---|---|---|---|
| Anisotropy (mean random-pair cosine) | < 0.2 | 0.2 – 0.3 | > 0.3 (narrow cone; insight rule) |
| Isotropy | 0.3 – 0.7 | < 0.2 | < 0.1 |
| Effective dimension | 50 – 200 (768-d) | < 30 | < 10 |
| Mean LID | 10 – 50 | < 8 or > 60 | < 5 |
| Mutual NN | 0.4 – 0.8 | < 0.3 | < 0.2 |
| Hubness skewness | 0 – 1.0 | 1.0 – 3.0 | > 3.0 |
| Neighbourhood Jaccard overlap | > 0.25 | 0.18 – 0.25 | < 0.18 (insight rule) |

| Pattern | Symptoms | Likely cause |
|---|---|---|
| Cone collapse | High anisotropy, low isotropy, NN distances all similar | Contrastive training without centring |
| Dimensional collapse | Low effective dimension | Dead dimensions, poor initialisation |
| Hub collapse | High hubness skewness, low mutual NN | High dimensionality, unbalanced training |
| Cluster collapse | Bimodal LID, small inter-cluster distances | Mode collapse |

Mitigations for hubness and anisotropy: mean-centring, whitening, or hubness-aware rescoring (CSLS, query-bank normalisation). Published gains for the latter are about 1 point when queries are scored one at a time.

---

## See Also

- [`tasks.md`](tasks.md) - Which task produces which benchmark section
- [`architecture.md`](architecture.md) - Component architecture and data contracts
- [`similarity_artefacts.md`](similarity_artefacts.md) - Artifact keys produced by the dedup task
- [`extending_benchmark.md`](extending_benchmark.md) - Guide to adding new components
- [`sequence.md`](sequence.md) - Execution flow diagrams
