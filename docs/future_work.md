# Future work: open hypotheses and ideas

What this benchmark was built to find out, what the first runs suggest, and what comes next. Each hypothesis names the part of the code that can test it, so most can be checked with existing scripts and new runs. Results quoted as "early evidence" come from small first runs (a handful of models on BDD100K, ACDC and nuScenes) and still need the full model set and more queries.

---

## Table of Contents

- [Hypotheses to verify](#hypotheses-to-verify)
  - [What embeddings encode](#what-embeddings-encode)
  - [Why retrieval fails](#why-retrieval-fails)
  - [Beyond a single vector](#beyond-a-single-vector)
  - [Evaluation itself](#evaluation-itself)
- [Methods and features to add](#methods-and-features-to-add)
- [Research tracks](#research-tracks)
- [Benchmark upkeep](#benchmark-upkeep)

---

## Hypotheses to verify

### What embeddings encode

| Hypothesis | How to test it here | Early evidence |
|---|---|---|
| **Static appearance lives on compact, nameable axes; relations and counts do not.** Weather, lighting and scene type can be read from a few directions of the embedding; object counts and spatial relations are spread out or missing. | `axes.py`: probe vs best-single-axis AUROC per attribute, compactness curves (`auroc@k`), eight decompositions (PCA, ICA, NMF, dictionary learning, sparse autoencoder, SpLiCE, ...) | Supported: one PCA axis covers 52% of static vs 13% of count attributes (18 models) |
| **Image embeddings lack an ego-motion axis that video embedders have.** Turning, braking and stopping are not recoverable from a single frame or a mean of frames, but are from native video embeddings. | `motion_axes.py` (ridge / probe on speed, yaw, acceleration; text-pair AUROC), `video_motion*` tasks: clip embedding vs best single frame | Partly supported: native video embeddings encode turning better than averaged frames in 5 of 6 models (not significant with n = 6); turn *direction* is barely encoded by any model; text retrieval of motion fails for all |
| **Larger models converge on similar representations.** Linear CKA between models rises with model size and training data, regardless of architecture family. | `axes.py stages=[shared]` (CKA on identical test frames), cluster the CKA matrix by family and size | Partly supported: CKA clusters by family and backbone rather than size; models closer to the rest retrieve better (Spearman 0.61) |
| **Dataset identity dominates the embedding space.** Which dataset a frame comes from is far easier to predict than its lighting or weather, and this hurts cross-dataset retrieval. | `axes.py` pooled stage (silhouette and probe accuracy for dataset vs attribute), `visualize.py groups=[cross_dataset]` | Supported: dataset probe accuracy 0.99–1.00 for every model; silhouette 0.26 for dataset vs 0.04 for lighting |
| **Embedding-space structure predicts retrieval quality.** Hubness, anisotropy and rank asymmetry correlate (negatively) with mAP across models. | `dedup` task structure metrics vs leaderboard mAP | |

### Why retrieval fails

| Hypothesis | How to test it here | Early evidence |
|---|---|---|
| **Failures split into encoding and alignment failures.** Either the attribute is not in the image vector at all (a probe fails), or it is there but the text query does not point along it (probe works, text query does not). | `axes.py` failure stage: probe AUROC vs text-query AUROC per query, failure classes per model | Supported: real models have almost no encoding failures (≤ 1% of queries) but 33–65% alignment failures |
| **Interventions confirm the split.** Ablating a concept direction hurts only that concept's queries; steering the query towards the image concept direction repairs alignment failures but not encoding failures. | `axes.py` ablation and steering (`ap_steered`, `ablation.csv`) | Supported: steering +0.14 AP on alignment failures; ablation −0.17 AP on the same concept vs −0.02 on others |
| **Counting is unsolved by every single-vector model.** Count queries stay near the same level for all embedders, far below the oracle, regardless of size. | `fields` and `queries` figures, count attributes in `medium_v2` / `hard_v2`, compositional `compose3_v2` | Refined: counts are linearly recoverable (probe AUROC 0.88) but poorly aligned with text; negated counts ("no cars") rank below chance |
| **Model scale gives diminishing returns for static attributes.** A 2B multimodal-LLM embedder is not significantly better than a base-size contrastive model on static queries; the gain shows up only on harder, compositional queries if at all. | `significance` tiers (pooled Wilcoxon + Holm), per-split ranks, 8B and giant variants | Supported: all four SigLIP2 sizes within 0.01 pooled mAP; GVE 7B below GVE 3B; Qwen3-VL-Embedding 8B not separable from 2B |
| **Prompt wording matters more for some concepts than others.** Weather words (overcast, cloudy, snowy) are far more sensitive to phrasing than scene types, and prompt ensembling closes most of the gap. | `easy_v2_paraphrase` vs `easy_v2` (ensemble), `paraphrase` figures | Supported: best vs worst of three wordings differ by 0.30 AP; averaging the wordings adds +0.046 AP (p = 0.001) |

### Beyond a single vector

| Hypothesis | How to test it here |
|---|---|
| **Scoring per semantic axis with late aggregation beats one query vector on composite queries**, and gives a natural reject signal. | `*_decomposed` tasks (`DecomposedRetriever`) vs dense retrieval on the same splits |
| **Retrieval can say "nothing matches".** Thresholds fitted on held-out queries separate answerable from null queries. | Null splits (`*_null_v2`), AUROC / FPR@95 / recall@tau, `abstention` figures |
| **Agreement across models is a confidence signal.** When independent embedders disagree on the top results, the query is more likely to have no answer. | Agreement AUROC in the leaderboard, `agreement` figures |
| **Describe-then-embed fixes counting and relations at a known cost.** Captioning every item with a VLM and retrieving over text recovers count and relation queries; the question is quality per GPU-second. | Caption tasks (`caption_*`), cost columns, annotation pipeline |
| **Model-made ground truth favours models of the same family.** Rankings change depending on whether labels come from humans, programs or a VLM. | `gt_source` on every annotation record; score the same queries against different label sources |

### Evaluation itself

| Hypothesis | How to test it here |
|---|---|
| **Many published comparisons are not statistically separable.** With per-query CIs and paired tests, adjacent models in typical leaderboards fall in the same tier. | `significance` group, pooled tests across splits |
| **Several splits can be solved from label frequencies alone.** A metadata-prior baseline (no images) matches weak models on some splits. | Metadata-prior row and its flag in the leaderboard |
| **A composite score is only meaningful if it is rank-stable.** Weights chosen by discriminative power and uniqueness keep the model order under perturbation. | `composite` (rank stability under Dirichlet-perturbed weights) |

---

## Methods and features to add

- **Exact geometric ground truth**: track functions over 3D boxes (in the style of RefAV) and ego-pose manoeuvres, giving exact spatial, count and motion queries and moment boundaries.
- **Hybrid retrieval**: exact geometric predicates as filters combined with semantic scoring.
- **Learned per-axis subspaces** for decomposed retrieval, and a joint semantic + motion decomposition for video.
- **Rerankers and other retrievers**: a VLM yes/no reranker with a quality-vs-N curve, a program retriever over tracks, multi-vector indexes (ColQwen-style, MetaEmbed), token-to-patch scoring.
- **Caption-then-retrieve on images**, and a tagger evaluation that scores VLM tags against human labels.
- **Box annotation** (Grounding DINO + VLM grounding) with COCO mAP against dataset boxes.
- **Embedding compression**: quality vs memory and latency for product quantisation, int8, binary codes and truncated (Matryoshka) dimensions.
- **More embedders**: VideoPrism-LvT, InternVideo-Next, VLM2Vec-V2, driving-tuned video embedders as weights become available.
- **More modalities**: LiDAR-only and camera + LiDAR text retrieval.
- **More datasets**: Argoverse 2 (with RefAV queries), Waymo Open, KITTI, synthetic out-of-distribution sets with exact inserted objects.

---

## Research tracks

| Track | Idea |
|---|---|
| Data-mining efficiency | Interactive loop (query, label the top results, refine with Rocchio, a linear probe or a VLM reranker); metric: positives found per label spent |
| Recall under incomplete labels | Stratified-sampling recall estimator with CIs, validated where labels are complete |
| Geographic shift | Per-city quality and cross-city neighbours (e.g. Boston vs Singapore in nuScenes) |
| Diversity-aware retrieval | Relevance and diversity together, for dataset curation |
| Human preference arena | Side-by-side anonymous retrieval results, votes turned into Elo, compared with qrel-based metrics |
| Beyond driving | The core is domain-agnostic: a pilot on a robotics dataset with kinematic event ground truth |

---

## Benchmark upkeep

- More queries per split, so that the top models separate with significance on every split, not only when pooled.
- A human-verified subset of the VLM video labels to measure their error rate.
- Video annotation at full nuScenes scale for stable label agreement between captioners.
- Frozen composite weights for a versioned release.
- Unit tests for the newer components (video track, axes analysis, figures).
