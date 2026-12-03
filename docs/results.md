# Results

First full run of the benchmark: 20 embedding models (CLIP-style, multimodal-LLM and video embedders) on BDD100K and ACDC frames and on nuScenes 8-second clips, plus the semantic-axes analysis on BDD100K. All numbers are on answerable queries only, with 95% bootstrap confidence intervals and paired significance tests; reference rows (random ranking, oracle, metadata prior) are in the full leaderboards.

The tables behind every figure are in [`results/tables/`](../results/tables); `python results/make_figures.py` redraws the figures. How each metric is defined: [`evaluation.md`](evaluation.md). The hypotheses these results speak to: [`future_work.md`](future_work.md).

---

## Table of Contents

- [Headline findings](#headline-findings)
- [Frame retrieval (BDD100K, ACDC)](#frame-retrieval-bdd100k-acdc)
- [Accuracy vs cost](#accuracy-vs-cost)
- [Why retrieval fails: semantic axes](#why-retrieval-fails-semantic-axes)
- [Video: motion is encoded but not retrievable](#video-motion-is-encoded-but-not-retrievable)
- [Representation similarity and dataset identity](#representation-similarity-and-dataset-identity)
- [Statistical tests](#statistical-tests)
- [Caveats](#caveats)
- [Reproducing](#reproducing)

---

## Headline findings

Every quantitative claim below is tested in [`statistical_tests.csv`](../results/tables/statistical_tests.csv) (`python results/stats.py`): effect size, 95% bootstrap CI, and a Holm-corrected p-value across all 21 tests. See [Statistical tests](#statistical-tests).

**Which model is best**

1. **Six very different models share first place, and only the top two ranks are stable.** On BDD100K, DINOv3 dino.txt, Qwen3-VL-Embedding 2B and 8B, Ovis-VL-Embedding 2B, EmbeddingGemma 2 and PE-Core G/14 are not significantly different (pooled mAP 0.470–0.524; paired Wilcoxon, Holm-corrected, 187 queries). Bootstrapping the queries, DINOv3 dino.txt ranks first in 76% of resamples and Qwen3-VL-Embedding 8B in 24%; the other four move anywhere between rank 2 and 12.
2. **Scale buys little.** SigLIP2 giant vs base: +0.008 AP (p = 0.79). Qwen3-VL-Embedding 8B vs 2B: +0.037 (p = 0.25). GVE 7B is significantly *worse* than GVE 3B (−0.066, p = 0.003). A base-size SigLIP2 reaches 92% of the best mean mAP at 18% of its latency and 9% of its GPU memory.
3. **Rankings transfer across datasets.** BDD100K and ACDC rank the 19 real models alike (Spearman ρ = 0.79, 95% CI 0.49–0.90).

**Why text retrieval fails**

4. **Failures are alignment failures, not missing information.** Linear probes recover the queried attributes from every real model (mean AUROC 0.94 static, 0.88 counts), yet 33–65% of text queries fail. Models with more alignment failures rank lower (ρ = −0.64, p = 0.025), and a perfectly aligned query direction would add +0.065 mean AP for every model (CI 0.052–0.080).
5. **Interventions confirm the diagnosis.** Steering a query towards the image-side concept direction (strength chosen on training frames) helps alignment failures more than working queries (+0.058 AP more, CI 0.047–0.069). Removing a concept direction hurts that concept by 0.15 AP more than other concepts (CI 0.14–0.17).
6. **Misalignment is visible geometrically.** The cosine between a text query and the probe direction predicts how well the query ranks (ρ = 0.59 over 108 queries), without needing labels for the query.
7. **Negation is the worst-aligned case: "no cars" retrieves cars.** Negated count queries rank below chance (mean AUROC 0.47; below 0.5 in 68% of model-query pairs) although probes recover the same attribute at 0.88. By family: contrastive image encoders 0.45 (below chance), multimodal-LLM embedders 0.50 (at chance): an LLM text tower does not fix negation here. Splitting the query into an operator and a concept does: ranking by the negated score of the positive query ("a road with cars") reaches 0.66 AUROC, +0.19 over the negated text query (CI 0.15–0.23, p < 0.001, better in 99 of 108 model-object pairs), closing almost half of the gap to the probe (0.88). Their alignment gap is 0.20 AUROC larger than for positive count queries (p = 0.001).
8. **Composition lowers AP because conjunctions are rare, not because they are misaligned.** From one to three attributes, AP falls from 0.48 to 0.24, but text AUROC *rises* (0.69 → 0.89), the probe–text gap shrinks (ρ = −0.54 over queries), and even a perfectly aligned direction falls from 0.58 to 0.26 AP. Compositional queries are a low-base-rate precision problem.
9. **Wording matters as much as model choice.** The best and worst of three phrasings of the same concept differ by 0.30 AP on average; averaging the three wordings beats a single wording by +0.046 AP (p = 0.001), which is why the main splits use prompt ensembles.
10. **Static appearance sits on single axes, counts do not.** One PCA axis covers 39 percentage points more static than count attributes (52% vs 13%, p = 0.002).

**Video**

11. **Ego-motion is encoded but not retrievable.** Text queries for turning, braking or stopping stay within 0.12 mAP of random for every model, yet probes on the same clip embeddings separate stopped from moving (AUROC 0.97) and turning from straight (0.94), and predict speed (R² up to 0.80).
12. **Which way the car turns is barely encoded.** Left-vs-right AUROC is only 0.11 above chance and 0.25 below turning-vs-straight (both p = 0.008); signed yaw has R² ≤ 0.05 while |yaw| reaches 0.73. The embeddings know *that* the car turns far better than *which way*.
13. **Native video embedding helps motion in 5 of 6 models, but the test is underpowered.** Turning-vs-straight AUROC +0.07 and |yaw| R² +0.20 over averaged frames (X-CLIP is the exception); with 6 models this is not significant after correction (p = 0.25).

**Representations**

14. **Similar representations retrieve the same frames.** CKA between models predicts the overlap of their top-8 results (Mantel ρ = 0.65, p = 0.001). Models cluster by family and backbone (SigLIP2 large ↔ so400m 0.97, Qwen3-VL 2B ↔ 8B 0.94, Qwen3-VL ↔ Ovis 0.91–0.92), and models closer to the rest retrieve better (ρ = 0.61, p = 0.026).
15. **Dataset identity dominates the embedding space.** A linear probe tells BDD100K, ACDC and nuScenes frames apart at 0.99–1.00 balanced accuracy for every model, and frames cluster by dataset far more than by lighting (silhouette 0.26 vs 0.04).

---

## Frame retrieval (BDD100K, ACDC)

![BDD100K significance tiers](../results/figures/bdd100k_tiers.png)

Pooled mAP over the five query splits (single attributes, two- and three-attribute compositions, object counts, special concepts). Bars of the same colour are not significantly different from the best model of their tier.

![BDD100K mAP per query split](../results/figures/bdd100k_splits.png)

- Object-count queries look easier than compositions partly because many are common: random ranking already reaches 0.31 mAP there.
- On ACDC (adverse weather, ~4k images), 18 of 20 models fall in one tier: the split has too few queries to separate them ([`acdc_tiers.png`](../results/figures/acdc_tiers.png)). The ranking still agrees with BDD100K (ρ = 0.79).

![Bootstrap rank intervals](../results/figures/rank_uncertainty.png)

Resampling the 187 pooled queries 2,000 times shows how much a single leaderboard position can be trusted: only the top two ranks and the bottom five (within three places) are stable; models in between move by up to nine places.

![mAP and Lift by base rate](../results/figures/base_rate.png)

Rare concepts (< 1% of frames) score lowest in mAP but beat random ranking by over 100×; common concepts score high mainly because they are common (Lift ≈ 2). Reporting mAP alone would rank concept difficulty backwards.

![Prompt wording](../results/figures/paraphrase.png)

Three phrasings per concept, each scored separately. The best and worst wording differ by 0.30 AP on average, more than the 0.20 pooled-mAP gap between the best and the worst real model. Averaging the three wordings (orange) beats the mean single wording for most concepts, so the main splits use these ensembles.

## Accuracy vs cost

![Accuracy vs latency and GPU memory](../results/figures/bdd100k_cost.png)

Mean mAP over splits against median query latency (text encoding + FAISS search) and peak GPU memory. The Pareto front runs CLIP B/32 → SigLIP2 base → EmbeddingGemma 2 / PE-Core G/14 → DINOv3 dino.txt → Qwen3-VL-Embedding 8B; the last step buys +0.003 mAP for 4.6× the GPU memory.

## Why retrieval fails: semantic axes

`experiments/axes.py` fits eight decompositions of each model's BDD100K image embeddings (PCA, factor analysis with varimax, ICA, NMF, dictionary learning, a top-k sparse autoencoder, SpLiCE and supervised probes) and classifies every text query:

- **encoding failure**: a linear probe cannot recover the queried attribute from the image embeddings (the information is not there);
- **alignment failure**: the probe recovers it, but the text query ranks the images clearly worse than the probe (the information is there, the query points the wrong way);
- **ok**: the text query is close to the probe.

![Failure classes, steering and ablation](../results/figures/axes_failures.png)

Encoding failures are essentially absent in real models (at most 1% of queries, against 100% for the random baseline): the image embeddings carry the queried attributes. What separates strong from weak models is how well the text side points at information the image side already has. Steering helps alignment failures most (+0.14 AP) and does nothing for encoding failures; ablation is concept-specific (−0.17 vs −0.02 AP).

![Single-axis coverage per decomposition](../results/figures/axes_coverage.png)

Share of attributes that a single axis separates with AUROC ≥ 0.8, averaged over 18 models (random excluded). Static attributes are often carried by one direction; counts are spread over many, which matches their poor retrieval.

**Embedding decomposition: what the unsupervised methods show.** Three results, all descriptive and largely expected:

- **The dominant axis is illumination.** The first principal component is closest to the concepts "night / dark night / headlights" in 16 of 18 models ([`axes_top_pcs.csv`](../results/tables/axes_top_pcs.csv)); PE-Core L/14 and X-CLIP put highway vs city first instead.
- **The task needs few dimensions.** 64 PCA or ICA components keep 95% of the retrieval ranking on average (minimum 0.88) for embeddings of 512 to 4,096 dimensions; sparse autoencoders give the purest single features (purity 0.38 vs about 0.2) but each latent covers few attributes.
- **How cleanly a model decomposes does not predict how well it retrieves.** Across 35 correlations between decomposition properties (single-axis coverage, purity, reconstruction, retrieval preservation, stability) and pooled mAP, 3 have raw p < 0.05 and none survives Holm correction ([`decomposition_vs_retrieval.csv`](../results/tables/decomposition_vs_retrieval.csv)).

The decomposition results that matter for retrieval are the supervised ones: concept directions that expose the alignment gap, ablate a concept selectively, steer a query, and, through a NOT operator, repair negation.

![Alignment headroom per model](../results/figures/alignment_headroom.png)

For each of 108 attribute queries: AP of the text query, of the concept direction alone (difference of class means on training frames, an oracle that sees labels), and of the text query steered towards that direction. The oracle direction alone adds 0.02 (DINOv3 dino.txt) to 0.15 AP (jina-v5-omni) over the text query, and steering the text query towards it adds 0.07–0.16 AP for every model, more than the direction alone: the text query and the image-side direction carry complementary information.

![Composition, negation and geometry](../results/figures/alignment_composition.png)

Left: ranking quality (AUROC) by query type. The probe recovers conjunctions as well as single attributes, and the text query actually ranks conjunctions *better*; negated count queries ("a road with no cars") rank below chance. Centre: AP falls with the number of attributes for the oracle direction as much as for the text query, because each added attribute makes positives rarer (base rate 21% → 3%). Right: per query and model, the cosine between text query and probe direction against text AUROC.

![Alignment gap per concept](../results/figures/concept_alignment_gap.png)

The gap is a property of the concept more than of the model: tunnel, night, fog and rain are well aligned in nearly every model, while negated counts and "clear weather" are poorly aligned in nearly all of them.

![Negation per model](../results/figures/negation.png)

For "no X" queries (no car, pedestrian, truck, bus, motorcycle, bicycle), the negated text query sits at or below chance for every model, while the image embeddings encode the absence (probe, 0.83–0.93). Because "no X" and "X present" are exact complements on the test frames, ranking by the negated score of the positive query is a training-free, label-free query decomposition (NOT + concept). It improves every model family, most for the contrastive encoders whose text queries do worst (SigLIP2 large and so400m: 0.38 → 0.74). The remaining gap to the probe is the ordinary alignment gap of the positive count queries. An LLM query decomposer that produces such clauses automatically is implemented (`DecomposedRetriever`, `*_decomposed` tasks) and is the next experiment.

## Video: motion is encoded but not retrievable

![Static vs motion queries on nuScenes clips](../results/figures/nuscenes_video.png)

Clips are 8 s windows of nuScenes front-camera video; motion labels come from ego pose (speed, yaw rate, acceleration) and static labels from scene annotations. Image models embed a clip as the mean of its frame embeddings; Cosmos-Embed1, X-CLIP, GVE, jina-v5-omni, Ovis and EmbeddingGemma 2 embed the video natively. Motion retrieval stays within 0.12 mAP of random for every model, and for 9 of 11 models the single best frame retrieves motion as well as or better than the clip embedding. Caption-then-retrieve (VLM captions embedded as text) reaches 0.63–0.70 mAP on clip and event queries but only 0.07–0.14 on motion-pose queries, so the captions miss motion too.

Retrieval failing does not mean the information is absent. `experiments/motion_axes.py` fits linear probes (ridge regression and logistic regression, cross-validated with whole scenes held out) on three feature types for 3,399 clips: the native clip embedding, the mean of the clip's frame embeddings, and its middle frame.

![Motion probes](../results/figures/motion_probes.png)

| Target (mean over models) | Native video embedding | Mean of frames | Middle frame |
|---|---|---|---|
| Stopped vs moving (AUROC) | 0.97 | 0.93 | 0.90 |
| Turning vs straight (AUROC) | 0.94 | 0.86 | 0.80 |
| Accelerating vs braking (AUROC) | 0.72 | 0.66 | 0.70 |
| Turning left vs right (AUROC) | 0.62 | 0.61 | 0.61 |
| Speed (R²) | 0.73 | 0.68 | 0.56 |
| \|Yaw change\| (R²) | 0.54 | 0.35 | 0.23 |
| Signed yaw change (R²) | −0.03 | −0.14 | −0.01 |

- **Motion is there, the text side misses it.** The same alignment failure as on frames: probes separate stopped, moving and turning clips almost perfectly, but no text query finds them.
- **Direction is an encoding failure.** Left vs right and signed yaw stay at chance for every model and every feature type, while the magnitude of the turn is recoverable. One plausible cause is horizontal-flip augmentation during contrastive training, which makes left and right equivalent; this is testable by probing models trained without flips.
- **Native video embeddings help mainly the multimodal-LLM embedders** (GVE-7B |yaw| R² 0.25 → 0.73, Ovis accelerating-vs-braking AUROC 0.75 → 0.86); X-CLIP's native embedding is no better than its averaged frames.
- **Part of speed is scene context:** a single middle frame already predicts speed with R² 0.56 (highways are fast, city streets slow). Turning and stopping gain most from temporal information.

## Representation similarity and dataset identity

![CKA between models](../results/figures/axes_cka.png)

Linear CKA between every pair of models, on the same 10,000 BDD100K test frames, clustered by similarity. Three groups emerge: the contrastive image encoders (SigLIP2, PE-Core, DINOv3, MetaCLIP 2), the multimodal-LLM embedders (Qwen3-VL-Embedding, Ovis, GVE, jina-v5), and a loose outlier group of X-CLIP, Cosmos-Embed1 and EmbeddingGemma 2, the models least like all others (mean CKA 0.62–0.64 against 0.73 overall). Pairs sharing a backbone are near-identical (Qwen3-VL-Embedding ↔ Ovis 0.91–0.92), and the six top-tier models are more similar to each other (0.77) than the rest are (0.71).

![Dataset identity vs lighting](../results/figures/axes_dataset_identity.png)

![CKA vs retrieval agreement](../results/figures/agreement_vs_cka.png)

Representation similarity translates into behaviour: model pairs with higher CKA return more of the same top-8 frames (Mantel ρ = 0.65, p = 0.001, permuting model labels because pairs share models). Even the most similar pair (SigLIP2 large / so400m, CKA 0.97) agrees on only 41% of its top-8 frames, and most pairs on under 10%: ensembles of these models have room to help.

3,000 frames each from BDD100K, ACDC and nuScenes per model. Every model separates the datasets almost perfectly; lighting is decodable too, but it barely shapes the clusters. For retrieval this means a query is scored inside a space organised first by camera, sensor and location, which is one reason rankings are computed per dataset here.

## Statistical tests

Each quantitative claim, its unit of analysis and its test. Correlations across models or queries use Spearman's ρ with a bootstrap CI over the units; paired comparisons use the Wilcoxon signed-rank test with a bootstrap CI of the mean difference; the CKA-vs-agreement test permutes model labels (Mantel), because model pairs are not independent. p-values are Holm-corrected over all tests in the table. Generated by `python results/stats.py`.

| Claim | Test | n | Effect | 95% CI | p (Holm) |
|---|---|---|---|---|---|
| Model rankings transfer from BDD100K to ACDC (models) | Spearman correlation | 19 | rho = 0.786 | [0.490, 0.904] | < 0.001 |
| Models more similar to the others retrieve better (mean CKA vs pooled mAP) | Spearman correlation | 19 | rho = 0.614 | [0.162, 0.881] | 0.026 |
| A larger share of alignment failures goes with lower pooled mAP (models) | Spearman correlation | 18 | rho = -0.640 | [-0.893, -0.144] | 0.025 |
| Ablating a concept direction hurts that concept more than others (AP change, models) | Wilcoxon signed-rank (paired) | 18 | mean difference (a - b) = -0.152 | [-0.165, -0.138] | < 0.001 |
| Steering helps alignment failures more than queries that already work (AP gain, models) | Wilcoxon signed-rank (paired) | 18 | mean difference (a - b) = 0.058 | [0.048, 0.069] | < 0.001 |
| A perfectly aligned query direction beats the text query (mean AP, models) | Wilcoxon signed-rank (paired) | 18 | mean difference (a - b) = 0.065 | [0.052, 0.080] | < 0.001 |
| Text-probe cosine predicts text-query AUROC (queries, averaged over models) | Spearman correlation | 108 | rho = 0.590 | [0.442, 0.713] | < 0.001 |
| The probe-text AUROC gap shrinks as queries combine more attributes (queries) | Spearman correlation | 108 | rho = -0.536 | [-0.678, -0.365] | < 0.001 |
| Negated count queries ('no cars') are worse aligned than positive ones (AUROC gap, queries) | Mann-Whitney U | 6 vs 12 | difference of means (a - b) = 0.202 | [0.158, 0.243] | 0.001 |
| One PCA axis covers more static than count attributes (share covered, models) | Wilcoxon signed-rank (paired) | 18 | mean difference (a - b) = 0.391 | [0.345, 0.435] | 0.002 |
| Native video embedding beats the mean of frames on turning_vs_straight (auroc, models) | Wilcoxon signed-rank (paired) | 6 | mean difference (a - b) = 0.071 | [0.029, 0.110] | 0.250 |
| Native video embedding beats the mean of frames on abs_yaw_deg (r2, models) | Wilcoxon signed-rank (paired) | 6 | mean difference (a - b) = 0.203 | [0.070, 0.338] | 0.250 |
| Whether the car turns is far better encoded than which way (AUROC, models) | Wilcoxon signed-rank (paired) | 11 | mean difference (a - b) = 0.252 | [0.236, 0.269] | 0.008 |
| Turn direction is only weakly above chance (left-vs-right AUROC minus 0.5, models) | Wilcoxon signed-rank (paired) | 11 | mean difference (a - b) = 0.108 | [0.094, 0.123] | 0.008 |
| Models with similar representations retrieve the same frames (CKA vs top-8 Jaccard) | Mantel (permutation of models) | 19 models, 171 pairs | rho = 0.649 |  | 0.001 |
| Scale: siglip2-giant-opt-patch16-384 vs siglip2-base (AP, pooled queries) | Wilcoxon signed-rank (paired) | 187 | mean difference (a - b) = 0.008 | [-0.024, 0.040] | 0.785 |
| Scale: qwen3-vl-embedding-8b vs qwen3-vl-embedding-2b (AP, pooled queries) | Wilcoxon signed-rank (paired) | 187 | mean difference (a - b) = 0.037 | [-0.001, 0.076] | 0.250 |
| Scale: gve-7b vs gve-3b (AP, pooled queries) | Wilcoxon signed-rank (paired) | 187 | mean difference (a - b) = -0.066 | [-0.102, -0.030] | 0.003 |
| Averaging three wordings beats a single wording on average (AP, models) | Wilcoxon signed-rank (paired) | 19 | mean difference (a - b) = 0.046 | [0.032, 0.059] | 0.001 |
| Spread between the best and worst wording of a concept (AP, models) | Wilcoxon signed-rank (paired) | 19 | mean (best - worst wording) = 0.301 | [0.284, 0.318] | < 0.001 |
| Negating the score of the positive query beats a negated text query (AUROC on 'no X', models) | Wilcoxon signed-rank (paired) | 18 | mean difference (a - b) = 0.189 | [0.147, 0.233] | < 0.001 |

Four tests are not significant after correction. Two are stated as trends only: native video embedding vs averaged frames, on both targets (6 models with both feature types). The other two are the scale comparisons SigLIP2 giant vs base and Qwen3-VL-Embedding 8B vs 2B, where no significant difference is the finding.

![Consistency across datasets and models](../results/figures/consistency.png)

## Caveats

- **Single run per model**, official checkpoints, no tuning. Confidence intervals cover query sampling, not training randomness.
- **Abstention is not reported** here: on the null-query splits the random baseline reaches AUROC 0.89, which means null and answerable queries differ in form, not only in answerability. The null-query construction needs revisiting before abstention numbers mean anything ([`bdd100k_abstention.csv`](../results/tables/bdd100k_abstention.csv) is included for transparency).
- **Latency** was measured on two GPU types (a 24 GB Turing workstation GPU in float16 for most models, 48 GB Ada GPUs in bfloat16 for the largest ones); compare memory and latency within the same order of magnitude only.
- **nuScenes frame retrieval** is not shown: only 6 of the 20 models were run on it so far.
- **Dataset-identity results** cover 19 models: the run for Qwen3-VL-Embedding 8B ran out of memory on the analysis machine. Cosmos-Embed1 has no nuScenes frame embeddings, so its comparison uses BDD100K and ACDC only.
- **Motion probes** use 13 models with clip embeddings; for image models the clip embedding is the mean of frame embeddings, so only the 7 native video embedders appear in the "native" column.
- **Video labels** come from ego pose and from two VLM captioners that had to agree; they are not human-verified.
- Cosmos-Embed1 is missing from the axes analysis.

## Reproducing

```bash
P=(site=public site.artifacts_root=$ART site.datasets_root=$DATA store=npy)
T="task=[easy_v2,easy_v2_paraphrase,easy_v2_grouped,medium_v2,medium_null_v2,compose3_v2,hard_v2,hard_null_v2,zero_shot_v2,special]"
python experiments/prepare.py "${P[@]}" adapter=bdd100k
python experiments/ingest.py  "${P[@]}" source=dataset dataset=bdd100k 'ingest_models=[clip_b32,siglip2_base]' gpu_plan.enabled=true
python experiments/run.py -m  "${P[@]}" dataset=bdd100k model=clip_b32,siglip2_base,random "$T"
python experiments/analyze.py "${P[@]}" results_root=$ART/similarity/bdd100k composite=frame_v2
python experiments/axes.py    "${P[@]}" dataset=bdd100k 'models=[clip_b32,siglip2_base,random]'
python experiments/visualize.py "${P[@]}" dataset=bdd100k composite=frame_v2
```

Large models run the same way through `cluster/launch.sh` (Kubernetes or Slurm); [`models.md`](models.md) lists the environment each model needs.
