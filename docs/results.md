# Results

First full run of the benchmark: 20 embedding models (CLIP-style, multimodal-LLM and video embedders) on BDD100K and ACDC frames and on nuScenes 8-second clips, plus the semantic-axes analysis on BDD100K. All numbers are on answerable queries only, with 95% bootstrap confidence intervals and paired significance tests; reference rows (random ranking, oracle, metadata prior) are in the full leaderboards.

The tables behind every figure are in [`results/tables/`](../results/tables); `python results/make_figures.py` redraws the figures. How each metric is defined: [`evaluation.md`](evaluation.md). The hypotheses these results speak to: [`future_work.md`](future_work.md).

---

## Table of Contents

- [Headline findings](#headline-findings)
- [Frame retrieval (BDD100K, ACDC)](#frame-retrieval-bdd100k-acdc)
- [Accuracy vs cost](#accuracy-vs-cost)
- [Why retrieval fails: semantic axes](#why-retrieval-fails-semantic-axes)
- [Video: motion is not captured](#video-motion-is-not-captured)
- [Caveats](#caveats)
- [Reproducing](#reproducing)

---

## Headline findings

1. **Six very different models share first place.** On BDD100K, DINOv3 dino.txt, Qwen3-VL-Embedding (2B and 8B), Ovis-VL-Embedding 2B, EmbeddingGemma 2 and PE-Core G/14 are not significantly different (pooled mAP 0.470–0.524, paired Wilcoxon with Holm correction over 5 query splits).
2. **Scale buys little.** All four SigLIP2 sizes (base to giant, ~0.1B to ~1B image parameters) land within 0.01 mAP of each other; GVE 7B is *worse* than GVE 3B; Qwen3-VL-Embedding 8B is not separable from 2B. A base-size SigLIP2 reaches 92% of the best model's mean mAP at 18% of its latency and 9% of its GPU memory.
3. **Composition is where everything breaks.** Single-attribute queries reach 0.62–0.78 mAP; two attributes drop to 0.25–0.51 and three attributes to 0.15–0.41, for every model.
4. **Failures are alignment failures, not missing information.** Linear probes recover every attribute from every real model's image embedding (mean AUROC 0.94 for weather / scene / lighting, 0.88 for object counts, over 18 models), yet 33–65% of text queries fail. The share of these *alignment* failures tracks the leaderboard (Spearman −0.64 with pooled mAP).
5. **Interventions confirm the diagnosis.** Steering a failing query towards the image-side concept direction raises its AP by +0.14 on average; removing a concept direction from the image embeddings costs that concept 0.17 AP but other concepts only 0.02.
6. **Static appearance sits on single axes, counts do not.** One PCA axis separates 52% of static attributes but 13% of count attributes; sparse autoencoders give the purest axes but cover fewer attributes.
7. **No model retrieves ego-motion.** On nuScenes clips, motion queries (turning, braking, stopping) reach at most 0.15 mAP against 0.04 for random, while static queries on the same clips reach 0.42–0.68. Native video embedders do no better than averaged image embeddings, and for 9 of 11 models the single best frame beats the clip embedding on motion queries.
8. **Model rankings transfer across datasets.** The 20-model ranking on BDD100K and ACDC has Spearman ρ = 0.82.

---

## Frame retrieval (BDD100K, ACDC)

![BDD100K significance tiers](../results/figures/bdd100k_tiers.png)

Pooled mAP over the five query splits (single attributes, two- and three-attribute compositions, object counts, special concepts). Bars of the same colour are not significantly different from the best model of their tier.

![BDD100K mAP per query split](../results/figures/bdd100k_splits.png)

- Paraphrasing the single-attribute queries changes a model's mAP by up to 0.09: prompt wording matters as much as the gap between tiers. The benchmark therefore averages several wordings per concept (prompt ensembling) in its main splits.
- Object-count queries look easier than compositions partly because many are common: random ranking already reaches 0.31 mAP there.
- On ACDC (adverse weather, ~4k images), 18 of 20 models fall in one tier: the split has too few queries to separate them ([`acdc_tiers.png`](../results/figures/acdc_tiers.png)). The ranking still agrees with BDD100K (ρ = 0.82).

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

## Video: motion is not captured

![Static vs motion queries on nuScenes clips](../results/figures/nuscenes_video.png)

Clips are 8 s windows of nuScenes front-camera video; motion labels come from ego pose (speed, yaw rate, acceleration) and static labels from scene annotations. Image models embed a clip as the mean of its frame embeddings; Cosmos-Embed1, X-CLIP, GVE, jina-v5-omni, Ovis and EmbeddingGemma 2 embed the video natively. Motion retrieval stays within 0.12 mAP of random for every model, and replacing the clip embedding by its single best frame helps on motion queries for 9 of 11 models: none of the embeddings carries usable motion information. Caption-then-retrieve (VLM captions embedded as text) reaches 0.63–0.70 mAP on clip and event queries but only 0.07–0.14 on motion-pose queries, so the captions miss motion too.

## Caveats

- **Single run per model**, official checkpoints, no tuning. Confidence intervals cover query sampling, not training randomness.
- **Abstention is not reported** here: on the null-query splits the random baseline reaches AUROC 0.89, which means null and answerable queries differ in form, not only in answerability. The null-query construction needs revisiting before abstention numbers mean anything ([`bdd100k_abstention.csv`](../results/tables/bdd100k_abstention.csv) is included for transparency).
- **Latency** was measured on two GPU types (a 24 GB Turing workstation GPU in float16 for most models, 48 GB Ada GPUs in bfloat16 for the largest ones); compare memory and latency within the same order of magnitude only.
- **nuScenes frame retrieval** is not shown: only 6 of the 20 models were run on it so far.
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
