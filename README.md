# Scene Search Benchmark

[![ci](https://github.com/SushainGarg/scene-search-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/SushainGarg/scene-search-benchmark/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

**How well can today's embedding models find a driving scene from a text description, and when they fail, why?**

This repository is an evaluation and analysis suite for text-to-scene retrieval on driving data ("a highway at night in the rain", "a junction with at least three pedestrians", "the car turns left"). It benchmarks 20 embedding models (CLIP-style, multimodal-LLM and video embedders) on BDD100K, ACDC and nuScenes under one statistically careful protocol, and then opens the embeddings up to explain the failures.

## Key results

### What this adds

![Motion probes](results/figures/motion_probes.png)

1. **Driving video embeddings encode ego-motion, but text cannot reach it, and turn direction is barely encoded at all.** On nuScenes clips, linear probes recover stopping and turning from native video embeddings (AUROC 0.97 / 0.94) and speed (R² up to 0.80), while text queries for the same motions stay within 0.12 mAP of random for every model. Which *way* the car turns is the exception: left vs right is only 0.11 AUROC above chance and signed yaw R² ≤ 0.05, against 0.73 for the size of the turn. Labels come from ego pose, so they are exact.
2. **Negation is unsolved even by current LLM-based embedders, and simple query decomposition recovers almost half of the gap.** "A road with no cars" ranks frames *below chance* for contrastive models (AUROC 0.45) and only *at chance* for multimodal-LLM embedders built on Qwen-VL, Ovis and Gemma (0.50), although every model's image embeddings encode the absence (probe AUROC 0.83–0.93). Splitting the query into an operator and a concept (ranking by the negated score of "a road with cars") lifts this to 0.66, training-free and better in 99 of 108 model-object cases, closing almost half of the gap to the probe.
3. **Low AP on compositional queries is a base-rate effect, not misalignment.** From one to three combined attributes, AP falls from 0.48 to 0.24, but text AUROC *rises* (0.69 → 0.89) and a perfectly aligned oracle direction loses as much AP (0.58 → 0.26). Benchmarks that report AP on conjunctions measure rarity as much as understanding. (These are attribute conjunctions such as weather + scene + lighting, not object–attribute binding.)
4. **A probe-versus-text diagnosis of 18 current embedders.** Retrieval failures are alignment failures (33–65% of text queries) rather than missing information, and models with more of them rank lower (ρ = −0.64). A perfectly aligned query would add 0.02–0.15 AP per model; steering the text query towards the image-side direction (strength chosen on training frames) adds 0.07–0.16, and misalignment is visible from geometry alone (text–probe cosine vs AUROC, ρ = 0.59).

### Benchmark results

- **Six very different models tie for first place** on BDD100K: DINOv3 dino.txt, Qwen3-VL-Embedding 2B / 8B, Ovis-VL-Embedding 2B, EmbeddingGemma 2 and PE-Core G/14 (pooled mAP 0.47–0.52, not significantly different). Over 2,000 bootstrap resamples of the 187 queries only the top two ranks are stable (DINOv3 dino.txt first in 76%).
- **Scale buys little**: SigLIP2 giant vs base +0.008 AP (p = 0.79), Qwen3-VL-Embedding 8B vs 2B +0.037 (p = 0.25), GVE 7B significantly *worse* than GVE 3B. A base-size SigLIP2 reaches 92% of the best mean mAP at 18% of its latency and 9% of its GPU memory.
- **Rankings transfer across datasets**: BDD100K and ACDC rank the models alike (Spearman ρ = 0.79, 95% CI 0.49–0.90).

### Consistent with prior work

These results reproduce known effects in the driving domain; they are sanity checks of the benchmark rather than new claims.

- Every model identifies *which dataset* a frame comes from (probe balanced accuracy 0.99–1.00), and frames cluster by dataset far more than by lighting, as in Torralba & Efros, *Unbiased Look at Dataset Bias* (CVPR 2011) and Liu & He, *A Decade's Battle on Dataset Bias: Are We There Yet?* (2024).
- Models cluster by family and backbone, models closer to the rest retrieve better (ρ = 0.61), and similar representations retrieve the same frames (Mantel ρ = 0.65), in line with Kornblith et al., *Similarity of Neural Network Representations Revisited* (ICML 2019) and Huh et al., *The Platonic Representation Hypothesis* (ICML 2024).
- Linear probes beat zero-shot text queries, the wording of a query changes AP by 0.30 between phrasings, and prompt ensembling helps (+0.046 AP), as in Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, ICML 2021) and Liang et al., *Mind the Gap* (NeurIPS 2022).
- Contrastive models fail negation and left/right relations, as in Yuksekgonul et al., *When and Why Vision-Language Models Behave Like Bags-of-Words* (ICLR 2023), Alhamoud et al., *Vision-Language Models Do Not Understand Negation* (CVPR 2025) and Kamath et al., *What's "Up" with Vision-Language Models?* (EMNLP 2023).
- Leaderboard positions near the top are not statistically separable, as argued in Dehghani et al., *The Benchmark Lottery* (2021).

Every quantitative claim is tested with an effect size, a bootstrap CI and a Holm-corrected p-value ([`statistical_tests.csv`](results/tables/statistical_tests.csv)). Full results, 18 figures and caveats: [`docs/results.md`](docs/results.md).

## What is inside

| Research | Engineering |
|---|---|
| Retrieval at several difficulty levels: single attributes, 2- and 3-attribute compositions, object counts, rare concepts, null queries, zero-shot classification, video motion and moment retrieval | One config-driven pipeline (Hydra) from raw dataset labels to leaderboards, for any image or video dataset through adapters and a shared label vocabulary |
| Statistics done properly: AP normalised by min(R, k), bootstrap CIs, paired Wilcoxon tests with Holm correction pooled across splits, random / oracle / metadata-prior reference rows, prompt ensembling and paraphrase sensitivity, a composite score with rank-stability checks | 20 embedders behind one encoder interface, including models that need three different `transformers` versions (side environments and container images per version) |
| Semantic axes of the embedding space: PCA, ICA, NMF, dictionary learning, a top-k sparse autoencoder, SpLiCE and probes; encoding-vs-alignment failure analysis with query steering and concept ablation; CKA between models; motion probes on video | Multi-GPU ingestion with a memory-probing planner, a resumable sharded vector store, and one launcher for local, Kubernetes and Slurm runs |
| VLM / LLM tooling: image and video annotation with two captioners and a structurer, caption-then-retrieve, LLM query decomposition | Figures, galleries and reports from saved results in one command; CI with tests and lint |

```mermaid
flowchart LR
    A[Dataset labels<br/>BDD100K, ACDC, nuScenes, ...] -->|prepare.py| B[Shared vocabulary<br/>metadata table]
    B -->|ingest.py / ingest_clips.py| C[(Vector store<br/>20 models)]
    B --> D[Query sets + qrels<br/>easy → compositional, nulls, video]
    C --> E[run.py<br/>retrieval, classification, sets, abstention]
    D --> E
    E -->|analyze.py| F[Leaderboards, significance,<br/>composite score]
    C -->|axes.py / motion_axes.py| G[Semantic axes,<br/>failure analysis]
    F --> H[visualize.py<br/>figures and galleries]
    G --> H
    V[VLM annotation<br/>annotate.py] --> D
```

## Install

```bash
uv sync --all-extras                                   # everything (CI does this)
uv sync --extra mllm --extra video --extra axes        # or only what you need; uv sync removes extras you do not list
```

Python ≥ 3.12. A CUDA GPU is recommended for ingestion; benchmarks, analytics and figures run on the CPU.

## Quick start

Datasets are not included: download them from their official sites (see [Datasets](#datasets)) into `$DATA/<dataset>/`, in the layout described in [`docs/datasets.md`](docs/datasets.md). All outputs go to `$ART`.

```bash
export ART=~/scene_search/artifacts DATA=~/scene_search/datasets
P=(site=public site.artifacts_root=$ART site.datasets_root=$DATA store=npy)

python experiments/prepare.py  "${P[@]}" adapter=bdd100k                                                # labels → shared vocabulary
python experiments/ingest.py   "${P[@]}" source=dataset dataset=bdd100k 'ingest_models=[clip_b32,siglip2_base,random]'
python experiments/run.py -m   "${P[@]}" dataset=bdd100k model=clip_b32,siglip2_base,random 'task=[easy_v2,medium_v2,medium_null_v2,hard_v2,zero_shot_v2]'
python experiments/analyze.py  "${P[@]}" results_root=$ART/similarity/bdd100k composite=frame_v2       # leaderboard, significance, composite
python experiments/visualize.py "${P[@]}" dataset=bdd100k composite=frame_v2                           # figures in $ART/similarity/bdd100k/figures
cat $ART/similarity/bdd100k/leaderboard.md
```

Every script is a [Hydra](https://hydra.cc) app: override any value with `key=value`, swap a config with `group=option`, print the composed config with `--cfg job`.

| Script | Does |
|---|---|
| `experiments/prepare.py` | Dataset labels → `metadata.csv.gz` in the shared vocabulary |
| `experiments/ingest.py`, `ingest_clips.py` | Frames / clips → one vector collection per model (multi-GPU with `gpu_plan.enabled=true`) |
| `experiments/run.py` | Runs the selected tasks for one model, or a sweep with `-m` |
| `experiments/analyze.py` | Reports, leaderboard, pooled significance and composite over all saved results |
| `experiments/visualize.py` | All figures from saved results (no GPU, no re-encoding) |
| `experiments/axes.py`, `motion_axes.py` | Semantic-axes, failure and representation analysis; motion probes on video |
| `experiments/annotate.py`, `export_annotations.py`, `clip_labels.py` | VLM + LLM annotation of images and videos; export; video ground truth from two captioners and ego pose |
| `experiments/serve.py`, `smoke_backend.py` | Print / run a vLLM server command; smoke-test a backend |
| `cluster/launch.sh` | Run any script locally, on Kubernetes or on Slurm ([`cluster/README.md`](cluster/README.md)) |

## Configuration

`conf/site/public.yaml` holds paths, weights and defaults. Models download from Hugging Face unless `site.weights.<model>` points to a local copy. DINOv3 models need Meta's checkpoint files (gated download) set in `site.weights`; PE-Core needs Meta's [`perception_models`](https://github.com/facebookresearch/perception_models) repository on `PYTHONPATH`. Some recent embedders need a different `transformers` version than the main environment; [`docs/models.md`](docs/models.md) lists which, and how to build the side environments and container images (`docker/Dockerfile`).

## Datasets

None of the data is redistributed here. Each dataset has its own licence; check it before use.

| Dataset | Source | Licence (summary) |
|---|---|---|
| BDD100K | [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu) | BDD100K licence; no redistribution |
| ACDC | [acdc.vision.ee.ethz.ch](https://acdc.vision.ee.ethz.ch) | Research use only |
| nuScenes | [nuscenes.org](https://www.nuscenes.org) | CC BY-NC-SA 4.0 |
| Mapillary Vistas | [mapillary.com/dataset/vistas](https://www.mapillary.com/dataset/vistas) | CC BY-NC-SA 4.0 (research edition) |

## Models

Model weights are downloaded from their publishers and keep their own licences; several (for example jina-embeddings-v5) are non-commercial. [`docs/models.md`](docs/models.md) lists every model with its licence. A few models (GVE, Cosmos-Embed1) load with `trust_remote_code=True`, which runs code from their Hugging Face repositories; results are stored as pickles. Only load models and result files you trust.

## Outputs

| Path | Content |
|---|---|
| `$ART/embeddings/<model>__<dataset>__<view>/` | Vectors (`.npy` shards) and ids |
| `$ART/similarity/<dataset>/` | Per-task results (`*_benchmark/`), `leaderboard.md` / `.csv`, `composite.csv`, `analytics/`, `figures/` |
| `$ART/axes/<dataset>/` | Axes, failure, structure, CKA and motion tables |

## Documentation

| Page | Content |
|---|---|
| [`results.md`](docs/results.md) | Results of the first full run, figures and caveats |
| [`architecture.md`](docs/architecture.md), [`sequence.md`](docs/sequence.md), [`class_diagram.md`](docs/class_diagram.md) | How the code is organised and how it runs |
| [`datasets.md`](docs/datasets.md) | Adapters, shared vocabulary, views, clips |
| [`tasks.md`](docs/tasks.md) | Task catalogue and task spec |
| [`evaluation.md`](docs/evaluation.md) | Every metric, abstention, sets, composite score |
| [`models.md`](docs/models.md) | Embedders, VLM / LLM backends, environments, licences |
| [`annotation.md`](docs/annotation.md) | Prompt sets, schemas, image and video annotation |
| [`axes.md`](docs/axes.md) | Semantic-axes and failure analysis |
| [`similarity_artefacts.md`](docs/similarity_artefacts.md) | Embedding-space analyzer outputs |
| [`extending_benchmark.md`](docs/extending_benchmark.md) | Adding models, datasets, tasks, metrics, backends |
| [`future_work.md`](docs/future_work.md) | Open hypotheses, planned methods and research tracks |
| [`cluster/README.md`](cluster/README.md) | Local, Kubernetes and Slurm runs |

## Future work

The benchmark was built to test a set of hypotheses about what driving-scene embeddings encode and why text retrieval fails. A few of them:

- Static appearance (weather, lighting, scene type) lives on compact, nameable axes of the embedding; counts and spatial relations do not.
- Retrieval failures split into *encoding* failures (the attribute is not in the image vector) and *alignment* failures (it is, but the text query misses it), and targeted ablation and query steering confirm which is which.
- Image embeddings lack an ego-motion axis that video embedders have.
- Counting stays unsolved by every single-vector model, and model scale gives diminishing returns on static attributes.
- Retrieval can learn to say "nothing matches", and disagreement between models signals unanswerable queries.

The full list, with the code that tests each one, planned methods (geometric ground truth, rerankers, multi-vector indexes, compression, LiDAR) and research tracks, is in [`docs/future_work.md`](docs/future_work.md).

## Tests

```bash
uv run pytest tests -q
uv run ruff check src experiments tests results
```

## License

Code: Apache License 2.0, see [LICENSE](LICENSE). Datasets and model weights are not covered by this licence.
