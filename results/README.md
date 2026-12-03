# Results data

Compact tables from the first full benchmark run, and the script that draws the headline figures from them. The write-up is [`docs/results.md`](../docs/results.md).

```bash
python results/stats.py            # tables/*.csv → tables/statistical_tests.csv
python results/make_figures.py      # tables/*.csv → figures/*.png (also writes bdd100k_rank_bootstrap.csv)
```

| Table | Content |
|---|---|
| `bdd100k_tiers.csv`, `acdc_tiers.csv` | Pooled mAP and significance tier per model |
| `bdd100k_map_by_split.csv`, `acdc_map_by_split.csv` | mAP per query split |
| `bdd100k_cost.csv` | Mean mAP, query latency, index size, peak GPU memory |
| `bdd100k_abstention.csv` | AUROC / FPR@95 on null-query splits (see the caveat in the write-up) |
| `nuscenes_video_map_by_split.csv` | Video and caption retrieval on nuScenes clips |
| `axes_methods_by_model.csv`, `axes_methods_mean.csv` | Decomposition quality: single-axis coverage, purity, reconstruction, retrieval preservation, stability |
| `axes_probe_auroc.csv` | Linear-probe AUROC per model and attribute |
| `axes_failures.csv` | Failure-class shares, steering gains and ablation effects per model |
| `axes_cka.csv` | Linear CKA between every pair of models on the same BDD100K test frames |
| `axes_pooled.csv` | Dataset identity vs lighting: silhouette and probe balanced accuracy on BDD100K + ACDC + nuScenes frames |
| `motion_probes.csv` | Motion probes on nuScenes clips per model and feature type (native clip, mean of frames, middle frame) |
| `axes_queries.csv` | Per query and model: text, probe, oracle-direction and steered AUROC / AP, text-probe cosine, failure class |
| `bdd100k_per_query_ap.csv` | AP per model for every answerable query of the pooled splits and the paraphrase split |
| `bdd100k_agreement.csv` | Mean top-8 Jaccard overlap of retrieved frames for every model pair |
| `bdd100k_buckets.csv` | mAP, P@8 and Lift@8 by query base rate (rare / medium / common) per split and model |
| `bdd100k_rank_bootstrap.csv` | Median rank, 95% interval and P(first) over 2,000 query resamples |
| `statistical_tests.csv` | Every tested claim: unit, test, effect size, bootstrap CI, raw and Holm-corrected p |
| `decomposition_vs_retrieval.csv` | Spearman correlations between decomposition properties and pooled mAP (exploratory, own Holm correction) |
| `axes_top_pcs.csv` | Top three PCA axes per model with their closest concept words and best-separated attributes |

Model names are as stored in the results (`name:` in `conf/model/*.yaml`).
