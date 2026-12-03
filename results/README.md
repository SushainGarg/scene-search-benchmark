# Results data

Compact tables from the first full benchmark run, and the script that draws the headline figures from them. The write-up is [`docs/results.md`](../docs/results.md).

```bash
python results/make_figures.py      # tables/*.csv → figures/*.png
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

Model names are as stored in the results (`name:` in `conf/model/*.yaml`).
