# Semantic axes and failure analysis

Two scripts read stored embeddings and labels; they encode nothing new except short texts (query texts, a concept vocabulary, motion phrases) with each model's text encoder.

| Script | Question | Inputs | Output folder |
|---|---|---|---|
| `experiments/axes.py` | Where does each labelled attribute live in a model's frame embedding space, and why do text queries fail? | frame collections, `metadata.csv.gz`, task query sets (`conf/task/*.yaml`), `conf/concepts/driving.txt` | `$ART/axes/<dataset>/` |
| `experiments/motion_axes.py` | Is ego motion (speed, acceleration, turning) recoverable from clip vectors, frame means or single frames? | clip and frame collections, ego pose in the nuScenes metadata | `$ART/axes/nuscenes/` |

Install the extra once: `uv sync --extra axes` (UMAP). Everything else is in the base environment.

## `axes.py`

**Split.** Items are split by `sample.group_col` (`sequence_id`) into train and test (`GroupShuffleSplit`, 30% test), then sampled (`sample.train`, `sample.test`). The same split is used for every model, so all tables compare models on the same items. Decompositions, probes, concept directions and steering strengths are fitted on train only; every number is measured on test.

**Attributes.** One binary target per label value: `weather=…`, `scene=…`, `lighting=…` (group `static`) and count thresholds such as `n_car>=8` (group `count`). Frames whose label is missing are left out of that target. Values with fewer than `attributes.min_support` positives or negatives in train or test are dropped.

**Decomposition methods** (`methods`, set one to `null` to skip it). All share `fit / transform / inverse`; `components` are directions in embedding space.

| Key | Method | Notes |
|---|---|---|
| `pca` | PCA | Explained variance reported |
| `fa_varimax` | Factor analysis, varimax rotation | |
| `ica` | FastICA | Directions are the mixing columns |
| `nmf` | NMF on the positive / negative split of centred vectors | Direction = positive part − negative part |
| `dictionary` | Mini-batch dictionary learning, OMP codes | Overcomplete |
| `sae` | TopK sparse autoencoder (PyTorch, GPU if available) | `min(d × expansion, max_latents)` latents, `k` active; dead-latent share reported |
| `splice` | SpLiCE: non-negative Lasso of the centred image vector over centred concept text vectors | Axes are concept words; `alpha: null` tunes the penalty to about `target_active` concepts per image |
| `probe` | One logistic probe per attribute | Supervised upper bound, one axis per attribute |

UMAP and t-SNE are not axis methods; they are scored as neighbourhood embeddings (`structure.csv`).

**Outputs** (`$ART/axes/<dataset>/`):

| File | One row per | Key columns |
|---|---|---|
| `methods.csv` | model × method | `coverage` (share of attributes with a single axis of AUROC ≥ `coverage_auroc`), `coverage_static`, `coverage_count`, `purity` (per axis, largest AUROC gap to 0.5 over all attributes divided by their sum; 1 = the axis tracks one attribute), `active_fraction`, `r2` (test reconstruction), `retrieval_preservation` (mean AP of `preservation_task` text queries on reconstructed vectors ÷ on the originals), `stability` (mean matched cosine of components across half-sample refits, Hungarian matching), `fit_s` |
| `attributes.csv` | model × method × attribute | `probe_auroc` (full linear probe), `best_axis_auroc`, `best_axis_name`, `auroc@m` (logistic on the m axes ranked best on train), `axes_for_90` (smallest m reaching 90% of the probe's gain over chance) |
| `axes.csv` | model × method × axis | `name` (top concept words by cosine; concept itself for SpLiCE, attribute for probes), `top_attributes`, `purity`, `active_rate` |
| `queries.csv` | model × query | `ap_text`, `auroc_text` (the text query as is), `auroc_probe` (recoverability: a probe trained for the query's filter), `ap_direction` (ranking by the train concept direction, i.e. the mean of positives minus negatives), `cos_probe`, `cos_direction` (alignment of the text vector with them), `alpha`, `ap_steered` (query moved along the concept direction, `alpha` fitted on train), `failure` |
| `ablation.csv` | model × ablated attribute × query | AP before and after projecting the attribute's concept direction out of the test vectors; `same_concept`, `same_field` |
| `structure.csv` | model × 2-D method | `trustworthiness`, `knn_recall@k` (overlap of k nearest neighbours in 2-D and in the full space), silhouettes by each categorical field, in the full space and in 2-D |
| `embed2d_<model>_<method>.csv.gz` | test item | 2-D coordinates and labels |
| `cka.csv` | model pair | Linear CKA on the shared test items |
| `pooled.csv` | model | Silhouette and probe balanced accuracy for **dataset identity** vs a shared field (`pooled.field`) over `pooled.datasets`: how much of the space encodes where an image comes from compared with what it shows |
| `run.json` | | Resolved config, sizes, attribute list |

**Failure classes** (`queries.csv` `failure`): `encoding` when the probe cannot recover the filter (`auroc_probe < failure.recoverable`); `alignment` when it can but the text query ranks clearly worse (`auroc_text < auroc_probe − failure.aligned_gap`); otherwise `ok`. Steering should mostly help `alignment` queries; ablating a concept direction should hurt queries with `same_concept` and leave others unchanged. The `random` model is the control for all of these.

## `motion_axes.py`

Clips come from the dataset's `clips` spec (8 s windows, 4 s stride on nuScenes). Per clip, ego pose gives `speed`, `speed_max`, `dspeed` (second-half minus first-half mean speed, per second), `yaw_deg` (heading change, + = left), and binary targets `left_vs_right` (|yaw| > `turn_deg`), `turning_vs_straight` (|yaw| > `turn_deg` vs < `straight_deg`), `stopped_vs_moving`, `accel_vs_brake` (moving clips with |dspeed| > `accel`). Written to `clip_kinematics.csv`.

For each model, three feature sets when the collections exist: `clip` (the model's clip collection: native video vectors for `native_video` models, frame means otherwise), `frames_mean` and `frame_mid` (from the frame collection). Ridge R² and logistic AUROC use 5-fold `GroupKFold` by scene, so no scene is in both train and test. `text_auroc` scores the same targets zero-shot with the difference of two motion phrases (`text_pairs`). Output: `motion.csv`.

## Commands

```bash
python experiments/axes.py "${P[@]}" dataset=bdd100k
python experiments/axes.py "${P[@]}" dataset=nuscenes pooled.datasets=[] 'failure.tasks=[easy,medium,hard]'
python experiments/motion_axes.py "${P[@]}"
```

Quick pass: `sample.train=5000 sample.test=3000 methods.sae.epochs=5 'structure.methods=[tsne]' stability.refits=1`.

Figures from these tables: `python experiments/visualize.py "${P[@]}" dataset=<dataset> 'groups=[axes]'` (see the README).
