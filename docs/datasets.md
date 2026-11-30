# Datasets: adapters, shared vocabulary, views

How raw datasets become something the benchmark can search and score. Three pieces per dataset:

1. an **adapter** (`src/factor_pipeline/adapters/<name>.py`) that reads the native labels into one table,
2. a **taxonomy map** (`conf/taxonomy/<name>.yaml`) that translates raw values into the shared vocabulary,
3. a **dataset config** (`conf/dataset/<name>.yaml`) that declares views, relations and (optionally) clips.

`experiments/prepare.py` runs 1 and 2 once and writes `metadata.csv.gz`. Everything else (`ingest.py`, `run.py`, `annotate.py`) reads only that table plus the dataset config.

**Related:** the README, [`tasks.md`](tasks.md), [`architecture.md`](architecture.md#core-data-model).

---

## Table of Contents

- [Supported datasets](#supported-datasets)
- [The metadata table](#the-metadata-table)
- [Shared vocabulary](#shared-vocabulary)
- [Dataset config: views, relations, clips](#dataset-config-views-relations-clips)
- [Adding a dataset](#adding-a-dataset)
- [Licences](#licences)

---

## Supported datasets

Expected layout under `site.datasets_root`. Verified against local copies; parsing streams one label file at a time (no 100 GB loads).

| Adapter | Folder | Rows | Labels used | Notes |
|---|---|---|---|---|
| `bdd100k` | `bdd100k/` (`labels/100k/{train,val,test}/*.json`, `images/100k/…`) | One per image (70k / 10k / 20k) | `attributes.{weather, scene, timeofday}`, object categories → counts | One keyframe per video, so `sequence_id` = image name (grouped = frame-level, a self-check) |
| `acdc` | `acdc/` (`rgb_anon/{condition}/{split}/{seq}/…`, `gt_detection/*.json`) | One per adverse frame | Condition folder (fog, rain, snow, night) → weather / lighting; COCO detection JSON → counts (test split has none: NaN) | Each frame has a normal-condition reference frame (`reference` view, `aligned` edge) |
| `nuscenes` | `nuscenes/` (`v1.0-mini/` or `v1.0-trainval/` JSON tables, `samples/…`) | One per keyframe sample | Scene description keywords (night, rain, parking lot), annotations → counts, `log.location`, `timestamp` | Plain JSON, no devkit. Counts cover the whole 360° sample, not just the front camera. `CAM_FRONT` and `LIDAR_TOP` file per sample. Has a `clips:` block |
| `mapillary` | `mapillary_vistas/` (`{training,validation}/v2.0/polygons/*.json`) | One per image | Object polygons → counts | No weather or time labels: count / negation splits only (`hard`, `zero_shot` skips missing fields) |
| `video_files` | any folder of video files (`adapter.params.paths`, globs, `**` recursive) | One per extracted frame (1 FPS, `adapter.params.fps`) | None: ground truth comes from the video annotation (`clip_labels.py`) | Frames written to `$ART/datasets/<adapter.dataset>/frames/<video>/`, longest side `max_side` (1280). `sequence_id` = file name without extension (must be unique), `timestamp` in seconds, `video_file`. Dataset config `video_files` (set `dataset.name`) has a `clips:` block; workflow in the README |
| `manifest` | any CSV / JSONL | One per row | Whatever columns are given | For image lists exported from voxel. Needs `item_id`, `camera_file` (absolute path or URI); `split` and `sequence_id` are filled if missing |

Planned (17e, waiting for data on disk): Drive-SynOOD-OD (exact OOD-object labels on BDD100K val), Argoverse 2 + RefAV queries (licence check first), Waymo Open Perception, KITTI. NVIDIA PhysicalAI-AV is internal-only by licence.

---

## The metadata table

`$ART/datasets/<adapter>/metadata.csv.gz`, one row per item.

| Column | Required | Meaning |
|---|---|---|
| `item_id` | yes | Unique id; also the vector id in every collection |
| `split` | yes | Dataset split (`train`, `val`, `v1.0-mini`, …) |
| `sequence_id` | yes | Scene / video / drive the item belongs to (used for grouping and clips) |
| `camera_file`, `lidar_file`, `ref_file` | per view | Path relative to the dataset folder, combined with `uri_template` in the dataset config |
| `timestamp` | for clips | Capture time (nuScenes: microseconds) |
| `weather`, `scene`, `lighting`, `traffic_density` | when known | Canonical values (below); NaN = unknown |
| `n_objects`, `n_car`, `n_van`, `n_truck`, `n_bus`, `n_motorcycle`, `n_bicycle`, `n_pedestrian` | when annotated | Counts. **NaN when the dataset does not annotate that class**, never 0, so "no vans" queries stay correct |
| `raw_<field>` | | Original value before mapping, for audit |
| anything else | | Kept as item metadata and usable in filters |

`prepare.py` also drops rows whose image is not on disk (`keep_present`), so partial downloads work. The count is in `taxonomy_report.json` (`rows_missing_images`).

---

## Shared vocabulary

`conf/taxonomy/shared.yaml` defines the canonical fields so results compare across datasets:

| Field | Values |
|---|---|
| `weather` | clear, cloudy, overcast, rainy, snowy, foggy |
| `scene` | urban, residential, highway, rural, parking, tunnel, construction, service_area |
| `lighting` | day, night, twilight, glare, tunnel |
| `traffic_density` | sparse (≤ 2 road users), medium (≤ 8), dense; **derived from `n_objects` the same way for every dataset** (`traffic_density_bins`) |
| counts | `n_objects`, `n_car`, `n_van`, `n_truck`, `n_bus`, `n_motorcycle`, `n_bicycle`, `n_pedestrian` |

Each `conf/taxonomy/<adapter>.yaml` maps raw values:

```yaml
fields:
  weather:
    source: weather                 # raw column
    values: {clear: clear, partly cloudy: cloudy, overcast: overcast, rainy: rainy, snowy: snowy, foggy: foggy}
  lighting:
    source: timeofday
    values: {daytime: day, night: night, dawn/dusk: twilight}
rename: {}                          # optional column renames, e.g. num_cars: n_car
```

`core/taxonomy.py` `normalise` keeps the raw column as `raw_<source>`, sets unmapped values to NaN, refuses values outside `shared.yaml`, and reports unmapped values per field. Raw values that should stay unknown (e.g. BDD `undefined`) are simply left out of the map.

---

## Dataset config: views, relations, clips

```yaml
name: nuscenes                       # used in collection names and annotation paths
results_dir: similarity/nuscenes     # results_root = $ART/<results_dir>
metadata_file: ${site.artifacts_root}/datasets/nuscenes/metadata.csv.gz
id_col: item_id
views:
  camera_frame: {modality: camera, granularity: frame, uri_template: "${site.datasets_root}/nuscenes/{camera_file}"}
  lidar_sweep:  {modality: lidar,  granularity: frame, uri_template: "${site.datasets_root}/nuscenes/{lidar_file}"}
  sequence:     {modality: camera, granularity: scene, id_col: sequence_id}
  text:         {modality: text,   granularity: text,  generated: true}
  clip:         {modality: video,  granularity: clip}
  clip_caption: {modality: text,   granularity: clip,  generated: true}
relations:
  - {src: camera_frame, dst: lidar_sweep, kind: aligned}
  - {src: camera_frame, dst: sequence,    kind: parent, key: sequence_id}
clips:
  view: clip
  frame_view: camera_frame
  frame_id_col: item_id
  sequence_col: sequence_id
  sequence_view: sequence
  time_col: timestamp
  time_scale: 1.0e-6                 # timestamp units → seconds
  fps: 1
  chunk_s: 8
  stride_s: 4
```

**Views** are the data types of a dataset. A view is *stored* (items come from the table; one collection per model) or *generated* (`generated: true`: texts built at run time, e.g. query text, class labels, captions).

| View key | Meaning |
|---|---|
| `modality` | Free string: `camera`, `lidar`, `text`, `video`, later `can`, `radar`… Decides the encoder (`model.encoders[modality]`) and the loader |
| `granularity` | `frame`, `clip`, `scene`, `text` |
| `id_col` | Column giving the item id (default `id_col` of the dataset). `sequence` uses `sequence_id`, so it has one item per sequence |
| `uri_template` / `uri_col` | Where the raw data is: a Python format string over the row, or a column holding the URI |

**Relations** become typed edges in `DatasetGraph`: `aligned` (same capture, e.g. camera ↔ LiDAR, adverse ↔ reference), `parent` (frame → sequence; used by `group_by`), `contains` (frame → clip, built from `clips:`). Edges come from metadata rows, so cross-modal ground truth is exact and free.

**Clips** (`core/clips.py`): frames of each sequence, ordered by time, resampled to `fps`, cut into `chunk_s` windows every `stride_s`. Clip id `<sequence>#<n>` with `t_start`, `t_end` (seconds from the sequence start), `t0` and the member `frame_ids`. The windows come from the same `windows()` function the video annotator uses, so clip ids equal annotation chunk keys. Frames without a timestamp or image are dropped; a stride longer than the chunk leaves gaps between clips.

**Clip labels** (`clips.labels`): path to the `clip_labels.jsonl` written by `experiments/clip_labels.py`. Its columns (`vlm_*`, `vlm_labelled`, `pose_ego_action`, `pair_*`) are merged into each clip's metadata, so video tasks can filter on them; a missing file just means no labels. nuScenes rows carry `ego_x`, `ego_y` (m, global frame) and `ego_yaw` (rad, counter-clockwise) from the front camera's ego pose, used for the pose labels, and `cam_sweeps` (JSON list of `[timestamp, file]` front-camera sweeps belonging to the sample), used by 4 FPS video annotation. Download steps for trainval: the README. Details in [`evaluation.md`](evaluation.md#video-track).

**Other dataset keys:** `mirrors` (`[{from: s3://…, to: /local/…}]`: a local copy tried first by the camera loader), `special_queries`, `special_queries_canonical` (CSV paths for the `special` tasks), `data_root`, `data_relative_path`, `s3`, `img_root`.

---

## Adding a dataset

1. **Adapter.** `src/factor_pipeline/adapters/<name>.py`:

   ```python
   from factor_pipeline.adapters.base import count_row, parse_many, register_adapter

   COUNTS = {"car": "n_car", "pedestrian": "n_pedestrian"}

   def _row(path):
       d = json.loads(path.read_text())
       return {"item_id": d["id"], "split": d["split"], "sequence_id": d["drive"], "camera_file": d["image"], "weather": d["weather"],
               **count_row([o["class"] for o in d["objects"]], COUNTS, ("car", "pedestrian"))}

   @register_adapter("<name>")
   def load(root, splits=("train", "val")):
       return parse_many(_row, [p for s in splits for p in sorted((Path(root) / "labels" / s).glob("*.json"))])
   ```

   Import it in `adapters/__init__.py`. Return the [required columns](#the-metadata-table). Use NaN for unannotated counts (`count_row` only for classes the dataset labels).
2. **Taxonomy.** `conf/taxonomy/<name>.yaml` mapping raw values to `shared.yaml`. Extend `shared.yaml` only if a value is genuinely new.
3. **Adapter config.** `conf/adapter/<name>.yaml`: `name`, `params` (passed to the adapter function).
4. **Dataset config.** `conf/dataset/<name>.yaml`: views, relations, `results_dir`, optional `clips:`.
5. **Prepare and check.** `prepare.py adapter=<name>`; look at row counts and unmapped values in `taxonomy_report.json`; then ingest and run `easy` with `clip_b32` and `random` (`random` must be at Lift ≈ 1).

A dataset without some fields still works: queries and classes are only built for fields present in the table.

---

## Licences

The benchmark ships code, configs and derived query / qrels files, never images. Check each dataset's terms before redistributing derived labels, in particular nuScenes and Mapillary (L-2), and Argoverse 2 / RefAV before adding them (L-1).
