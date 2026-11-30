# Annotation: captions, structured records, video events

`experiments/annotate.py` runs vision-language captioners (and optionally a detector) over images or videos, then an instruction-tuned LLM turns everything into one structured record per image or per video event. Retrieval and embedders never call these models; they only read the files this writes.

```text
images / video ──> captioners (VLMs, any number) ──┐
                └─> detector (Grounding DINO, optional) ┼─> structurer (instruct LLM) ──> schema JSON ──> exports (voxel, table)
                                                   ┘
```

## Editable inputs (no code)

| What | Where | Notes |
|---|---|---|
| Prompt sets | `conf/prompts/<id>.yaml` | `id`, `version`, `modality`, `context` (prefix; video sets can use `{n}`, `{t_start}`, `{t_end}`), `prompts: [{id, text}]`, `structure.instructions` for the structurer |
| Schemas | `conf/schema/<id>.yaml` | `fields:` with types `enum`, `multi`, `integer`, `number`, `string`, `list` (of objects or of a field). Each field may have a `description`; it is shown to the structurer. Converted to JSON schema, so outputs always parse (invalid → `null`) |
| Models | `conf/backend/*.yaml` | Captioners: `backend@captioners.<name>=<file>`; detector: `+backend@detector=grounding_dino`; structurer: `backend@structurer=<file>` |

Shipped sets:

- `scene_image_v1` + `driving_scene_v1`: environment, road users (count, position, in ego lane), traffic control, image quality, and a **discovery** prompt asking what a safety engineer would flag that standard labels miss → `novel_findings`.
- `scene_video_v1` + `driving_event_v1`: ego manoeuvres, other road users' actions with times, environment changes, discovery (near misses, rare events), searchable summary.

Bump `version` when you change a prompt set or schema; it is part of the output path and of every record, so results from different versions never mix.

## Image mode

```bash
python experiments/annotate.py dataset=nuscenes site.datasets_root=$DATA site.vllm_base_url=http://<service>:8000/v1 limit=20
python experiments/annotate.py ... +backend@captioners.large=qwen3_vl_30b_a3b_vllm +backend@detector=grounding_dino
python experiments/annotate.py ... backend@structurer=qwen3_vl_8b_local      # no server: structure with the local VLM in text-only mode
```

Output: `<artifacts_root>/annotations/<dataset>/image/<prompt_set>@<v>__<schema>@<v>/part-<rank>.jsonl`, one record per image:

`item_id`, `location`, `raw` (captioner → prompt → answer), `detections`, `output` (schema object), `latency_ms` (per captioner, detector, structurer), `prompt_set`, `schema`, `captioners`, `detector`, `structurer`, `gt_source`.

Image lists from voxel: `prepare.py adapter=manifest adapter.params.path=<manifest.csv>` (columns `item_id`, `camera_file`), then `annotate.py dataset=manifest`.

## Video mode

```bash
python experiments/annotate.py mode=video prompts=scene_video_v1 schema=driving_event_v1 dataset=nuscenes site.datasets_root=$DATA
python experiments/annotate.py mode=video prompts=scene_video_v1 schema=driving_event_v1 video.kind=files 'video.paths=[/data/drives/*.mp4]' video.name=drives
```

1. **Decode at 4 FPS** (`video.fps`): video files with PyAV (`uv sync --extra video`), or frame sequences grouped by `sequence_id` and ordered by `timestamp` (`video.time_scale` converts to seconds). nuScenes keyframes are only 2 Hz, so the extra frames come from the front-camera sweeps (about 12 Hz): the adapter writes them per sample in `cam_sweeps`, read through `video.sweeps_col`. Sweeps missing on disk are skipped (the run then falls back to keyframes), sweeps outside the keyframe range are ignored so chunk ids stay equal to clip ids. 4 FPS gives 32 images per 8 s chunk: the vLLM servers need `--limit-mm-per-prompt={"image": 32}` (about 8k image tokens per request). 8 FPS (64 images) does not fit the 16k context of the 8B server.
2. **Chunk**: `video.chunk_s` = 8 s windows every `video.stride_s` = 4 s (50% overlap); frames downscaled to `video.max_side`.
3. **Skip near-duplicates**: each chunk is embedded with a clip embedder (`dedup.model`, default Cosmos-Embed1, which sees motion). A chunk whose cosine similarity to the last captioned chunk is ≥ `dedup.threshold` is skipped and points to it (`represented_by`), unless `dedup.min_cadence` chunks have been skipped in a row.
4. **Caption and structure** the kept chunks (frames sent in order with their timestamps).
5. **Merge into events**: contiguous chunks whose records agree on `merge.keys` (default `event_type`, `ego_action`, `risk`) become one event; the structurer writes the event's record from all its chunks.

Outputs in the same directory layout under `video/`:

- `chunks-<rank>.jsonl`: every chunk with `t_start`, `t_end` (seconds from the start of the video), `kept`, `represented_by`, `similarity_to_kept`, and for kept chunks `raw`, `detections`, `output`.
- `events-<rank>.jsonl`: `video_id`, `source`, `t0` (absolute start for frame sequences), `event_id`, `t_start`, `t_end`, `chunk_ids`, `source_chunks`, `output`.

Chunk keys equal the clip ids built from the same `clips:` settings. The chunk records become video ground truth through `experiments/clip_labels.py` and a caption corpus through `from: annotations`; see `evaluation.md` (Video track).

### Video ground truth: v3 prompts and two captioners

`scene_video_v3` + `driving_event_v3` are the prompt set and schema for building ground truth (v2 is kept for comparison):

- Left and right are defined from the camera car's own heading, with the image cues for turns and lane changes (the scene sweeping right in the image means a left turn); the car's motion is never judged from other vehicles' motion blur.
- A per-second ego timeline (`ego_timeline`, seconds inside the clip only), the visual evidence for every manoeuvre, `ego_confidence`, and "unclear" instead of guessing.
- Agent events only for road users whose action matters to the camera car, each once, at most 8; `enters_ego_path` only when it moves into the car's lane or path. Parked, following and oncoming traffic is left out.
- Lists are capped in the schema (`max_items`, enforced during generation), so the output cannot loop until the token limit. Disagreements are recorded only between sources actually shown.

- Version 2 of both (`scene_video_v3@2`, `driving_event_v3@2`), after the 40-clip pilot: frame-rate neutral wording for 4 FPS, a one-line definition per agent action (crossing traffic at a junction is `crossing` or `turning_across`, not `cut_in`), and `ego_timeline` up to 24 entries so merged events keep their whole timeline. Pilot numbers and conclusions: [`evaluation.md`](evaluation.md#pilot-result-40-clips-nuscenes-mini). Ego-motion labels from the captioners are reported but not used as ground truth.

v2 runs hit two failure modes that v3 and the run settings address: structured outputs cut off at 512 tokens (null records) and agents repeated for every second. Keep `captioners.primary.client.max_tokens=1536 structurer.client.max_tokens=2048`. Add a mild repetition penalty to the structurer if lists still repeat: `structurer.client.extra_body='{repetition_penalty: 1.05}'` for a structurer whose `extra_body` is null (Qwen), or `+structurer.client.extra_body.repetition_penalty=1.05` for Nemotron, which keeps its thinking switch. `dedup.enabled=false` avoids copying a kept chunk's motion labels to skipped neighbours.

Annotate the same videos with two captioners from different model families into separate folders, then derive agreed labels:

```bash
python experiments/annotate.py mode=video prompts=scene_video_v3 schema=driving_event_v3 dataset=nuscenes site.datasets_root=$DATA site.vllm_base_url=$VLLM backend@captioners.primary=qwen3_vl_30b_a3b_vllm out_dir=$ART/annotations/nuscenes/video/qwen captioners.primary.client.max_tokens=1536 structurer.client.max_tokens=2048 dedup.enabled=false
python experiments/annotate.py mode=video prompts=scene_video_v3 schema=driving_event_v3 dataset=nuscenes site.datasets_root=$DATA site.vllm_base_url=$VLLM backend@captioners.primary=gemma4_31b_vllm out_dir=$ART/annotations/nuscenes/video/gemma captioners.primary.client.max_tokens=1536 structurer.client.max_tokens=2048 dedup.enabled=false
python experiments/clip_labels.py dataset=nuscenes site.datasets_root=$DATA
```

The structurer is the same for both runs. Each backend connects to its own `site.vllm_urls.<backend>`.

### Structurer and decomposer: interim setup until Nemotron is served

| | Default (`conf/annotate.yaml`, `conf/decomposer/default.yaml`) | In use now |
|---|---|---|
| Structurer | `nemotron3_nano_30b_a3b_vllm` (instruct, reasoning off) | `qwen3_vl_30b_a3b_vllm`, via `backend@structurer=qwen3_vl_30b_a3b_vllm` |
| Query decomposer | `nemotron3_nano_30b_a3b_vllm` | `qwen3_vl_30b_a3b_vllm`, via `decomposer.backend=qwen3_vl_30b_a3b_vllm` |

Why: the instruct `NVIDIA-Nemotron-3-Nano-30B-A3B` checkpoint is not available on the cluster yet. Of the Nemotron variants that are (`Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4`, `-Reasoning-BF16`, `NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16`), none fits: NVFP4 targets Blackwell GPUs (the cluster's 48 GB cards are Ada), the Reasoning models think before answering unless their template can switch it off, and the Base model is not instruction-tuned.

Consequence: in the Qwen captioner run the same model family captions and structures, so the records are not independent of the captioner. Treat annotations made in this setup as pipeline tests; `provenance.structurer` in every record says which model structured it (`qwen3-vl-30b-a3b` now).

**Switching to Nemotron when it is available:**

1. Copy `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` (fits one 48 GB GPU) to `cluster_dat/models/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`, free a GPU (`./vllm/set-ray-workers.sh max-ultra-1gpu-pool 1`) and `kubectl apply -f vllm/nemotron3-nano-30b-a3b.yaml` in the `gpu-cluster-infra` repo (NodePort `:30802`, served name `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, which is what `conf/backend/nemotron3_nano_30b_a3b_vllm.yaml` calls).
2. Check it: `python scripts/check_vllm_endpoints.py site.vllm_host=<node IP> --backends nemotron3_nano_30b_a3b` (no `<think>` block, valid JSON).
3. Drop the two overrides above; the defaults then use Nemotron. Its backend config already sends `extra_body: {chat_template_kwargs: {enable_thinking: false}}`; add a repetition penalty with `+structurer.client.extra_body.repetition_penalty=1.05` (the `+` adds the key and keeps the thinking switch; replacing `extra_body` would turn reasoning back on).
4. Re-annotate into new folders (e.g. `.../video/qwen_nemo`, `.../video/gemma_nemo`): resume skips items already written, so reusing a folder keeps the Qwen-structured records. Point `conf/clip_labels.yaml` (`annotations:`) and `conf/task/caption_*` at the new folders, then rerun `clip_labels.py`. The decomposition cache is per backend and needs nothing.

## Export

```bash
python experiments/export_annotations.py path=<annotation dir> format=voxel   # JSONL for voxel
python experiments/export_annotations.py path=<annotation dir> format=table   # flat CSV
```

- `voxel`, images: `item_id`, `filepath`, `auto_scene_caption` (summary), `auto_scene` (record), `annotation` (provenance).
- `voxel`, videos: one line per video with `auto_events` (`t_start`, `t_end`, `summary`, `event`, `chunk_ids`).
- `table`: one row per image or event; nested fields flattened (`road_users` also gives `n_<class>` counts).

## Distributed runs

Items (or videos) are split by `RANK` / `WORLD_SIZE`: rank r takes every N-th item or video and writes its own `part-<r>.jsonl` (images) or `chunks-<r>.jsonl` / `events-<r>.jsonl` (videos). Restarting skips items or videos already written by **any** rank, so the number of ranks can change between runs without annotating anything twice.

```bash
scripts/annotate_ranks.sh 4 -- mode=video video.kind=files 'video.paths=[/data/drives/*.mp4]' video.name=drives \
  prompts=scene_video_v3 schema=driving_event_v3 site.datasets_root=$DATA $V $S batch_size=32 dedup.enabled=false \
  backend@captioners.primary=qwen3_vl_30b_a3b_vllm +backend@captioners.second=gemma4_31b_vllm \
  captioners.primary.client.max_tokens=1536 captioners.second.client.max_tokens=1536 structurer.client.max_tokens=2048 \
  out_dir=$ART/annotations/drives/video
GPUS=0,1 scripts/annotate_ranks.sh 4 -- ... +backend@detector=grounding_dino      # local GPU models: ranks share GPUs round-robin
```

The launcher starts the ranks in the background with their own Hydra folder and log (`logs/annotate/<timestamp>/rank<r>.log`, or `LOG_DIR`), waits, prints each rank's exit status and the record count per part file. Ctrl-C stops all ranks. `torchrun --nproc_per_node N` also works but shares one Hydra folder.

Throughput:

- **Server side.** Scale the busy models on the cluster (runbook `vllm/SCALING.md` in `gpu-cluster-infra`): free GPUs from the Ray workers, `kubectl scale` the Deployment, and the same NodePort spreads requests over the replicas. The spread is per connection (keep-alive), so it is roughly even, not exact.
- **Client side.** A rank sends at most `batch_size` requests at a time (one prompt for all chunks of a batch, capped by the backend's `max_concurrency`, 32), and captioners run one after the other. vLLM is efficient with about 16–32 requests in flight per replica: use `batch_size=16`–`32` and about one or two ranks per replica of the busiest model.
- **Local GPU models.** Grounding DINO (`+backend@detector=…`), Cosmos dedup (`dedup.enabled=true`) and local VLMs (`qwen3_vl_8b_local`) run inside each rank: every rank then needs GPU memory. Either set `GPUS` with the launcher, or let `gpu_plan.enabled=true` measure the local models and choose ranks per GPU and their batch sizes (the README).
- Video ranks hold one video at a time; a very long video occupies its rank until done, so many short files parallelise better than one long one.

## Caveats

- `limit` counts items still to do: a rerun with the same `limit` annotates the next batch of new items.
- With `video.stride_s > video.chunk_s` the frames between windows are skipped (gaps between chunks).
- For frame sequences, frames without a timestamp are dropped before chunking.
- The caption retrieval tasks (`conf/task/caption_*_easy.yaml`) read a fixed `<prompts>@1__<schema>@1` directory; update their `source.path` after bumping a version.
- Provenance (`gt_source = model:<captioners>+<detector>+<structurer>`) marks every record as model-made. Do not use these records as ground truth for evaluating the same model families.

**Related:** [`models.md`](models.md) (backends), the README (commands and verification), [`tasks.md`](tasks.md) (`from: annotations`).
