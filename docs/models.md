# Models: embedders, VLM / LLM backends, detectors

Two kinds of models, kept apart on purpose:

- **Embedders** (`conf/model/*.yaml`, `encoders/`) turn images and text into vectors for retrieval. They never call a VLM.
- **Backends** (`conf/backend/*.yaml`, `inference/`) generate text, structured tags or boxes. They are used by the annotation runner (`annotate.py`) and the query decomposer, never by retrieval directly.

All commands for this page are collected in the README.

**Local weights or Hugging Face.** Each new model reads `site.weights.<key>`. If that key is set to a local path, the weights load from there; if it is unset or `???`, the Hugging Face id in the config is used and downloaded into the `HF_HOME` cache. Set it in `conf/site/<site>.yaml` or per run, e.g. `site.weights.qwen3_vl_8b=~/models/Qwen3-VL-8B-Instruct`. vLLM servers do the same (`serve.model_path`) and keep the Hugging Face name as `--served-model-name`, so clients don't change when the server loads local weights. `conf/site/public.yaml` sets Hugging Face ids for CLIP, SigLIP2 and MetaCLIP 2; DINOv3 models need Meta's `.pth` files (gated download) set in `site.weights`. Verify each licence before release.

## What each model does for us

Running example: one nuScenes front-camera frame, rainy night, wet road, a bus ahead, two pedestrians.

| Model type | Sees | Produces for the example | Used for | Cost profile |
|---|---|---|---|---|
| **Embedder** (CLIP, SigLIP2, DINOv3-txt, Qwen3-VL-Embedding, GME, Jina v4, MetaCLIP 2) | Image once at ingest; query text at search time | One vector, close to the vectors of "rain", "night", "bus on the road" | The search engine: retrieval metrics, zero-shot classification, abstention, dedup and space structure | Cheap per query; corpus embedded once |
| **Clip embedder** (Cosmos-Embed1) | 8 frames | One vector per clip | Motion / event queries ("car braking hard") in T3 | As above, per clip |
| **VLM** (Qwen3-VL 8B / 30B / 235B) | Image + prompt | Free-form answers to each prompt, e.g. "Night, heavy rain, wet urban street, a bus ahead in the same lane, two pedestrians on the right pavement" | Captions for caption-then-retrieve, real-world tags for voxel, grounding boxes, yes/no reranking of a short list | Expensive per image; run offline or on short candidate lists |
| **Instruct LLM** (Nemotron 3 Nano 30B-A3B, Qwen3-30B-A3B-Instruct) | Text only | Captioning side: the VLM answers become one schema object, e.g. `{"weather": "rainy", "lighting": "night", "road_users": [{"class": "bus", "count": 1, "position": "ahead"}, {"class": "pedestrian", "count": 2, "position": "right"}]}`. Query side: "rainy night bus" becomes clauses `rainy`, `night`, `bus` | Structuring annotations for export and evaluation; query decomposition for intersection retrieval | Cheap (text only) |
| **Detector** (Grounding DINO) | Image + class names | Boxes: `bus 0.82 [612,340,880,560]`, `person 0.61`, `person 0.55`, `traffic sign 0.47` | Traffic-sign boxes for voxel (AIOP-1988), counts and positions where datasets lack 3D boxes, crops for sign-type tagging | Moderate per image |

## Embedders

| Config | Class | Hugging Face id | Modalities | Licence (check before release) |
|---|---|---|---|---|
| `clip_b32` | `ClipEncoder` | site path (e.g. `openai/clip-vit-base-patch32`) | text, camera | MIT |
| `clip_l14_dino_adapter` | `ClipEncoder` (text, CLIP ViT-L/14 LAION) + `DinoClipImageEncoder` (DINOv3 ViT-B/16 with a trained adapter into CLIP space) | site paths | text, camera | MIT / DINOv3 licence |
| `siglip2_base`, `siglip2_large` | `SigLiPEncoderBase`, `SigLipEncoder` | site paths (`google/siglip2-base-…`, `…-large-…`) | text, camera | Apache-2.0 |
| `dinov3_txt` | `DinoEncoder` (dino.txt) | site `.pth` files + BPE vocab; needs the `dinov3` package on `PYTHONPATH` | text, camera | DINOv3 licence |
| `random` | `RandomEncoder` | none | text, camera | Sanity baseline: Lift ≈ 1, AUROC ≈ 0.5 |
| `metaclip2` | `HFEncoder` (any model with `get_text_features` / `get_image_features`) | a MetaCLIP 2 checkpoint | text, camera | to check |
| `qwen3_vl_embedding` | `STEncoder` | `Qwen/Qwen3-VL-Embedding-2B` | text, camera | to check |
| `qwen3_vl_embedding_8b` | `STEncoder` | `Qwen/Qwen3-VL-Embedding-8B` | text, camera | to check |
| `gme_qwen2vl` | `STEncoder` (query instruction inside the input dict) | `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` | text, camera | Apache-2.0. **Does not load with sentence-transformers 5** (see Known issues) |
| `jina_v4` | `STEncoder` (`task=retrieval`, `prompt_name=query`) | `jinaai/jina-embeddings-v4` | text, camera | Qwen Research License: likely non-commercial, internal evaluation only. **Not usable as configured** (see Known issues) |
| `cosmos_embed1` | `CosmosEmbedEncoder` | `nvidia/Cosmos-Embed1-448p` | text, camera (a frame repeated 8×), video (8 frames) | NVIDIA Open Model License |
| `siglip2_so400m`, `siglip2_giant` | `SigLipEncoder` | `google/siglip2-so400m-patch16-512`, `google/siglip2-giant-opt-patch16-384` | text, camera | Apache-2.0 |
| `metaclip2_giant` (`metaclip2` = worldwide L/14) | `HFEncoder` | `facebook/metaclip-2-worldwide-giant` | text, camera | to check |
| `pe_core_l14`, `pe_core_g14` | `PECoreEncoder` | `facebook/PE-Core-L14-336`, `-G14-448` (`.pt` checkpoint) | text, camera; video as mean of frames | Apache-2.0. Needs a clone of Meta's `perception_models` repo on `PYTHONPATH` (`export PYTHONPATH=~/perception_models:$PYTHONPATH`); an editable install is removed by every `uv sync` |
| `jina_v5_omni_small`, `jina_v5_omni_nano` | `STEncoder` (raw images, video as frame arrays) | `jinaai/jina-embeddings-v5-omni-small` / `-nano` | text, camera, video | **CC BY-NC 4.0**. transformers 5 environment (its `Qwen3VLProcessor` video processor does not load in 4.57). Loads in `site.half_dtype` (float16 on pre-Ampere GPUs, where bfloat16 is emulated and very slow). PEFT warnings about missing `audio_tower` adapters are harmless |
| `embeddinggemma2` | `STEncoder` (images as lists, video as dicts) | `google/embeddinggemma-2` | text, camera, video | Licence reported as Apache-2.0 or CC BY-NC, check. bf16/fp32 only (config: fp32). transformers 5 environment with sentence-transformers >= 6.1 (the checkpoint was saved with 6.1) |
| `ovis_vl_embedding_2b` | `STEncoder` (raw images, video as dicts) | `ATH-MaaS/Ovis-VL-Embedding-2B` | text, camera, video | Apache-2.0. transformers 5 environment |
| `gve_3b`, `gve_7b` | `GVEEncoder` (Qwen2.5-VL chat template, last-token embedding) | `Alibaba-NLP/GVE-3B`, `-7B` | text, camera, video | Apache-2.0. Needs `qwen-vl-utils` (in the `mllm` extra) and the **transformers 4.51.3** environment: its remote code expects the Qwen2.5-VL layout from before transformers 4.52 |
| `xclip_large` | `XCLIPEncoder` | `microsoft/xclip-large-patch14` | text, camera (frame repeated 8×), video (8 frames) | MIT. Video embeddings come from the full forward pass, because `get_video_features` is broken in transformers 4.57 |
| `qwen3_embedding_0_6b`, `_4b`, `_8b` | `STEncoder` (text only) | `Qwen/Qwen3-Embedding-0.6B` / `-4B` / `-8B` | text (caption corpora) | Apache-2.0 |

Weights live under `site.models_root`, one entry per model in `site.weights`; every config falls back to the Hugging Face id. Qwen3-VL-Embedding configs carry `key_mapping: {"^model\\.": ""}`: with `transformers` 4.57 the checkpoint's `model.`-prefixed weight names otherwise do not load and the model runs with random weights.

**Three environments.** The models need different `transformers` versions, so they run from three environments (and three container images built from the same commit). Collections are plain files, so all three write to the same store and every analysis reads them together.

| Environment | transformers / sentence-transformers | Models | Image (`docker/Dockerfile`) |
|---|---|---|---|
| main (`uv sync`) | 4.57 / 5.x | everything not listed below, incl. Cosmos-Embed1 and the Qwen3-VL-Embedding models | `--build-arg` none (`:<tag>`) |
| transformers 5 | >= 5.12.1 / >= 6.1 | `jina_v5_omni_*`, `ovis_vl_embedding_2b`, `embeddinggemma2` | `--build-arg TRANSFORMERS=">=5.12.1" --build-arg ST=">=6.1"` (`:<tag>-t5`) |
| transformers 4.51 | 4.51.3 / 5.x | `gve_3b`, `gve_7b` | `--build-arg TRANSFORMERS="==4.51.3"` (`:<tag>-t451`) |

Local side environments use uv's `--override`, because the project itself pins `transformers>=4.57,<5`:

```bash
echo "transformers>=5.12.1" > ~/t5-override.txt && echo "sentence-transformers>=6.1" >> ~/t5-override.txt
uv venv ~/venv-t5 --python 3.13 && VIRTUAL_ENV=~/venv-t5 uv pip install -e ".[mllm,video]" --override ~/t5-override.txt
echo "transformers==4.51.3" > ~/t451-override.txt
uv venv ~/venv-t451 --python 3.13 && VIRTUAL_ENV=~/venv-t451 uv pip install -e ".[mllm,video]" --override ~/t451-override.txt
~/venv-t5/bin/python experiments/ingest.py ...        # or ~/venv-t451/bin/python
```
Check a new model or environment with a memory probe before a full run: `python experiments/ingest.py source=dataset dataset=acdc ... "ingest_models=[<model>]" gpu_plan.probe=true` loads the model, encodes a few synthetic images and prints `GPU_PLAN_PROBE`.

**Known issues**
- `gme_qwen2vl`: its bundled `custom_st.py` predates sentence-transformers 5 and fails with `_load_model() got multiple values for argument 'cache_dir'`. Fix by patching that file in the model folder, or pin sentence-transformers 4 in a separate environment.
- `jina_v4`: with recent PEFT its task LoRA adapters do not load (`missing adapter keys ... lora_A.default.retrieval`), so the model silently runs without them; PEFT 0.15.2 loads them but breaks jina v5, and its sentence-transformers config only declares the text modality. It needs a dedicated encoder using jina's own `encode_text` / `encode_image` and its own environment. Excluded from the current runs.
- Turing GPUs (Titan RTX, RTX 20xx) have no fast bfloat16 (3.8 vs 45 TFLOPS in float16): keep `site.half_dtype: float16` there; the cluster's Ada GPUs use bfloat16.

**Not integrated:** VidVec-7B (its remote code needs exactly `transformers==4.46.3`; needs a third environment), VideoPrism-LvT (JAX/Flax only, no PyTorch path), Alpamayo-R1 (a driving vision-language-action model that predicts trajectories, not a captioner or embedder).

`STEncoder` options: `query_prompt` (instruction for queries), `prompt_in_input` (GME style: the instruction goes inside each input dict), `text_kwargs` / `image_kwargs` (extra `encode` arguments, e.g. Jina's `task`), `trust_remote_code`, `model_kwargs`, `batch_size`. The image input format (`{"image": PIL}`) through sentence-transformers is the first thing to check on each new model.

Collections are named `<name>__<dataset>__<view>`. To add an embedder, see [`extending_benchmark.md`](extending_benchmark.md#add-an-embedder).

**Video embedders to add next** (for the video track), in priority order: Qwen3-VL-Embedding 2B / 8B with video input (top open model on MVEB 2026; check video input through sentence-transformers), GVE-3B / 7B (`Alibaba-NLP/GVE-*`, Qwen2.5-VL based, Apache-2.0, UVRB benchmark), PE-Core L / G (Meta Perception Encoder, frame-averaged, Apache-2.0), X-CLIP large (classic video-text baseline in transformers), VideoPrism-LvT base / large (`google/videoprism-lvt-*`, transformers main; licence to check), InternVideo-Next (CVPR 2026). TraVEL (driving-tuned Qwen3-VL-Embedding) if weights are released; it reports off-the-shelf models at R@1 ≤ 2.4 on driving-video retrieval, so expect low absolute numbers.

Not added yet: VLM2Vec-V2 (its pooling code lives in the authors' repo, not in a loadable class) and multi-vector models such as ColQwen (need a multi-vector index).

Install: `uv sync --extra mllm` (sentence-transformers, peft for Jina, einops for Cosmos, qwen-vl-utils for GVE).

## VLM / LLM backends

Every backend implements `generate(images, prompt, schema=None) -> list[str]` (`images=None` means text-only, i.e. an LLM). With a JSON schema, outputs are guaranteed to parse or come back as `null`; per-item latency is in `backend.latency_ms`.

| Config | Client | Model | Notes |
|---|---|---|---|
| `qwen3_vl_8b_local` (default) | `HFVLM`, local PyTorch | `Qwen/Qwen3-VL-8B-Instruct` | Runs on any machine with one ~24 GB GPU; `device_map: auto` splits larger models over visible GPUs |
| `qwen3_vl_8b_vllm` | `OpenAICompatibleVLM` | `Qwen/Qwen3-VL-8B-Instruct` | Same model on the vLLM cluster |
| `qwen3_vl_30b_a3b_vllm` | `OpenAICompatibleVLM` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | MoE; tensor parallel 2 by default |
| `qwen3_vl_235b_a22b_vllm` | `OpenAICompatibleVLM` | `Qwen/Qwen3-VL-235B-A22B-Instruct` | Tensor parallel 8 × pipeline parallel 2 over Ray (multi-node) |
| `nemotron3_nano_30b_a3b_vllm` | `OpenAICompatibleVLM` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | Instruction-tuned text LLM (NVIDIA Nemotron Open Model License, commercial use). Default **structurer**: turns free-form VLM answers into schema JSON and decomposes queries. Reasoning switched off via `extra_body: {chat_template_kwargs: {enable_thinking: false}}` |
| `qwen3_30b_a3b_instruct_vllm` | `OpenAICompatibleVLM` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Alternative instruction-tuned text LLM (Apache-2.0, to confirm) |
| `gemma4_31b_vllm` | `OpenAICompatibleVLM` | `google/gemma-4-31B-it` | **Second-family video captioner** for agreed video ground truth (Gemma terms, to check). Served FP8 on one 48 GB GPU |
| `gemma3_27b_vllm` | `OpenAICompatibleVLM` | `google/gemma-3-27b-it` | Older alternative to Gemma 4 |
| `cosmos_reason2_8b_vllm`, `cosmos_reason2_32b_vllm` | `OpenAICompatibleVLM` | `nvidia/Cosmos-Reason2-8B` / `-32B` | Physical-AI video reasoning on Qwen3-VL (driving categories in its evaluation); recommended 4 fps. Thinks only when the prompt asks for `<think>`; 32B served FP8. `:30805` / `:30806` |
| `molmo2_8b_vllm` | `OpenAICompatibleVLM` | `allenai/Molmo2-8B` | Independent family for agreement; strong on counting / pointing. Research and educational use (training data non-commercial). `:30807` |
| `glm46v_flash_vllm` | `OpenAICompatibleVLM` | `zai-org/GLM-4.6V-Flash` (9B) | Independent family (MIT). Thinking disabled via `chat_template_kwargs`. `:30808`. The full GLM-4.6V (106B; ~210 GB BF16, ~110 GB FP8) does not fit the cluster: no GPU has more than 48 GB, the largest node has 4 × 24 GB, and splitting one model across nodes over 1 GbE is ruled out. A 4-bit AWQ build (~60 GB) could run with tensor parallel 4 on a 4 × 3090 node if ever needed |
| `llava_ov2_8b_vllm` | `OpenAICompatibleVLM` | `lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct` | Custom code; vLLM support unverified (the card documents only Transformers ≥ 5.7). `:30810` |
| `qwen35_35b_a3b_vllm`, `qwen35_27b_vllm`, `qwen38_27b_vllm` | `OpenAICompatibleVLM` | `Qwen/Qwen3.5-35B-A3B`, `Qwen3.5-27B`, `Qwen3.8-27B` | Successors to Qwen3-VL with vision built in; stronger captioner or structurer. Thinking on by default, disabled via `chat_template_kwargs`; FP8 on one 48 GB GPU. Need a recent vLLM (Qwen3.5: vLLM main at release). `:30811`–`:30813` |
| `nemotron3_nano_30b_a3b_base_vllm` | `OpenAICompatibleVLM` in completion mode | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16` | Text-only *base* LLM (not instruction-tuned). Kept for experiments only; use the instruct model above for structuring. It is not an embedder either: a base LLM without contrastive training gives poor retrieval vectors |

Switching model = one config: `backend=qwen3_vl_30b_a3b_vllm`. Any other model vLLM or transformers supports is a copy of one of these files with a new `model`.

**Serving.** `serve:` in a vLLM backend config defines the server: `model_path` (local or Hugging Face), `served_model_name`, `tensor_parallel_size`, `pipeline_parallel_size`, `data_parallel_size`, `distributed_executor_backend` (`ray` for multi-node), `max_model_len`, `host`, `port`, `gpus`, `extra_args`.

```bash
python experiments/serve.py backend=qwen3_vl_30b_a3b_vllm            # prints the vllm serve command
python experiments/serve.py backend=qwen3_vl_30b_a3b_vllm run=true   # also runs it on this machine
```

**Where clients connect.** Each backend reads `site.vllm_urls.<backend>` (e.g. `site.vllm_urls.nemotron3_nano_30b_a3b`), which defaults to `site.vllm_base_url`. One router URL (Ray Serve, a gateway) therefore needs only `site.vllm_base_url`; one server per model sets each key. `scripts/check_vllm_endpoints.py` checks every endpoint with the right input type.

Install: `uv sync --extra vlm` (OpenAI client). vLLM itself is installed on the serving side only.

## Detector

| Config | Class | Model | Output |
|---|---|---|---|
| `grounding_dino` | `HFDetector` (`AutoModelForZeroShotObjectDetection`) | `IDEA-Research/grounding-dino-base` (Apache-2.0, to confirm) | Per image: `[{"label", "score", "bbox_xyxy_px", "image_wh"}]` |

`detect(images, classes)` takes free-text class names (e.g. `["traffic sign", "traffic light"]`). Thresholds: `box_threshold`, `text_threshold`.

## Smoke test (stage 2 verification)

```bash
python experiments/smoke_backend.py dataset=nuscenes site.datasets_root=$DATA site.weights.qwen3_vl_8b=<path>
python experiments/smoke_backend.py backend=qwen3_vl_8b_vllm site.vllm_base_url=http://<service>:8000/v1 dataset=nuscenes site.datasets_root=$DATA
python experiments/smoke_backend.py backend=grounding_dino 'classes=[traffic sign,traffic light,car,pedestrian]' site.weights.grounding_dino=<path> dataset=nuscenes site.datasets_root=$DATA
```

Writes `smoke.jsonl` (item id, output, latency) and `latency.json` to the Hydra run directory. Pass `schema=...` (a JSON schema) to check structured output.
