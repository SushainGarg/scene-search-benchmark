"""Annotate images or videos with vision-language models.

One or more VLM captioners describe each item (optionally with Grounding DINO detections), and an LLM
structurer turns the captions into a record that follows the configured JSON schema. Video mode cuts each
video into overlapping chunks, optionally drops near-duplicate chunks, annotates the rest and merges
consecutive chunks into events. Records are written as JSON lines per rank and the run resumes where it
stopped.
"""

import glob
import json
from itertools import islice
from pathlib import Path
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.annotation.envelope import PartWriter, rank
from factor_pipeline.annotation.structure import render_sources, structure
from factor_pipeline.annotation.video import Deduplicator, _shrink, chunks, clip_vectors, decode_file, decode_sequence, merge_events
from factor_pipeline.gpu_plan import probe, run_planned, synthetic_image
from factor_pipeline.core.builders import dataset_from_config
from factor_pipeline.core.loaders import MIRRORS, load
from factor_pipeline.core.types import SensorRef
from factor_pipeline.data.image_iter import ImageBatchIterator
from factor_pipeline.profiling import report, reset, timer


def build_backends(cfg):
    """Instantiate the captioners, detector and structurer, sharing one client between roles that point at
    the same endpoint.
    """
    cache = {}

    def build(node):
        key = json.dumps(OmegaConf.to_container(node.client, resolve=True), sort_keys=True)
        if key not in cache:
            with timer(f"load.{node.name}"):
                cache[key] = instantiate(node.client)
        return cache[key]

    detector = build(cfg.detector) if cfg.get("detector") else None
    return {node.name: build(node) for node in cfg.captioners.values()}, detector, build(cfg.structurer)


def annotate(cfg, backends, items, detect_frames, context):
    """Caption, detect and structure a batch of items. Returns the structured records, the raw captions and
    per-stage latency.
    """
    captioners, detector, structurer = backends
    raw, latency = [{} for _ in items], [{} for _ in items]
    for name, vlm in captioners.items():
        for p in cfg.prompts.prompts:
            with timer(f"caption.{name}.{p.id}"):
                texts = vlm.generate(items, [c + p.text for c in context])
            for i, (text, ms) in enumerate(zip(texts, vlm.latency_ms)):
                raw[i].setdefault(name, {})[p.id] = text
                latency[i][name] = latency[i].get(name, 0.0) + ms
    with timer("detect"):
        detections = detector.detect(detect_frames, list(cfg.classes)) if detector else [None] * len(items)
    sources = [render_sources(r, d, cfg.detector.name if detector else None) for r, d in zip(raw, detections)]
    with timer("structure"):
        outputs, structure_ms = structure(structurer, sources, cfg.prompts.structure.instructions, cfg.schema, context)
    detect_ms = detector.latency_ms if detector else [None] * len(items)
    return [{"raw": r, "detections": d, "output": o, "latency_ms": {**l, "detector": dm, "structurer": sm}} for r, d, o, l, dm, sm in zip(raw, detections, outputs, latency, detect_ms, structure_ms)]


def provenance(cfg):
    """Prompt set, schema, model names and ground-truth source recorded with every annotation."""
    names = [n.name for n in cfg.captioners.values()]
    return {
        "prompt_set": f"{cfg.prompts.id}@{cfg.prompts.version}",
        "schema": f"{cfg.schema.id}@{cfg.schema.version}",
        "captioners": names,
        "detector": cfg.detector.name if cfg.get("detector") else None,
        "structurer": cfg.structurer.name,
        "gt_source": "model:" + "+".join(names + ([cfg.detector.name] if cfg.get("detector") else []) + [cfg.structurer.name]),
    }


def run_images(cfg, out, backends, prov):
    """Annotate this rank's images that are not yet done, writing one record per item."""
    writer = PartWriter(out)
    r, world = rank()
    todo = (it for i, it in enumerate(instantiate(cfg.source.discovery).discover()) if i % world == r and it.item_id not in writer.done)
    todo = islice(todo, cfg.limit) if cfg.limit else todo
    for batch in instantiate(cfg.source.loader)(ImageBatchIterator(todo, cfg.batch_size)).iter_batches():
        if not batch.records:
            continue
        rows = annotate(cfg, backends, batch.images, batch.images, [cfg.prompts.get("context", "")] * len(batch.images))
        writer.write([{"item_id": rec.item_id, "location": rec.location, "mode": "image", **prov, **row} for rec, row in zip(batch.records, rows)])


def videos(cfg):
    """Videos to annotate: (video id, source, start time, frames) from video files, or reconstructed from
    dataset sequences (keyframes plus camera sweeps at ``video.fps``).
    """
    v = cfg.video
    if v.kind == "files":
        for path in sorted({p for pattern in v.paths for p in glob.glob(pattern, recursive=True)}):
            yield Path(path).stem, path, 0.0, decode_file(path, v.fps)
        return
    dataset = dataset_from_config(OmegaConf.to_container(cfg.dataset, resolve=True))
    corpus = dataset.corpora[v.view]
    meta = corpus.meta
    for seq, group in meta.groupby(v.sequence_col, sort=True):
        group = group.dropna(subset=[v.time_col]).sort_values(v.time_col)
        if group.empty:
            continue
        t0 = float(group[v.time_col].iloc[0]) * v.time_scale
        timed = [(float(t) * v.time_scale - t0, next(iter(corpus.get(i).sources.values()))) for i, t in zip(group.index, group[v.time_col]) if corpus.get(i).sources]
        if v.get("sweeps_col") and v.sweeps_col in group:
            template = dataset.views[v.view].uri_template
            extra = ((float(t) * v.time_scale - t0, template.format(camera_file=f)) for s in group[v.sweeps_col].dropna() for t, f in json.loads(s))
            timed += [(t, SensorRef("camera", uri)) for t, uri in extra if timed and 0 <= t <= timed[-1][0] and Path(uri).exists()]
        yield str(seq), str(seq), t0, decode_sequence(sorted(timed, key=lambda x: x[0]), v.fps, load)


def run_videos(cfg, out, backends, prov):
    """Annotate this rank's videos chunk by chunk and write chunk and event records."""
    chunk_writer, event_writer = PartWriter(out, "chunks", "chunk_key"), PartWriter(out, "events", "event_key")
    done = {k.split("#")[0] for k in event_writer.done}
    encoder = instantiate(cfg.dedup.model.encoders.get("video") or cfg.dedup.model.encoders.camera) if cfg.dedup.enabled else None
    r, world = rank()
    for n, (vid, source, t0, frames) in enumerate(islice(videos(cfg), cfg.limit) if cfg.limit else videos(cfg)):
        if n % world != r or vid in done:
            continue
        dedup, meta, batch = Deduplicator(encoder, cfg.dedup.threshold, cfg.dedup.min_cadence), [], []
        for c in chunks(frames, cfg.video.fps, cfg.video.chunk_s, cfg.video.stride_s, cfg.video.max_side):
            batch.append(c)
            if len(batch) == cfg.batch_size:
                meta += video_batch(cfg, vid, source, batch, dedup, backends, prov, chunk_writer)
                batch = []
        if batch:
            meta += video_batch(cfg, vid, source, batch, dedup, backends, prov, chunk_writer)
        events = describe_events(cfg, merge_events(meta, list(cfg.merge["keys"])), meta, backends[2])
        event_writer.write([{"event_key": f"{vid}#{e['event_id']}", "video_id": vid, "source": source, "t0": t0, **e, **prov} for e in events])


def video_batch(cfg, vid, source, batch, dedup, backends, prov, writer):
    """Deduplicate, annotate and write one batch of chunks."""
    with timer("dedup"):
        dedup(batch)
    kept = [c for c in batch if c["kept"]]
    context = [cfg.prompts.context.format(n=len(c["frames"]), t_start=c["t_start"], t_end=c["t_end"]) for c in kept]
    rows = dict(zip([c["chunk_id"] for c in kept], annotate(cfg, backends, [c["frames"] for c in kept], [c["frames"][len(c["frames"]) // 2] for c in kept], context))) if kept else {}
    meta = [{k: v for k, v in c.items() if k != "frames"} | (rows.get(c["chunk_id"], {}) if c["kept"] else {}) for c in batch]
    writer.write([{"chunk_key": f"{vid}#{m['chunk_id']}", "video_id": vid, "source": source, **m, **prov} for m in meta if f"{vid}#{m['chunk_id']}" not in writer.done])
    return meta


def describe_events(cfg, events, meta, structurer):
    """Give every merged event a structured description; events spanning several chunks are re-structured
    from their chunks' captions.
    """
    by_id = {m["chunk_id"]: m for m in meta}
    multi = [e for e in events if len(e["source_chunks"]) > 1]
    for e in events:
        e["output"] = by_id[e["source_chunks"][0]].get("output")
    if multi:
        sources = ["\n\n".join(f"### Chunk {i} ({by_id[i]['t_start']:.0f}-{by_id[i]['t_end']:.0f} s)\n{json.dumps(by_id[i].get('output'))}" for i in e["source_chunks"]) for e in multi]
        context = [f"These are consecutive chunks of one event from {e['t_start']:.0f} s to {e['t_end']:.0f} s. " for e in multi]
        with timer("describe_events"):
            outputs, _ = structure(structurer, sources, cfg.merge.instructions, cfg.schema, context)
        for e, o in zip(multi, outputs):
            e["output"] = o
    return events


def probe_local(cfg, backends):
    """Measure GPU memory of the locally run models (detector, local captioners or structurer) at two batch
    sizes, for the GPU planner.
    """
    captioners, detector, structurer = backends
    local = lambda o: o is not None and not type(o).__module__.endswith("openai_api")
    parts = [(f"captioners.{k}.client.batch_size", captioners[node.name], "caption") for k, node in cfg.captioners.items()]
    parts = [p for p in parts + [("detector.client.batch_size", detector, "detect"), ("structurer.client.batch_size", structurer, "structure")] if local(p[1])]
    video = cfg.mode == "video"
    encoder = instantiate(cfg.dedup.model.encoders.get("video") or cfg.dedup.model.encoders.camera) if video and cfg.dedup.enabled else None
    image = _shrink(synthetic_image(), cfg.video.max_side if video else 1280)
    item = [image] * max(1, round(cfg.video.chunk_s * cfg.video.fps)) if video else image

    def run(n):
        for _, obj, kind in parts:
            obj.batch_size = n
            if kind == "caption":
                obj.generate([item] * n, ["Describe this driving scene in detail."] * n)
            elif kind == "detect":
                obj.detect([image] * n, list(cfg.classes))
            else:
                obj.generate(None, ["Summarise: " + "a car passes a pedestrian at a junction. " * 200] * n)
        if encoder:
            clip_vectors(encoder, [item] * n)

    probe(run, list(cfg.gpu_plan.probe_sizes), lambda n: n, [k for k, _, _ in parts] + (["batch_size"] if encoder else []))


@hydra.main(version_base=None, config_path="../conf", config_name="annotate")
def main(cfg):
    """Annotate images or videos according to ``cfg.mode`` (or probe memory / plan GPUs)."""
    reset()
    if cfg.gpu_plan.enabled:
        return run_planned(cfg, Path(__file__).resolve(), HydraConfig.get().runtime.output_dir)
    MIRRORS[:] = OmegaConf.to_container(cfg.dataset, resolve=True).get("mirrors", [])
    out = Path(cfg.out_dir)
    backends = build_backends(cfg)
    if cfg.gpu_plan.probe:
        return probe_local(cfg, backends)
    (run_videos if cfg.mode == "video" else run_images)(cfg, out, backends, provenance(cfg))
    r, _ = rank()
    (out / f"latency-{r}.json").write_text(json.dumps(report(), indent=2))
    print(f"annotations in {out}")


if __name__ == "__main__":
    main()
