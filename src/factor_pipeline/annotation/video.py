"""Video handling for annotation and clip retrieval: frame resampling, decoding, fixed-length chunking,
near-duplicate chunk removal and merging chunks into events.
"""

import json
from collections import deque
import numpy as np
from factor_pipeline.ingestion.models import ImageBatch


def resample(timed, fps):
    """Keep (t, payload) pairs at most every 1 / ``fps`` seconds."""
    next_t = None
    for t, payload in timed:
        if next_t is None:
            next_t = t
        if t + 1e-6 >= next_t:
            yield t, payload
            while next_t <= t + 1e-6:
                next_t += 1.0 / fps


def decode_file(path, fps):
    """Decode a video file into (t, PIL image) at ``fps``."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        timed = ((float(f.pts * stream.time_base), f) for f in container.decode(stream) if f.pts is not None)
        for t, frame in resample(timed, fps):
            yield t, frame.to_image()


def decode_sequence(timed_refs, fps, load):
    """Load frames of a timed sequence of sensor references at ``fps``."""
    for t, ref in resample(timed_refs, fps):
        yield t, load(ref)


def _shrink(image, max_side):
    """RGB copy of an image with its longer side at most ``max_side``."""
    image = image.convert("RGB")
    if max_side and max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    return image


def windows(timed, fps, chunk_s, stride_s):
    """Sliding windows of ``chunk_s`` seconds every ``stride_s`` seconds over timed payloads. Yields (index,
    start, end, payloads); a final partial window is kept if it has new frames.
    """
    n, step = max(1, round(chunk_s * fps)), max(1, round(stride_s * fps))
    window, new, idx, skip = deque(), 0, 0, 0
    for t, payload in timed:
        if skip:
            skip -= 1
            continue
        window.append((t, payload))
        new += 1
        if len(window) == n:
            yield idx, window[0][0], window[-1][0] + 1.0 / fps, [p for _, p in window]
            idx, new = idx + 1, 0
            for _ in range(min(step, n)):
                window.popleft()
            # stride longer than the chunk: drop the frames between windows
            skip = step - n if step > n else 0
    if window and new:
        yield idx, window[0][0], window[-1][0] + 1.0 / fps, [p for _, p in window]


def chunks(frames, fps, chunk_s, stride_s, max_side=640):
    """Chunks of shrunk frames ready for captioning."""
    for idx, t_start, t_end, images in windows(((t, _shrink(im, max_side)) for t, im in frames), fps, chunk_s, stride_s):
        yield {"chunk_id": idx, "t_start": t_start, "t_end": t_end, "frames": images}


def clip_vectors(encoder, clips):
    """Embedding per clip: native video encoding if the encoder supports it, else the normalised mean of its
    frame embeddings.
    """
    if "video" in getattr(encoder, "modalities", ()):
        return encoder.encode("video", clips)
    vecs = np.stack([encoder.encode_img(ImageBatch(records=[], images=frames)).mean(axis=0) for frames in clips])
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class Deduplicator:
    """Drops chunks that look like the last kept chunk.

    A chunk is kept if its clip embedding's cosine similarity to the last kept chunk is below
    ``threshold``, or if ``min_cadence`` chunks have been dropped in a row. Dropped chunks record which
    kept chunk represents them. With no encoder, every chunk is kept.
    """

    def __init__(self, encoder, threshold=0.95, min_cadence=4):
        self.encoder, self.threshold, self.min_cadence = encoder, threshold, min_cadence
        self.kept_vec, self.kept_id, self.since = None, None, 0

    def __call__(self, batch):
        """Mark each chunk of the batch as kept or represented by an earlier chunk."""
        if self.encoder is None:
            for c in batch:
                c.update(kept=True, represented_by=c["chunk_id"], similarity_to_kept=None)
            return batch
        for c, v in zip(batch, clip_vectors(self.encoder, [c["frames"] for c in batch])):
            sim = float(v @ self.kept_vec) if self.kept_vec is not None else None
            if sim is None or sim < self.threshold or self.since >= self.min_cadence:
                self.kept_vec, self.kept_id, self.since = v, c["chunk_id"], 0
                c.update(kept=True, represented_by=c["chunk_id"], similarity_to_kept=sim)
            else:
                self.since += 1
                c.update(kept=False, represented_by=self.kept_id, similarity_to_kept=sim)
        return batch


def merge_events(chunks_meta, keys):
    """Merge consecutive, overlapping chunks whose outputs agree on ``keys`` into events, and record which
    kept chunks each event came from.
    """
    outputs = {c["chunk_id"]: c.get("output") for c in chunks_meta if c["kept"]}
    events, current = [], None
    for c in sorted(chunks_meta, key=lambda c: c["t_start"]):
        out = outputs.get(c["represented_by"])
        sig = tuple(json.dumps((out or {}).get(k), sort_keys=True) for k in keys) if out else None
        if current and sig is not None and sig == current["signature"] and c["t_start"] <= current["t_end"]:
            current["chunk_ids"].append(c["chunk_id"])
            current["t_end"] = max(current["t_end"], c["t_end"])
        else:
            current = {"event_id": len(events), "t_start": c["t_start"], "t_end": c["t_end"], "chunk_ids": [c["chunk_id"]], "signature": sig}
            events.append(current)
    for e in events:
        e["source_chunks"] = sorted({next(c["represented_by"] for c in chunks_meta if c["chunk_id"] == i) for i in e["chunk_ids"]})
        e.pop("signature")
    return events
