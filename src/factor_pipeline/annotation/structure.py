"""Multi-source structuring: an LLM reads the captions from every captioner (and detections) and fills the schema."""

import json
from factor_pipeline.annotation.schemas import describe, to_json_schema


def render_sources(captions, detections=None, detector=None):
    """Prompt text listing each captioner's answers and, if present, the detector's boxes."""
    parts = [f"### Captioner: {model}\n" + "\n".join(f"[{pid}] {text}" for pid, text in answers.items()) for model, answers in captions.items()]
    if detections is not None:
        boxes = "\n".join(f"- {d['label']} score {d['score']:.2f} box [{', '.join(f'{v:.0f}' for v in d['bbox_xyxy_px'])}] in a {d['image_wh'][0]}x{d['image_wh'][1]} image" for d in detections)
        parts.append(f"### Detector: {detector} (open-vocabulary boxes)\n{boxes or '- nothing detected'}")
    return "\n\n".join(parts)


def structure(llm, sources, instructions, schema_cfg, context=None):
    """One schema-conforming record per item from its rendered sources (guided JSON decoding). Items whose
    output does not validate get None.
    """
    fields = describe(schema_cfg)
    prompts = [f"{instructions}\n\n{c or ''}Fields to fill:\n{fields}\n\nSources:\n{s}" for s, c in zip(sources, context or [None] * len(sources))]
    outputs = llm.generate(None, prompts, to_json_schema(schema_cfg))
    return [json.loads(o) for o in outputs], list(llm.latency_ms)
