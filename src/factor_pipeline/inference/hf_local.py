"""A transformers image-text-to-text model run locally as a ``VLM``."""

import json
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from factor_pipeline.inference.base import VLM, parse, schema_instruction
from factor_pipeline.profiling import timer, TIMINGS


class HFVLM(VLM):
    """Local VLM with the model's chat template, batched generation and JSON-schema instructions."""

    def __init__(self, model_path, dtype="bfloat16", device_map="auto", batch_size=4, max_new_tokens=512, attn_implementation=None, name=None):
        kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=getattr(torch, dtype), device_map=device_map, **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.processor.tokenizer.padding_side = "left"
        self.batch_size, self.max_new_tokens, self.name = batch_size, max_new_tokens, name or str(model_path).rstrip("/").split("/")[-1]
        self.latency_ms = []

    def _run(self, images, prompts):
        """Generate for a batch of (images, prompt) pairs."""
        messages = [[{"role": "user", "content": [{"type": "image", "image": f} for f in (im if isinstance(im, (list, tuple)) else [im] if im is not None else [])] + [{"type": "text", "text": p}]}] for im, p in zip(images, prompts)]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def generate(self, images, prompt, schema=None):
        """Outputs for all inputs in batches; with ``schema``, parsed and validated JSON."""
        prompts = self._prompts(images, prompt)
        prompts = [schema_instruction(p, schema) for p in prompts] if schema else prompts
        images = images if images is not None else [None] * len(prompts)
        texts, self.latency_ms = [], []
        for i in range(0, len(prompts), self.batch_size):
            with timer(f"{self.name}.batch"):
                batch = self._run(images[i:i + self.batch_size], prompts[i:i + self.batch_size])
            self.latency_ms += [TIMINGS[f"{self.name}.batch"][-1] / len(batch)] * len(batch)
            texts += batch
        if not schema:
            return texts
        parsed = [parse(t, schema) for t in texts]
        retry = [i for i, v in enumerate(parsed) if v is None]
        if retry:
            for i, t in zip(retry, self._run([images[i] for i in retry], [prompts[i] for i in retry])):
                parsed[i] = parse(t, schema)
        return [json.dumps(v) for v in parsed]
