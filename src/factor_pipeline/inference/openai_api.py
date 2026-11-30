"""OpenAI-compatible HTTP backend (vLLM, hosted APIs) as a ``VLM``, with concurrent requests and guided JSON
decoding.
"""

import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from omegaconf import OmegaConf
from openai import NOT_GIVEN, OpenAI
from factor_pipeline.inference.base import VLM, parse
from factor_pipeline.profiling import TIMINGS


def _data_uri(image, quality):
    """Image as a base64 JPEG data URI."""
    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class OpenAICompatibleVLM(VLM):
    """Chat or completion requests to an OpenAI-compatible server; ``extra_body`` passes server options
    (guided JSON, sampling, chat-template flags).
    """

    def __init__(self, base_url, model, api_key_env="OPENAI_API_KEY", max_concurrency=16, max_tokens=512, temperature=0.0, completion=False, extra_body=None, jpeg_quality=90, timeout=600, name=None):
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "EMPTY"), timeout=timeout)
        self.model, self.max_concurrency, self.max_tokens, self.temperature = model, max_concurrency, max_tokens, temperature
        self.completion, self.jpeg_quality, self.name = completion, jpeg_quality, name or model.split("/")[-1]
        self.extra_body = OmegaConf.to_container(extra_body, resolve=True) if OmegaConf.is_config(extra_body) else dict(extra_body or {})
        self.latency_ms = []

    def _request(self, image, prompt, schema):
        """One request (images as data URIs). Returns the text and the latency."""
        start = time.perf_counter()
        if self.completion:
            out = self.client.completions.create(model=self.model, prompt=prompt, max_tokens=self.max_tokens, temperature=self.temperature, extra_body={**self.extra_body, **({"guided_json": schema} if schema else {})} or None)
            text = out.choices[0].text
        else:
            frames = image if isinstance(image, (list, tuple)) else [image] if image is not None else []
            content = [{"type": "image_url", "image_url": {"url": _data_uri(f, self.jpeg_quality)}} for f in frames] + [{"type": "text", "text": prompt}]
            fmt = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}} if schema else NOT_GIVEN
            out = self.client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": content}], max_tokens=self.max_tokens, temperature=self.temperature, response_format=fmt, extra_body=self.extra_body or None)
            text = out.choices[0].message.content
        ms = (time.perf_counter() - start) * 1000
        TIMINGS[f"{self.name}.request"].append(ms)
        return (json.dumps(parse(text, schema)) if schema else text), ms

    def generate(self, images, prompt, schema=None):
        """Outputs for all inputs with up to ``max_concurrency`` requests in flight; with ``schema``, parsed
        and validated JSON.
        """
        prompts = self._prompts(images, prompt)
        items = list(zip(images if images is not None else [None] * len(prompts), prompts))
        with ThreadPoolExecutor(self.max_concurrency) as pool:
            results = list(pool.map(lambda a: self._request(a[0], a[1], schema), items))
        self.latency_ms = [ms for _, ms in results]
        return [text for text, _ in results]
