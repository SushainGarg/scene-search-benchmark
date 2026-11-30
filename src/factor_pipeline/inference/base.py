"""Backend interfaces and JSON-output validation."""

import json
from abc import ABC, abstractmethod


def valid(value, schema):
    """Whether a value matches a (small subset of) JSON Schema: type, enum, required properties, item types."""
    kind = schema.get("type")
    if "enum" in schema and value not in schema["enum"]:
        return False
    if kind == "object":
        return isinstance(value, dict) and all(k in value for k in schema.get("required", [])) and all(valid(v, schema["properties"][k]) for k, v in value.items() if k in schema.get("properties", {}))
    if kind == "array":
        return isinstance(value, list) and all(valid(v, schema.get("items", {})) for v in value)
    if kind == "string":
        return isinstance(value, str)
    if kind in ("number", "integer"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def parse(text, schema):
    """Parse model output as JSON (stripping code fences) and return it only if it matches ``schema``."""
    try:
        value = json.loads(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
    except (json.JSONDecodeError, AttributeError):
        return None
    return value if valid(value, schema) else None


def schema_instruction(prompt, schema):
    """Append a JSON-only instruction with the schema to a prompt (for backends without guided decoding)."""
    return f"{prompt}\n\nAnswer with JSON only, matching this JSON schema:\n{json.dumps(schema)}"


class VLM(ABC):
    """Vision-language model: ``generate(images, prompt, schema)`` returns one text or parsed JSON per input."""

    latency_ms: list

    @abstractmethod
    def generate(self, images, prompt, schema=None):
        """One output per image (or per prompt when ``images`` is None); with ``schema``, parsed and validated JSON."""
        pass

    def _prompts(self, images, prompt):
        """One prompt per input from a single prompt or a list."""
        n = len(images) if images is not None else len(prompt)
        return [prompt] * n if isinstance(prompt, str) else list(prompt)


class Detector(ABC):
    """Zero-shot object detector: ``detect(images, classes)`` returns boxes per image."""

    latency_ms: list

    @abstractmethod
    def detect(self, images, classes):
        """Boxes (label, score, xyxy pixels, image size) per image."""
        pass
