"""Annotation schemas (``conf/schema/*.yaml``) as JSON Schema for guided decoding, and as plain-text field
descriptions for prompts.
"""

from omegaconf import OmegaConf


def _spec(cfg):
    """Plain dict from an OmegaConf node or dict."""
    return OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg


def _field(spec):
    """JSON Schema for one field (enum, multi-select, integer, number, string, list of objects)."""
    kind = spec["type"]
    if kind == "enum":
        return {"type": "string", "enum": list(spec["values"])}
    if kind == "multi":
        return {"type": "array", "items": {"type": "string", "enum": list(spec["values"])}}
    if kind == "list":
        items = _object(spec["items"]) if isinstance(spec["items"], dict) and "type" not in spec["items"] else _field(spec["items"])
        return {"type": "array", "items": items} | ({"maxItems": spec["max_items"]} if "max_items" in spec else {})
    if kind in ("string", "integer", "number"):
        return {"type": kind}
    raise ValueError(f"unknown schema field type '{kind}'")


def _object(fields):
    """JSON Schema object with every field required and no extra properties."""
    return {"type": "object", "properties": {k: _field(v) for k, v in fields.items()}, "required": list(fields), "additionalProperties": False}


def to_json_schema(schema_cfg):
    """JSON Schema for a schema config, passed to the LLM for guided JSON decoding."""
    return _object(_spec(schema_cfg)["fields"])


def describe(schema_cfg, indent=""):
    """Bullet-list description of the fields (allowed values, item limits, descriptions) for the structurer prompt."""
    lines = []
    for name, f in (_spec(schema_cfg)["fields"] if indent == "" else schema_cfg).items():
        allowed = f" One of: {', '.join(f['values'])}." if f["type"] in ("enum", "multi") else f" At most {f['max_items']} items." if "max_items" in f else ""
        lines.append(f"{indent}- {name} ({f['type']}): {f.get('description', '')}{allowed}")
        if f["type"] == "list" and isinstance(f["items"], dict) and "type" not in f["items"]:
            lines += describe(f["items"], indent + "  ").splitlines()
    return "\n".join(lines)
