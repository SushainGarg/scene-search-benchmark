"""LLM query decomposition: split a natural-language query into simple clauses (with negation) for the
decomposed retriever. Results are cached on disk.
"""

import json
from pathlib import Path
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.annotation.structure import structure
from factor_pipeline.profiling import timer


class QueryDecomposer:
    """Calls an LLM backend with a JSON schema to turn each query into clauses, caching results by query
    text.
    """

    def __init__(self, backend, schema_cfg, instructions, cache_path):
        self.backend, self.schema_cfg, self.instructions = backend, schema_cfg, instructions
        self.cache_path = Path(cache_path)
        rows = [json.loads(line) for line in self.cache_path.read_text().splitlines() if line] if self.cache_path.exists() else []
        self.cache = {r["query"]: r["clauses"] for r in rows}

    def __call__(self, texts):
        """Clauses for each text, decomposing only texts not yet in the cache."""
        todo = sorted({str(t) for t in texts} - set(self.cache))
        if todo:
            with timer("decompose"):
                outputs, _ = structure(self.backend, [f"Query: {t}" for t in todo], self.instructions, self.schema_cfg)
            rows = [{"query": t, "clauses": [c for c in (o or {}).get("clauses", []) if c.get("text")] or [{"text": t, "axis": "other", "negated": "no"}]} for t, o in zip(todo, outputs)]
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            self.cache.update({r["query"]: r["clauses"] for r in rows})
        return [self.cache[str(t)] for t in texts]


def build_decomposer(cfg, conf_dir):
    """Build a ``QueryDecomposer`` from ``cfg.decomposer`` (backend, schema, instructions, cache path).
    """
    d = cfg.decomposer
    merged = OmegaConf.merge(OmegaConf.masked_copy(cfg, ["site"]), {"backend": OmegaConf.load(Path(conf_dir) / "backend" / f"{d.backend}.yaml"), "schema": OmegaConf.load(Path(conf_dir) / "schema" / f"{d.schema}.yaml")})
    with timer(f"load.{merged.backend.name}"):
        backend = instantiate(merged.backend.client)
    return QueryDecomposer(backend, merged.schema, d.instructions, Path(d.cache_dir) / f"{merged.backend.name}__{merged.schema.id}@{merged.schema.version}__v{d.version}.jsonl")
