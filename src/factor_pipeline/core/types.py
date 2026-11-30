"""Core data model: sensor references, items, views, corpora, the dataset graph, queries, relevance
judgements (qrels) and ranked runs.

Everything the benchmark evaluates is expressed with these types, so datasets, tasks and models stay
independent of each other.
"""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


@dataclass
class SensorRef:
    """Pointer to one piece of sensor data (camera image, LiDAR sweep, video): its modality and URI."""
    modality: str
    uri: str
    sensor: str | None = None
    fmt: str | None = None
    t_start: float | None = None
    t_end: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Item:
    """One retrievable unit (frame, clip, sequence, generated text) with its sensor sources, time span,
    parent and metadata.
    """
    item_id: str
    granularity: str = "frame"
    t_start: float | None = None
    t_end: float | None = None
    parent_id: str | None = None
    sources: dict[str, SensorRef] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d):
        """Rebuild an item from its JSON form, including nested sensor references."""
        return cls(**{**d, "sources": {k: SensorRef(**v) for k, v in d.get("sources", {}).items()}})

    @property
    def id(self):
        """Alias for ``item_id``."""
        return self.item_id

    @property
    def location(self):
        """URI of the item's first sensor source, or None if it has none."""
        return next(iter(self.sources.values())).uri if self.sources else None


@dataclass
class View:
    """A named way of looking at a dataset (camera frames, clips, sequences, text) with its modality, granularity and how ids and URIs are formed.
    """
    name: str
    modality: str
    granularity: str = "frame"
    id_col: str | None = None
    uri_col: str | None = None
    uri_template: str | None = None
    generated: bool = False
    parts: list[str] = field(default_factory=list)


@dataclass
class Query:
    """One benchmark query: id, the view it is expressed in (text, image, clip), its content and metadata such as the label filter it stands for.
    """
    query_id: str
    view: str
    content: Any
    meta: dict = field(default_factory=dict)


def apply_filter(df, spec):
    """Return the index labels of the rows of ``df`` that satisfy every condition in ``spec``.

    Each key is a column; a value is either a list of allowed values (set membership, also matched
    against list-valued cells) or a dict with ``min`` / ``max`` for a numeric range. A missing column
    matches nothing.
    """
    mask = np.ones(len(df), dtype=bool)
    for col, val in spec.items():
        if col not in df.columns:
            return []
        if isinstance(val, dict):
            mask &= pd.to_numeric(df[col], errors="coerce").between(val.get("min", -np.inf), val.get("max", np.inf)).to_numpy()
        else:
            vals = set(val if isinstance(val, (list, tuple)) else [val])
            if df[col].dtype == object and df[col].map(lambda v: isinstance(v, (list, tuple, set))).any():
                mask &= df[col].map(lambda v: isinstance(v, (list, tuple, set)) and bool(vals & set(v))).to_numpy()
            else:
                mask &= df[col].isin(vals).to_numpy()
    return list(df.index[mask])


class Corpus:
    """The items of one view, indexed by id, with lazy access to their metadata as a DataFrame."""

    def __init__(self, view, items):
        self.view = view
        self.items = {i.item_id: i for i in items}
        self._meta = None

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items.values())

    def __contains__(self, item_id):
        return item_id in self.items

    @property
    def ids(self):
        """Item ids in insertion order."""
        return list(self.items)

    def get(self, item_id):
        """Item by id."""
        return self.items[item_id]

    @property
    def meta(self):
        """Metadata of all items as a DataFrame indexed by item id (built on first use)."""
        if self._meta is None:
            self._meta = pd.DataFrame([i.meta for i in self.items.values()], index=self.ids)
        return self._meta

    def filter(self, spec):
        """Ids of the items whose metadata satisfies ``spec`` (see ``apply_filter``)."""
        return apply_filter(self.meta, spec)

    def restrict(self, ids):
        """A new corpus with only the given ids."""
        keep = set(ids)
        return Corpus(self.view, [i for i in self if i.item_id in keep])

    def attach_sources(self, items):
        """Merge the sensor sources of ``items`` into the matching items of this corpus."""
        for item in items:
            if item.item_id in self.items:
                self.items[item.item_id].sources.update(item.sources)

    def to_jsonl(self, path):
        """Write one JSON line per item."""
        Path(path).write_text("".join(json.dumps(asdict(i), default=str) + "\n" for i in self))

    @classmethod
    def from_jsonl(cls, view, path):
        """Read a corpus written by ``to_jsonl``."""
        return cls(view, [Item.from_dict(json.loads(line)) for line in Path(path).read_text().splitlines() if line])


class DatasetGraph:
    """Typed links between items of different views (for example frame -> sequence ``parent``, frame -> LiDAR ``aligned``, frame -> clip ``contains``). Every edge is stored in both directions.
    """

    def __init__(self, views):
        self.views = views
        self.edges = defaultdict(lambda: defaultdict(set))

    def add(self, src, dst, kind, a, b):
        """Link item ``a`` of view ``src`` to item ``b`` of view ``dst`` with relation ``kind`` (and the
        reverse).
        """
        self.edges[(src, dst, kind)][a].add(b)
        self.edges[(dst, src, kind)][b].add(a)

    def neighbours(self, item_id, src, dst, kind="aligned"):
        """Items of view ``dst`` linked to ``item_id`` of view ``src`` by relation ``kind``."""
        return self.edges[(src, dst, kind)].get(item_id, set()) if (src, dst, kind) in self.edges else set()

    def to_jsonl(self, path):
        """Write the edges, one source item per line."""
        Path(path).write_text("".join(json.dumps({"src": s, "dst": d, "kind": k, "a": a, "b": sorted(bs)}) + "\n" for (s, d, k), m in self.edges.items() for a, bs in m.items()))

    @classmethod
    def from_jsonl(cls, views, path):
        """Read a graph written by ``to_jsonl``."""
        graph = cls(views)
        for line in Path(path).read_text().splitlines():
            if line:
                e = json.loads(line)
                for b in e["b"]:
                    graph.edges[(e["src"], e["dst"], e["kind"])][e["a"]].add(b)
        return graph


@dataclass
class Dataset:
    """A prepared dataset: its metadata table, corpora per view and the graph that connects them."""
    graph: DatasetGraph
    corpora: dict[str, Corpus]
    metadata: pd.DataFrame | None = None

    @property
    def views(self):
        """View definitions, keyed by name."""
        return self.graph.views

class QuerySet(list):
    """A list of queries that can be saved to and loaded from JSON lines."""

    def to_jsonl(self, path):
        """Write one JSON line per query."""
        Path(path).write_text("".join(json.dumps(asdict(q), default=str) + "\n" for q in self))

    @classmethod
    def from_jsonl(cls, path):
        """Read queries written by ``to_jsonl``."""
        return cls(Query(**json.loads(line)) for line in Path(path).read_text().splitlines() if line)


class Qrels(dict):
    """Relevance judgements: query id -> {item id: grade}. ``spans`` optionally holds ground-truth time
    spans for moment retrieval.
    """

    def __init__(self, *args, spans=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.spans = spans or {}

    def total_relevant(self, qid):
        """Number of items with a positive grade for query ``qid``."""
        return sum(1 for g in self.get(qid, {}).values() if g > 0)

    def base_rate(self, qid, n_items):
        """Share of the corpus that is relevant: the precision a random ranking would get."""
        return self.total_relevant(qid) / n_items if n_items else 0.0

    def lift(self, graph, src_view, dst_view, kind="parent"):
        """Map judgements to a coarser view through the graph (for example frames to sequences). A parent gets the best grade of its children.
        """
        out = Qrels()
        for qid, rel in self.items():
            best = {}
            for c, g in rel.items():
                for p in graph.neighbours(c, src_view, dst_view, kind):
                    best[p] = max(best.get(p, g), g)
            out[qid] = best
        return out

    def to_tsv(self, path):
        """Write TREC-style qrels (``qid 0 item grade``)."""
        Path(path).write_text("".join(f"{qid}\t0\t{item}\t{g}\n" for qid, rel in self.items() for item, g in rel.items()))

    @classmethod
    def from_tsv(cls, path):
        """Read qrels written by ``to_tsv``."""
        qrels = cls()
        for line in Path(path).read_text().splitlines():
            if line:
                qid, _, item, g = line.split("\t")
                qrels.setdefault(qid, {})[item] = int(g)
        return qrels


class Run(dict):
    """Ranked results: query id -> [(item id, score), ...], best first."""

    def to_trec(self, path, tag):
        """Write a TREC run file tagged with ``tag``."""
        Path(path).write_text("".join(f"{qid} Q0 {item} {rank} {float(score):.6f} {tag}\n" for qid, hits in self.items() for rank, (item, score) in enumerate(hits, 1)))

    @classmethod
    def from_trec(cls, path):
        """Read a TREC run file."""
        run = cls()
        for line in Path(path).read_text().splitlines():
            if line:
                qid, _, item, _, score, _ = line.split()
                run.setdefault(qid, []).append((item, float(score)))
        return run

    def to_dict(self):
        """{qid: {item: score}} as expected by ranx."""
        return {qid: {item: float(score) for item, score in hits} for qid, hits in self.items()}

    def lift(self, graph, src_view, dst_view, kind="parent"):
        """Map a ranking to a coarser view through the graph. A parent takes the best score of its
        children; results are re-sorted.
        """
        out = Run()
        for qid, hits in self.items():
            best = {}
            for item, score in hits:
                for p in graph.neighbours(item, src_view, dst_view, kind):
                    best[p] = max(best.get(p, score), score)
            out[qid] = sorted(best.items(), key=lambda x: -x[1])
        return out
