"""Retrievers and embedding helpers used by the tasks: dense FAISS search, LLM-decomposed soft
intersection, and a label-frequency prior.
"""

import faiss
import numpy as np
import pandas as pd
from factor_pipeline.benchmark.templates import PROMPT_TEMPLATES
from factor_pipeline.core.types import Run
from factor_pipeline.similarity.backends.faiss import FaissBackend
from factor_pipeline.similarity.models import EmbeddingBatch, QuerySearchResult


class MissingEncoder(KeyError):
    """Raised when a model lacks an encoder for a modality, or its embeddings for a view were never
    ingested. Tasks catch it and skip the model.
    """
    pass


class PriorRetriever:
    """Baseline that ignores the content and ranks items by how common their labels are (sum of log label
    frequencies for the queried fields). A split this baseline can solve is answerable from label
    statistics alone.
    """

    def __init__(self, corpus):
        self.meta = corpus.meta
        self._logp = {}

    def _field(self, f):
        """Log frequency of each item's value of field ``f`` (minus infinity where it is missing)."""
        if f not in self._logp:
            col = self.meta[f] if f in self.meta.columns else pd.Series(np.nan, index=self.meta.index)
            self._logp[f] = np.log(col.map(col.value_counts(normalize=True)).astype(float)).fillna(-np.inf)
        return self._logp[f]

    def retrieve(self, queries, k):
        """Top-``k`` items per query by summed log label frequency."""
        run = Run()
        for q in queries:
            fields = list(q.meta.get("filter", {}))
            if fields:
                run[q.query_id] = [(str(i), float(s)) for i, s in sum(self._field(f) for f in fields).nlargest(k).items()]
        return run


def encode_templated(encoder, phrases, templates=PROMPT_TEMPLATES):
    """Average text embedding of each phrase over several prompt templates ("a photo of {}", ...)."""
    return np.mean([encoder.encode_txt([t.format(p) for p in phrases]) for t in templates], axis=0)


def encode_text(encoder, texts, templated):
    """Embed query texts.

    A query given as a list of wordings is embedded as the normalised mean of its wordings (prompt
    ensembling). ``templated`` is False (plain), True (default templates) or a list of templates.
    """
    if any(isinstance(t, (list, tuple)) for t in texts):
        groups = [list(t) if isinstance(t, (list, tuple)) else [t] for t in texts]
        flat, bounds = np.asarray(encode_text(encoder, [p for g in groups for p in g], templated), dtype=np.float32), np.cumsum([0] + [len(g) for g in groups])
        means = np.stack([flat[a:b].mean(axis=0) for a, b in zip(bounds[:-1], bounds[1:])])
        return means / np.linalg.norm(means, axis=1, keepdims=True)
    if not templated:
        return encoder.encode_txt(texts)
    return encode_templated(encoder, texts, templated) if isinstance(templated, list) else encode_templated(encoder, texts)


def item_vectors(index, ids):
    """Stored vectors of the given ids from a FAISS index. Raises if any id is not indexed."""
    if hasattr(index.index, "make_direct_map"):
        index.index.make_direct_map()
    pos = {d: i for i, d in enumerate(index.dataset_id_buffer)}
    missing = [i for i in ids if i not in pos]
    if missing:
        raise KeyError(f"{len(missing)} query items are not in the index, e.g. {missing[:3]}")
    return np.vstack([index.index.reconstruct(pos[i]) for i in ids])


def all_vectors(index):
    """Every vector in a FAISS index, in index order."""
    return index.index.reconstruct_n(0, index.index.ntotal)


def build_index(vectors, ids, locations, faiss_cfg):
    """FAISS index over ``vectors`` with their ids and locations."""
    backend = FaissBackend(embedding_dim=vectors.shape[1], **faiss_cfg)
    backend.fit(EmbeddingBatch(vectors=vectors, locations=list(locations), dataset_ids=list(ids)))
    return backend


def embed_queries(queries, ctx, templated):
    """Embed a list of queries according to their view: text with the text encoder, dataset items by
    looking up their stored vectors, anything else with the matching encoder.
    """
    view = ctx.dataset.views[queries[0].view]
    if view.modality == "text":
        return encode_text(ctx.encoder("text"), [q.content for q in queries], templated)
    if view.name in ctx.dataset.corpora:
        return item_vectors(ctx.index(view.name), [q.content for q in queries])
    return ctx.encoder(view.modality).encode(view.modality, [q.content for q in queries])


class DecomposedRetriever:
    """Soft-intersection retrieval with LLM clauses.

    Each query is split into clauses; every clause ranks the whole corpus and its scores are turned into
    percentiles (inverted for negated clauses). An item's score is the minimum (or product) over
    clauses, so it must satisfy all of them.
    """

    def __init__(self, index, decomposer, ctx, templated=True, combine="min"):
        self.index, self.decomposer, self.ctx, self.templated, self.combine = index, decomposer, ctx, templated, combine

    def retrieve(self, queries, k):
        """Run, neighbour results and the clauses used, for each query."""
        if not queries:
            return Run(), [], {}
        clauses = self.decomposer([q.content for q in queries])
        texts = sorted({c["text"] for cs in clauses for c in cs})
        qv = np.asarray(encode_text(self.ctx.encoder("text"), texts, self.templated), dtype=np.float32)
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)
        vectors = np.asarray(all_vectors(self.index), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        n = len(vectors)
        # rank percentile of every item for each clause (0 = least similar, 1 = most similar)
        pct = {t: (np.argsort(np.argsort(vectors @ v)) / max(n - 1, 1)).astype(np.float32) for t, v in zip(texts, qv)}
        pos = {t: i for i, t in enumerate(texts)}
        ids, paths = self.index.dataset_id_buffer, self.index.path_buffer
        run, knn = Run(), []
        for i, (q, cs) in enumerate(zip(queries, clauses)):
            parts = np.stack([1.0 - pct[c["text"]] if c.get("negated") == "yes" else pct[c["text"]] for c in cs])
            score = parts.min(axis=0) if self.combine == "min" else parts.prod(axis=0)
            top = np.argsort(-score)[:k]
            run[q.query_id] = [(ids[j], float(score[j])) for j in top]
            knn.append(QuerySearchResult(query_idx=i, query_data=q.content, query_embeddings=qv[[pos[c["text"]] for c in cs]].mean(axis=0), distances=score[top], indexes=top, paths=[paths[j] for j in top], dataset_ids=[ids[j] for j in top]))
        return run, knn, {q.query_id: cs for q, cs in zip(queries, clauses)}


class DenseRetriever:
    """Nearest-neighbour search of query embeddings in a FAISS index. With ``exclude_self``, an item used
    as its own query is removed from its results.
    """

    def __init__(self, index, source_view, ctx, templated=True, exclude_self=True):
        self.index = index
        self.source_view = source_view
        self.ctx = ctx
        self.templated = templated
        self.exclude_self = exclude_self

    def retrieve(self, queries, k):
        """Top-``k`` (id, score) per query, plus the raw neighbour results. Scores are similarities (L2
        distances are negated).
        """
        if not queries:
            return Run(), []
        same_view = self.exclude_self and queries[0].view == self.source_view
        sign = -1.0 if self.index.metric == faiss.METRIC_L2 else 1.0
        knn = self.index.search([q.content for q in queries], embed_queries(queries, self.ctx, self.templated), k + int(same_view))
        run = Run()
        for q, r in zip(queries, knn):
            run[q.query_id] = [(d, sign * float(s)) for d, s in zip(r.dataset_ids, r.distances) if not (same_view and d == q.content)][:k]
        return run, knn
