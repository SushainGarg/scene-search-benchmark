"""Benchmark task types and the context they run in.

A task is configuration (``conf/task/*.yaml``): its ``type`` selects one of the classes registered here.
``RetrievalTask`` ranks a corpus for each query and scores the ranking, ``ClassificationTask`` does
zero-shot classification with text prompts, and ``NeighbourhoodTask`` analyses the structure of an
embedding space.
"""

import json
from collections import defaultdict
from dataclasses import replace
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.benchmark.templates import PROMPT_TEMPLATES
from factor_pipeline.core.builders import _val, build_corpus, build_qrels, build_queries, view_name
from factor_pipeline.core.evaluation import ClassificationEvaluator, RetrievalEvaluator, moment_metrics
from factor_pipeline.core.retrieval import DecomposedRetriever, DenseRetriever, MissingEncoder, PriorRetriever, all_vectors, build_index, embed_queries, encode_text
from factor_pipeline.core.types import Qrels, Run
from factor_pipeline.data_adapter.qdrant_source import QdrantEmbeddingSource
from factor_pipeline.profiling import timer
from factor_pipeline.similarity.analyzers.clustering import DuplicateGroupAnalyzer
from factor_pipeline.similarity.analyzers.duplicates import DuplicateAnalyzer
from factor_pipeline.similarity.analyzers.faiss import FaissGenericAnalyzer
from factor_pipeline.similarity.analyzers.hubness import HubnessAnalyzer
from factor_pipeline.similarity.analyzers.sim_mets import SimilarityMetricsAnalyzer
from factor_pipeline.similarity.analyzers.structure import StructuralInsightsAnalyzer
from factor_pipeline.similarity.backends.faiss import FaissBackend
import logging

log = logging.getLogger(__name__)

TASKS = {}
ANALYZERS = {cls.__name__: cls for cls in (DuplicateAnalyzer, FaissGenericAnalyzer, DuplicateGroupAnalyzer, HubnessAnalyzer, SimilarityMetricsAnalyzer, StructuralInsightsAnalyzer)}


def register_task(name):
    """Class decorator that registers a task type under ``name``."""
    def decorator(cls):
        TASKS[name] = cls
        return cls
    return decorator


def collection_name(model_cfg, dataset_cfg, view):
    """Vector-store collection of a model, dataset and view: ``<model>__<dataset>__<view>``, or a legacy
    name if the dataset config asks for one.
    """
    legacy = model_cfg.get("collections", {}) if dataset_cfg.get("legacy_collections") else {}
    return legacy.get(view, f"{model_cfg.name}__{dataset_cfg.name}__{view}")


def build_task(name, spec):
    """Instantiate the task class registered for ``spec['type']``."""
    if spec["type"] not in TASKS:
        raise ValueError(f"unknown task type '{spec['type']}' for task '{name}'")
    return TASKS[spec["type"]](name, spec)


class TaskContext:
    """Everything a task needs while running for one model and dataset: the dataset, the model's encoders
    (loaded on demand), FAISS indexes built from the stored embeddings, and an optional query
    decomposer.
    """

    def __init__(self, dataset, model_cfg, store, batch_size, faiss_cfg, dataset_cfg, decomposer_factory=None):
        self.dataset = dataset
        self.decomposer_factory, self._decomposer = decomposer_factory, None
        self.dataset_cfg = dataset_cfg
        self.model_cfg = model_cfg
        self.store = store
        self.batch_size = batch_size
        self.faiss_cfg = faiss_cfg
        self._encoders = {}
        self._indexes = {}

    def encoder(self, modality):
        """The model's encoder for ``modality`` (text, camera, video), loaded once. Raises
        ``MissingEncoder`` if the model has none.
        """
        if modality not in self.model_cfg.encoders:
            raise MissingEncoder(f"model '{self.model_cfg.name}' has no '{modality}' encoder")
        node = self.model_cfg.encoders[modality]
        key = json.dumps(OmegaConf.to_container(node, resolve=True), sort_keys=True)
        if key not in self._encoders:
            self._encoders[key] = instantiate(node)
        return self._encoders[key]

    def decomposer(self):
        """The LLM query decomposer, created on first use."""
        if self._decomposer is None:
            if self.decomposer_factory is None:
                raise MissingEncoder("no query decomposer configured")
            self._decomposer = self.decomposer_factory()
        return self._decomposer

    def collection(self, view):
        """Collection name for ``view`` with this model and dataset."""
        return collection_name(self.model_cfg, self.dataset_cfg, view)

    def index(self, view, **overrides):
        """FAISS index over the stored embeddings of ``view``, built once per set of overrides. Raises
        ``MissingEncoder`` if the collection is missing or empty.
        """
        key = (view, json.dumps(overrides, sort_keys=True))
        if key not in self._indexes:
            if not self.store.exists(self.collection(view)) or not self.store.count(self.collection(view)):
                raise MissingEncoder(f"no index '{self.collection(view)}' (missing or empty) for view '{view}' and model '{self.model_cfg.name}'")
            source = QdrantEmbeddingSource(store=self.store, collection=self.collection(view), batch_size=self.batch_size)
            backend = FaissBackend(embedding_dim=source.embedding_dim(), **{**self.faiss_cfg, **overrides})
            backend.fit(source.iter_batches())
            self._indexes[key] = backend
        return self._indexes[key]

    def source_index(self, spec, corpus, templated):
        """Index for the task's source: the stored collection for a dataset view, or vectors encoded on the
        fly for a generated corpus.
        """
        name = view_name(spec)
        if name in self.dataset.corpora:
            return self.index(name)
        view = self.dataset.views[name]
        texts = [item.meta["text"] for item in corpus]
        vectors = encode_text(self.encoder("text"), texts, templated) if view.modality == "text" else self.encoder(view.modality).encode(view.modality, texts)
        return build_index(vectors, corpus.ids, texts, self.faiss_cfg)


@register_task("retrieval")
class RetrievalTask:
    """Ranked retrieval: queries (text, image or clip) against a corpus, scored with ranking, set and
    abstention metrics.

    Options in the task spec include ``condense`` (judge each query only on items whose queried labels
    are known), ``group_by`` (lift frames to sequences), ``deep_k`` and full-depth expansion for set
    metrics, ``prior`` (a label-frequency baseline), ``retriever: decomposed`` (LLM clauses), and
    ``prompt_sensitivity``.
    """

    def __init__(self, name, spec):
        self.name = name
        self.spec = spec

    def run(self, ctx):
        """Run the task for the model in ``ctx`` and return per-query results, analysis (prior, prompt
        sensitivity, decomposition) and latency.
        """
        templated = self.spec.get("templated", True)
        k, eval_k, deep_k, group = self.spec.get("k", 16), self.spec.get("eval_k", 8), self.spec.get("deep_k") or 0, self.spec.get("group_by")
        src = view_name(self.spec["source"])
        with timer(f"{self.name}.queries"):
            source = build_corpus(self.spec["source"], ctx.dataset)
            queries = build_queries(self.spec["query"], ctx.dataset)
        unit = ctx.dataset.corpora.get(group or src, source)
        keep = set(unit.filter(self.spec["restrict"])) if self.spec.get("restrict") else set(unit.ids) if self.spec["relevance"].get("corpus") else None
        lifted = (lambda r: r.lift(ctx.dataset.graph, src, group, self.spec.get("group_kind", "parent"))) if group else (lambda r: r)
        restrict = (lambda r: Run({q: [h for h in v if h[0] in keep] for q, v in r.items()}) if isinstance(r, Run) else Qrels({q: {d: g for d, g in v.items() if d in keep} for q, v in r.items()})) if keep is not None else (lambda r: r)
        # condense: judge each query only on items whose queried labels are known, and drop the rest from its ranking
        known, fields_of = {}, {q.query_id: tuple(sorted(q.meta.get("filter", {}))) for q in queries}
        if self.spec.get("condense") and not group:
            meta = source.meta
            for f in set(fields_of.values()):
                known[f] = set(meta.index[meta[list(f)].notna().all(axis=1)]) if f and all(c in meta.columns for c in f) else set(meta.index)
        condense = (lambda r: Run({q: [h for h in v if h[0] in known[fields_of[q]]] for q, v in r.items()}) if isinstance(r, Run) else r) if known else (lambda r: r)
        lift = lambda r: restrict(lifted(condense(r)))
        index = ctx.source_index(self.spec["source"], source, templated)
        with timer(f"{self.name}.retrieve"):
            decomposed = self.spec.get("retriever") == "decomposed"
            retriever = DecomposedRetriever(index, ctx.decomposer(), ctx, templated, self.spec.get("combine", "min")) if decomposed else DenseRetriever(index, src, ctx, templated)
            run, knn, *clauses = retriever.retrieve(queries, max(k, deep_k))
            run = lift(run)
        with timer(f"{self.name}.qrels"):
            qrels = build_qrels(self.spec["relevance"], queries, ctx.dataset, source)
            qrels = restrict(qrels) if self.spec["relevance"].get("corpus") else lift(qrels)
        n_items = len(keep) if keep is not None else len(ctx.dataset.corpora[group]) if group else len(source)
        n_items = {q: len(known[f]) for q, f in fields_of.items()} if known else n_items
        depth = min(len(source), index.index.ntotal) - int(bool(queries) and queries[0].view == src)
        full = lambda r: lambda qids: lift(r.retrieve([q for q in queries if q.query_id in set(qids)], depth)[0])
        with timer(f"{self.name}.evaluate"):
            retrieval = RetrievalEvaluator(eval_k, deep_k).evaluate(queries, run, qrels, n_items, full(retriever))
        if self.spec.get("moment"):
            moments = moment_metrics(run, qrels, unit)
            for q, r in zip([q for q in queries if q.query_id in qrels], retrieval):
                r.extra |= moments.get(q.query_id, {})
        if deep_k > k:
            knn = [replace(r, distances=r.distances[:k], indexes=r.indexes[:k], paths=r.paths[:k], dataset_ids=r.dataset_ids[:k]) for r in knn]
        out = {"retrieval": retrieval, "knn": knn, "queries": queries, "qrels": qrels, "run": run, "analysis": {"decomposition": clauses[0]} if clauses else {}}
        if self.spec.get("prior", True) and any("filter" in q.meta for q in queries) and not self.spec["relevance"].get("via"):
            with timer(f"{self.name}.prior"):
                prior = PriorRetriever(source)
                out["analysis"]["prior"] = RetrievalEvaluator(eval_k, deep_k).evaluate(queries, lift(prior.retrieve(queries, max(k, deep_k))), qrels, n_items, lambda qids: lift(prior.retrieve([q for q in queries if q.query_id in set(qids)], len(source))))
        if self.spec.get("prompt_sensitivity") and templated:
            with timer(f"{self.name}.prompt_sensitivity"):
                per = {t: float(np.mean([r.average_precision for r in RetrievalEvaluator(eval_k).evaluate(queries, lift(DenseRetriever(index, src, ctx, [t]).retrieve(queries, max(k, deep_k))[0]), qrels, n_items)])) for t in PROMPT_TEMPLATES}
            out["analysis"]["prompt_sensitivity"] = {"map": per, "std": float(np.std(list(per.values())))}
        return out


@register_task("classification")
class ClassificationTask:
    """Zero-shot classification: assign every item to the nearest class prompt per field. With
    ``calibrate``, each class text's mean similarity over the corpus is subtracted first, so a text that
    is close to every image does not absorb the predictions.
    """

    def __init__(self, name, spec):
        self.name = name
        self.spec = spec

    def run(self, ctx):
        """Classify every item of the source corpus for each field and return classification and bias
        results.
        """
        source_name = view_name(self.spec["source"])
        source = build_corpus(self.spec["source"], ctx.dataset)
        classes = build_queries(self.spec["classes"], ctx.dataset)
        index = ctx.index(source_name)
        items, vectors = index.dataset_id_buffer, index._normalise(all_vectors(index))
        by_field = defaultdict(list)
        for q in classes:
            by_field[q.meta.get("field") or self.spec["classes"]["field"]].append(q)
        for field in [f for f, qs in by_field.items() if len(qs) < 2]:
            log.warning(f"[SKIP] zero-shot field '{field}': fewer than two classes in this dataset")
            del by_field[field]
        predictions, truth = {}, {}
        for field, qs in by_field.items():
            labels = [q.meta.get("label") or str(ctx.dataset.corpora[q.view].get(q.content).meta.get(field)) for q in qs]
            class_vectors = embed_queries(qs, ctx, self.spec.get("templated", True))
            if self.spec.get("calibrate"):
                class_vectors = np.asarray(class_vectors, dtype=np.float32)
                scores = vectors @ (class_vectors / np.linalg.norm(class_vectors, axis=1, keepdims=True)).T
                nearest = (scores - scores.mean(axis=0)).argmax(axis=1)[:, None]
            else:
                _, nearest = build_index(class_vectors, labels, labels, ctx.faiss_cfg).index.search(vectors, 1)
            predictions[field] = [(item, labels[n[0]]) for item, n in zip(items, nearest)]
            truth[field] = {i.item_id: str(i.meta[field]) for i in source if _val(i.meta.get(field)) is not None}
        classification, bias = ClassificationEvaluator().evaluate({f: p for f, p in predictions.items() if truth[f]}, truth)
        return {"classification": classification, "bias": bias, "queries": classes}


@register_task("neighbourhood")
class NeighbourhoodTask:
    """Structure of an embedding space without queries: neighbourhood statistics, hubness, duplicates and
    clustering.
    """

    def __init__(self, name, spec):
        self.name = name
        self.spec = spec

    def run(self, ctx):
        """Compute the configured structure analyses on the source index."""
        index = ctx.index(view_name(self.spec["source"]), **self.spec.get("faiss", {}))
        state = {"nn": index.neighborhood()}
        analysis = {}
        for name, cfg in self.spec.get("analyzers", {}).items():
            cfg = dict(cfg or {})
            init, expand, inputs = cfg.pop("init", {}), cfg.pop("expand", False), cfg.pop("inputs", [])
            analyzer = ANALYZERS[name](index, **init)
            output = analyzer.run({**state, **{k: analysis[k] for k in inputs if k in analysis}, **cfg})
            analysis[analyzer.output_key] = output
            if expand and isinstance(output, dict):
                analysis.update(output)
        return {"analysis": analysis}
