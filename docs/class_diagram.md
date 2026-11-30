# Class diagrams

The main classes per package and how they relate. Fields and methods are the ones other code depends on, not every attribute. For behaviour see [`architecture.md`](architecture.md) and [`sequence.md`](sequence.md).

---

## Core data model (`core/types.py`)

```mermaid
classDiagram
    class Dataset {
        graph: DatasetGraph
        corpora: dict
        metadata: DataFrame
        views
    }
    class DatasetGraph {
        views: dict
        edges: dict
        add(src, dst, kind, a, b)
        neighbours(item_id, src, dst, kind)
        to_jsonl(path)
        from_jsonl(views, path)
    }
    class View {
        name: str
        modality: str
        granularity: str
        id_col
        uri_col
        uri_template
        generated: bool
        parts: list
    }
    class Corpus {
        view: View
        ids
        meta: DataFrame
        get(item_id)
        filter(spec)
        restrict(ids)
        to_jsonl(path)
    }
    class Item {
        item_id: str
        granularity: str
        t_start
        t_end
        parent_id
        sources: dict
        meta: dict
    }
    class SensorRef {
        modality: str
        uri: str
        sensor
        fmt
        t_start
        t_end
    }
    class Query {
        query_id: str
        view: str
        content
        meta: dict
    }
    class QuerySet {
        to_jsonl(path)
        from_jsonl(path)
    }
    class Qrels {
        spans
        total_relevant(qid)
        base_rate(qid, n_items)
        lift(graph, src, dst, kind)
        to_tsv(path)
        from_tsv(path)
    }
    class Run {
        lift(graph, src, dst, kind)
        to_trec(path, tag)
        from_trec(path)
    }
    Dataset *-- DatasetGraph
    Dataset *-- Corpus
    DatasetGraph o-- View
    Corpus --> View
    Corpus *-- Item
    Item *-- SensorRef
    QuerySet *-- Query
```

`QuerySet` is a `list`; `Qrels` and `Run` are `dict`s keyed by query id.

---

## Tasks, retrievers, evaluators (`core/tasks.py`, `core/retrieval.py`, `core/evaluation.py`, `core/decompose.py`)

```mermaid
classDiagram
    class TaskContext {
        dataset: Dataset
        model_cfg
        store: VectorStore
        faiss_cfg
        encoder(modality)
        index(view, overrides)
        source_index(spec, corpus, templated)
        decomposer()
        collection(view)
    }
    class RetrievalTask {
        name
        spec
        run(ctx) dict
    }
    class ClassificationTask {
        run(ctx) dict
    }
    class NeighbourhoodTask {
        run(ctx) dict
    }
    class DenseRetriever {
        retrieve(queries, k) Run, knn
    }
    class DecomposedRetriever {
        combine: min or product
        retrieve(queries, k) Run, knn, clauses
    }
    class PriorRetriever {
        retrieve(queries, k) Run
    }
    class QueryDecomposer {
        cache_path
        __call__(texts) clauses
    }
    class RetrievalEvaluator {
        k
        deep_k
        recall_target
        evaluate(queries, run, qrels, n_items)
    }
    class ClassificationEvaluator {
        evaluate(predictions, truth)
    }
    class MissingEncoder
    RetrievalTask --> TaskContext
    ClassificationTask --> TaskContext
    NeighbourhoodTask --> TaskContext
    RetrievalTask --> DenseRetriever
    RetrievalTask --> DecomposedRetriever
    RetrievalTask --> PriorRetriever
    RetrievalTask --> RetrievalEvaluator
    ClassificationTask --> ClassificationEvaluator
    DecomposedRetriever --> QueryDecomposer
    TaskContext ..> MissingEncoder : raises
```

Tasks are registered in `TASKS` by `@register_task("<type>")` and built by `build_task(name, spec)`.

---

## Embeddings (`encoders/`, `storage/`, `similarity/`)

```mermaid
classDiagram
    class BaseEncoder {
        modalities
        embedding_dim
        load_model(kwargs)
        encode_txt(texts) ndarray
        encode_img(batch) ndarray
        encode(modality, data) ndarray
    }
    class ClipEncoder
    class SigLipEncoder
    class DinoEncoder
    class DinoClipImageEncoder
    class HFEncoder
    class STEncoder
    class CosmosEmbedEncoder {
        encode(video, clips)
    }
    class RandomEncoder
    BaseEncoder <|-- ClipEncoder
    BaseEncoder <|-- SigLipEncoder
    BaseEncoder <|-- DinoEncoder
    BaseEncoder <|-- DinoClipImageEncoder
    BaseEncoder <|-- HFEncoder
    BaseEncoder <|-- STEncoder
    BaseEncoder <|-- CosmosEmbedEncoder
    BaseEncoder <|-- RandomEncoder

    class VectorStore {
        create_collection(name, dim)
        exists(name)
        upsert(name, ids, vectors, payloads)
        scroll(name)
        count(name)
        vector_dim(name)
    }
    class NpyVectorStore
    class QdrantVectorStore
    VectorStore <|-- NpyVectorStore
    VectorStore <|-- QdrantVectorStore

    class QdrantEmbeddingSource {
        iter_batches()
        embedding_dim()
    }
    class FaissBackend {
        index
        dataset_id_buffer
        path_buffer
        fit(batches)
        search(queries, vectors, k)
        neighborhood()
        clone()
    }
    QdrantEmbeddingSource --> VectorStore
    FaissBackend ..> QdrantEmbeddingSource : fit from
```

`SigLiPEncoderBase` subclasses `SigLipEncoder`. `QdrantEmbeddingSource` reads from any `VectorStore`, not only Qdrant.

---

## Neighbourhood analyzers (`similarity/analyzers/`)

```mermaid
classDiagram
    class SimilarityAnalyzer {
        backend: FaissBackend
        output_key
        run(config) dict
    }
    SimilarityAnalyzer <|-- FaissGenericAnalyzer
    SimilarityAnalyzer <|-- DuplicateAnalyzer
    SimilarityAnalyzer <|-- DuplicateGroupAnalyzer
    SimilarityAnalyzer <|-- HubnessAnalyzer
    SimilarityAnalyzer <|-- SimilarityMetricsAnalyzer
    SimilarityAnalyzer <|-- StructuralInsightsAnalyzer
```

---

## Inference and annotation (`inference/`, `annotation/`)

```mermaid
classDiagram
    class VLM {
        latency_ms: list
        generate(images, prompt, schema) list~str~
    }
    class Detector {
        latency_ms: list
        detect(images, classes) list
    }
    class OpenAICompatibleVLM {
        base_url
        model
        max_concurrency
        completion
        extra_body
    }
    class HFVLM {
        model_path
        batch_size
        max_new_tokens
    }
    class HFDetector {
        box_threshold
        text_threshold
    }
    VLM <|-- OpenAICompatibleVLM
    VLM <|-- HFVLM
    Detector <|-- HFDetector

    class PartWriter {
        path
        done: set
        write(rows)
    }
    class Deduplicator {
        threshold
        min_cadence
        __call__(chunks)
    }
    class QueryDecomposer
    QueryDecomposer --> VLM : structure()
    Deduplicator --> BaseEncoder : clip_vectors()
```

Free functions carry most of the annotation logic: `schemas.to_json_schema`, `structure.render_sources` / `structure`, `video.resample` / `windows` / `chunks` / `merge_events`, `export.export`, `envelope.read_annotations`.

---

## Results (`similarity/models.py`, `benchmark/models.py`)

```mermaid
classDiagram
    class BenchmarkRun {
        model_name
        retrieval: list
        classification: list
        bias: list
        knn: list
        analysis: dict
        latency: dict
    }
    class QueryBenchmarkResult {
        query
        query_fields
        meta_constraints
        retrieved_ids
        precision_at_k
        recall_at_k
        ndcg_at_k
        reciprocal_rank
        average_precision
        base_rate
        total_relevant
        extra: dict
    }
    class SemanticClassificationResult {
        category
        accuracy
        balanced_accuracy
        precision
        f1
        confusion_matrix
        labels
    }
    class SemanticBiasResult {
        category
        class_accuracy
        class_support
        prediction_distribution
        confusion_pairs
    }
    class QuerySearchResult {
        query_idx
        query_data
        distances
        indexes
        paths
        dataset_ids
    }
    BenchmarkRun *-- QueryBenchmarkResult
    BenchmarkRun *-- SemanticClassificationResult
    BenchmarkRun *-- SemanticBiasResult
    BenchmarkRun *-- QuerySearchResult
```
