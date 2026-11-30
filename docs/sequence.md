# Execution flows

Step-by-step sequence diagrams of what each program does, in the order of function calls. Use it with a debugger or when changing a step. File and function names are under `src/factor_pipeline/` unless they start with `experiments/`.

**Related:** [`architecture.md`](architecture.md), the README.

---

## Table of Contents

- [Prepare](#prepare)
- [Ingest frames](#ingest-frames)
- [Ingest clips](#ingest-clips)
- [Benchmark run](#benchmark-run)
- [Retrieval task in detail](#retrieval-task-in-detail)
- [Decomposed retrieval](#decomposed-retrieval)
- [Classification task](#classification-task)
- [Neighbourhood (dedup) task](#neighbourhood-dedup-task)
- [Analytics](#analytics)
- [Image annotation](#image-annotation)
- [Video annotation](#video-annotation)

---

## Prepare

```mermaid
sequenceDiagram
    participant P as experiments/prepare.py
    participant A as adapters.load(name)
    participant T as core/taxonomy.normalise
    P->>P: load conf/taxonomy/shared.yaml + <adapter>.yaml
    P->>A: adapter.params (root, version, …)
    A-->>P: raw DataFrame (item_id, split, sequence_id, files, raw fields, counts)
    P->>P: keep_present(raw, root): drop rows whose image is missing
    P->>T: normalise(raw, mapping, shared)
    T-->>P: canonical DataFrame (+ raw_* columns, derived traffic_density), coverage report
    P->>P: write metadata.csv.gz, taxonomy_report.json, prepare_latency.json
```

---

## Ingest frames

```mermaid
sequenceDiagram
    participant I as experiments/ingest.py
    participant S as store (npy / Qdrant)
    participant D as source.discovery
    participant L as source.loader
    participant E as encoders (one per model)
    loop each name in ingest_models
        I->>I: load conf/model/<name>.yaml, merge site
        I->>E: instantiate encoders[source.modality] (skip models without it)
        I->>S: create_collection(<model>__<dataset>__<view>, embedding_dim) if missing
    end
    I->>D: discover() → Items (CorpusDiscovery / filesystem / S3 listing)
    I->>L: iter_batches(ImageBatchIterator(items, batch_size))
    loop each batch (loader prefetches the next one in threads)
        L-->>I: ImageBatch(records, images)
        loop each (encoder, collection)
            I->>E: encode(modality, batch) → float32 (N, D), L2-normalised
            I->>S: upsert(collection, ids, vectors, payloads)
        end
        I->>I: print last_key=… (resume point)
    end
    I->>I: latency.json (s3_wait, encode, upsert, images/s)
```

---

## Ingest clips

```mermaid
sequenceDiagram
    participant C as experiments/ingest_clips.py
    participant B as core/builders.dataset_from_config
    participant K as core/clips.attach_clips
    participant V as annotation/video.clip_vectors
    C->>B: dataset config with clips:
    B->>K: group frames by sequence, resample to fps, windows(chunk_s, stride_s)
    K-->>B: clip Corpus (<seq>#<n>), contains + parent edges
    loop each model
        C->>C: encoder = encoders.video or encoders.camera
        C->>C: create collection <model>__<dataset>__clip
    end
    loop batches of clips
        C->>C: load + shrink member frames (thread pool, mirrors)
        C->>V: video encoder → encode("video", clips) / image encoder → mean of frame vectors
        C->>C: upsert with payload pooling, video_id, t_start, t_end
    end
```

---

## Benchmark run

```mermaid
sequenceDiagram
    participant R as experiments/run.py
    participant B as builders
    participant X as TaskContext
    participant T as Task
    participant O as tracking + files
    R->>R: ExperimentTracker.ENABLED = site.tracking; profiling.reset()
    R->>B: dataset_from_config(dataset) → Dataset (corpora, graph, clips)
    R->>X: TaskContext(dataset, model, store, faiss, decomposer factory)
    R->>X: probe_latency: text encoder, index(latency.view), n single-query searches
    R->>R: write dataset/graph.jsonl
    loop each task in cfg.task
        R->>T: build_task(name, spec).run(ctx)
        T-->>R: retrieval / classification / bias / knn / analysis / queries / qrels / run
        Note over R: MissingEncoder → [SKIP]
    end
    R->>R: latency/<model>_<version>.json (probe + per-task timers)
    loop each group
        R->>O: BenchmarkRun → ClearML (if on)
        R->>O: <group>_benchmark/: pkl, json, queries.jsonl, qrels.tsv, .trec, structure, galleries
    end
    Note over R: with -m, AnalyticsCallback.on_multirun_end → analytics.report.run_all
```

---

## Retrieval task in detail

```mermaid
sequenceDiagram
    participant T as RetrievalTask.run
    participant B as builders
    participant X as TaskContext
    participant Rt as Dense / Decomposed retriever
    participant E as RetrievalEvaluator
    T->>B: build_corpus(source) (stored corpus, or generated texts e.g. captions)
    T->>B: build_queries(query spec) → QuerySet with meta.filter / split
    T->>X: source_index: stored → collection index; generated → embed now
    T->>Rt: retrieve(queries, max(k, deep_k)) → Run, kNN (+ clauses)
    T->>T: group_by → Run.lift to parent view
    T->>B: build_qrels(relevance, queries, dataset, source) (+ lift)
    T->>E: evaluate(queries, run, qrels, n_items)
    E->>E: ranx metrics per query, base rate, top1 score, half
    E->>E: τ from half-0 answerable queries; accept, set P/R/F1
    T->>T: PriorRetriever on the same queries → analysis.prior (filter tasks without via)
    T->>T: prompt_sensitivity → rerun per template → analysis.prompt_sensitivity
```

---

## Decomposed retrieval

```mermaid
sequenceDiagram
    participant Rt as DecomposedRetriever
    participant Q as QueryDecomposer
    participant L as LLM backend (Nemotron via vLLM by default)
    participant Enc as text encoder
    Rt->>Q: decompose(query texts)
    Q->>Q: lookup cache <backend>__query_v1@1__v<version>.jsonl
    Q->>L: structure() for unseen texts with query_v1 JSON schema
    L-->>Q: {clauses: [{text, axis, negated}]} (invalid → whole query as one clause)
    Q->>Q: append to cache
    Rt->>Enc: embed every distinct clause once (templated)
    Rt->>Rt: cosine vs all corpus vectors → rank percentile per clause
    Rt->>Rt: negated → 1 − percentile; score = min (or product) over clauses
    Rt-->>Rt: top max(k, deep_k) per query → Run, kNN, clauses per query
```

---

## Classification task

```mermaid
sequenceDiagram
    participant T as ClassificationTask.run
    participant X as TaskContext
    participant E as ClassificationEvaluator
    T->>T: classes = build_queries(classes spec) (one per field value)
    T->>X: index(source view) → all item vectors
    loop each field
        T->>T: embed class prompts (templated) → in-memory index
        T->>T: nearest class for every item
        T->>T: truth = item metadata value (items with a value only)
    end
    T->>E: evaluate(predictions, truth) → SemanticClassificationResult, SemanticBiasResult
```

---

## Neighbourhood (dedup) task

```mermaid
sequenceDiagram
    participant T as NeighbourhoodTask.run
    participant X as TaskContext
    participant A as analyzers (in config order)
    T->>X: index(view, faiss overrides e.g. metric l2, top_k 11)
    T->>T: state.nn = index.neighborhood() (kNN of every item)
    loop each analyzer in spec.analyzers
        T->>A: run({nn, earlier outputs named in inputs, run config})
        A-->>T: output stored under analyzer.output_key (expand: merged into analysis)
    end
    Note over T: StructuralInsightsAnalyzer → summary, insights, flags → *_structure.json/md + plots
```

---

## Analytics

```mermaid
sequenceDiagram
    participant A as analytics.report.run_all
    participant M as retrieval / classification / bias reports
    participant L as leaderboard.build
    participant C as composite.build
    loop each *_benchmark folder
        A->>M: load_runs → per-benchmark reports and plots (only the applicable ones)
    end
    A->>L: all runs, all benchmarks
    L->>L: model rows (answerable queries) with CIs, significance, sanity + prior rows
    L->>L: abstention columns (report half), agreement matrix, base-rate buckets
    L->>C: composite_cfg
    C->>C: z-score per metric, weights = discriminative power × uniqueness (calibration half)
    C-->>L: composite section, composite.csv, composite_weights.json
    L->>L: leaderboard.md, leaderboard.csv, leaderboard_buckets.csv
```

---

## Image annotation

```mermaid
sequenceDiagram
    participant N as experiments/annotate.py
    participant W as PartWriter (part-<rank>.jsonl)
    participant V as captioners (VLMs)
    participant G as detector (optional)
    participant S as structurer (instruct LLM)
    N->>N: build backends once (cached by client config)
    N->>W: read done item ids (resume)
    N->>N: discover items, keep i % WORLD_SIZE == RANK and not done, limit
    loop batches of images
        loop each captioner, each prompt in the prompt set
            N->>V: generate(images, context + prompt) → free-form answers
        end
        N->>G: detect(images, classes) → boxes
        N->>N: render_sources: answers per captioner + boxes as text
        N->>S: structure(sources, instructions, schema) → one JSON object per image
        N->>W: write records (raw, detections, output, latency_ms, provenance)
    end
```

---

## Video annotation

```mermaid
sequenceDiagram
    participant N as experiments/annotate.py (mode=video)
    participant D as decode (PyAV file or frame sequence)
    participant K as chunks / windows
    participant U as Deduplicator (clip embedder)
    participant P as captioners + structurer
    participant M as merge_events + describe_events
    loop each video (rank-sharded, skip if events already written)
        N->>D: frames resampled to video.fps
        D->>K: 8 s windows every 4 s, frames shrunk to max_side
        loop batches of chunks
            N->>U: embed chunks, cosine to last kept chunk
            U-->>N: kept / represented_by / similarity_to_kept (min_cadence forces a keep)
            N->>P: caption + structure kept chunks (frames in order with timestamps)
            N->>N: write chunks-<rank>.jsonl
        end
        N->>M: contiguous chunks with equal merge.keys → events
        M->>P: structurer writes one record per multi-chunk event
        N->>N: write events-<rank>.jsonl
    end
```
