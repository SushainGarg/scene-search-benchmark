"""Run benchmark tasks for one model on one dataset and save per-benchmark results.

Tasks are grouped by benchmark; each group's results go to ``<results_root>/<group>_benchmark/`` as a
pickle, a JSON summary, TREC runs and the query / qrels files. With ``-m model=a,b`` Hydra runs one model
after another, and the analytics callback rebuilds the leaderboard at the end.

Usage: ``python experiments/run.py -m dataset=bdd100k model=clip_b32,siglip2_base
'task=[easy_v2,medium_v2]'``
"""

import json
import pickle
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf
from factor_pipeline.benchmark.models import BenchmarkRun
from factor_pipeline.core.builders import build_queries, dataset_from_config
from factor_pipeline.core.decompose import build_decomposer
from factor_pipeline.core.loaders import MIRRORS
from factor_pipeline.core.retrieval import MissingEncoder
from factor_pipeline.core.tasks import TaskContext, build_task
from factor_pipeline.profiling import report, reset, timer
from factor_pipeline.similarity.analyzers.structure import to_markdown
from factor_pipeline.visualization.similarity.structure_plots import plot_structure
from factor_pipeline.tracking import log_bias, log_classification, log_retrieval
from factor_pipeline.tracking.experiment import ExperimentTracker, track_experiment
from factor_pipeline.visualization.similarity.faiss_generic_similarity import FaissGenericSimilarityVisualiser
from factor_pipeline.visualization.similarity.faiss_query_similarity import FaissQuerySimilarityVisualiser

CONF = Path(__file__).resolve().parents[1] / "conf"


def probe_latency(cfg, ctx):
    """Time query encoding and search on a few queries, for the latency columns of the leaderboard."""
    with timer("model_load"):
        encoder = ctx.encoder("text")
    index = ctx.index(cfg.latency.view)
    queries = build_queries(OmegaConf.to_container(cfg.latency.query, resolve=True), ctx.dataset)[: cfg.latency.n_queries]
    for q in queries:
        with timer("query_end_to_end"):
            with timer("query_encode"):
                emb = encoder.encode_txt([q.content])
            with timer("query_search"):
                index.search([q.content], emb, cfg.faiss.top_k)
    return {**report(cfg.latency.warmup), "n_items": index.index.ntotal, "bytes_per_item": index.index.d * 4, "index_bytes": index.index.ntotal * index.index.d * 4}


def track(cfg, group, result, suite):
    """Log hyperparameters and summary metrics of one benchmark group to the experiment tracker (a no-op when
    tracking is disabled).
    """
    task_name = f"{cfg.model.name}_{group}_{cfg.version}_{datetime.now():%Y%m%d_%H%M%S}"
    with track_experiment(f"EmbeddingAnalysis/{cfg.model.name}", task_name, tags=[cfg.model.name, "benchmark", cfg.version, group, suite]) as tracker:
        try:
            params = OmegaConf.to_container(cfg, resolve=True)
        except Exception:
            params = OmegaConf.to_container(cfg, resolve=False)
        tracker.log_hyperparameters(params)
        if result.retrieval:
            log_retrieval(tracker, result.retrieval)
        if result.classification:
            log_classification(tracker, result.classification)
        if result.bias:
            log_bias(tracker, result.bias)
        structure = (result.analysis or {}).get("structure")
        if structure:
            tracker.log_metrics({k: v for k, v in structure["summary"].items() if v is not None}, series="Structure")
            tracker.log_text("structure_insights", "\n".join(structure["insights"]))
        tracker.log_metrics({f"{name}/{k}": v for name, d in result.latency["timings"].items() for k, v in d.items()}, series="Latency")
        tracker.log_text("hardware", json.dumps(result.latency["hardware"]))
        tracker.log_artifact("benchmark_result", result)


def save(cfg, group, result, parts, suite):
    """Write one benchmark group's results: pickle, JSON summary, query set, qrels and TREC runs."""
    out = Path(cfg.results_root) / ("" if suite == "frame" else suite) / f"{group}_benchmark"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.model.name}_{cfg.version}"
    with open(out / f"{stem}.pkl", "wb") as f:
        pickle.dump(result, f)
    (out / f"{stem}.json").write_text(json.dumps(asdict(result), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    structure = (result.analysis or {}).get("structure")
    if structure:
        (out / f"{stem}_structure.json").write_text(json.dumps({k: structure[k] for k in ("summary", "insights", "flags")}, indent=2, default=str))
        (out / f"{stem}_structure.md").write_text(to_markdown(structure, f"{cfg.model.name} / {group}"))
        plot_structure(structure, out / f"{stem}_structure")
    for name, part in parts.items():
        if "queries" in part:
            part["queries"].to_jsonl(out / f"{name}_queries.jsonl")
        if "qrels" in part:
            part["qrels"].to_tsv(out / f"{name}_qrels.tsv")
        if "run" in part:
            part["run"].to_trec(out / f"{stem}_{name}.trec", cfg.model.name)
    if cfg.visualize and result.knn:
        viz_dir = out / stem
        viz_dir.mkdir(exist_ok=True)
        FaissQuerySimilarityVisualiser({"knn": result.knn}, cfg.dataset.get("img_root"), viz_dir).plot_obj()
    if cfg.visualize and result.analysis and not result.retrieval:
        viz_dir = out / f"{stem}_analysis"
        viz_dir.mkdir(exist_ok=True)
        FaissGenericSimilarityVisualiser(result.analysis, cfg.dataset.get("img_root"), viz_dir).plot_obj()


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    """Build the dataset and model context, run every configured task, and save the results grouped by benchmark."""
    ExperimentTracker.ENABLED = cfg.site.tracking
    reset()
    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    MIRRORS[:] = dataset_cfg.get("mirrors", [])
    dataset = dataset_from_config(dataset_cfg)
    ctx = TaskContext(dataset, cfg.model, instantiate(cfg.store), cfg.data.batch_size, OmegaConf.to_container(cfg.faiss, resolve=True), cfg.dataset, lambda: build_decomposer(cfg, CONF))
    try:
        latency = probe_latency(cfg, ctx)
    except MissingEncoder as e:
        print(f"[SKIP] latency probe: {e}")
        latency = report()
    dataset_dir = Path(cfg.results_root) / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    dataset.graph.to_jsonl(dataset_dir / "graph.jsonl")
    groups, suites = defaultdict(dict), {}
    for name, spec in OmegaConf.to_container(cfg.task, resolve=True).items():
        group = spec.get("group", name)
        suites[group] = spec.get("track", "frame")
        try:
            with timer(f"task.{name}"):
                groups[group][name] = build_task(name, spec).run(ctx)
        except MissingEncoder as e:
            print(f"[SKIP] task '{name}': {e}")
    latency["pipeline"] = report()["timings"]
    latency_dir = Path(cfg.results_root) / "latency"
    latency_dir.mkdir(parents=True, exist_ok=True)
    (latency_dir / f"{cfg.model.name}_{cfg.version}.json").write_text(json.dumps(latency, indent=2))
    for group, parts in groups.items():
        merged = {k: v for part in parts.values() for k, v in part.items() if k in ("retrieval", "classification", "bias", "knn", "analysis")}
        result = BenchmarkRun(cfg.model.name, latency=latency, **merged)
        track(cfg, group, result, suites[group])
        save(cfg, group, result, parts, suites[group])


if __name__ == "__main__":
    main()
