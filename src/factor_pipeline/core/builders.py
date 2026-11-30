"""Build datasets, query sets, corpora and relevance judgements from configuration.

Tasks never construct these by hand: a task config names a query source, a corpus and a relevance rule,
and the functions here turn them into ``QuerySet``, ``Corpus`` and ``Qrels`` objects.
"""

import json
from itertools import combinations, permutations, product
from pathlib import Path
import numpy as np
import pandas as pd
from factor_pipeline.benchmark.constants import CLASSES
from factor_pipeline.benchmark.query_builder import CategoryQueryBuilderV1, SemanticQueryBuilderV1
from factor_pipeline.benchmark.templates import COUNT_NOUNS, COUNT_TEMPLATES, QUERY_TEMPLATES, default_template
from factor_pipeline.core.types import Corpus, Dataset, DatasetGraph, Item, Query, QuerySet, Qrels, SensorRef, View, apply_filter


def _val(v):
    """None for NaN, otherwise the value unchanged."""
    return None if isinstance(v, float) and np.isnan(v) else v


def _uri(row, view):
    """Sensor URI of a metadata row for ``view``: from the view's URI template, or from its URI column.
    """
    if view.uri_template:
        return view.uri_template.format(**row)
    if view.uri_col and _val(row.get(view.uri_col)) is not None:
        return str(row[view.uri_col])
    return None


def dataset_from_config(cfg, metadata=None):
    """Build a ``Dataset`` from a dataset config: read the metadata table, create one corpus per view with
    sensor sources, link views in the graph (parent, aligned) and attach clips if the config has a
    ``clips`` section. ``metadata`` overrides the table on disk.
    """
    df = metadata if metadata is not None else pd.read_csv(cfg["metadata_file"])
    id_col = cfg["id_col"]
    views = {name: View(name=name, **spec) for name, spec in cfg["views"].items()}
    graph = DatasetGraph(views)
    records = df.to_dict("records")
    corpora = {}
    clips = cfg.get("clips")
    for view in views.values():
        if view.generated or view.parts or (clips and view.name == clips["view"]):
            continue
        key = view.id_col or id_col
        items = {}
        for row in records:
            if _val(row.get(key)) is None or str(row[key]) in items:
                continue
            uri = _uri(row, view)
            sources = {view.modality: SensorRef(view.modality, uri, fmt=uri.rsplit(".", 1)[-1] if "." in uri else None)} if uri else {}
            items[str(row[key])] = Item(str(row[key]), view.granularity, sources=sources, meta=dict(row) if key == id_col else {key: row[key]})
        corpora[view.name] = Corpus(view, items.values())
    for rel in cfg.get("relations", []):
        src, dst, kind = views[rel["src"]], views[rel["dst"]], rel.get("kind", "aligned")
        src_key, dst_key = src.id_col or id_col, rel.get("key") or dst.id_col or id_col
        for row in records:
            if _val(row.get(src_key)) is None or _val(row.get(dst_key)) is None:
                continue
            a, b = str(row[src_key]), str(row[dst_key])
            graph.add(src.name, dst.name, kind, a, b)
            if kind == "parent" and src.name in corpora and a in corpora[src.name]:
                corpora[src.name].get(a).parent_id = b
    dataset = Dataset(graph, corpora, df)
    if clips:
        from factor_pipeline.core.clips import attach_clips
        attach_clips(dataset, clips)
    return dataset


def _labels(df, spec):
    """Class labels per field for a classification task: all values present in the data (``from: unique``)
    or an explicit list.
    """
    if spec["from"] == "unique":
        return {f: sorted(df[f].dropna().astype(str).unique().tolist()) for f in spec.get("fields") or CLASSES if f in df.columns}
    return {spec["field"]: [str(label) for label in spec["labels"]]}


def build_queries(spec, dataset):
    """Build the query set described by ``spec``.

    Sources (``spec['from']``): ``templates`` (one text per label value), ``phrases`` (natural phrases
    per value from ``conf/queries``; single values or composed pairs / triples built from fragments;
    ``variant`` picks the first phrase, all paraphrases, or an ensemble of every wording;
    ``include_null`` / ``null_order`` add combinations that match nothing), ``metadata_fields`` and
    ``combinations`` (generated text for label values and their combinations), ``counts`` (object-count
    queries such as "3 or more pedestrians"), ``explicit``, ``unique`` and ``csv`` (hand-written or
    listed queries with label filters), ``sample`` and ``all`` (dataset items used as queries),
    ``jsonl`` (a saved query set) and ``annotations`` (VLM captions of clips or events). Label-based
    queries carry their filter in ``meta['filter']``.
    """
    view, source = spec["view"], spec.get("from")
    df = dataset.corpora[spec["corpus"]].meta if spec.get("corpus") else dataset.metadata
    if source == "templates":
        import yaml
        texts, out = yaml.safe_load(Path(spec["path"]).read_text())["fields"], []
        for f in spec["fields"]:
            for value, text in (texts.get(f.removeprefix("vlm_").removeprefix("pose_")) or {}).items() if f in df.columns else []:
                n = len(apply_filter(df, {f: [value]}))
                if n >= spec.get("min_support", 1) or (spec.get("include_null") and n == 0):
                    out.append(Query(f"{f}={value}", view, text, {"filter": {f: [value]}, "fields": [f], "split": spec.get("split", "motion") if n else "null"}))
        return QuerySet(out)
    if source == "phrases":
        import yaml
        doc = yaml.safe_load(Path(spec["path"]).read_text())
        table, templates, out, minimum, variant = doc["fields"], doc.get("pairs", {}), [], spec.get("min_support", 1), spec.get("variant", "primary")
        fields = [f for f in spec["fields"] if f in df.columns and f in table]
        values = {f: [v for v in sorted(df[f].dropna().astype(str).unique()) if v in table[f]] for f in fields}
        # an ensemble query keeps every wording; its embedding is their mean (see encode_text)
        pick = lambda texts: texts if variant == "ensemble" else texts[0]
        frags = lambda f, v: table[f][v].get("frags") or [table[f][v]["frag"]]
        if spec.get("classes"):
            return QuerySet(Query(f"{f}={v}", view, pick(table[f][v]["phrases"]), {"field": f, "label": v, f: v}) for f in fields for v in values[f])
        if spec.get("order", 1) == 1:
            for f in fields:
                for v in values[f]:
                    if len(apply_filter(df, {f: [v]})) >= minimum:
                        meta = {"filter": {f: [v]}, "fields": [f], "split": spec.get("split", "easy"), "concept": f"{f}={v}"}
                        texts = table[f][v]["phrases"]
                        out += [Query(f"{f}={v}~{i}", view, t, meta) for i, t in enumerate(texts)] if variant == "all" else [Query(f"{f}={v}", view, pick(texts), meta)]
            return QuerySet(out)

        def composed(order, nulls_only):
            for combo in combinations(fields, order):
                template = next((templates[k] for k in ("+".join(p) for p in permutations(combo)) if k in templates), None)
                for vals in product(*(values[f] for f in combo)) if template else []:
                    flt = {f: [v] for f, v in zip(combo, vals)}
                    n = len(apply_filter(df, flt))
                    if (n >= minimum and not nulls_only) or (n == 0 and (nulls_only or spec.get("include_null"))):
                        texts = [template.format(**dict(zip(combo, fr))) for fr in product(*(frags(f, v) for f, v in zip(combo, vals)))]
                        yield Query("&".join(f"{f}={v}" for f, v in flt.items()), view, pick(texts), {"filter": flt, "fields": list(combo), "split": spec.get("split", "medium") if n else "null"})
        out = list(composed(spec.get("order", 2), False))
        if spec.get("null_order"):
            out += list(composed(spec["null_order"], True))
        return QuerySet(out)
    if source == "explicit" and isinstance(spec.get("fields"), dict):
        return QuerySet(Query(f"{f}={label}", view, text, {"field": f, "label": label}) for f, labels in spec["fields"].items() for label, text in labels.items())
    if source == "metadata_fields":
        return QuerySet(
            Query(f"{col}={val}", view, SemanticQueryBuilderV1.build({col.removeprefix("raw_"): [val]}).data, {"filter": {col: [val]}, "fields": [col], "split": spec.get("split", "easy")})
            for col in spec.get("fields") or CLASSES if col in df.columns
            for val in sorted(df[col].dropna().astype(str).unique().tolist())
        )
    if source == "combinations":
        fields, null = [f for f in spec["fields"] if f in df.columns], spec.get("include_null", False)
        pairs = []
        for pair in combinations(fields, spec.get("order", 2)):
            sizes = df.groupby(list(pair)).size()
            pairs += [(pair, vals, n) for vals, n in sizes.items() if n >= spec.get("min_support", 10)]
            pairs += [(pair, vals, 0) for vals in product(*(sorted(df[f].dropna().unique()) for f in pair)) if null and vals not in sizes.index]
        return QuerySet(
            Query("&".join(f"{f}={v}" for f, v in zip(pair, vals)), view, SemanticQueryBuilderV1.build({f.removeprefix("raw_"): [v] for f, v in zip(pair, vals)}).data, {"filter": {f: [v] for f, v in zip(pair, vals)}, "fields": list(pair), "split": spec.get("split", "medium") if n else "null"})
            for pair, vals, n in pairs
        )
    if source == "counts":
        n, null = spec.get("at_least", 3), spec.get("include_null", False)
        support = {(f, kind): len(apply_filter(df, {f: COUNT_TEMPLATES[kind][1](n)})) for f in spec["fields"] if f in df.columns for kind in spec.get("kinds", list(COUNT_TEMPLATES))}
        return QuerySet(
            Query(f"{f}:{kind}", view, COUNT_TEMPLATES[kind][0].format(one=COUNT_NOUNS[f][0], many=COUNT_NOUNS[f][1], n=n), {"filter": {f: COUNT_TEMPLATES[kind][1](n)}, "fields": [f], "split": spec.get("split", "hard") if s else "null", "kind": kind})
            for (f, kind), s in support.items()
            if s >= spec.get("min_support", 10) or (null and s == 0)
        )
    if source == "csv":
        rows, rename = pd.read_csv(spec["path"]), spec.get("filter_rename", {})
        return QuerySet(
            Query(str(r.query_id), view, r.query, {
                "category": _val(getattr(r, "category", None)),
                "query_type": _val(getattr(r, "query_type", None)),
                "difficulty": _val(getattr(r, "difficulty", None)),
                "gt_source": _val(getattr(r, "gt_source", None)),
                **({"filter": {rename.get(k, k): v for k, v in json.loads(r.meta).items()}} if isinstance(getattr(r, "meta", None), str) else {}),
            })
            for r in rows.itertuples()
        )
    if source in ("unique", "explicit"):
        return QuerySet(
            Query(f"{f}={val}", view, QUERY_TEMPLATES.get(f.removeprefix("raw_"), lambda x, f=f: default_template(f.removeprefix("raw_"), x))(CategoryQueryBuilderV1.build(val)), {"field": f, "label": val, f: val})
            for f, vals in _labels(df, spec).items() for val in vals
        )
    if source == "sample":
        ids = dataset.corpora[view].ids
        chosen = np.random.default_rng(spec.get("seed", 0)).choice(len(ids), min(spec.get("n", len(ids)), len(ids)), replace=False)
        return QuerySet(Query(ids[i], view, ids[i]) for i in sorted(chosen))
    if source == "all":
        return QuerySet(Query(i, view, i) for i in dataset.corpora[view].ids)
    if source == "jsonl":
        return QuerySet.from_jsonl(spec["path"])
    if source == "annotations":
        from factor_pipeline.annotation.envelope import chunk_outputs, read_annotations
        from factor_pipeline.annotation.export import caption_text
        level = spec.get("level", "chunks")
        rows = read_annotations(spec["path"], level, "chunk_key" if level == "chunks" else "event_key")
        outputs = chunk_outputs(spec["path"]) if level == "chunks" else {k: r.get("output") for k, r in rows.items()}
        out = []
        for key, r in rows.items():
            output = outputs.get(key)
            if output:
                members = {"members": [f"{r['video_id']}#{c}" for c in r["chunk_ids"]]} if level == "events" else {}
                out.append(Query(key, view, caption_text(output), {"video_id": r["video_id"], "t_start": r["t_start"], "t_end": r["t_end"], **members}))
        return QuerySet(out)
    raise ValueError(f"unknown query source '{source}' for view '{view}'")


def build_corpus(spec, dataset):
    """The corpus to search: an existing view by name, or a generated corpus (for example caption texts)
    described by ``spec``.
    """
    if isinstance(spec, str):
        return dataset.corpora[spec]
    view = dataset.views[spec["view"]]
    if not view.generated:
        return dataset.corpora[view.name]
    return Corpus(view, [Item(q.query_id, "generated", meta={**q.meta, "text": q.content}) for q in build_queries(spec, dataset)])


def view_name(spec):
    """View name of a source / corpus spec given either as a string or as a dict with ``view``."""
    return spec if isinstance(spec, str) else spec["view"]


def build_qrels(rel, queries, dataset, source):
    """Relevance judgements for ``queries`` over corpus ``source``.

    Rules (``rel['rule']``): ``qrels_file`` (read a TSV), ``filter`` (an item is relevant if its
    metadata satisfies the query's label filter; with ``via``, the filter is applied to frames and the
    clips containing them are relevant), ``aligned`` (items linked to the query item in the dataset
    graph, for example the matching LiDAR sweep) and ``attribute_match`` (items sharing the query item's
    value of ``field``). A query item is never relevant to itself.
    """
    rule = rel["rule"]
    if rule == "qrels_file":
        return Qrels.from_tsv(rel["path"])
    qrels, target = Qrels(), dataset.corpora[rel["corpus"]] if rel.get("corpus") else source
    for q in queries:
        if rule == "filter":
            if "filter" not in q.meta:
                continue
            if not rel.get("via") and any(f not in target.meta.columns or target.meta[f].isna().all() for f in q.meta["filter"]):
                continue
            if rel.get("via"):
                clips = {c for f in dataset.corpora[rel["via"]].filter(q.meta["filter"]) for c in dataset.graph.neighbours(f, rel["via"], rel.get("clip_view", source.view.name), rel.get("kind", "contains"))}
                ids = [i.item_id for i in source if i.item_id in clips or clips & set(i.meta.get("members") or [])]
            else:
                ids = target.filter(q.meta["filter"])
        elif rule == "aligned":
            ids = dataset.graph.neighbours(q.content, q.view, source.view.name, rel.get("kind", "aligned"))
        elif rule == "attribute_match":
            value = dataset.corpora[q.view].get(q.content).meta.get(rel["field"]) if q.view in dataset.corpora else q.meta.get(rel["field"])
            if _val(value) is None:
                continue
            ids = source.filter({rel["field"]: [value]})
        else:
            raise ValueError(f"unknown relevance rule '{rule}'")
        qrels[q.query_id] = {i: 1 for i in ids if i != q.content or q.view != source.view.name}
    return qrels
