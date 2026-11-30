"""Semantic-axis analysis of stored frame embeddings for one dataset.

For each model: fit every decomposition on train items and score its axes on test items, analyse why
each text query succeeds or fails, ablate concept directions, and score 2-D neighbourhood embeddings.
The ``shared`` stage adds CKA between models and dataset-identity vs label decodability across datasets.
Outputs CSV tables under ``out_dir`` (see ``docs/axes.md``).

Usage: ``python experiments/axes.py dataset=bdd100k 'models=[clip_b32]'
'stages=[methods,failure,structure]'``
"""

import json
import time
from itertools import combinations
from pathlib import Path
import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from factor_pipeline.axes import failure
from factor_pipeline.axes.data import aligned, attributes, dataset_config, filter_labels, load_vectors, model_config, normalize, split, supported, to_numpy
from factor_pipeline.axes.methods import build
from factor_pipeline.axes.metrics import auroc_matrix, axes_needed, compactness, linear_cka, name_axes, probe_auroc, purity, query_ap, r2, silhouettes, sparsity, stability, structure
from factor_pipeline.core.builders import build_queries, dataset_from_config
from factor_pipeline.core.retrieval import encode_text
from factor_pipeline.core.tasks import collection_name

CONF = Path(__file__).resolve().parents[1] / "conf"


def texts(enc, items, templated, chunk=32):
    """Normalised text vectors for ``items``, encoded in chunks (a list item is an ensemble of wordings).
    """
    return normalize(np.vstack([to_numpy(encode_text(enc, items[i:i + chunk], templated)) for i in range(0, len(items), chunk)])) if items else None


def method_rows(name, mcfg, spec, cfg, Xtr, Ytr, Xte, Yte, info, concepts, words, probes, preservation):
    """Fit one decomposition and score it: a summary row, one row per attribute (best single axis,
    compactness curve) and one row per axis (name, top attributes, purity). None if the method cannot
    run for this model.
    """
    make = lambda: build(spec, cfg.methods[spec], cfg.seed, concepts, words)
    m = make()
    if m is None:
        return None
    n = min(cfg.sample.code_train, len(Xtr))
    start = time.time()
    m.fit(Xtr, Ytr)
    fit_s = time.time() - start
    Zte, Ztr = m.transform(Xte), m.transform(Xtr[:n])
    A, Atr = auroc_matrix(Zte, Yte), auroc_matrix(Ztr, Ytr.iloc[:n])
    curves = compactness(Ztr, Ytr.iloc[:n], Zte, Yte, Atr, list(cfg.compactness))
    labels = m.words if m.named else name_axes(m.components, concepts, words)
    gap = np.nan_to_num(np.abs(A - 0.5))
    attr_rows = []
    for j, c in enumerate(Yte.columns):
        b = int(np.argmax(gap[:, j]))
        attr_rows.append({"model": name, "method": spec, "attribute": c, "group": info[c]["group"], "field": info[c]["field"], "positives_test": int((Yte[c] == 1).sum()),
                          "probe_auroc": probes[c], "best_axis": b, "best_axis_auroc": 0.5 + gap[b, j], "best_axis_sign": float(np.sign(A[b, j] - 0.5)), "best_axis_name": labels[b],
                          **{f"auroc@{s}": v for s, v in curves[c].items()}, "axes_for_90": axes_needed(curves[c], 0.5 + 0.9 * (probes[c] - 0.5))})
    pur = purity(A)
    axis_rows = [{"model": name, "method": spec, "axis": i, "name": labels[i], "top_attributes": ", ".join(f"{Yte.columns[j]} {A[i, j]:.2f}" for j in np.argsort(-gap[i])[:3]),
                  "max_auroc_gap": float(gap[i].max()), "purity": float(pur[i]), "active_rate": float((np.abs(Zte[:, i]) > 1e-6).mean())} for i in range(Zte.shape[1])]
    best = pd.DataFrame(attr_rows).set_index("attribute")["best_axis_auroc"]
    groups = pd.Series({c: info[c]["group"] for c in Yte.columns})
    Xh = m.inverse(Zte)
    pres = np.nan
    if Xh is not None and preservation:
        qv, labs = preservation
        pres = float(np.nanmean(query_ap(normalize(Xh), qv, labs)) / max(np.nanmean(query_ap(Xte, qv, labs)), 1e-12))
    row = {"model": name, "method": spec, "k": Zte.shape[1], "coverage": float((best >= cfg.coverage_auroc).mean()),
           **{f"coverage_{g}": float((best[groups == g] >= cfg.coverage_auroc).mean()) for g in groups.unique()},
           "purity": float(np.nanmean(pur)), "active_fraction": sparsity(Zte), "r2": r2(Xte, Xh), "retrieval_preservation": pres,
           "stability": stability(make, Xtr, cfg.stability.refits, cfg.seed) if spec in cfg.stability.methods else np.nan, "fit_s": fit_s,
           "dead_latents": getattr(m, "dead", np.nan), "splice_alpha": getattr(m, "alpha", np.nan) if spec == "splice" else np.nan,
           "explained_variance": float(m.explained.sum()) if hasattr(m, "explained") else np.nan}
    return row, attr_rows, axis_rows


def pooled(cfg, store):
    """Across datasets: silhouette and probe balanced accuracy for dataset identity against a shared label
    field, per model.
    """
    rows, rng = [], np.random.default_rng(cfg.seed)
    field = cfg.pooled.field
    for name in cfg.models:
        mcfg = model_config(cfg, name, CONF / "model")
        X, dl, fl = [], [], []
        for d in cfg.pooled.datasets:
            dc = dataset_config(cfg, d, CONF / "dataset")
            coll = collection_name(mcfg, dc, cfg.view)
            if not store.exists(coll):
                continue
            ids, V = load_vectors(store, coll)
            meta = pd.read_csv(dc.metadata_file, low_memory=False)
            meta = meta.assign(**{dc.id_col: meta[dc.id_col].astype(str)}).set_index(dc.id_col)
            pick = np.sort(rng.choice(len(ids), min(cfg.pooled.n, len(ids)), replace=False))
            X.append(V[pick])
            dl += [d] * len(pick)
            fl += list(meta[field].reindex(ids[pick])) if field in meta.columns else [np.nan] * len(pick)
        if len(X) < 2:
            continue
        X, dl, fl = np.vstack(X), pd.Series(dl), pd.Series(fl)
        row = {"model": mcfg.name, "datasets": "+".join(dl.unique()), **silhouettes(X, None, {"dataset": dl, field: fl})}
        for label, y in (("dataset", dl), (field, fl)):
            m = y.notna().to_numpy()
            if y[m].nunique() > 1:
                pred = cross_val_predict(LogisticRegression(class_weight="balanced", max_iter=1000), X[m], y[m].astype(str), cv=StratifiedKFold(5, shuffle=True, random_state=cfg.seed))
                row[f"probe_bacc:{label}"] = float(balanced_accuracy_score(y[m].astype(str), pred))
        rows.append(row)
    return pd.DataFrame(rows)


@hydra.main(version_base=None, config_path="../conf", config_name="axes")
def main(cfg):
    """Run the configured stages for every model and write the tables."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = instantiate(cfg.store)
    dcfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    if dcfg.get("clips"):
        dcfg["clips"] = {k: v for k, v in dcfg["clips"].items() if k != "labels"}
    dataset = dataset_from_config(dcfg)
    meta = dataset.metadata.assign(**{dcfg["id_col"]: dataset.metadata[dcfg["id_col"]].astype(str)}).set_index(dcfg["id_col"])
    train_ids, test_ids = split(meta, cfg.sample, cfg.seed)
    Y, info = attributes(meta, cfg.attributes)
    Y = Y[supported(Y, [train_ids, test_ids], cfg.attributes.min_support)]
    words = [w.strip() for w in Path(cfg.concepts).read_text().splitlines() if w.strip() and not w.startswith("#")]
    specs = {t: OmegaConf.to_container(OmegaConf.load(CONF / "task" / f"{t}.yaml")[t], resolve=True) for t in cfg.failure.tasks if (CONF / "task" / f"{t}.yaml").exists()}
    qsets = {t: [q for q in build_queries(s["query"], dataset) if q.meta.get("filter")] for t, s in specs.items()}
    print({"train": len(train_ids), "test": len(test_ids), "attributes": list(Y.columns), "queries": {t: len(q) for t, q in qsets.items()}})
    tables = {k: [] for k in ("methods", "attributes", "axes", "queries", "ablation", "structure")}
    tests = {}
    for name in cfg.models:
        mcfg = model_config(cfg, name, CONF / "model")
        coll = collection_name(mcfg, cfg.dataset, cfg.view)
        if not store.exists(coll):
            print(f"[SKIP] {name}: no collection {coll}")
            continue
        ids, X = load_vectors(store, coll)
        tr, Xtr = aligned(ids, X, train_ids)
        te, Xte = aligned(ids, X, test_ids)
        Ytr, Yte, mtr, mte = Y.loc[tr], Y.loc[te], meta.loc[tr], meta.loc[te]
        if "shared" in cfg.stages:
            tests[mcfg.name] = pd.DataFrame(Xte, index=te)
        if not {"methods", "failure", "structure"} & set(cfg.stages):
            continue
        enc = instantiate(mcfg.encoders.text) if "text" in mcfg.encoders and {"methods", "failure"} & set(cfg.stages) else None
        concepts = texts(enc, words, True) if enc is not None else None
        qv = {t: texts(enc, [q.content for q in qs], specs[t].get("templated", True)) for t, qs in qsets.items()} if enc is not None else {}
        del enc
        torch.cuda.empty_cache()
        print(f"[{mcfg.name}] train {len(tr)} test {len(te)} dim {X.shape[1]}")
        probes = {c: probe_auroc(Xtr, Ytr[c], Xte, Yte[c])[0] for c in Y.columns} if "methods" in cfg.stages else {}
        pt = cfg.preservation_task
        preservation = (qv[pt], [filter_labels(mte, q.meta["filter"]) for q in qsets[pt]]) if qv.get(pt) is not None else None
        for spec in cfg.methods if "methods" in cfg.stages else []:
            if cfg.methods[spec] is None:
                continue
            try:
                res = method_rows(mcfg.name, mcfg, spec, cfg, Xtr, Ytr, Xte, Yte, info, concepts, words, probes, preservation)
            except Exception as e:
                print(f"[FAIL] {mcfg.name} {spec}: {e!r}")
                continue
            if res:
                tables["methods"].append(res[0])
                tables["attributes"] += res[1]
                tables["axes"] += res[2]
                print(f"  {spec}: coverage {res[0]['coverage']:.2f} purity {res[0]['purity']:.2f} r2 {res[0]['r2']:.2f} ({res[0]['fit_s']:.0f}s)")
        for t, qs in qsets.items() if "failure" in cfg.stages else []:
            if qv.get(t) is None:
                continue
            try:
                df, kept = failure.queries(mcfg.name, t, qs, qv[t], Xtr, mtr, Xte, mte, cfg.failure)
                tables["queries"].append(df)
                if t in cfg.failure.ablate_tasks and kept:
                    tables["ablation"].append(failure.ablation(mcfg.name, kept, Xtr, Ytr, Xte, info))
            except Exception as e:
                print(f"[FAIL] {mcfg.name} failure/{t}: {e!r}")
        if cfg.structure.methods and "structure" in cfg.stages:
            n = min(cfg.sample.structure, len(te))
            labels = {f: mte[f].iloc[:n] for f in cfg.attributes.categorical if f in mte.columns}
            labels = {f: l.reset_index(drop=True) for f, l in labels.items()}
            try:
                s, coords = structure(Xte[:n], labels, list(cfg.structure.methods), cfg.structure.k, cfg.seed)
            except Exception as e:
                print(f"[FAIL] {mcfg.name} structure: {e!r}")
                continue
            tables["structure"].append(s.assign(model=mcfg.name))
            for method, E in coords.items():
                pd.DataFrame({"item_id": te[:n], "x": E[:, 0], "y": E[:, 1], **{f: l.to_numpy() for f, l in labels.items()}}).to_csv(out / f"embed2d_{mcfg.name}_{method}.csv.gz", index=False)
    for k, rows in tables.items():
        if rows:
            (pd.concat(rows) if isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)).to_csv(out / f"{k}.csv", index=False)
    common = None
    for df in tests.values():
        common = df.index if common is None else common.intersection(df.index)
    if common is not None and len(tests) > 1:
        pd.DataFrame([{"a": a, "b": b, "cka": linear_cka(tests[a].loc[common].to_numpy(), tests[b].loc[common].to_numpy())} for a, b in combinations(tests, 2)]).to_csv(out / "cka.csv", index=False)
    if cfg.pooled.datasets and "shared" in cfg.stages:
        pooled(cfg, store).to_csv(out / "pooled.csv", index=False)
    (out / "run.json").write_text(json.dumps({"config": OmegaConf.to_container(cfg, resolve=False), "out_dir": str(out), "models": list(cfg.models), "train": len(train_ids), "test": len(test_ids), "attributes": {c: info[c] for c in Y.columns}}, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
