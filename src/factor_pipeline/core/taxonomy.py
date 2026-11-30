"""Mapping of dataset-specific labels onto the shared vocabulary (``conf/taxonomy/shared.yaml``), with
coverage reports and filter migration for old query files.
"""

import numpy as np
import pandas as pd


def normalise(df, mapping, shared):
    """Map a dataset's label columns onto the shared vocabulary.

    Each field in ``mapping['fields']`` names its source column and a value map; unmapped values become
    missing (never guessed). The raw column is kept as ``raw_<source>``. If the table has ``n_objects``,
    ``traffic_density`` is binned from it. Returns the new table and a per-field report of mapped and
    unmapped counts. Raises if a mapping produces a value outside the shared vocabulary.
    """
    fields, rename = mapping.get("fields", {}), mapping.get("rename", {})
    out = df.rename(columns=rename)
    report = {}
    for field, spec in fields.items():
        raw = df[spec["source"]]
        mapped = raw.map(spec["values"])
        invalid = set(mapped.dropna()) - set(shared["fields"][field])
        if invalid:
            raise ValueError(f"'{field}' maps to values outside the shared vocabulary: {sorted(invalid)}")
        out[f"raw_{spec['source']}"] = raw
        if spec["source"] != field:
            out = out.drop(columns=[spec["source"]], errors="ignore")
        out[field] = mapped
        report[field] = {"mapped": int(mapped.notna().sum()), "unmapped": {str(k): int(v) for k, v in raw[mapped.isna() & raw.notna()].value_counts().items()}}
    if "n_objects" in out.columns:
        low, high = shared["traffic_density_bins"]
        if "traffic_density" in out.columns:
            out["raw_traffic_density"] = out["traffic_density"]
        out["traffic_density"] = pd.cut(pd.to_numeric(out["n_objects"], errors="coerce"), [-np.inf, low, high, np.inf], labels=["sparse", "medium", "dense"]).astype(object)
    return out, report


def migrate_filter(spec, mapping):
    """Translate a filter written in raw dataset labels into shared-vocabulary labels. Returns the new filter and the values that had no mapping.
    """
    fields, rename = mapping.get("fields", {}), mapping.get("rename", {})
    by_source = {s["source"]: (field, s["values"]) for field, s in fields.items()}
    out, unmapped = {}, []
    for key, value in spec.items():
        if key in by_source:
            field, values = by_source[key]
            mapped = [values.get(v) for v in (value if isinstance(value, list) else [value])]
            unmapped += [f"{key}={v}" for v, m in zip(value if isinstance(value, list) else [value], mapped) if m is None]
            out[field] = sorted({m for m in mapped if m is not None})
        else:
            out[rename.get(key, key)] = value
    return out, unmapped


def legacy_filter(spec, mapping):
    """Point a raw-label filter at the preserved ``raw_*`` columns so old queries still evaluate against
    the original labels.
    """
    fields, rename = mapping.get("fields", {}), mapping.get("rename", {})
    sources = {s["source"] for s in fields.values()}
    return {(f"raw_{k}" if k in sources else rename.get(k, k)): v for k, v in spec.items()}
