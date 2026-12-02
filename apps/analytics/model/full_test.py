"""Verify complete held-out RF predictions without changing any chart or widget."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import explain as ex


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parts_sha256(parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def read_predictions(paths, entry):
    parts = entry.get("parts")
    if parts:
        if parts_sha256(parts) != entry.get("sha256") or len(paths) != len(parts):
            raise ValueError("full-test part manifest checksum does not match")
        for path, part in zip(paths, parts):
            if sha256(path) != part.get("sha256"):
                raise ValueError("full-test Parquet part checksum does not match its manifest")
    elif len(paths) != 1 or sha256(paths[0]) != entry.get("sha256"):
        raise ValueError("full-test Parquet checksum does not match its manifest")
    return pd.read_parquet(list(paths) if len(paths) > 1 else paths[0])


def reference(bundle):
    """Expectations come from the same archived run that supplies Model evaluation."""
    bundle = Path(bundle)
    summary = json.loads((bundle / "ml_baseline/all_models_run_summary.json").read_text())
    run = json.loads((bundle / "RUN.json").read_text())
    model = json.loads((bundle / "shap/selected_refit/shap_meta.json").read_text())
    matrix = pd.read_csv(bundle / "ml_baseline/selected_model_confusion_matrix.csv", index_col=0)
    return {"rows": summary["chronological_test_sample"], "features": summary["features"],
            "model_sha256": model["model_sha256"], "source_commit": run["source"]["commit"],
            "counts": dict(zip(("tn", "fp", "fn", "tp"), map(int, matrix.to_numpy().ravel())))}


def validate(frame, entry, expected, sample_features, sample_values):
    """Reject truncated cohorts, other RF runs and features/predictions misjoined by row."""
    from .cohorts import validate_frame, counts

    if entry.get("coverage") != "full_test" or entry.get("rows") != expected["rows"]:
        raise ValueError("RF diagnostics require every chronological test row")
    if entry.get("model_sha256") != expected["model_sha256"]:
        raise ValueError("full-test predictions belong to a different fitted RF model")
    if entry.get("source_commit") != expected["source_commit"]:
        raise ValueError("full-test predictions belong to a different source run")
    features = expected["features"]
    if entry.get("features") != features or list(frame.columns) != ["row_id", *features, *ex.SCORE_COLS]:
        raise ValueError("full-test feature names/order differ from the original 33-feature run")
    frame = validate_frame(frame)
    if len(frame) != expected["rows"]:
        raise ValueError(f"expected {expected['rows']:,} test rows, received {len(frame):,}")
    observed = counts(frame)
    if any(observed[key] != value for key, value in expected["counts"].items()):
        raise ValueError("full-test confusion counts differ from Model evaluation")
    if entry.get("counts") != observed:
        raise ValueError("full-test manifest counts differ from the prediction rows")
    if not sample_values.index.isin(frame.index).all():
        raise ValueError("archived explanation records are missing from the full test set")
    aligned = frame.loc[sample_values.index]
    for column in ex.SCORE_COLS:
        if not np.allclose(aligned[column], sample_values[column], rtol=0, atol=ex.TOL):
            raise ValueError(f"full-test {column} differs from the archived RF predictions")
    for column in features:
        left, right = aligned[column], sample_features[column]
        if pd.api.types.is_numeric_dtype(right):
            equal = np.allclose(left.astype(float), right.astype(float), rtol=0, atol=0, equal_nan=True)
        else:
            equal = left.reset_index(drop=True).astype("string").equals(
                right.reset_index(drop=True).astype("string"))
        if not equal:
            raise ValueError(f"full-test feature {column} is misaligned with archived records")
    # Unique IDs have no analytical use as a feature. Arrow strings keep the full
    # population compact while retaining the existing record-selector ID values.
    frame.index = frame.index.astype("string[pyarrow]")
    return frame


@st.cache_resource(show_spinner=False, max_entries=1)
def _read(paths, signature, entry_json, expected_json, sample_signature, _explanation):
    entry, expected = json.loads(entry_json), json.loads(expected_json)
    return validate(read_predictions(paths, entry), entry, expected,
                    _explanation.features, _explanation.values)


def read_full_test(path, entry, explanation):
    if not explanation.ready:
        raise ValueError("archived RF evidence is required to verify the complete test cohort")
    expected = reference(explanation.root)
    paths = [path]
    if "parts" in entry:
        parts = entry["parts"]
        if (not isinstance(parts, list) or not parts
                or not all(isinstance(part, dict) and isinstance(part.get("file"), str) for part in parts)
                or parts[0].get("file") != entry["file"]):
            raise ValueError("full-test parts must start with the registered file")
        paths = [(path.parent / part["file"]).resolve() for part in parts]
        if len(set(paths)) != len(paths):
            raise ValueError("full-test part filenames must be unique")
        for part_path in paths:
            part_path.relative_to(path.parent.resolve())
    signature = tuple((str(part), part.stat().st_size, part.stat().st_mtime_ns) for part in paths)
    sample_signature = hashlib.sha256(pd.util.hash_pandas_object(
        explanation.features.join(explanation.values[list(ex.SCORE_COLS)]), index=True).values.tobytes()).hexdigest()
    # All changing inputs participate in the cache key. Callers treat the shared
    # frame as immutable; every interactive filter creates a new DataFrame.
    return _read(tuple(map(str, paths)), signature, json.dumps(entry, sort_keys=True),
                 json.dumps(expected, sort_keys=True), sample_signature, explanation)
