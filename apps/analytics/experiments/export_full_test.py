"""Export original RF refit predictions for every held-out row, without training.

Run in the original inference environment (scikit-learn 1.5.2), or a compatible
environment containing the unchanged cleaning source and original saved model.
The existing chart, widget, explanation and evaluation files are not rewritten.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import explain as ex, full_test as full
from model.data import load_run


@contextmanager
def export_workspace(folder):
    """Keep expensive inference output for inspection if final validation fails."""
    workspace = Path(tempfile.mkdtemp(prefix=".full-test-", dir=folder))
    try:
        yield workspace
    except BaseException:
        print(f"Pending inference output retained at {workspace}", flush=True)
        raise
    else:
        shutil.rmtree(workspace)


def predictions(pipe, features):
    """RF.predict uses the class with maximum forest-averaged probability."""
    probabilities = np.asarray(pipe.predict_proba(features))
    classes = np.asarray(pipe.classes_)
    if not np.array_equal(classes, [0, 1]) or probabilities.shape != (len(features), 2):
        raise ValueError("expected the original binary RF probability outputs")
    return classes[probabilities.argmax(axis=1)].astype(np.int8), probabilities[:, 1]


def publish(frame_path, root, explanation, metadata, part_rows=400_000):
    """Validate before atomically making the complete file discoverable by the app."""
    from model.cohorts import counts

    if part_rows < 1:
        raise ValueError("part_rows must be positive")
    folder = root / "data/model_cohorts"
    expected = full.reference(explanation.root)
    raw = pd.read_parquet(frame_path)
    entry = {"name": ex.SHAP_MODEL, "file": "rf_refit_full_test.parquet",
             "split": "future_period_test", "coverage": "full_test", "rows": len(raw),
             "features": expected["features"], "source_commit": expected["source_commit"],
             "model_sha256": metadata["model_sha256"], "sha256": full.sha256(frame_path),
             "counts": counts(raw), **metadata}
    full.validate(raw, entry, expected, explanation.features, explanation.values)
    outputs = [(frame_path, entry["file"])]
    if len(raw) > part_rows or frame_path.stat().st_size > 24 << 20:
        outputs, parts = [], []
        for number, start in enumerate(range(0, len(raw), part_rows)):
            name = f"rf_refit_full_test_{number:03d}.parquet"
            pending = frame_path.parent / name
            raw.iloc[start:start + part_rows].to_parquet(pending, index=False, compression="zstd")
            if pending.stat().st_size >= 25 << 20:
                raise ValueError("Parquet part exceeds the browser upload limit; use smaller part_rows")
            outputs.append((pending, name))
            parts.append({"file": name, "sha256": full.sha256(pending)})
        entry.update(file=parts[0]["file"], parts=parts, sha256=full.parts_sha256(parts))
        # Re-read the physical files before exposing them to the dashboard.
        full.validate(full.read_predictions(tuple(str(p) for p, _ in outputs), entry), entry,
                      expected, explanation.features, explanation.values)
    del raw
    registry_path = folder / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {"schema_version": 1, "models": []}
    if registry.get("schema_version") != 1 or not isinstance(registry.get("models"), list):
        raise ValueError("existing model-cohort registry is invalid")
    previous = next((item for item in registry["models"] if item["name"] == ex.SHAP_MODEL), {})
    registry["models"] = [entry, *[item for item in registry["models"] if item["name"] != ex.SHAP_MODEL]]
    folder.mkdir(parents=True, exist_ok=True)
    for pending, name in outputs:
        pending.replace(folder / name)
    registry_tmp = folder / "registry.json.tmp"
    registry_tmp.write_text(json.dumps(registry, indent=2) + "\n")
    registry_tmp.replace(registry_path)
    # The top-level integrity check covers the new cohort and registry as well.
    manifest_path = root / "data/ARTIFACTS.json"
    manifest = json.loads(manifest_path.read_text())
    old_names = [part["file"] for part in previous.get("parts", [])] or [previous.get("file")]
    for name in old_names:
        if name and name not in [new for _, new in outputs]:
            manifest["files"].pop(str((folder / name).relative_to(root / "data")), None)
    for path in [*(folder / name for _, name in outputs), registry_path]:
        manifest["files"][str(path.relative_to(root / "data"))] = {
            "sha256": full.sha256(path), "bytes": path.stat().st_size}
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_tmp.replace(manifest_path)
    print(json.dumps({"rows": entry["rows"], "counts": entry["counts"], "sha256": entry["sha256"],
                      "file": str(folder / entry["file"])}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--stats-path", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT, help="Analytics app to receive the validated cohort")
    parser.add_argument("--batch-rows", type=int, default=25_000)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.batch_rows < 1 or args.jobs < 1:
        raise ValueError("batch-rows and jobs must be positive")

    root = args.root.resolve()
    bundle = root / "data/ml_binary"
    expected = full.reference(bundle)
    model_hash = full.sha256(args.model_path)
    if model_hash != expected["model_sha256"]:
        raise ValueError("model file is incomplete or is not the original selected refit")
    sys.path.insert(0, str(args.code_dir.resolve() / "src/cleaning"))
    uc = importlib.import_module("us_accidents_cleaning")
    import joblib
    import sklearn
    if sklearn.__version__ != "1.5.2":
        raise ValueError("load the saved RF using its original scikit-learn 1.5.2 environment")
    pipe = joblib.load(args.model_path, mmap_mode="r")
    estimator = pipe.named_steps["model"]
    if type(estimator).__name__ != "RandomForestClassifier" or estimator.n_features_in_ != len(expected["features"]):
        raise ValueError("expected the original 33-feature RandomForestClassifier")
    if list(pipe.feature_names_in_) != expected["features"]:
        raise ValueError("saved pipeline feature order differs from the archived run")
    estimator.n_jobs = args.jobs
    stats = uc.load_imputation_stats(args.stats_path)
    baseline = load_run(bundle, root / "data/processed/cleaning_log.json")
    explanation = ex.load_explain(bundle, baseline)
    if not baseline.ready or not explanation.ready:
        raise ValueError("the archived baseline/explanation bundle failed validation")
    # Match the team's original sorted part-file traversal and the IDs used by
    # the SHAP sample. Filtering and inference are bounded to one batch at a time.
    parts = sorted(args.data_path.glob("part_*.parquet"))
    if not parts:
        raise ValueError("no cleaned part_*.parquet files found")
    columns = list(dict.fromkeys(uc.feature_columns() + ["Start_Month", "Severity", "Split_Time", "ID", "Start_Time"]))
    folder = root / "data/model_cohorts"
    folder.mkdir(parents=True, exist_ok=True)
    total, oldest, newest = 0, None, None
    with export_workspace(folder) as temporary:
        output = Path(temporary) / "predictions.parquet"
        writer = None
        try:
            for part in parts:
                for batch in pq.ParquetFile(part).iter_batches(columns=columns, batch_size=args.batch_rows):
                    raw = batch.to_pandas()
                    raw = raw.loc[raw.Split_Time == "test"].copy()
                    if raw.empty:
                        continue
                    times = pd.to_datetime(raw.Start_Time, errors="raise")
                    if times.isna().any() or (times < pd.Timestamp("2022-05-01")).any():
                        raise ValueError("a test row precedes the original chronological boundary")
                    oldest = times.min() if oldest is None else min(oldest, times.min())
                    newest = times.max() if newest is None else max(newest, times.max())
                    features, labels = uc.build_model_frame(raw, stats)
                    if not features.index.equals(raw.index) or list(features.columns) != expected["features"]:
                        raise ValueError("original preprocessing changed row alignment or feature order")
                    predicted, scores = predictions(pipe, features)
                    out = features.copy()
                    out.insert(0, "row_id", raw.ID.astype("string[pyarrow]"))
                    out["y_true"] = (labels.to_numpy() >= 3).astype(np.int8)
                    out["y_pred"] = predicted
                    out["p_more_severe"] = scores
                    table = pa.Table.from_pandas(out, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(output, table.schema, compression="zstd")
                    writer.write_table(table)
                    total += len(out)
                print(f"{part.name}: {total:,} / {expected['rows']:,} test rows", flush=True)
        finally:
            if writer is not None:
                writer.close()
        if total != expected["rows"]:
            raise ValueError(f"expected {expected['rows']:,} test rows, exported {total:,}")
        publish(output, root, explanation, {"model_sha256": model_hash,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "method": "Original fitted pipeline predict_proba; RF argmax labels; no training or sampling",
            "test_time_min": str(oldest), "test_time_max": str(newest),
            "imputation_sha256": full.sha256(args.stats_path),
            "preprocessing_sha256": full.sha256(Path(uc.__file__)),
            "scikit_learn_version": sklearn.__version__})


if __name__ == "__main__":
    main()
