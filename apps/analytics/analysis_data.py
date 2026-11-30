"""Validated aggregates and clearly scoped, descriptive calculations for RAPIDS/EDA."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = 7_610_699
SIZES = (100_000, 1_000_000, ROWS)
TASKS = {
    "dashboard_cube": "Dashboard group counts",
    "weather_statistics": "Weather numeric aggregation",
    "low_visibility_severe_filter": "Severe / low-visibility filter",
    "monthly_counts": "Datetime extraction + counts",
    "event_key_deduplication": "Event-key deduplication",
    "chronological_sort": "Chronological key sort",
}
BACKENDS = {"cpu_pandas": "CPU · pandas", "gpu_cudf": "GPU · cuDF"}


def load(folder: Path) -> dict:
    tables = {name: pd.read_csv(folder / f"{name}.csv", keep_default_na=False) for name in (
        "benchmark_timings", "benchmark_summary", "setup_timings", "eda_dashboard_cube",
        "eda_monthly_counts", "eda_weekday_hour", "eda_weather_statistics")}
    for name in ("correctness", "source_manifest", "environment"):
        tables[name] = json.loads((folder / f"{name}.json").read_text())
    validate(tables)
    return tables


def validate(data: dict) -> None:
    """Recompute speedups from raw repeats and reconcile all saved EDA totals."""
    raw, summary = data["benchmark_timings"], data["benchmark_summary"]
    reps = int(data["environment"]["protocol"]["repetitions"])
    if len(summary) != len(TASKS) * len(SIZES) or len(raw) != len(summary) * 2 * reps:
        raise ValueError("Incomplete benchmark cases or repetitions")
    if set(raw.backend) != set(BACKENDS) or set(summary.task) != set(TASKS) or set(summary.n_rows) != set(SIZES):
        raise ValueError("Unexpected benchmark task, size or backend")
    if not np.isfinite(raw.seconds).all() or not raw.seconds.gt(0).all() or raw.duplicated(["task", "n_rows", "backend", "repeat"]).any():
        raise ValueError("Invalid or duplicate raw timings")
    scope = "compute_only_resident_data_wall_synchronized"
    if set(raw.timing_scope) != {scope}:
        raise ValueError("Timings mix incompatible scopes")
    if summary.duplicated(["task", "n_rows"]).any():
        raise ValueError("Duplicate benchmark summary")
    for row in summary.itertuples():
        sample = raw[(raw.task == row.task) & (raw.n_rows == row.n_rows)]
        for backend in BACKENDS:
            if set(sample.loc[sample.backend == backend, "repeat"]) != set(range(1, reps + 1)):
                raise ValueError("Missing benchmark repetition")
        median = sample.groupby("backend").seconds.median()
        if not np.allclose([median.cpu_pandas, median.gpu_cudf, median.cpu_pandas / median.gpu_cudf],
                           [row.cpu_median_seconds, row.gpu_median_seconds, row.speedup], rtol=1e-10):
            raise ValueError("Summary does not match raw timings")
    checks = data["correctness"]["checks"]
    if not data["correctness"]["all_passed"] or len(checks) != len(summary) or not all(c["correct"] for c in checks):
        raise ValueError("CPU/GPU equivalence evidence is incomplete")
    if {(c["task"], c["n_rows"]) for c in checks} != {(r.task, r.n_rows) for r in summary.itertuples()}:
        raise ValueError("Correctness evidence covers different cases")
    for key in ("eda_dashboard_cube", "eda_monthly_counts", "eda_weekday_hour"):
        table = data[key]
        if not np.isfinite(table.n).all() or not table.n.ge(0).all() or not table.n.eq(table.n.astype(int)).all() or int(table.n.sum()) != ROWS:
            raise ValueError(f"Invalid aggregate totals: {key}")
    cube = data["eda_dashboard_cube"]
    severity_totals = cube.groupby("Severity").n.sum().sort_index()
    for name in ("eda_monthly_counts", "eda_weekday_hour"):
        totals = data[name].groupby("Severity").n.sum().sort_index()
        if not severity_totals.equals(totals):
            raise ValueError(f"Severity totals disagree: {name}")
    if cube.duplicated(["State", "Weather_Group", "Start_Hour", "Severity"]).any() or not set(cube.Severity).issubset({1, 2, 3, 4}):
        raise ValueError("Invalid dashboard grain or severity codes")
    if not cube.Start_Hour.between(0, 23).all() or data["source_manifest"]["rows"] != ROWS:
        raise ValueError("Invalid source row count or local hour")


def signature(folder: Path) -> tuple:
    return tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(folder.iterdir()) if p.is_file())


def rates(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    work = frame.assign(severe_n=frame.n.where(frame.Severity >= 3, 0))
    out = work.groupby(keys, dropna=False)[["n", "severe_n"]].sum().reset_index()
    out["share"] = out.severe_n.div(out.n.where(out.n > 0))
    return out


def cohort(cube: pd.DataFrame, states: list[str], weather: list[str], hours: tuple) -> pd.DataFrame:
    return cube[cube.State.isin(states) & cube.Weather_Group.isin(weather) & cube.Start_Hour.between(*hours)]


def strict_break_even(cpu: float, gpu: float, transfer: float) -> int | None:
    """First integer query count for which H2D + q*GPU < q*CPU (not a full pipeline estimate)."""
    if cpu <= gpu:
        return None
    return math.floor(transfer / (cpu - gpu)) + 1


def verify_manifest(root: Path) -> int:
    """Offline integrity check; no CUDA or source dataset required."""
    entries = json.loads((root / "data" / "ARTIFACTS.json").read_text())["files"]
    for rel, expected in entries.items():
        path = root / "data" / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"Result integrity mismatch: {rel}")
    return len(entries)
