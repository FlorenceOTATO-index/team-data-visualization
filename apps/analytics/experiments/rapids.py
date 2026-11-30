#!/usr/bin/env python3
"""Reproducible pandas/cuDF EDA benchmark on the committed cleaned records.

Manifest and validation commands work without CUDA. --run requires the pinned
Linux NVIDIA environment. No cleaning, model training, or raw-data download occurs.
"""
from __future__ import annotations

import argparse
import gc
import fcntl
import hashlib
import importlib.metadata as metadata
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

PROTOCOL_VERSION = "2.0"
EXPECTED_ROWS = 7_610_699
COLUMNS = [
    "Severity", "Start_Time", "Start_Hour", "Start_DayOfWeek", "State",
    "Weather_Group", "Temperature(F)", "Visibility(mi)", "Event_Key",
]
TASK_NAMES = [
    "dashboard_cube", "weather_statistics", "low_visibility_severe_filter",
    "monthly_counts", "event_key_deduplication", "chronological_sort",
]
TASK_LABELS = {
    "dashboard_cube": "Dashboard group counts",
    "weather_statistics": "Weather numeric aggregation",
    "low_visibility_severe_filter": "Severe / low-visibility filter",
    "monthly_counts": "Datetime extraction + counts",
    "event_key_deduplication": "Event-key deduplication",
    "chronological_sort": "Chronological key sort",
}
RTOL = 1e-6
ATOL = 1e-5


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_text(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return str(exc)


def make_manifest(data_dir, output, repo):
    import pyarrow.parquet as pq
    if (output / "environment.json").exists():
        raise ValueError("Do not overwrite a measured source manifest; use a new output directory")
    files = sorted(data_dir.glob("part_*.parquet"))
    if len(files) != 31:
        raise ValueError(f"Expected 31 committed cleaned parts, found {len(files)}")
    entries = []
    for path in files:
        parquet = pq.ParquetFile(path)
        entries.append({"name": path.name, "bytes": path.stat().st_size,
                        "rows": parquet.metadata.num_rows, "sha256": sha256(path),
                        "git_blob_sha1": run_text(["git", "-C", str(repo), "rev-parse",
                                                  f"HEAD:data/processed/us_accidents_clean/{path.name}"])})
    rows = sum(f["rows"] for f in entries)
    if rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, found {rows:,}")
    changed = run_text(["git", "-C", str(repo), "diff", "HEAD", "--name-only", "--",
                        "data/processed/us_accidents_clean"])
    if changed:
        raise ValueError(f"Cleaned source differs from source commit: {changed}")
    value = {"created_utc": now(), "source_commit": run_text(["git", "-C", str(repo), "rev-parse", "HEAD"]),
             "source_path": "data/processed/us_accidents_clean", "rows": rows,
             "columns": len(pq.read_schema(files[0])),
             "selected_columns": COLUMNS, "parts": entries,
             "row_order": "Lexicographically sorted part names; physical row order within each part.",
             "dataset_digest": hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}
    write_json(output / "source_manifest.json", value)
    print(f"Manifest: {len(files)} files, {rows:,} rows, {value['columns']} columns", flush=True)


def verify_source(data_dir, manifest):
    import pyarrow.parquet as pq
    actual = sorted(p.name for p in data_dir.glob("part_*.parquet"))
    if actual != [p["name"] for p in manifest["parts"]]:
        raise ValueError("Source filenames do not match the committed manifest")
    for entry in manifest["parts"]:
        path = data_dir / entry["name"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Source hash mismatch: {path.name}")
        if pq.ParquetFile(path).metadata.num_rows != entry["rows"]:
            raise ValueError(f"Source row count mismatch: {path.name}")


def gpu_snapshot():
    fields = "index,name,uuid,memory.total,memory.free,utilization.gpu,driver_version"
    raw = run_text(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    records = []
    for line in raw.splitlines():
        v = [s.strip() for s in line.split(",")]
        if len(v) == 7:
            records.append(dict(zip(fields.split(","), v)))
    return {"utc": now(), "gpus": records}


# Identical public DataFrame operations run on pandas and native cuDF.
# No backend branching, pandas accelerator, or CPU fallback is used.
def dashboard_cube(frame):
    return frame.groupby(["State", "Weather_Group", "Start_Hour", "Severity"],
                         dropna=False, sort=False).size().reset_index(name="n")


def weather_statistics(frame):
    result = frame.groupby("Weather_Group", dropna=False, sort=False).agg(
        {"Temperature(F)": ["count", "mean"], "Visibility(mi)": ["count", "mean"]})
    result.columns = ["temperature_n", "temperature_mean_f", "visibility_n", "visibility_mean_mi"]
    return result.reset_index()


def low_visibility_severe_filter(frame):
    selected = (frame["Severity"] >= 3) & (frame["Visibility(mi)"] <= 2.0)
    return frame.loc[selected, ["Event_Key", "Start_Time", "State", "Severity", "Visibility(mi)"]].reset_index(drop=True)


def monthly_counts(frame):
    monthly = frame[["Severity"]].copy()
    monthly["year"] = frame["Start_Time"].dt.year
    monthly["month"] = frame["Start_Time"].dt.month
    return monthly.groupby(["year", "month", "Severity"], dropna=False,
                           sort=False).size().reset_index(name="n")


def event_key_deduplication(frame):
    return frame[["Event_Key", "Severity", "Start_Time"]].drop_duplicates(subset=["Event_Key"], keep="first")


def chronological_sort(frame):
    return frame[["Start_Time", "Event_Key", "Severity"]].sort_values(["Start_Time", "Event_Key", "Severity"])


TASKS = {name: globals()[name] for name in TASK_NAMES}


def normalized(frame, task):
    # Result conversion, canonical ordering, and comparison are outside timings.
    import pandas as pd
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    frame = frame.copy()
    for col in frame.columns:
        if isinstance(frame[col].dtype, pd.CategoricalDtype):
            frame[col] = frame[col].astype(object)
    keys = {
        "dashboard_cube": ["State", "Weather_Group", "Start_Hour", "Severity"],
        "weather_statistics": ["Weather_Group"],
        "low_visibility_severe_filter": ["Event_Key", "Start_Time", "State", "Severity", "Visibility(mi)"],
        "monthly_counts": ["year", "month", "Severity"],
        "event_key_deduplication": ["Event_Key"],
        "chronological_sort": ["Start_Time", "Event_Key", "Severity"],
    }[task]
    if task != "chronological_sort":
        frame = frame.sort_values(keys, na_position="last", kind="mergesort")
    return frame.reset_index(drop=True)


def compare_results(cpu, gpu, task):
    import numpy as np
    import pandas as pd
    left, right = normalized(cpu, task), normalized(gpu, task)
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        raise AssertionError(f"Output shape or column mismatch for {task}")
    details = {}
    for col in left.columns:
        a, b = left[col], right[col]
        if pd.api.types.is_float_dtype(a.dtype):
            av, bv = a.to_numpy(dtype=float, na_value=np.nan), b.to_numpy(dtype=float, na_value=np.nan)
            np.testing.assert_allclose(av, bv, rtol=RTOL, atol=ATOL, equal_nan=True)
            finite = np.isfinite(av) & np.isfinite(bv)
            delta = np.abs(av[finite] - bv[finite])
            details[col] = {"comparison": "allclose", "max_absolute_error": float(delta.max(initial=0)),
                            "rtol": RTOL, "atol": ATOL, "null_masks_equal": bool(a.isna().equals(b.isna()))}
        else:
            pd.testing.assert_series_equal(a, b, check_dtype=False, check_names=True, check_exact=True)
            details[col] = {"comparison": "exact", "equal": True}
    digest = lambda x: hashlib.sha256(pd.util.hash_pandas_object(x, index=False).values.tobytes()).hexdigest()
    evidence = {"task": task, "correct": True, "result_rows": len(left),
                "columns": details, "cpu_result_digest": digest(left), "gpu_result_digest": digest(right)}
    return evidence, left


def measure(function, frame, synchronize=None):
    # Wall time includes dispatch, allocation, native DataFrame work and completed
    # GPU kernels. Input construction, transfer, I/O and validation are excluded.
    gc.collect()
    if synchronize:
        synchronize()
    start = time.perf_counter()
    result = function(frame)
    if synchronize:
        synchronize()
    elapsed = time.perf_counter() - start
    return elapsed, result


def validate_outputs(output):
    # Shared offline checks also validate the web app's saved aggregates.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis_data import load
    data = load(output)
    return {"status": "passed", "benchmark_cases": len(data["benchmark_summary"]),
            "raw_timings": len(data["benchmark_timings"]),
            "cpu_gpu_correctness_checks": len(data["correctness"]["checks"]),
            "full_data_record_count": EXPECTED_ROWS, "validated_utc": now()}


def run_benchmark(data_dir, output, repeats, warmups):
    if repeats < 3 or warmups < 1:
        raise ValueError("Use at least three measured repetitions and one warmup")
    os.environ.setdefault("CUDF_SPILL", "0")
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import cudf
    import cupy as cp
    import rmm

    manifest = json.loads((output / "source_manifest.json").read_text())
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "visible:0")
    if cp.cuda.runtime.getDeviceCount() != 1:
        raise ValueError("Expose exactly one idle GPU using CUDA_VISIBLE_DEVICES before running")
    cp.cuda.Device(0).use()
    synchronize = cp.cuda.runtime.deviceSynchronize
    # A real allocation, arithmetic operation, and completed GPU reduction prove
    # the import/runtime works before touching the full input.
    assert int(cp.arange(5).sum().get()) == 10
    synchronize()
    gpu_packages = sorted(d.metadata["Name"] for d in metadata.distributions()
                          if d.metadata["Name"].lower().startswith(("cudf-cu", "libcudf-cu", "pylibcudf-cu", "cupy-cuda", "rmm-cu")))
    versions = {pkg: metadata.version(pkg) for pkg in gpu_packages + ["pandas", "numpy", "pyarrow"]}
    properties = cp.cuda.runtime.getDeviceProperties(0)
    hardware = {"host": platform.node(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
                "gpu_name": str(properties["name"]), "gpu_uuid": str(properties.get("uuid", "not exposed")),
                "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "cuda_driver": cp.cuda.runtime.driverGetVersion()}
    threads = {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]}
    fingerprint = hashlib.sha256(json.dumps({
        "protocol": PROTOCOL_VERSION, "source": manifest["dataset_digest"], "script_sha256": sha256(Path(__file__)), "warmups": warmups,
        "functions": {n: inspect.getsource(f) for n, f in TASKS.items()},
        "columns": COLUMNS, "versions": versions, "device": selected, "repeats": repeats,
        "hardware": hardware, "threads": threads,
        "sizes": [100_000, 1_000_000, manifest["rows"]], "float_input": "float64",
    }, sort_keys=True).encode()).hexdigest()
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    previous = json.loads((output / "environment.json").read_text()) if (output / "environment.json").exists() else None
    if previous and previous.get("run_fingerprint") != fingerprint:
        raise ValueError("Existing results use another protocol/environment; use a new output directory")
    if previous and (output / "COMPLETE.json").exists():
        print(json.dumps(validate_outputs(output), indent=2), flush=True)
        print("Completed checkpoint verified; no benchmark computation repeated.", flush=True)
        return

    preflight = gpu_snapshot()
    mem_free, mem_total = cp.cuda.runtime.memGetInfo()
    if mem_free < 3 * 1024 ** 3:
        raise RuntimeError("Less than 3 GiB free on selected device; wait for an idle allocation")
    environment = previous or {
        "created_utc": now(), "protocol_version": PROTOCOL_VERSION, "run_fingerprint": fingerprint,
        "source": manifest, "script_sha256": sha256(Path(__file__)),
        "platform": platform.platform(), "python": sys.version, "hostname": platform.node(),
        "cpu": run_text(["lscpu"]), "ram": run_text(["free", "-b"]),
        "disk": run_text(["df", "-B1", str(output)]), "packages": versions,
        "cuda_runtime_version": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver_version": cp.cuda.runtime.driverGetVersion(),
        "cuda_toolkit": run_text([shutil.which("nvcc"), "--version"]) if shutil.which("nvcc") else "not on PATH; runtime/driver recorded separately",
        "CUDA_VISIBLE_DEVICES": selected, "logical_device": 0,
        "gpu_name": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "rmm_memory_resource": type(rmm.mr.get_current_device_resource()).__name__,
        "preflight": preflight, "resource_snapshots": [],
        "protocol": {
            "repetitions": repeats, "warmups_per_backend_task_size": warmups,
            "timer": "time.perf_counter wall-clock; deviceSynchronize immediately before and after GPU work",
            "scope": "compute-only on resident native pandas/cuDF frames; includes allocations and dispatch",
            "excluded": ["Parquet I/O", "input sampling/casting", "host-to-device transfer", "GPU-to-host conversion", "canonical ordering for validation", "figure rendering", "first import/context setup"],
            "ordering": "warmup and measured backend order alternate CPU-first/GPU-first by repetition; task order reversed for alternate sizes",
            "sampling": "100k and 1m use deterministic evenly spaced physical row positions across all 31 parts; full uses every record",
            "native_storage": "pandas Python-object strings; native cuDF strings; same values and numeric dtypes, no categorical pre-encoding",
            "numeric_inputs": "Temperature(F), Visibility(mi) cast from committed float32 values to float64 before timing",
            "group_semantics": "dropna=False, sort=False; no unobserved categorical levels; count non-null for means",
            "float_comparison": {"rtol": RTOL, "atol": ATOL},
            "compute_threads": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
            "allocation": "Native default RMM memory resource; no managed-memory spilling or CPU fallback",
            "contention": "No exclusivity or CPU isolation enforced; inspect snapshots and use an idle allocation"},
    }
    environment["resource_snapshots"].append({"stage": "before_source_verification", **preflight})
    write_json(output / "environment.json", environment)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (output / "requirements-lock.txt").write_text(freeze)
    start = time.perf_counter()
    verify_source(data_dir, manifest)
    verification_seconds = time.perf_counter() - start
    print("Source SHA-256 verified for all 31 committed parts.", flush=True)
    start = time.perf_counter()
    table = pa.concat_tables([pq.read_table(data_dir / e["name"], columns=COLUMNS) for e in manifest["parts"]])
    full = table.to_pandas(ignore_metadata=True)
    del table
    for col in ["State", "Weather_Group"]:
        full[col] = full[col].astype(object)
    for col in ["Temperature(F)", "Visibility(mi)"]:
        full[col] = full[col].astype("float64")
    assert len(full) == manifest["rows"]
    load_seconds = time.perf_counter() - start
    setup = [{"stage": "verify_source_sha256", "n_rows": len(full), "seconds": verification_seconds,
              "timing_scope": "source_verification_not_compute"},
             {"stage": "read_projected_parquet_and_cast_cpu", "n_rows": len(full), "seconds": load_seconds,
              "timing_scope": "io_and_cpu_preparation_not_compute"}]
    environment["selected_projection"] = {"columns": COLUMNS, "cpu_dtypes": {c: str(t) for c, t in full.dtypes.items()},
                                          "cpu_full_bytes_deep": int(full.memory_usage(index=True, deep=True).sum())}
    all_timings, checks = [], []
    full_results = {}
    for size_index, n in enumerate([100_000, 1_000_000, len(full)]):
        positions = np.linspace(0, len(full) - 1, n, dtype=np.int64) if n != len(full) else None
        cpu = full.iloc[positions].reset_index(drop=True) if positions is not None else full
        start = time.perf_counter()
        gpu = cudf.from_pandas(cpu)
        synchronize()
        transfer_seconds = time.perf_counter() - start
        setup.append({"stage": "host_to_device_native_dataframe", "n_rows": n, "seconds": transfer_seconds,
                      "timing_scope": "transfer_not_compute"})
        environment["resource_snapshots"].append({"stage": f"resident_input_{n}", **gpu_snapshot(),
                                                   "selected_device_free_bytes": int(cp.cuda.runtime.memGetInfo()[0]),
                                                   "gpu_frame_bytes_deep": int(gpu.memory_usage(index=True, deep=True).sum())})
        write_json(output / "environment.json", environment)
        ordered_tasks = list(TASKS.items())[::1 if size_index % 2 == 0 else -1]
        for name, function in ordered_tasks:
            checkpoint = checkpoint_dir / f"{n}_{name}.json"
            if checkpoint.exists():
                cached = json.loads(checkpoint.read_text())
                if cached["fingerprint"] != fingerprint:
                    raise ValueError(f"Invalid checkpoint {checkpoint.name}")
                all_timings.extend(cached["timings"])
                checks.append(cached["correctness"])
                if n == len(full) and name in ["dashboard_cube", "monthly_counts", "weather_statistics"]:
                    full_results[name] = pd.read_csv(output / f"eda_{name}.csv")
                print(f"Resume {n:,} {name}", flush=True)
                continue
            for warm in range(warmups):
                order = ["cpu_pandas", "gpu_cudf"] if warm % 2 == 0 else ["gpu_cudf", "cpu_pandas"]
                results = {backend: function(cpu if backend == "cpu_pandas" else gpu) for backend in order}
                synchronize()
                # Match every warmup's result, not just the first successful operation.
                evidence, canonical = compare_results(results["cpu_pandas"], results["gpu_cudf"], name)
                evidence["n_rows"] = n
                del results
                gc.collect()
            task_times = []
            for repeat in range(1, repeats + 1):
                order = ["cpu_pandas", "gpu_cudf"] if repeat % 2 else ["gpu_cudf", "cpu_pandas"]
                for backend in order:
                    seconds, result = measure(function, cpu if backend == "cpu_pandas" else gpu,
                                              synchronize if backend == "gpu_cudf" else None)
                    task_times.append({"backend": backend, "task": name, "n_rows": n,
                                       "repeat": repeat, "seconds": seconds,
                                       "timing_scope": "compute_only_resident_data_wall_synchronized"})
                    del result
            if n == len(full) and name in ["dashboard_cube", "monthly_counts", "weather_statistics"]:
                canonical.to_csv(output / f"eda_{name}.csv", index=False)
                full_results[name] = canonical
            write_json(checkpoint, {"fingerprint": fingerprint, "timings": task_times, "correctness": evidence})
            all_timings.extend(task_times)
            checks.append(evidence)
            med = pd.DataFrame(task_times).groupby("backend").seconds.median()
            print(f"Done {n:,} {name}: CPU {med['cpu_pandas']:.6f}s / GPU {med['gpu_cudf']:.6f}s = {med['cpu_pandas']/med['gpu_cudf']:.2f}x; correct", flush=True)
            del canonical
            environment["resource_snapshots"].append({"stage": f"after_{n}_{name}", **gpu_snapshot()})
            write_json(output / "environment.json", environment)
        del gpu
        if positions is not None:
            del cpu
        gc.collect()
    timings = pd.DataFrame(all_timings).sort_values(["n_rows", "task", "repeat", "backend"])
    timings.to_csv(output / "benchmark_timings.csv", index=False)
    summary = timings.groupby(["task", "n_rows", "backend"]).seconds.median().unstack("backend").reset_index()
    summary = summary.rename(columns={"cpu_pandas": "cpu_median_seconds", "gpu_cudf": "gpu_median_seconds"})
    summary["speedup"] = summary.cpu_median_seconds / summary.gpu_median_seconds
    summary["correct"] = True
    summary.to_csv(output / "benchmark_summary.csv", index=False)
    pd.DataFrame(setup).to_csv(output / "setup_timings.csv", index=False)
    write_json(output / "correctness.json", {"all_passed": all(e["correct"] for e in checks),
                "integer_counts_and_keys": "exact equality", "float_tolerances": {"rtol": RTOL, "atol": ATOL}, "checks": checks})
    weekdays = full.groupby(["Start_DayOfWeek", "Start_Hour", "Severity"], dropna=False).size().reset_index(name="n")
    weekdays.to_csv(output / "eda_weekday_hour.csv", index=False)
    environment["finished_utc"] = now()
    environment["postflight"] = gpu_snapshot()
    write_json(output / "environment.json", environment)
    validation = validate_outputs(output)
    write_json(output / "validation.json", validation)
    write_json(output / "COMPLETE.json", {"finished_utc": now(), "run_fingerprint": fingerprint, **validation})
    print(json.dumps(validation, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/us_accidents_clean"))
    parser.add_argument("--output-dir", type=Path, default=Path("rapids_results_v2"))
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=3)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-manifest", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.make_manifest:
        make_manifest(args.data_dir, args.output_dir, args.repo)
    elif args.run:
        # One process per result folder; a crashed process releases the OS lock.
        with (args.output_dir / ".run.lock").open("w") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Another benchmark is already using this result folder")
            run_benchmark(args.data_dir, args.output_dir, args.repeats, args.warmups)
    else:
        print(json.dumps(validate_outputs(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
