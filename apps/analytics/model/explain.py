"""Feature importance and SHAP for the Random Forest tab, read from the run bundle (``data/ml_binary/``).

Two sources, two models, named apart on the page:
- ``rf_feature_importance/``: impurity importance of a GPU Random Forest (cuML) trained on a stratified 10% sample of
  each chronological split (``scripts/rf_feature_importance.py`` @ 2abd74f). It is not the baseline Random Forest.
- ``shap/selected_refit/``: SHAP values (``shap.TreeExplainer``, tree-path-dependent) of the pipeline's selected model
  refit on fit + validation, the "Random Forest (refit)" entry of the Baseline tab, for 3,000 accidents drawn at random
  from the chronological test, plus 20 single-accident explanations (10 per actual class) from that cohort. The values
  are on the probability scale: each one is the change in P(more severe) a feature brings to that accident, and the
  base value plus all of them is the model's P(more severe).

Every number shown comes from these files. The loader recomputes the SHAP summary and the single-accident rows from
the cohort and checks the files against each other and against the baseline run (``load_explain``). Their SHA-256 is
in the bundle's RUN.json and is checked with the bundle.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BaselineRun

IMPORTANCE_DIR = "rf_feature_importance"
SHAP_DIR = "shap/selected_refit"
FILES = {
    "importance": f"{IMPORTANCE_DIR}/random_forest_feature_importance.csv",
    "importance_metrics": f"{IMPORTANCE_DIR}/random_forest_feature_importance_metrics.json",
    "global": f"{SHAP_DIR}/shap_global_importance.csv",
    "local": f"{SHAP_DIR}/shap_local_explanations.csv",
    "values": f"{SHAP_DIR}/shap_cohort_values.parquet",
    "features": f"{SHAP_DIR}/shap_cohort_features.parquet",
    "meta": f"{SHAP_DIR}/shap_meta.json",
    "done": f"{SHAP_DIR}/DONE.json",
}
# RUN.json names the importance source; these are used when it does not.
IMPORTANCE_LABEL = "GPU Random Forest (cuML), stratified 10% sample"
IMPORTANCE_SHORT = "GPU RF (cuML, 10%)"
SHAP_MODEL = "Random Forest (refit)"
THRESHOLD = 0.5  # the refit labels an accident more severe when P(more severe) >= 0.5 (checked on the cohort)
TOL = 1e-9  # the same number copied between two files
ADDITIVITY_TOL = 1e-6  # base value + SHAP values vs P(more severe)
VALUE_TOL = 1e-4  # a feature value written as text in the local file vs the cohort's float32
SAMPLE_SLACK = 2  # a stratified 10% sample rounds once per class
TOP_FEATURES = 12  # bars in the importance chart (the chosen feature is added when it ranks lower)
MAX_GROUPS = 12  # groups in a category chart: the most common ones
MAX_STEPS = 8  # features named in a waterfall; the rest are summed into one bar
NUMERIC_BINS = 10  # equal-count bins for the average line of a numeric feature with many values
SCORE_COLS = ("y_true", "y_pred", "p_more_severe")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")  # Start_DayOfWeek is pandas dt.dayofweek (Monday = 0)
OUTCOMES = ("caught", "missed", "false_alarm", "correct")  # display order of the single-accident explanations
OUTCOME_NAMES = {"caught": "Caught", "missed": "Missed", "false_alarm": "False alarm", "correct": "Correct, less severe"}
LABELS = {
    "Road_Type": "Road type", "Start_Lat": "Latitude", "Start_Lng": "Longitude", "Pressure(in)": "Pressure (in)",
    "Wind_Speed(mph)": "Wind speed (mph)", "State": "State", "Region": "Region", "Crossing": "Crossing",
    "Traffic_Signal": "Traffic signal", "Temperature(F)": "Temperature (°F)", "Timezone": "Time zone",
    "Weather_Group": "Weather", "Start_Hour": "Hour of day", "Wind_Direction": "Wind direction",
    "Start_DayOfWeek": "Day of week", "Is_Weekend": "Weekend", "Humidity(%)": "Humidity (%)", "Stop": "Stop sign",
    "Junction": "Junction", "Station": "Station", "Sunrise_Sunset": "Day or night", "Is_Rush_Hour": "Rush hour",
    "Visibility(mi)": "Visibility (mi)", "Precipitation(in)": "Precipitation (in)", "Amenity": "Amenity",
    "Weather_Windy": "Windy", "Is_Holiday": "Holiday", "Give_Way": "Give-way sign", "Railway": "Railway",
    "Traffic_Calming": "Traffic calming", "No_Exit": "No exit", "Bump": "Speed bump", "Roundabout": "Roundabout",
}


def label(feature: str) -> str:
    return LABELS.get(feature, feature.replace("_", " "))


class _Invalid(ValueError):
    pass


@dataclass
class Explain:
    root: Path
    status: str = "missing"  # missing | invalid | ready
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    importance: pd.DataFrame | None = None  # feature, importance (share of the impurity decrease), rank
    importance_metrics: dict = field(default_factory=dict)
    importance_label: str = IMPORTANCE_LABEL
    importance_short: str = IMPORTANCE_SHORT
    shap: pd.DataFrame | None = None  # feature, mean_abs_shap, mean_shap, rank (shap_global_importance.csv)
    values: pd.DataFrame | None = None  # cohort SHAP values by row_id, with y_true, y_pred, p_more_severe
    features: pd.DataFrame | None = None  # cohort feature values by row_id
    local: pd.DataFrame | None = None  # shap_local_explanations.csv
    meta: dict = field(default_factory=dict)
    day_names: bool = False  # Start_DayOfWeek shown as Mon..Sun (only when its weekend rows match Is_Weekend)

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    @property
    def feature_names(self) -> list[str]:
        """Every feature, largest mean |SHAP| first."""
        return list(self.shap.sort_values("rank")["feature"])

    @property
    def base_value(self) -> float:
        return float(self.meta["base_value"])

    @property
    def cohort_rows(self) -> int:
        return len(self.values)


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise _Invalid(f"{path.name} is not valid JSON ({exc}).") from exc


def _csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise _Invalid(f"{path.name} cannot be read as CSV ({exc}).") from exc


def _parquet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        if isinstance(exc, FileNotFoundError):
            raise
        raise _Invalid(f"{path.name} cannot be read as Parquet ({exc}).") from exc


def _need(frame: pd.DataFrame, cols, name: str) -> None:
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise _Invalid(f"{name} lacks the column(s) {', '.join(missing)}.")


def load_explain(root: Path, baseline: BaselineRun | None = None) -> Explain:
    """Read and cross-check the importance and SHAP files under the bundle folder ``root``. Never raises on bad data:
    the status and messages say what is wrong."""
    root = Path(root).expanduser()
    e = Explain(root=root)
    e.missing_files = [f for f in FILES.values() if not (root / f).is_file()]
    if e.missing_files:
        return e
    try:
        _read(e, root, baseline)
        _check(e, baseline)
    except FileNotFoundError as exc:  # a file vanished while the bundle was being replaced
        e.missing_files = [Path(exc.filename).name if exc.filename else str(exc)]
        return e
    except (_Invalid, KeyError, TypeError, ValueError, IndexError) as exc:
        e.errors.append(str(exc) if isinstance(exc, _Invalid)
                        else f"The importance or SHAP files cannot be read ({type(exc).__name__}: {exc}).")
    e.status = "invalid" if e.errors else "ready"
    return e


def _read(e: Explain, root: Path, b: BaselineRun | None) -> None:
    source = ((b.run if b is not None else {}) or {}).get("rf_feature_importance_source") or {}
    e.importance_label = source.get("label") or IMPORTANCE_LABEL
    e.importance_short = source.get("short_label") or IMPORTANCE_SHORT
    e.importance = _csv(root / FILES["importance"])
    _need(e.importance, ("feature", "importance", "importance_percent", "rank"), FILES["importance"])
    e.importance_metrics = _json(root / FILES["importance_metrics"])
    if not isinstance(e.importance_metrics, dict):
        raise _Invalid(f"{FILES['importance_metrics']} must be a JSON object.")
    e.shap = _csv(root / FILES["global"])
    _need(e.shap, ("feature", "mean_abs_shap", "mean_shap", "rank"), FILES["global"])
    e.local = _csv(root / FILES["local"])
    _need(e.local, ("row_id", *SCORE_COLS, "feature", "value", "contribution", "base_value"), FILES["local"])
    values = _parquet(root / FILES["values"])
    features = _parquet(root / FILES["features"])
    _need(values, ("row_id", *SCORE_COLS), FILES["values"])
    _need(features, ("row_id",), FILES["features"])
    e.values, e.features = values.set_index("row_id"), features.set_index("row_id")
    e.meta = _json(root / FILES["meta"])
    if not isinstance(e.meta, dict) or "base_value" not in e.meta:
        raise _Invalid(f"{FILES['meta']} must be a JSON object with a base_value.")
    e.meta["_done"] = _json(root / FILES["done"])


def _ok(e: Explain, ok: bool, passed: str, failed: str) -> None:
    (e.checks if ok else e.errors).append(passed if ok else failed)


def _check(e: Explain, b: BaselineRun | None) -> None:
    imp, glob, values, feats = e.importance, e.shap, e.values, e.features
    names = [c for c in values.columns if c not in SCORE_COLS]
    same = (imp["feature"].is_unique and glob["feature"].is_unique and set(imp["feature"]) == set(glob["feature"])
            == set(names) == set(feats.columns))
    _ok(e, same, f"The impurity importance, the SHAP summary and both SHAP cohort files list the same {len(names)} "
                 "features, each once.",
        "The importance and SHAP files do not list the same features once each.")
    if not same:
        return

    v = imp["importance"].to_numpy(float)
    order = imp.sort_values("rank")["importance"].to_numpy(float)
    _ok(e, bool((v >= 0).all() and abs(v.sum() - 1) <= 1e-6 and sorted(imp["rank"]) == list(range(1, len(imp) + 1))
                and (np.diff(order) <= TOL).all() and np.allclose(imp["importance_percent"], 100 * v, atol=1e-4)),
        f"Impurity importances are non-negative, sum to 1 and are ranked largest first ({FILES['importance']}).",
        f"{FILES['importance']}: importances must be non-negative, sum to 1 and be ranked largest first.")
    m = e.importance_metrics
    if b is not None and b.ready and all(k in m for k in ("train_rows", "test_rows", "sample_fraction_per_split")):
        c, f = b.counts, float(m["sample_fraction_per_split"])
        near = (abs(m["train_rows"] - f * c["development_sample"]) <= SAMPLE_SLACK
                and abs(m["test_rows"] - f * c["chronological_test_sample"]) <= SAMPLE_SLACK)
        _ok(e, near, f"The importance sample is {f:.0%} of each chronological split: {m['train_rows']:,} of "
                     f"{c['development_sample']:,} training rows and {m['test_rows']:,} of "
                     f"{c['chronological_test_sample']:,} test rows.",
            f"{FILES['importance_metrics']}: {m['train_rows']:,} / {m['test_rows']:,} rows are not {f:.0%} of the "
            "baseline run's development and chronological test rows.")

    meta, done = e.meta, e.meta["_done"]
    pick = b.pipeline_pick if b is not None else meta.get("model")
    _ok(e, meta.get("model") == pick and meta.get("role") == "selected_refit" and meta.get("class_index") == 1,
        f"SHAP explains the pipeline's selected model, {meta.get('model')}, refit on fit + validation, for the "
        "more-severe class.",
        f"{FILES['meta']} does not describe the refit of the selected model ({pick}) for the more-severe class.")
    test_rows = b.counts["chronological_test_sample"] if b is not None and b.ready else meta.get("test_rows")
    ids_ok = values.index.is_unique and list(values.index) == list(feats.index)
    _ok(e, ids_ok and meta.get("cohort_rows") == done.get("rows") == len(values) and meta.get("test_rows") == test_rows,
        f"The cohort is {len(values):,} chronological test accidents (of {test_rows:,}); {FILES['meta']}, DONE.json and "
        "both cohort files agree on it, row for row.",
        "The SHAP cohort files, shap_meta.json and DONE.json disagree on the cohort or its test-split size.")

    s = values[names].to_numpy(float)
    p = values["p_more_severe"].to_numpy(float)
    gap = float(np.abs(e.base_value + s.sum(axis=1) - p).max())
    _ok(e, gap <= ADDITIVITY_TOL,
        f"Base value ({e.base_value:.2f}) + the {len(names)} SHAP values = P(more severe) for every cohort accident "
        f"(largest gap {gap:.1e}).",
        f"Base value + SHAP values differ from P(more severe) by up to {gap:.2e}.")
    _ok(e, bool((values["y_pred"].to_numpy() == (p >= THRESHOLD)).all()),
        f"The predicted label is P(more severe) ≥ {THRESHOLD} for all {len(values):,} cohort accidents.",
        f"The cohort's predicted labels do not follow P(more severe) ≥ {THRESHOLD}.")

    g = glob.set_index("feature")
    mean_abs, mean = np.abs(values[names]).mean(), values[names].mean()
    ranks = mean_abs.rank(ascending=False, method="first").astype(int)
    _ok(e, bool(np.allclose(g.loc[names, "mean_abs_shap"], mean_abs, rtol=0, atol=TOL)
                and np.allclose(g.loc[names, "mean_shap"], mean, rtol=0, atol=TOL)
                and (g.loc[names, "rank"] == ranks).all()),
        f"{FILES['global']} equals the mean |SHAP| and mean SHAP of the cohort, ranked by mean |SHAP|.",
        f"{FILES['global']} differs from the mean |SHAP| or mean SHAP of the cohort.")

    _ok(e, _local_matches(e, names),
        f"The {e.local['row_id'].nunique()} single-accident explanations ({_per_class(e)}) are cohort accidents with "
        "the same SHAP values, feature values and scores.",
        f"{FILES['local']} does not match the cohort (row, SHAP value, feature value or score).")

    if "Start_DayOfWeek" in feats and "Is_Weekend" in feats:
        dow, wk = feats["Start_DayOfWeek"].astype("Int64"), feats["Is_Weekend"].astype("Int64")
        e.day_names = bool(((dow >= 5).astype("Int64") == wk).all() and dow.dropna().between(0, 6).all())
        if e.day_names:
            e.checks.append("Start_DayOfWeek 5 and 6 are exactly the weekend accidents, so 0 is Monday.")
        else:
            e.warnings.append("Start_DayOfWeek does not line up with Is_Weekend, so the day of week is shown as a number.")


def _per_class(e: Explain) -> str:
    n = e.local.groupby("row_id")["y_true"].first().value_counts()
    return f"{int(n.get(1, 0))} more severe, {int(n.get(0, 0))} less severe"


def _local_matches(e: Explain, names: list[str]) -> bool:
    loc, values, feats = e.local, e.values, e.features
    if not set(loc["row_id"]) <= set(values.index) or set(loc["feature"]) != set(names):
        return False
    if not loc.groupby("row_id")["feature"].apply(lambda f: f.is_unique and len(f) == len(names)).all():
        return False
    if not np.allclose(loc["base_value"].astype(float), e.base_value, rtol=0, atol=TOL):
        return False
    for rid, rows in loc.groupby("row_id"):
        r = rows.set_index("feature")
        if not np.allclose(r.loc[names, "contribution"].astype(float), values.loc[rid, names].astype(float), rtol=0, atol=TOL):
            return False
        if any(int(rows[c].iloc[0]) != int(values.loc[rid, c]) for c in ("y_true", "y_pred")) or \
                abs(float(rows["p_more_severe"].iloc[0]) - float(values.loc[rid, "p_more_severe"])) > TOL:
            return False
        for f in names:
            if not _same_value(r.loc[f, "value"], feats.loc[rid, f]):
                return False
    return True


def _same_value(text, cohort) -> bool:
    if pd.isna(cohort):
        return pd.isna(text) or str(text) in ("", "nan", "<NA>", "None")
    try:
        return abs(float(text) - float(cohort)) <= VALUE_TOL * max(1.0, abs(float(cohort)))
    except (TypeError, ValueError):
        return str(text) == str(cohort)


# ----------------------------------------------------------------------------
# Rows for the charts and their headings
# ----------------------------------------------------------------------------
def importance_rows(e: Explain, chosen: str | None = None, top: int = TOP_FEATURES) -> pd.DataFrame:
    """The ``top`` features by mean |SHAP| (plus ``chosen`` when it ranks lower), with both measures and both ranks."""
    g = e.shap.set_index("feature")
    i = e.importance.set_index("feature")
    keep = e.feature_names[:top]
    if chosen in g.index and chosen not in keep:
        keep.append(chosen)
    return pd.DataFrame({
        "feature": keep, "label": [label(f) for f in keep],
        "shap": [float(g.loc[f, "mean_abs_shap"]) for f in keep], "shap_rank": [int(g.loc[f, "rank"]) for f in keep],
        "impurity": [float(i.loc[f, "importance"]) for f in keep], "impurity_rank": [int(i.loc[f, "rank"]) for f in keep],
    })


def importance_takeaway(e: Explain) -> str:
    s = e.shap.sort_values("rank")["feature"].iloc[0]
    i = e.importance.sort_values("rank")["feature"].iloc[0]
    if s == i:
        return f"{label(s)} matters most by both measures"
    return f"{label(s)} has the largest SHAP impact; {label(i)} the largest impurity importance"


def kind(e: Explain, feature: str) -> str:
    """'category' (named groups, ordered by their average SHAP), 'flag' (0/1 shown as Yes/No), 'day' (Mon..Sun) or
    'numeric'."""
    col = e.features[feature]
    if feature == "Start_DayOfWeek" and e.day_names:
        return "day"
    if isinstance(col.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(col.dtype) or col.dtype == object:
        return "category"
    if set(pd.unique(col.dropna().astype(float))) <= {0.0, 1.0}:
        return "flag"
    return "numeric"


@dataclass
class Dependence:
    feature: str
    kind: str
    groups: pd.DataFrame | None = None  # group, mean, count (category, flag, day)
    points: pd.DataFrame | None = None  # row_id, x, shap (numeric)
    bins: pd.DataFrame | None = None  # x, shap, count: the average line (numeric)
    shown: int = 0  # groups drawn
    total: int = 0  # groups in the cohort

    @property
    def label(self) -> str:
        return label(self.feature)


def dependence(e: Explain, feature: str) -> Dependence:
    """How one feature's value relates to its SHAP value over the cohort."""
    k = kind(e, feature)
    x, s = e.features[feature], e.values[feature].astype(float)
    if k == "numeric":
        x = x.astype(float)
        pts = pd.DataFrame({"row_id": e.values.index, "x": x.to_numpy(), "shap": s.to_numpy()}).dropna()
        if pts["x"].nunique() <= 24:
            key = pts["x"]
        else:
            key = pd.qcut(pts["x"], NUMERIC_BINS, duplicates="drop")
        bins = pts.groupby(key, observed=True).agg(x=("x", "mean"), shap=("shap", "mean"), count=("shap", "size"))
        return Dependence(feature, k, points=pts, bins=bins.reset_index(drop=True))
    if k == "flag":
        g = np.where(x.astype(float) == 1, "Yes", "No")
        order = ["Yes", "No"]
    elif k == "day":
        g = [DAYS[int(v)] for v in x]
        order = list(DAYS)
    else:
        g = x.astype(object).where(x.notna(), "Missing").astype(str).to_numpy()
        order = None
    d = pd.DataFrame({"group": g, "shap": s.to_numpy()}).groupby("group").agg(mean=("shap", "mean"), count=("shap", "size"))
    total = len(d)
    if order is not None:
        d = d.reindex([o for o in order if o in d.index])
    else:
        d = d.sort_values(["count", "mean"], ascending=[False, False]).head(MAX_GROUPS).sort_values("mean", ascending=False)
    return Dependence(feature, k, groups=d.reset_index(), shown=len(d), total=total)


def signed(x: float, digits: int = 3) -> str:
    """+0.154 / −0.119, with a true minus sign for headings."""
    return f"{x:+.{digits}f}".replace("-", "\u2212")


def _moves(x: float) -> str:
    return "raises" if x > 0 else ("lowers" if x < 0 else "does not move")


def dependence_takeaway(d: Dependence) -> str:
    lab = d.label
    if d.kind == "numeric":
        b = d.bins
        lo, hi = float(b["shap"].iloc[0]), float(b["shap"].iloc[-1])
        return f"{lab}: {signed(lo)} on average at its lowest values, {signed(hi)} at its highest"
    g = d.groups.set_index("group")["mean"]
    if len(g) == 1:
        return f"{lab}: every cohort accident is {g.index[0]} (average SHAP {signed(float(g.iloc[0]))})"
    if d.kind == "flag":
        yes, no = float(g["Yes"]), float(g["No"])
        return (f"{lab} = Yes {_moves(yes)} P(more severe) by {abs(yes):.3f} on average; "
                f"No {_moves(no)} it by {abs(no):.3f}")
    top, bot = g.idxmax(), g.idxmin()
    hi, lo = float(g[top]), float(g[bot])
    if hi > 0 > lo:
        return f"{top} raises P(more severe) by {hi:.3f} on average; {bot} lowers it by {-lo:.3f}"
    if lo >= 0:
        return f"Every {lab.lower()} group raises P(more severe) on average; {top} most ({signed(hi)})"
    return f"Every {lab.lower()} group lowers P(more severe) on average; {bot} most ({signed(lo)})"


def outcome(y_true: int, y_pred: int) -> str:
    return {(1, 1): "caught", (1, 0): "missed", (0, 1): "false_alarm", (0, 0): "correct"}[(int(y_true), int(y_pred))]


def records(e: Explain) -> pd.DataFrame:
    """The single-accident explanations: row_id, y_true, y_pred, p, outcome; by outcome, then highest P first."""
    r = e.local.groupby("row_id", sort=False)[list(SCORE_COLS)].first().reset_index()
    r = r.rename(columns={"p_more_severe": "p"})
    r["outcome"] = [outcome(t, p) for t, p in zip(r["y_true"], r["y_pred"])]
    r["order"] = r["outcome"].map(OUTCOMES.index)
    return r.sort_values(["order", "p", "row_id"], ascending=[True, False, True]).drop(columns="order").reset_index(drop=True)


def default_record(e: Explain) -> str:
    """The false alarm with the highest P(more severe), else the first record: false alarms are what the precision
    drop on the chronological test is made of."""
    r = records(e)
    fa = r[r["outcome"] == "false_alarm"]
    return str((fa if not fa.empty else r)["row_id"].iloc[0])


def record_name(rec: pd.Series) -> str:
    return f"{OUTCOME_NAMES[rec['outcome']]} · {rec['row_id']} · P {rec['p']:.3f}"


def show_value(e: Explain, feature: str, value) -> str:
    k = kind(e, feature)
    if pd.isna(value) or str(value) in ("", "nan", "<NA>"):
        return "missing"
    if k == "flag":
        return "Yes" if float(value) == 1 else "No"
    if k == "day":
        return DAYS[int(float(value))]
    if k == "numeric":
        return f"{float(value):.6g}"
    return str(value)


def waterfall(e: Explain, row_id: str, top: int = MAX_STEPS) -> pd.DataFrame:
    """One accident's path from the base value to its P(more severe): the ``top`` largest contributions, then the
    others summed. Columns: feature (None for the sum), label, contribution, start, end."""
    rows = e.local[e.local["row_id"] == row_id].copy()
    rows["size"] = rows["contribution"].abs()
    rows = rows.sort_values(["size", "feature"], ascending=[False, True])
    head, rest = rows.head(top), rows.iloc[top:]
    steps = [{"feature": r.feature, "label": f"{label(r.feature)} = {show_value(e, r.feature, r.value)}",
              "contribution": float(r.contribution)} for r in head.itertuples()]
    if len(rest):
        steps.append({"feature": None, "label": f"{len(rest)} other features", "contribution": float(rest["contribution"].sum())})
    d = pd.DataFrame(steps)
    d["end"] = e.base_value + d["contribution"].cumsum()
    d["start"] = d["end"] - d["contribution"]
    return d


def record_takeaway(rec: pd.Series, steps: pd.DataFrame) -> str:
    p = rec["p"]
    lead = {"caught": f"Caught: P(more severe) {p:.3f} for a more-severe accident",
            "missed": f"Missed: P(more severe) {p:.3f} for a more-severe accident",
            "false_alarm": f"False alarm: P(more severe) {p:.3f} for a less-severe accident",
            "correct": f"Correct: P(more severe) {p:.3f} for a less-severe accident"}[rec["outcome"]]
    named = steps[steps["feature"].notna()]
    if named.empty:
        return lead
    first = named.iloc[0]
    return f"{lead}; {first['label']} moves it most ({signed(first['contribution'])})"
