"""Run one case through the implementation named by IMPL: `new` (incr) or `old` (increment)."""

import json
import os
import tempfile
import warnings
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

FIELDS = (
    "control_level",
    "treatment_level",
    "diff",
    "diff_se",
    "diff_df",
    "diff_lower",
    "diff_upper",
    "lift",
    "lift_lower",
    "lift_upper",
    "p_value",
    "reason",
)


def _columns(case, number):
    """One row per unit: arm, the case's y, w and x columns, and a unit id."""
    arms = case["arms"]
    columns = {"arm": [label for label, arm in arms.items() for _ in arm["y"]]}
    for name in next(iter(arms.values())):
        columns[name] = [number(value) for arm in arms.values() for value in arm[name]]
    return columns | {"unit": list(range(len(columns["arm"])))}


def _new_runtime(case):
    """Analyze the case with incr.analyze."""
    import incr
    import polars as pl

    kind = case["metric"]["kind"]
    covariate = "x" if case["metric"]["covariate"] else None
    if kind == "ratio":
        metric = incr.ratio("y", "w", covariate=covariate)
    else:
        metric = getattr(incr, kind)("y", covariate=covariate)
    result = incr.analyze(
        pl.DataFrame(_columns(case, lambda value: value)),
        arm="arm",
        control=case["control"],
        metrics=[metric],
        alpha=case["alpha"],
        alternative=case["alternative"],
    )
    return {row["arm"]: _new_row(row) for row in result.to_dicts(detail="full")}


def _new_row(row):
    """A full result row of incr under the case field names."""
    levels = {"control_level": row["control"], "treatment_level": row["treatment"]}
    return levels | {field: row[field] for field in FIELDS[2:]}


def _new_planning(case):
    """Solve the case with incr.sample_size, incr.power or incr.mde."""
    import incr

    arguments = dict(case)
    baseline = dict(arguments.pop("baseline"))
    constructor = getattr(incr.Baseline, baseline.pop("kind"))
    plan = getattr(incr, arguments.pop("solve"))(constructor(**baseline), **arguments)
    return {
        "n_control": plan.n_control,
        "n_treatment": plan.n_treatment,
        "power": plan.power,
        "lift": plan.lift,
    }


def _old_runtime(case):
    """Analyze the case with increment.from_frame and increment.run."""
    import polars as pl

    import increment
    from increment.errors import CodedError

    kind, alpha, alternative = case["metric"]["kind"], case["alpha"], case["alternative"]
    method = {}
    if case["metric"]["covariate"]:
        method = {"decision_method": increment.Method.cuped(covariates="x")}
    if kind == "ratio":
        metric = increment.MetricSpec(
            name="m", type="ratio", numerator="y", denominator="w", **method
        )
    else:
        metric = increment.MetricSpec(name="m", type="mean", value_column="y", **method)
    plan = None
    if (alpha, alternative) != (0.05, "two-sided"):
        plan = increment.AnalysisPlan(alpha=alpha, alternative=alternative, primary="m")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            experiment, reader = increment.from_frame(
                pl.DataFrame(_columns(case, float)),
                shape="summary",
                unit="unit",
                group="arm",
                control=case["control"],
                metrics=[metric],
                plan=plan,
            )
            rows = increment.run(experiment, reader).readout()
    except CodedError as refusal:
        unavailable = dict.fromkeys(FIELDS) | {"reason": refusal.code}
        return {label: unavailable for label in case["arms"] if label != case["control"]}
    return {row.group_id: _old_row(row) for row in rows}


def _old_row(row):
    """A readout row of increment under the case field names."""
    return {
        "control_level": row.mean_control,
        "treatment_level": row.mean_treat,
        "diff": row.abs_diff,
        "diff_se": row.abs_se,
        "diff_df": row.abs_reference_df,
        "diff_lower": row.abs_lb,
        "diff_upper": row.abs_ub,
        "lift": row.lift and row.lift.value,
        "lift_lower": row.lift and row.lift.lb,
        "lift_upper": row.lift and row.lift.ub,
        "p_value": row.p_value(),
        "reason": row.failure_code or row.relative_unavailable_reason,
    }


def _old_planning(case):
    """Solve the case with increment.power; its n_per_arm is the treatment arm's size."""
    from increment.errors import CodedError
    from increment.estimators import Baseline, PowerDesign
    from increment.power import (
        ArmPlanningProcedure,
        achieved_power,
        minimum_detectable_effect,
        required_sample_size,
    )

    given = dict(case["baseline"])
    kind, rho = given.pop("kind"), given.pop("rho", 0.0)
    if kind == "mean":
        baseline = Baseline(mean=given["mean"], var=given["sd"] ** 2, cuped_rho=rho)
    elif kind == "conversion":
        baseline = Baseline.from_proportion(given["rate"], cuped_rho=rho)
    else:
        sd_y, sd_w = given["numerator_sd"], given["denominator_sd"]
        baseline = Baseline.from_ratio(
            given["numerator_mean"],
            given["denominator_mean"],
            sd_y**2,
            sd_w**2,
            given["correlation"] * sd_y * sd_w,
            cuped_rho=rho,
        )
    procedure = ArmPlanningProcedure.standard(
        kind, alpha=case["alpha"], alternative=case["alternative"]
    )
    n_control = case.get("n_control")
    n_treatment = case.get("n_treatment") or n_control
    allocation = case.get("allocation") or n_treatment / (n_control + n_treatment)
    design = PowerDesign(power=case.get("power", 0.8), allocation=allocation)
    try:
        if case["solve"] == "sample_size":
            plan = required_sample_size(case["lift"], baseline, procedure, design)
        elif case["solve"] == "power":
            plan = achieved_power(n_treatment, case["lift"], baseline, procedure, design)
        else:
            plan = minimum_detectable_effect(n_treatment, baseline, procedure, design)
    except CodedError as refusal:
        return dict.fromkeys(("n_control", "n_treatment", "power", "lift")) | {
            "reason": refusal.code
        }
    return {
        "n_control": plan.n_total - plan.n_per_arm,
        "n_treatment": plan.n_per_arm,
        "power": plan.power,
        "lift": plan.mde_relative,
        "reason": plan.mde_unavailable_reason,
    }


def _connect(case):
    """An in-memory DuckDB connection holding the case's `exposures` and events tables."""
    import ibis
    import pyarrow as pa

    times, totals = {("exposures", case["exposures"]["columns"][2])}, set()
    for measure in case["measures"].values():
        times.add((measure["table"], measure["time"]))
        totals.add((measure["table"], measure["column"]))
    con = ibis.duckdb.connect()
    if "session_time_zone" in case:
        con.raw_sql(f"SET TimeZone = '{case['session_time_zone']}'")
    for name, table in ({"exposures": case["exposures"]} | case["events"]).items():
        arrays = {}
        for column, values in zip(table["columns"], zip(*table["rows"], strict=True), strict=True):
            if (name, column) in times:
                stamps = [v and datetime.fromisoformat(v) for v in values]
                zone = "UTC" if any(s and s.tzinfo for s in stamps) else None
                if zone:
                    stamps = [s and (s if s.tzinfo else s.replace(tzinfo=UTC)) for s in stamps]
                arrays[column] = pa.array(stamps, pa.timestamp("us", tz=zone))
            elif (name, column) in totals:
                numbers = [v if v is None else float(v) for v in values]
                arrays[column] = pa.array(numbers, pa.float64())
            else:
                arrays[column] = pa.array(values)
        con.create_table(name, pa.table(arrays))
    return con


def _new_warehouse(case):
    """Declare the case as an incr.Experiment and read its units, summary and rows."""
    import incr

    con = _connect(case)
    unit, arm, time = case["exposures"]["columns"][:3]
    by = case.get("by")
    measures, events = {}, {table: con.table(table) for table in case["events"]}
    for name, given in case["measures"].items():
        column = [given["column"]] if given["kind"] == "total" else []
        windows = {"time": given["time"], "days": given["days"], "pre_days": given["pre_days"]}
        measures[name] = getattr(incr, given["kind"])(events[given["table"]], *column, **windows)
    window = {key: case[key] for key in ("start", "end", "observed_through", "utc_offset")}
    exposures = con.table("exposures")
    experiment = incr.Experiment(
        exposures, unit=unit, arm=arm, time=time, measures=measures, **window
    )
    out = {"units": {}}
    for row in experiment.units(by=by).to_pyarrow().to_pylist():
        key, exposed = str(row.pop(unit)), row.pop("exposed_at")
        if exposed.tzinfo:
            exposed = exposed.astimezone(UTC).replace(tzinfo=None)
        out["units"][key] = {
            "arm": row.pop(arm),
            "segment": row.pop(by, None),
            "exposed_at": exposed.isoformat(),
            "exposure_day": str(row.pop("exposure_day")),
        } | row
    names = case.get("summarize", measures)
    try:
        summary = incr.summarize(experiment, metrics=[incr.mean(m) for m in names], by=by)
    except incr.IncrError as refusal:
        kind = type(refusal).__name__
        return out | {"refusal": {"class": kind, "code": refusal.code, "field": refusal.field}}

    def nested(of):
        """of(segment, arm) per enrolled cell, keyed by arm and, with `by`, by segment above it."""
        cells = {
            s: {a: of(s, a) for a in summary.arms if summary.enrolled.get((s, a))}
            for s in summary.segments
        }
        return cells if by else cells[None]

    def level(name, segment, label):
        """The units with a value for a measure in a cell, and their mean."""
        moments = summary.moments.get((name, segment, label))
        n = moments.n if moments else 0
        return {"n": n, "mean": float(moments.mean[0]) if n else None}

    out |= {
        "enrolled": nested(lambda s, a: summary.enrolled[s, a]),
        "conflicting": summary.conflicting,
        "arms": {name: nested(partial(level, name)) for name in names},
    }
    if "metrics" in case:
        metrics = [
            getattr(incr, m["kind"])(*m["columns"], covariate=m["covariate"])
            for m in case["metrics"]
        ]
        request = {key: case[key] for key in ("control", "alpha", "alternative")}
        out["rows"] = {}
        for row in incr.analyze(experiment, metrics=metrics, **request).to_dicts(detail="full"):
            out["rows"].setdefault(row["metric"], {})[row["arm"]] = _new_row(row)
    return out


def _old_definitions(case):
    """Today's definitions: a fact per time column, a metric per measure, CUPED for `pre_days`."""
    unit, arm, time = case["exposures"]["columns"][:3]
    through, minutes = case["observed_through"], round(abs(case["utc_offset"]) * 60)
    cuped = {"decision_method": {"name": "cuped", "variance_reduction": "cuped"}}
    columns, times, metrics, plan, lookback, primary = {}, {}, [], {}, None, None
    for name in case.get("summarize", case["measures"]):
        given = case["measures"][name]
        kind, fact = given["kind"], f"{given['table']}_{given['time']}"
        columns[fact] = columns.get(fact) or given["column"]
        times[fact] = given["table"], given["time"]
        shape = {"type": "mean", "aggregation": "sum" if kind == "total" else "count"}
        shape = {"type": "conversion"} if kind == "occurred" else shape
        window = {"name": name, "entity": unit, "fact": fact, "window_days": given["days"]}
        metrics.append(shape | window)
        lookback = given["pre_days"] or lookback
        plan[name] = {"metric": name} | (cuped if given["pre_days"] else {})
    for metric in case.get("metrics", ()):
        name = "/".join(metric["columns"])
        if metric["kind"] == "ratio":
            parts = [
                {key: part[key] for key in ("fact", "aggregation", "window_days")}
                for part in metrics
                if part["name"] in metric["columns"]
            ]
            if parts[0]["window_days"] != parts[1]["window_days"]:
                continue  # today's package refuses it: definition.ratio.window_mismatch
            ratio = {"name": name, "type": "ratio", "entity": unit}
            metrics.append(ratio | dict(zip(("numerator", "denominator"), parts, strict=True)))
            plan[name] = {"metric": name}
        if metric["covariate"]:
            lookback = case["measures"][metric["covariate"]]["pre_days"]
            plan[name] |= cuped
        primary = plan.pop(name)
    sign = "-" if case["utc_offset"] < 0 else "+"
    experiment = {
        "name": "case",
        "exposure": "exposure",
        "unit": unit,
        "start": case["start"],
        "end": min(case["end"] or through, through),
        "observation_end": through,
        "day_boundary": f"UTC{sign}{minutes // 60:02d}:{minutes % 60:02d}",
        "control_group": min(row[1] for row in case["exposures"]["rows"] if row[1]),
        "plan": {"secondaries": list(plan.values())} | ({"primary": primary} if primary else {}),
    }
    exposure = f"SELECT {unit} AS unit_id, {time} AS ts, {arm} AS group_id FROM exposures"
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": fact,
                "sql": f"SELECT '{fact}' AS event, * FROM {times[fact][0]}",
                "timestamp_column": times[fact][1],
                "entities": [unit],
                "facts": [{"name": fact, "column": column}],
            }
            for fact, column in columns.items()
        ],
        "exposures": [{"name": "exposure", "sql": exposure}],
        "metrics": metrics,
        "experiments": [experiment | ({"n_pre_periods": lookback} if lookback else {})],
    }


def _old_warehouse(case):
    """Run today's definitions for the case and read its counts, exported moments and rows."""
    import pyarrow.parquet as pq

    import increment
    from increment import workflows
    from increment.errors import CodedError

    con, rows, definitions = _connect(case), (), _old_definitions(case)
    skipped = ["units"] + ["enrolled", "arms", "refusal"] * ("by" in case)
    with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Path(directory, "definitions.yaml").write_text(json.dumps(definitions))
        try:
            experiment, reader = increment.from_definitions(
                directory, con, experiment_name="case", on_mixed_assignment="exclude"
            )
            with reader:
                counts = workflows.unit_counts(experiment, reader)
                workflows.export_moments(experiment, reader, Path(directory, "moments.parquet"))
                moments = pq.read_table(Path(directory, "moments.parquet")).to_pylist()
                rows = increment.run(experiment, reader).readout()
        except CodedError as refusal:
            # Cases with one unit per arm have no test result; their counts and means still hold.
            if refusal.code != "family.evidence.incomplete":
                kind = {"class": type(refusal).__name__, "code": refusal.code, "field": None}
                return {"refusal": kind, "not_comparable": ["units"]}
    enrolled = {label: n for label, n in counts.items() if not label.startswith("(")}
    out = {"enrolled": enrolled, "conflicting": sum(counts.values()) - sum(enrolled.values())}
    out |= {"arms": {}, "not_comparable": skipped}
    for name in case.get("summarize", case["measures"]):
        out["arms"][name] = dict.fromkeys(enrolled, {"n": 0, "mean": None})
        for row in moments:
            if row["metric"] == name:
                side = "x" if case["measures"][name]["pre_days"] else "y"
                mean = row[f"ref_{side}"] + row[f"c{side}1"] / row["n"]
                out["arms"][name][row["group_id"]] = {"n": row["n"], "mean": mean}
    if "metrics" in case:
        requested = ["/".join(metric["columns"]) for metric in case["metrics"]]
        defined = {metric["name"] for metric in definitions["metrics"]}
        skipped += ["rows"] * (not defined.issuperset(requested))
        out["rows"] = {name: {} for name in requested}
        for row in rows:
            if row.metric in requested:
                out["rows"][row.metric][row.group_id] = _old_row(row)
    return out


IMPL = os.environ.get("IMPL", "new")
run_runtime = {"new": _new_runtime, "old": _old_runtime}[IMPL]
run_planning = {"new": _new_planning, "old": _old_planning}[IMPL]
run_warehouse = {"new": _new_warehouse, "old": _old_warehouse}[IMPL]
