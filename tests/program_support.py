"""Saved results built by hand, for the tests of `incr.program`."""

import json
from datetime import date, datetime, timedelta
from functools import partial

import polars as pl

import increment as incr
from increment import measure
from increment.cells import Decision
from increment.result import Result, ResultRow
from increment.sample_ratio import SampleRatio

HALVES = incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent")
CONSISTENT = SampleRatio({}, None, "consistent")
UNAVAILABLE = SampleRatio({}, None, "unavailable")
MISMATCH = SampleRatio({"a": 1, "b": 2}, {"a": 0.5, "b": 0.5}, "mismatch")


def row(arm="b", *, metric="y", **fields):
    return ResultRow(metric=metric, arm=arm, **fields)


def result(
    rows,
    metrics=None,
    *,
    sequential=None,
    date=None,
    sample_ratio=CONSISTENT,
    created=None,
    measures=None,
    design=None,
):
    if design is None and sequential is not None:
        design = HALVES
    spec = incr.Spec(
        metrics=metrics or [incr.mean("y")], date=date, sequential=sequential, design=design
    )
    provenance = {}
    if created is not None:
        provenance["created"] = created
    if measures is not None:
        provenance["measures"] = json.dumps(measures)
    return Result(
        rows=tuple(rows),
        spec=spec,
        decision=Decision("not_evaluated", ("primary_unavailable",)),
        sample_ratio=sample_ratio,
        provenance=provenance,
    )


def arms_row(*, n_control=5000, n_treatment=5000, arm_errors=True, **fields):
    """A plain mean with control 10, treatment 11, errors 0.3 and 0.4 on the arms' averages."""
    extra = {"control_se": 0.3, "treatment_se": 0.4} if arm_errors else {}
    base = {
        "control": 10.0,
        "treatment": 11.0,
        "n_control": n_control,
        "n_treatment": n_treatment,
        "diff": 1.0,
        "diff_se": 0.5,
        "lift": 0.1,
        "log_lift_se": 0.04,
        "extra": extra,
    }
    return row(**{**base, **fields})


def warehouse(con):
    """200 units, each with an amount one day and twenty days after exposure: the events, and what
    makes exposures with the `measures` given."""
    units = [f"u{i:03d}" for i in range(200)]
    at = [datetime(2025, 3, 3, 9) + timedelta(hours=i) for i in range(200)]
    log = {"user": units, "arm": ["a" if i % 2 else "b" for i in range(200)], "at": at}
    events = {
        "user": [u for u in units for _ in range(2)],
        "ts": [t + offset for t in at for offset in (timedelta(days=1), timedelta(days=20))],
        "amount": [v for i in range(200) for v in (float(i % 5 + 1), 100.0)],
    }
    con.create_table("log", pl.DataFrame(log).to_arrow())
    con.create_table("events", pl.DataFrame(events).to_arrow())
    return measure.Events(con.table("events"), time="ts"), partial(
        incr.Exposures,
        con.table("log"),
        unit="user",
        arm="arm",
        exposed="at",
        start=date(2025, 3, 3),
        end=date(2025, 3, 8),
        observed_through=date(2025, 3, 31),
    )
