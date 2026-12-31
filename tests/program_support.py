"""Saved results built by hand, for the tests of `incr.program`."""

import json
from pathlib import Path

import increment as incr
from increment.cells import Decision
from increment.result import Result, ResultRow
from increment.sample_ratio import SampleRatio

# Programmes integrated on a dense grid.
CASES = json.loads((Path(__file__).parent / "program_effects.json").read_text())["cases"]
HALVES = incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent")
CONSISTENT = SampleRatio({}, None, "consistent")
UNAVAILABLE = SampleRatio({}, None, "unavailable")
MISMATCH = SampleRatio({"a": 1, "b": 2}, {"a": 0.5, "b": 0.5}, "mismatch")


def row(arm="b", *, metric="y", **fields):
    return ResultRow(metric=metric, arm=arm, **fields)


def result(rows, metrics=None, *, sequential=None, design=None, sample_ratio=CONSISTENT):
    if design is None and sequential is not None:
        design = HALVES
    spec = incr.Spec(
        metrics=metrics or [incr.mean("y")],
        sequential=sequential,
        design=design,
    )
    return Result(
        rows=tuple(rows),
        spec=spec,
        decision=Decision("not_evaluated", ("primary_unavailable",)),
        sample_ratio=sample_ratio,
        provenance={},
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
        "scale": "lift",
        "method": "welch",
        "control_arm": "a",
        "finding": "inconclusive",
    }
    return row(**{**base, **fields})
