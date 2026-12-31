"""The numbers that other tools computed for the reference cases, beside the package's own.

`tests/references/<file>.json` holds the saved numbers, written by the generators in
`validation/references/`. A method here gives the package's numbers for one case under the same
names as the saved ones. `LINES` says which saved numbers each row of the table shows and holds.
"""

import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl

import increment as incr
from increment import quantiles
from increment.cells import Key, Test
from increment.compare import compare
from increment.heterogeneity.answers import Difference
from increment.moments import centred
from increment.plan import Decision, select
from increment.result import Result, ResultRow
from increment.sample_ratio import SampleRatio

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "tests" / "references"
KEY = Key("m", "t")
HET = incr.heterogeneity


def cases(file: str) -> list[dict[str, Any]]:
    return json.loads((REFERENCES / f"{file}.json").read_text("utf-8"))["cases"]


def leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    """Each number of a saved value under its path: "two-sided/lift_lower", "selected/0"."""
    if isinstance(value, dict):
        found: dict[str, Any] = {}
        for key, part in value.items():
            found |= leaves(part, f"{prefix}/{key}" if prefix else key)
        return found
    if isinstance(value, list):
        return {f"{prefix}/{i}": part for i, part in enumerate(value)}
    return {prefix: value}


def _arm(y: list[float]) -> Any:
    return centred({"y": np.array(y)}, third=False)


def plain(case: dict[str, Any]) -> dict[str, Any]:
    inputs = case["inputs"]
    cell = compare(KEY, "mean", _arm(inputs["control"]), _arm(inputs["treatment"]))
    level = inputs["level"]
    row = cell.cut(Test(level))
    assert row.diff is not None and row.lift is not None
    shown: dict[str, Any] = {
        "difference": row.diff.point,
        "difference_df": row.diff.df,
        "lift": row.lift.point,
        "lift_df": row.lift.df,
    }
    for side in ("two-sided", "greater", "less"):
        cut = cell.cut(Test(level, side))
        assert cut.diff is not None and cut.lift is not None
        shown[side] = {
            "difference_lower": cut.diff.lower,
            "difference_upper": cut.diff.upper,
            "difference_p_value": cell.cut(Test(level, side, scale="diff")).p_value,
            "lift_lower": cut.lift.lower,
            "lift_upper": cut.lift.upper,
            "lift_p_value": cut.p_value,
        }
    return shown


def covariate(case: dict[str, Any]) -> dict[str, Any]:
    inputs = case["inputs"]
    control, treatment = inputs["control_y"], inputs["treatment_y"]
    data = pl.DataFrame(
        {
            "arm": ["c"] * len(control) + ["a"] * len(treatment),
            "y": np.array(control + treatment, float),
            "x": np.array(inputs["control_x"] + inputs["treatment_x"], float),
        }
    )
    alpha = inputs["alpha"]
    (row,) = incr.analyze(
        data, metrics=[incr.mean("y", covariate="x")], arm="arm", control="c", alpha=alpha
    ).rows
    # `df` is the difference's only where the difference is tested, as under a margin on it.
    metric = incr.mean("y", covariate="x", better="higher", margin_diff=1.0)
    (tested,) = incr.analyze(data, metrics=[metric], arm="arm", control="c", alpha=alpha).rows
    return {
        "difference": row.diff,
        "lower": row.diff_lower,
        "upper": row.diff_upper,
        "df": tested.df,
    }


def percentiles(case: dict[str, Any]) -> dict[str, Any]:
    inputs = case["inputs"]
    control, treatment = inputs["control"], inputs["treatment"]
    q, level = inputs["quantile"], inputs["level"]
    data = pl.DataFrame(
        {
            "arm": ["a"] * len(control) + ["b"] * len(treatment),
            "y": np.array(control + treatment, float),
        }
    )
    row = incr.analyze(
        data, metrics=[incr.quantile("y", q)], arm="arm", control="a", alpha=level
    ).rows[0]
    control_ranks = quantiles.ranks(len(control), q, level)
    treatment_ranks = quantiles.ranks(len(treatment), q, level)
    assert control_ranks is not None and treatment_ranks is not None
    (low_c, high_c), (low_t, high_t) = control_ranks, treatment_ranks
    return {
        "control_low_rank": low_c,
        "control_high_rank": high_c,
        "treatment_low_rank": low_t,
        "treatment_high_rank": high_t,
        "control_percentile": row.control,
        "treatment_percentile": row.treatment,
        "se": row.se,
        "lift": row.lift,
        "lift_lower": row.lift_lower,
        "lift_upper": row.lift_upper,
    }


def _by_segment(diffs: list[float], errors: list[float]) -> Result:
    """A result with one row for each segment "a", "b", ... and its difference and error."""
    rows = [
        ResultRow(metric="y", segment=chr(97 + i), arm="t", diff=point, diff_se=error)
        for i, (point, error) in enumerate(zip(diffs, errors, strict=True))
    ]
    spec = incr.Spec(metrics=[incr.mean("y", better="higher")], by="s")
    return Result(
        rows=tuple(rows),
        spec=spec,
        decision=Decision("not_evaluated"),
        sample_ratio=SampleRatio({}, None, "unavailable"),
    )


def segments(case: dict[str, Any]) -> dict[str, Any]:
    inputs = case["inputs"]
    found = HET.test(_by_segment(inputs["diffs"], inputs["errors"]))
    (row,) = (one for one in found.rows if one.scale == "diff")
    assert isinstance(row, Difference)
    shown: dict[str, Any] = {
        "q": row.q,
        "spread": row.spread,
        "pooled": row.pooled,
        "pooled_lower": row.pooled_lower,
        "pooled_upper": row.pooled_upper,
        "i2_lower": row.i2_lower,
        "i2_upper": row.i2_upper,
    }
    if row.i2 is not None:  # five or more segments only
        shown["i2"] = row.i2
    return shown


def selection(case: dict[str, Any]) -> dict[str, Any]:
    won, _ = select(case["inputs"]["p_values"], case["inputs"]["q"])
    return {"selected": won}


class First:
    """A model that repeats its first column, whatever it is shown."""

    at = 0

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        pass

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x[:, self.at]


class Linear:
    """Least squares with an intercept, the solution the reference generator also takes."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.b = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(x)), x]) @ self.b


# The aipw error is not saved or compared: the package also centres the residual in the
# influence (section 2.2 of the method note), which DoubleML does not.
ADJUSTED = {
    "dml": ("diff", "diff_se", "diff_lower", "diff_upper"),
    "aipw": ("diff",),
    "iptw": ("diff", "diff_se", "diff_lower", "diff_upper"),
}


def adjusted(method: str, case: dict[str, Any]) -> dict[str, Any]:
    inputs = case["inputs"]
    table = pl.DataFrame({name: values for name, values in inputs.items() if name != "alpha"})
    crossfit: dict[str, Any] = (
        {} if method == "iptw" else {"outcome": Linear, "folds": case["folds"]}
    )
    row = incr.analyze(
        table,
        metrics=[incr.mean("y")],
        design=incr.Observational(
            method=method, adjust=case["adjust"], propensity=First, **crossfit
        ),
        arm="arm",
        control="out",
        unit="id",
        alpha=inputs["alpha"],
    ).row()
    return {name: getattr(row, name) for name in ADJUSTED[method]}


class Method(NamedTuple):
    file: str  # the saved file in tests/references
    key: str | None  # the key in each case's expected values that holds the method's numbers
    run: Callable[[dict[str, Any]], dict[str, Any]]  # the package's numbers for one case


METHODS: dict[str, Method] = {
    "plain": Method("plain", None, plain),
    "covariate": Method("covariate", None, covariate),
    "percentiles": Method("percentiles", None, percentiles),
    "segments": Method("segments", None, segments),
    "selection": Method("selection", None, selection),
    "dml": Method("adjustment", "dml", partial(adjusted, "dml")),
    "aipw": Method("adjustment", "aipw", partial(adjusted, "aipw")),
    "iptw": Method("adjustment", "iptw", partial(adjusted, "iptw")),
}


def saved(method: str, case: dict[str, Any]) -> dict[str, Any]:
    """The saved numbers of one case for a method, under their names."""
    key = METHODS[method].key
    return leaves(case["expected"] if key is None else case["expected"][key])


def package(method: str, case: dict[str, Any]) -> dict[str, Any]:
    """The package's numbers for one case, under the same names as the saved ones."""
    return leaves(METHODS[method].run(case))


class Line(NamedTuple):
    method: str  # the key in METHODS
    claim: str  # what the row says it is
    tool: str  # what computed the saved numbers
    shown: tuple[str, ...]  # saved names printed: one number, or a low and a high
    held: tuple[str, ...] = ()  # saved names this row checks but does not print
    picked: bool = False  # the shown names are flags: printed as "k of n picked"


def _covers(name: str, leaf: str) -> bool:
    return leaf == name or leaf.startswith(f"{name}/")


def _mine(line: Line, leaf: str) -> bool:
    return any(_covers(name, leaf) for name in (*line.shown, *line.held))


def _same(theirs: Any, ours: Any) -> bool:
    if theirs is None or ours is None:
        return theirs is ours
    if isinstance(theirs, float) or isinstance(ours, float):
        return math.isclose(theirs, ours, rel_tol=1e-9, abs_tol=0.0)
    return theirs == ours


class Mismatch(NamedTuple):
    case: str  # the case's name in its file
    name: str  # the saved name
    theirs: Any  # None when the package gives no such number
    ours: Any  # None when the saved file has no such number


class Row(NamedTuple):
    line: Line
    case: str  # the case the row shows: the first that differs, else the first
    theirs: dict[str, Any]  # the saved numbers this row covers, in that case
    ours: dict[str, Any]  # the package's numbers for the same names; empty when it failed
    mismatches: list[Mismatch]  # every differing number, in every case
    failure: str | None  # the first case the method raised on, with the error


class Report(NamedTuple):
    rows: list[Row]
    numbers: int  # saved numbers, in every case of every method
    same: int  # saved numbers that agree with the package, in cases that ran
    cases: int  # cases of every file
    unplaced: list[str]  # saved numbers no row shows, or that more than one row shows


def _row(line: Line, runs: list[tuple[str, dict[str, Any], dict[str, Any] | Exception]]) -> Row:
    mismatches: list[Mismatch] = []
    failure = None
    for case, expected, got in runs:
        if isinstance(got, Exception):
            failure = failure or f"case {case}: {type(got).__name__}: {' '.join(str(got).split())}"
            continue
        for leaf in (leaf for leaf in expected if _mine(line, leaf)):
            if leaf not in got or not _same(expected[leaf], got[leaf]):
                mismatches.append(Mismatch(case, leaf, expected[leaf], got.get(leaf)))
        for leaf in (leaf for leaf in got if _mine(line, leaf) and leaf not in expected):
            mismatches.append(Mismatch(case, leaf, None, got[leaf]))
    shown = mismatches[0].case if mismatches else runs[0][0]
    case, expected, got = next(run for run in runs if run[0] == shown)
    theirs = {leaf: value for leaf, value in expected.items() if _mine(line, leaf)}
    ours = (
        {}
        if isinstance(got, Exception)
        else {leaf: value for leaf, value in got.items() if _mine(line, leaf)}
    )
    return Row(line, case, theirs, ours, mismatches, failure)


def check_all() -> Report:
    """Every line of `LINES` against the package, in every case of its method."""
    runs: dict[str, list[tuple[str, dict[str, Any], dict[str, Any] | Exception]]] = {}
    numbers = same = 0
    unplaced: list[str] = []
    for method, spec in METHODS.items():
        runs[method] = []
        for case in cases(spec.file):
            expected = saved(method, case)
            numbers += len(expected)
            try:
                got: dict[str, Any] | Exception = package(method, case)
            except Exception as error:
                got = error
            runs[method].append((case["name"], expected, got))
            for leaf in expected:
                owners = sum(1 for line in LINES if line.method == method and _mine(line, leaf))
                if owners != 1:
                    unplaced.append(f"{method} case {case['name']}: {leaf} is in {owners} rows")
                elif not isinstance(got, Exception) and leaf in got:
                    same += _same(expected[leaf], got[leaf])
    rows = [_row(line, runs[line.method]) for line in LINES]
    total_cases = sum(len(cases(file)) for file in {spec.file for spec in METHODS.values()})
    return Report(rows, numbers, same, total_cases, unplaced)


LINES = (
    Line("plain", "Difference between two arms", "R t.test", ("difference",), ("difference_df",)),
    Line(
        "plain",
        "  its 95% interval",
        "R t.test",
        ("two-sided/difference_lower", "two-sided/difference_upper"),
        tuple(
            f"{side}/{name}"
            for side in ("greater", "less")
            for name in ("difference_lower", "difference_upper")
        ),
    ),
    Line(
        "plain",
        "  its p-value",
        "R t.test",
        ("two-sided/difference_p_value",),
        tuple(f"{side}/difference_p_value" for side in ("greater", "less")),
    ),
    Line("plain", "Lift, change relative to control", "formula, in R", ("lift",), ("lift_df",)),
    Line(
        "plain",
        "  its 95% interval",
        "formula, in R",
        ("two-sided/lift_lower", "two-sided/lift_upper"),
        tuple(
            f"{side}/{name}"
            for side in ("greater", "less")
            for name in ("lift_lower", "lift_upper")
        ),
    ),
    Line(
        "plain",
        "  its p-value",
        "formula, in R",
        ("two-sided/lift_p_value",),
        tuple(f"{side}/lift_p_value" for side in ("greater", "less")),
    ),
    Line(
        "covariate",
        "Difference, adjusted for earlier data",
        "R, t.test of the adjusted outcome",
        ("difference",),
        ("df",),
    ),
    Line(
        "covariate", "  its 95% interval", "R, t.test of the adjusted outcome", ("lower", "upper")
    ),
    Line(
        "percentiles",
        "Percentile of the control arm (median in the first case)",
        "R pbinom and quantile",
        ("control_percentile",),
        ("control_low_rank", "control_high_rank"),
    ),
    Line(
        "percentiles",
        "Percentile of the treatment arm (median in the first case)",
        "R pbinom and quantile",
        ("treatment_percentile",),
        ("treatment_low_rank", "treatment_high_rank"),
    ),
    Line("percentiles", "Lift at the percentile", "formula, in R", ("lift",)),
    Line("percentiles", "  its 95% interval", "formula, in R", ("lift_lower", "lift_upper")),
    Line("percentiles", "  its standard error, log scale", "formula, in R", ("se",)),
    Line(
        "segments",
        "How much the segments differ, the spread between them",
        "metafor (R)",
        ("spread",),
        ("q",),
    ),
    Line("segments", "Pooled effect over the segments", "metafor (R)", ("pooled",)),
    Line("segments", "  its 95% interval", "metafor (R)", ("pooled_lower", "pooled_upper")),
    Line(
        "segments",
        "Share of the spread that is real, I² (its 95% interval)",
        "metafor (R)",
        ("i2_lower", "i2_upper"),
        ("i2",),
    ),
    Line(
        "selection",
        "Secondary metrics picked, Benjamini-Hochberg",
        "R p.adjust, method BH",
        ("selected",),
        picked=True,
    ),
    Line("dml", "Difference, arms not randomized", "DoubleML", ("diff",)),
    Line("dml", "  its standard error", "DoubleML", ("diff_se",)),
    Line("dml", "  its 95% interval", "DoubleML", ("diff_lower", "diff_upper")),
    Line("aipw", "Difference, doubly robust (AIPW)", "DoubleML", ("diff",)),
    Line("iptw", "Difference, weighted by the chances (IPTW)", "statsmodels, HC0", ("diff",)),
    Line("iptw", "  its standard error", "statsmodels, HC0", ("diff_se",)),
    Line("iptw", "  its 95% interval", "statsmodels, HC0", ("diff_lower", "diff_upper")),
)
