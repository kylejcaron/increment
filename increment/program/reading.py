"""One estimate per experiment and scale: what a saved result gives a program, or why not."""

import json
import math
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace

from increment import pool
from increment.compare import UNRELIABLE
from increment.numerics import welch_df
from increment.result import Result, ResultRow
from increment.sample_ratio import mismatch_code

SCALES = ("lift", "diff")
SMALL_ARMS = 2000  # a smaller arm with fewer units than this makes its estimate noisy

REASONS = {
    "no_row": "the result has no single row for this metric and arm: with several arms, say which with arm=; check the metric's name",
    "shared_index": "the experiments share the error of the index's weights, which an average does not shrink",
    "other_definition": "the experiment measured this metric another way: its kind, cap, floor, q, band or days differ from most others",
    "no_plain_estimate": "the result keeps no arm averages, arm errors or counts, or an arm has under two units",
    "no_error_on_scale": "the result has no error on this scale, so no estimate is possible",
}
NOTES = {
    "monitored": "the experiment had looks, and it is read by its arms' plain averages and errors, which do not allow for stopping at a look",
    "read_plain": "the smaller arm holds under 45% of the units, so the plain averages and errors are read",
    "ratio_unchecked": "the sample ratio was not checked, so the split is taken as planned",
    "small_arms": "one arm has fewer than 2,000 units, so its estimate is noisy",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentEstimate:
    y: float | None = None  # the difference, or the logarithm of the ratio of the arms
    v: float | None = None  # its variance
    df: float | None = None  # of its error; None: Normal
    q: tuple[float, float] | None = None  # (se / average)**2 of control and of the arm, on "lift"
    monitored: bool = False  # the experiment had looks
    plain: bool = False  # read from the arms' plain averages and errors
    reason: str | None = None  # why it is left out: a word of REASONS, or the row's own
    notes: tuple[str, ...] = ()  # codes of NOTES


@dataclass(frozen=True, slots=True, kw_only=True)
class Read:
    row: ResultRow | None
    estimates: Mapping[str, ExperimentEstimate]  # by scale
    definition: Mapping[str, object]  # only what the result says of the metric
    directed: bool = False  # the metric says which way is better, so a finding can judge it
    made: str | None = None  # when the result was created, to break a tie in agree
    metrics: tuple[str, ...] = ()  # the names of the metrics the result declares


def read(result: Result, metric: str, arm: str | None = None) -> Read:
    """The estimate of one metric and arm on each scale, or the reason it is left out."""
    spec_metric = next((m for m in result.spec.metrics if m.name == metric), None)
    known = {
        "definition": {} if spec_metric is None else _definition(result, spec_metric),
        "made": result.provenance.get("created"),
        "metrics": tuple(m.name for m in result.spec.metrics),
    }
    rows = [
        r
        for r in result.rows
        if r.metric == metric
        and (arm is None or r.arm == arm)
        and r.segment is None
        and r.date is None
        and r.estimand is None
    ]
    row = rows[0] if len(rows) == 1 else None
    design = result.spec.design
    reason = None
    if design is not None and design.kind == "observational":
        reason = "not_randomized"
    elif spec_metric is None or row is None:
        row, reason = None, "no_row"
    if reason is not None:
        none = {scale: ExperimentEstimate(reason=reason) for scale in SCALES}
        return Read(row=row, estimates=none, **known)

    looks = result.spec.sequential is not None
    counts = _counts(row)
    uneven = bool(
        spec_metric.covariates and counts and min(counts) < pool.UNEVEN * sum(counts)
    )  # as pool.unit_weights decides it
    holds = {
        "monitored": looks,
        "read_plain": uneven,
        "ratio_unchecked": result.sample_ratio.finding == "unavailable",
        "small_arms": counts is not None and min(counts) < SMALL_ARMS,
    }
    notes = tuple(code for code, one in holds.items() if one)

    estimates = {
        scale: _one(
            row,
            scale,
            mismatch=mismatch_code(result.sample_ratio),
            long_term=spec_metric.kind == "long_term",
            looks=looks,
            plain=uneven,
            notes=notes,
        )
        for scale in SCALES
    }
    estimates["lift"] = _limited(estimates["lift"], row)
    return Read(row=row, estimates=estimates, directed=spec_metric.better is not None, **known)


def agree(reads: Mapping[str, Read]) -> dict[str, Read]:
    """Leave out the reads that measure a key another way than most of the voters do."""
    voters = {
        name: r for name, r in reads.items() if any(e.y is not None for e in r.estimates.values())
    }
    keys = sorted({key for r in voters.values() for key in r.definition})
    standing = {}
    for key in keys:
        votes = [(r.made or "", r.definition[key]) for r in voters.values() if key in r.definition]
        counts = Counter(value for _, value in votes)
        # The most common value; on a tie, the value of the vote made last.
        standing[key] = max(votes, key=lambda vote: (counts[vote[1]], vote[0]))[1]
    out = {}
    for name, r in reads.items():
        differs = name in voters and any(
            standing[key] != value for key, value in r.definition.items()
        )
        if not differs:
            out[name] = r
            continue
        estimates = {
            scale: ExperimentEstimate(reason="other_definition", monitored=e.monitored)
            for scale, e in r.estimates.items()
        }
        out[name] = replace(r, estimates=estimates)
    return out


def _one(
    row: ResultRow,
    scale: str,
    *,
    mismatch: str | None,
    long_term: bool,
    looks: bool,
    plain: bool,
    notes: tuple[str, ...],
) -> ExperimentEstimate:
    """The estimate of one scale. A row with looks is always read plain, and gives its own reason
    only where it has no point on either scale."""
    found = pool.estimate(row, scale)
    reason = mismatch
    if reason is None and looks:
        reason = row.reason if row.lift is None and row.diff is None else None
    elif reason is None and found is None:
        reason = _lost(row, scale, "no_error_on_scale")
    if reason is None and long_term:
        reason = "shared_index"
    if reason is None and (looks or plain):
        found = _plain(row, scale)
        if isinstance(found, str):
            reason = found if looks else _lost(row, scale, found)
    if reason is not None:
        return ExperimentEstimate(reason=reason, monitored=looks)
    plain = looks or plain
    y, v, df = found if plain else (*found, _df(row, scale))
    return ExperimentEstimate(y=y, v=v, df=df, monitored=looks, plain=plain, notes=notes)


def _plain(row: ResultRow, scale: str) -> tuple[float, float, float | None] | str:
    """The estimate from the arms' averages and errors with Welch's df, or the reason there is
    none."""
    counts = _counts(row)
    if _errors(row, "diff") is None or counts is None or min(counts) < 2:
        return "no_plain_estimate"
    errors = _errors(row, scale)
    if errors is None:
        return "nonpositive_mean"
    v = errors[0] * errors[0] + errors[1] * errors[1]
    if not sys.float_info.min <= v < math.inf:  # nor one lost to underflow
        return "no_error_on_scale"
    control, treatment = row.control, row.treatment
    y = treatment - control if scale == "diff" else math.log(treatment / control)
    if not math.isfinite(y):
        return "no_error_on_scale"
    return y, v, welch_df(errors[0], counts[0] - 1, errors[1], counts[1] - 1)


def _lost(row: ResultRow, scale: str, reason: str) -> str:
    """The row's own reason where the row has no point on the scale; else the reader's."""
    if getattr(row, scale) is None and row.reason is not None:
        return row.reason
    return reason


def _df(row: ResultRow, scale: str) -> float | None:
    """The row's own df on the scale it shows; on the other, Welch's from the arms, else the row's."""
    plain = row.scale != scale and _plain(row, scale)
    return plain[2] if isinstance(plain, tuple) else row.df


def _limited(lift: ExperimentEstimate, row: ResultRow) -> ExperimentEstimate:
    """The lift with its arms' lean, or left out where its logarithm, or that lean, is too noisy for
    the core's rule.

    An arm average at or below zero leaves no lean to correct, so the lift is not kept either.
    """
    if lift.y is None:
        return lift
    errors = _errors(row, "lift")
    q = errors and (errors[0] * errors[0], errors[1] * errors[1])
    if (
        (errors is None and _errors(row, "diff") is not None)
        or math.sqrt(lift.v) >= UNRELIABLE
        or (q and math.sqrt(sum(q)) >= UNRELIABLE)
    ):
        return replace(lift, y=None, v=None, df=None, reason="unreliable_lift")
    return replace(lift, q=q)


def _errors(row: ResultRow, scale: str) -> tuple[float, float] | None:
    """The arms' plain errors, on "lift" relative to their averages; None where the result does not
    keep them, or, on "lift", where an average is not above zero."""
    control, treatment = row.control, row.treatment
    se_c, se_t = row.extra.get("control_se"), row.extra.get("treatment_se")
    if None in (control, treatment, se_c, se_t):
        return None
    if scale == "diff":
        return se_c, se_t
    return (se_c / control, se_t / treatment) if min(control, treatment) > 0 else None


def _counts(row: ResultRow) -> tuple[int, int] | None:
    """The arms' unit counts, or None where the result does not keep them."""
    if row.n_control is None or row.n_treatment is None:
        return None
    return row.n_control, row.n_treatment


def _definition(result: Result, metric) -> dict[str, object]:
    out: dict[str, object] = {
        key: getattr(metric, key) for key in ("kind", "cap", "floor", "q", "band")
    }
    windows = _windows(result, metric)
    for i, window in enumerate(windows):
        if window is not None:
            out[f"measure {i}"] = window
    days = _days(result, metric, windows)
    if days is not None:
        out["days"] = days
    return out


def _windows(result: Result, metric) -> list[tuple[object, ...] | None]:
    """What each measured column of a warehouse metric counts, in order: its kind and window;
    None where the result does not say, which differs from nothing."""
    measures = result.provenance.get("measures")
    if measures is None:
        return [None] * len(metric.measured)
    saved = json.loads(measures)
    return [_window(saved[column]) if column in saved else None for column in metric.measured]


def _window(measure: dict) -> tuple[object, ...]:
    """The kind of one measure and its window: days ("all" for no end), a band, or days before
    exposure."""
    kind = measure["kind"]
    if "days" in measure:
        return (kind, "days", "all" if measure["days"] is None else measure["days"])
    if measure.get("band") is not None:
        return (kind, "band", tuple(measure["band"]))
    if "pre_days" in measure:
        return (kind, "pre_days", measure["pre_days"])
    return (kind, None, None)


def _days(result: Result, metric, windows: list) -> object | None:
    """The metric's window: its days, "all" for no end, or a band (first, after), where every
    measured column says the same. From the spec, or from the warehouse measures."""
    if metric.days is not None:
        return metric.days
    if result.spec.date is not None:
        return "all"
    if not windows or None in windows or len({window[1:] for window in windows}) != 1:
        return None
    _, label, value = windows[0]
    return value if label in ("days", "band") else None
