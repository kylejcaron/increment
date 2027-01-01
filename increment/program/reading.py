"""One estimate per experiment and scale: what a saved result gives a program, or why not."""

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial

from increment import pool
from increment.compare import UNRELIABLE
from increment.numerics import welch_df
from increment.result import Result, ResultRow
from increment.sample_ratio import mismatch_code

SCALES = ("lift", "diff")
READ_DESIGNS = ("randomized", "switchback")  # a switchback's windows are randomized
SMALL_ARMS = 2000  # a smaller arm with fewer units than this makes its estimate noisy

REASONS = {
    "other_design": "the design measures another effect than giving the change to everyone, so it is not averaged with ordinary experiments",
    "no_row": "no row for this metric and arm: with several arms, give arm=; check the metric's name; a result by segment has no row for the whole experiment, so analyze without by= and save that",
    "shared_index": "the experiments are scored by one long-term index and share its error, which an average does not shrink",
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
    directed: bool = False  # the metric says which way is better, so a finding can judge it
    metrics: tuple[str, ...] = ()  # the names of the metrics the result declares


def read(result: Result, metric: str, arm: str | None = None) -> Read:
    """The estimate of one metric and arm on each scale, or the reason it is left out."""
    spec_metric = next((m for m in result.spec.metrics if m.name == metric), None)
    metrics = tuple(m.name for m in result.spec.metrics)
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
    design, looks = result.spec.design, result.spec.sequential is not None
    if design is not None and design.kind == "observational":
        reason = "not_randomized"
    elif design is not None and design.kind not in READ_DESIGNS:
        reason = "other_design"
    elif spec_metric is None or row is None:
        row, reason, looks = None, "no_row", False
    else:
        reason = mismatch_code(result.sample_ratio)
    if reason is not None:
        none = dict.fromkeys(SCALES, ExperimentEstimate(reason=reason, monitored=looks))
        return Read(row=row, estimates=none, metrics=metrics)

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

    long_term = spec_metric.kind == "long_term"
    one = partial(_one, row, long_term=long_term, looks=looks, plain=uneven, notes=notes)
    estimates = {"lift": _limited(one("lift"), row), "diff": one("diff")}
    return Read(
        row=row, estimates=estimates, directed=spec_metric.better is not None, metrics=metrics
    )


def _one(
    row: ResultRow,
    scale: str,
    *,
    long_term: bool,
    looks: bool,
    plain: bool,
    notes: tuple[str, ...],
) -> ExperimentEstimate:
    """The estimate of one scale. A row with looks is always read plain, and gives its own reason
    only where it has no point on either scale and its arms give no estimate on this one."""
    found = pool.estimate(row, scale)
    reason = None
    if looks:
        no_point = row.lift is None and row.diff is None
        reason = row.reason if no_point and isinstance(_plain(row, scale), str) else None
    elif found is None:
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
    counts = row.n_control, row.n_treatment
    return None if None in counts else counts
