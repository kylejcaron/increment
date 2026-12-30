"""One estimate per experiment and scale: what a saved result gives a program, or why not."""

import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace

from increment import pool
from increment.numerics import welch_df
from increment.result import Result, ResultRow

SCALES = ("lift", "diff")
SMALL_ARMS = 2000  # a smaller arm with fewer units than this makes its estimate noisy

REASONS = {
    "no_row": "The result has no one row for this metric and arm.",
    "sample_ratio_mismatch": "The arms were not split as planned, so the result is not read.",
    "shared_index": "A long-term metric is read from a shared index, not from this experiment.",
    "other_definition": "The experiment measured this metric another way than the others.",
    "no_plain_estimate": "The result keeps no arm errors, so no plain estimate is possible.",
    "no_error_on_scale": "The result has no error on this scale, so no estimate is possible.",
}
NOTES = {
    "monitored": "The experiment checked its results as it ran, and its interval allows for that.",
    "read_plain": "The arms are too uneven for the covariate, so the plain averages were read.",
    "ratio_unchecked": "The sample ratio was not checked, so the split is taken as planned.",
    "small_arms": "One arm has fewer than 2,000 units, so its estimate is noisy.",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentEstimate:
    y: float | None = None  # the difference, or the logarithm of the ratio of the arms
    v: float | None = None  # its variance
    df: float | None = None  # of its error; None: Normal
    q_control: float | None = (
        None  # (control_se / control)**2, on "lift", where the arms have errors
    )
    q_treatment: float | None = None
    monitored: bool = False  # the experiment had looks
    plain: bool = False  # read from the arms' plain averages and errors
    reason: str | None = None  # why it is left out: a word of REASONS, or the row's own
    notes: tuple[str, ...] = ()  # codes of NOTES


@dataclass(frozen=True, slots=True, kw_only=True)
class Read:
    row: ResultRow | None
    estimates: Mapping[str, ExperimentEstimate]  # by scale
    definition: Mapping[str, object]  # only what the result says of the metric
    made: str | None = None  # when the result was created, to break a tie in agree


def read(result: Result, metric: str, arm: str | None = None) -> Read:
    """The estimate of one metric and arm on each scale, or the reason it is left out."""
    spec_metric = next((m for m in result.spec.metrics if m.name == metric), None)
    definition = _definition(result, spec_metric) if spec_metric is not None else {}
    made = result.provenance.get("created")
    rows = [
        r
        for r in result.rows
        if r.metric == metric
        and (arm is None or r.arm == arm)
        and r.segment is None
        and r.date is None
        and r.estimand is None
    ]
    if spec_metric is None or len(rows) != 1:
        none = {scale: ExperimentEstimate(reason="no_row") for scale in SCALES}
        return Read(row=None, estimates=none, definition=definition, made=made)

    row = rows[0]
    looks = result.spec.sequential is not None
    counts = _counts(row)
    uneven = bool(spec_metric.covariates) and _uneven(counts)
    flags = []
    if looks:
        flags.append("monitored")
    if uneven:
        flags.append("read_plain")
    if result.sample_ratio.finding == "unavailable":
        flags.append("ratio_unchecked")
    if counts is not None and min(counts) < SMALL_ARMS:
        flags.append("small_arms")
    notes = tuple(flags)

    estimates = {
        scale: _one(
            row,
            scale,
            mismatch=result.sample_ratio.finding == "mismatch",
            long_term=spec_metric.kind == "long_term",
            looks=looks,
            plain=looks or uneven,
            notes=notes,
        )
        for scale in SCALES
    }
    q_control, q_treatment = _quotients(row)
    estimates["lift"] = replace(estimates["lift"], q_control=q_control, q_treatment=q_treatment)
    return Read(row=row, estimates=estimates, definition=definition, made=made)


def agree(reads: Mapping[str, Read]) -> dict[str, Read]:
    """Leave out the reads that measure a key another way than most of the voters do."""
    voters = {
        name: r for name, r in reads.items() if any(e.y is not None for e in r.estimates.values())
    }
    keys = sorted({key for r in voters.values() for key in r.definition})
    standing = {}
    for key in keys:
        votes = [(r.made or "", r.definition[key]) for r in voters.values() if key in r.definition]
        standing[key] = _standing(votes)
    out = {}
    for name, r in reads.items():
        differs = name in voters and any(
            standing[key] != value for key, value in r.definition.items()
        )
        if not differs:
            out[name] = r
            continue
        estimates = {
            scale: ExperimentEstimate(
                reason="other_definition",
                q_control=e.q_control,
                q_treatment=e.q_treatment,
                monitored=e.monitored,
            )
            for scale, e in r.estimates.items()
        }
        out[name] = replace(r, estimates=estimates)
    return out


def _standing(votes: list[tuple[str, object]]) -> object:
    """The most common value; on a tie, the value of the vote made last."""
    counts = Counter(value for _, value in votes)
    top = max(counts.values())
    tied = {value for value, n in counts.items() if n == top}
    return max((v for v in votes if v[1] in tied), key=lambda v: v[0])[1]


def _one(
    row: ResultRow,
    scale: str,
    *,
    mismatch: bool,
    long_term: bool,
    looks: bool,
    plain: bool,
    notes: tuple[str, ...],
) -> ExperimentEstimate:
    if mismatch:
        return ExperimentEstimate(reason="sample_ratio_mismatch", monitored=looks)
    if long_term:
        return ExperimentEstimate(reason="shared_index", monitored=looks)
    if plain:
        got = _plain(row, scale)
        if isinstance(got, str):
            return ExperimentEstimate(reason=got, monitored=looks)
        y, v, df = got
        return ExperimentEstimate(y=y, v=v, df=df, monitored=looks, plain=True, notes=notes)
    estimate = pool.estimate(row, scale)
    if estimate is None:
        return ExperimentEstimate(reason=row.reason or "no_error_on_scale", monitored=looks)
    y, v = estimate
    df = row.df if row.scale == scale else None
    return ExperimentEstimate(y=y, v=v, df=df, monitored=looks, notes=notes)


def _plain(row: ResultRow, scale: str) -> tuple[float, float, float | None] | str:
    """The estimate from the arms' averages and errors, or the reason there is none."""
    control, treatment = row.control, row.treatment
    se_c, se_t = _arm_errors(row)
    if control is None or treatment is None or se_c is None or se_t is None:
        return "no_plain_estimate"
    if scale == "diff":
        counts = _counts(row)
        if counts is None or min(counts) < 2:
            return "no_plain_estimate"
        df = welch_df(se_c, counts[0] - 1, se_t, counts[1] - 1)
        return treatment - control, se_c**2 + se_t**2, df
    if control <= 0 or treatment <= 0:
        return "nonpositive_mean"
    return math.log(treatment / control), (se_c / control) ** 2 + (se_t / treatment) ** 2, None


def _quotients(row: ResultRow) -> tuple[float | None, float | None]:
    """The squared relative errors of the arms' averages, where they are defined."""
    control, treatment = row.control, row.treatment
    se_c, se_t = _arm_errors(row)
    if None in (control, treatment, se_c, se_t) or control <= 0 or treatment <= 0:
        return None, None
    return (se_c / control) ** 2, (se_t / treatment) ** 2


def _arm_errors(row: ResultRow) -> tuple[float | None, float | None]:
    return row.extra.get("control_se"), row.extra.get("treatment_se")


def _counts(row: ResultRow) -> tuple[int, int] | None:
    """The arms' unit counts, or None where the result does not keep them."""
    if row.n_control is None or row.n_treatment is None:
        return None
    return row.n_control, row.n_treatment


def _uneven(counts: tuple[int, int] | None) -> bool:
    """The smaller arm holds under pool.UNEVEN of all units."""
    if counts is None or sum(counts) == 0:
        return False
    return min(counts) / sum(counts) < pool.UNEVEN


def _definition(result: Result, metric) -> dict[str, object]:
    out: dict[str, object] = {"kind": metric.kind}
    for key in ("cap", "floor", "q", "band"):
        value = getattr(metric, key)
        if value is not None:
            out[key] = value
    days = _days(result, metric)
    if days is not None:
        out["days"] = days
    return out


def _days(result: Result, metric) -> object | None:
    """The metric's days, or "all" for no end; from the spec, else from the measure in the warehouse."""
    if metric.days is not None:
        return metric.days
    if result.spec.date is not None:
        return "all"
    measures = result.provenance.get("measures")
    if measures is None or not metric.measured:
        return None
    measure = json.loads(measures).get(metric.measured[0])
    if measure is None or measure.get("kind") != "days":
        return None
    return "all" if measure["days"] is None else measure["days"]
