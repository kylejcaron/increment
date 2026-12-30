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
from increment.sample_ratio import SampleRatio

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
    directed: bool = False  # the metric says which way is better, so a finding can judge it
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
    design = result.spec.design
    if design is not None and design.kind == "observational":
        none = {scale: ExperimentEstimate(reason="not_randomized") for scale in SCALES}
        row = rows[0] if len(rows) == 1 else None
        return Read(row=row, estimates=none, definition=definition, made=made)
    if spec_metric is None or len(rows) != 1:
        none = {scale: ExperimentEstimate(reason="no_row") for scale in SCALES}
        return Read(row=None, estimates=none, definition=definition, made=made)
    directed = spec_metric.better is not None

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
            mismatch=_mismatch(result.sample_ratio),
            long_term=spec_metric.kind == "long_term",
            looks=looks,
            plain=uneven,
            notes=notes,
        )
        for scale in SCALES
    }
    q_control, q_treatment = _quotients(row)
    estimates["lift"] = _limited(
        replace(estimates["lift"], q_control=q_control, q_treatment=q_treatment), row
    )
    return Read(row=row, estimates=estimates, definition=definition, directed=directed, made=made)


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


def _mismatch(sizes: SampleRatio) -> str | None:
    """The core's word for arms not split as planned: the rule of `plan._arm_reasons`."""
    if sizes.finding != "mismatch":
        return None
    return "trigger_mismatch" if sizes.reason == "triggered" else "allocation_mismatch"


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
    if mismatch:
        return ExperimentEstimate(reason=mismatch, monitored=looks)
    if looks:
        return _looked(row, scale, long_term=long_term, notes=notes)
    estimate = pool.estimate(row, scale)
    if estimate is None:
        return ExperimentEstimate(reason=_lost(row, scale, "no_error_on_scale"))
    if long_term:
        return ExperimentEstimate(reason="shared_index")
    if plain:
        got = _plain(row, scale)
        if isinstance(got, str):
            return ExperimentEstimate(reason=_lost(row, scale, got))
        y, v, df = got
        return ExperimentEstimate(y=y, v=v, df=df, plain=True, notes=notes)
    y, v = estimate
    return ExperimentEstimate(y=y, v=v, df=_df(row, scale), notes=notes)


def _looked(
    row: ResultRow, scale: str, *, long_term: bool, notes: tuple[str, ...]
) -> ExperimentEstimate:
    """A look's row: its own reason if it has no point, shared_index if long-term, else a plain read."""
    if row.lift is None and row.diff is None and row.reason is not None:
        return ExperimentEstimate(reason=row.reason, monitored=True)
    if long_term:
        return ExperimentEstimate(reason="shared_index", monitored=True)
    got = _plain(row, scale)
    if isinstance(got, str):
        return ExperimentEstimate(reason=got, monitored=True)
    y, v, df = got
    return ExperimentEstimate(y=y, v=v, df=df, monitored=True, plain=True, notes=notes)


def _plain(row: ResultRow, scale: str) -> tuple[float, float, float | None] | str:
    """The estimate from the arms' averages and errors, or the reason there is none."""
    control, treatment = row.control, row.treatment
    se_c, se_t = _arm_errors(row)
    counts = _counts(row)
    if None in (control, treatment, se_c, se_t) or counts is None or min(counts) < 2:
        return "no_plain_estimate"
    if scale == "diff":
        v = se_c * se_c + se_t * se_t
        if not _usable(v):
            return "no_error_on_scale"
        return treatment - control, v, _arm_df(row, scale)
    if control <= 0 or treatment <= 0:
        return "nonpositive_mean"
    rel_c, rel_t = se_c / control, se_t / treatment
    v = rel_c * rel_c + rel_t * rel_t
    if not _usable(v):
        return "no_error_on_scale"
    return math.log(treatment / control), v, _arm_df(row, scale)


def _usable(v: float) -> bool:
    """A variance that can divide: positive, finite, and not lost to underflow."""
    return sys.float_info.min <= v < math.inf


def _lost(row: ResultRow, scale: str, reason: str) -> str:
    """The row's own reason where the row has no point on the scale; else the reader's."""
    if getattr(row, scale) is None and row.reason is not None:
        return row.reason
    return reason


def _df(row: ResultRow, scale: str) -> float | None:
    """The row's own df on the scale it shows; on the other, Welch's from the arms, else the row's."""
    if row.scale == scale:
        return row.df
    arm = _arm_df(row, scale)
    return row.df if arm is None else arm


def _arm_df(row: ResultRow, scale: str) -> float | None:
    """Welch's df from the arms' errors (relative ones on lift), or None where the arms lack them."""
    control, treatment = row.control, row.treatment
    se_c, se_t = _arm_errors(row)
    counts = _counts(row)
    if None in (control, treatment, se_c, se_t) or counts is None or min(counts) < 2:
        return None
    if scale == "lift":
        if control <= 0 or treatment <= 0:
            return None
        se_c, se_t = se_c / control, se_t / treatment
    if not _usable(se_c * se_c + se_t * se_t):
        return None
    return welch_df(se_c, counts[0] - 1, se_t, counts[1] - 1)


def _limited(lift: ExperimentEstimate, row: ResultRow) -> ExperimentEstimate:
    """A lift is left out where its logarithm, or its arms' lean, is too noisy for the core's rule.

    An arm average at or below zero leaves no lean to correct, so the lift is not kept either.
    """
    if lift.y is None:
        return lift
    lean = lift.q_control is not None and lift.q_treatment is not None
    if (
        _nonpositive_arm(row)
        or math.sqrt(lift.v) >= UNRELIABLE
        or (lean and math.sqrt(lift.q_control + lift.q_treatment) >= UNRELIABLE)
    ):
        return replace(lift, y=None, v=None, df=None, reason="unreliable_lift")
    return lift


def _nonpositive_arm(row: ResultRow) -> bool:
    """Both arms' averages and errors are known and one average is at or below zero."""
    control, treatment = row.control, row.treatment
    se_c, se_t = _arm_errors(row)
    if None in (control, treatment, se_c, se_t):
        return False
    return min(control, treatment) <= 0


def _quotients(row: ResultRow) -> tuple[float | None, float | None]:
    """The squared relative errors of the arms' averages, where they are defined."""
    control, treatment = row.control, row.treatment
    se_c, se_t = _arm_errors(row)
    if None in (control, treatment, se_c, se_t) or control <= 0 or treatment <= 0:
        return None, None
    rel_c, rel_t = se_c / control, se_t / treatment
    q_c, q_t = rel_c * rel_c, rel_t * rel_t
    return (q_c if q_c < math.inf else None), (q_t if q_t < math.inf else None)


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
