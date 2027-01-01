"""What the whole site would have gained had an arm gone to every enrolled unit.

The gain is the effect per unit times the enrolled units, and its share is of what the site would
have had with nobody treated. Section numbers are those of docs/development/methods/sitewide.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from fractions import Fraction
from itertools import product
from typing import Any, NamedTuple, NoReturn, Unpack

from scipy import special

from increment import _units
from increment.cells import SIZE, Arms, Note, Reading, Slice
from increment.compare import FEW_CLUSTERS, as_float
from increment.design import label
from increment.errors import check_choice, check_number, refuse
from increment.metrics import Metric, written
from increment.moments import Moments, covariance, exact_mean
from increment.numerics import interval, leftover, root
from increment.reading import read, source_of
from increment.result import Result, ResultRow
from increment.sample_ratio import SampleRatio, check_all, notes_on
from increment.spec import Given, Spec
from increment.summary import Summary
from increment.tables import Piece, Printed, as_frame, as_told

__all__ = ["Impact", "impact"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


UNEVEN = Fraction(1, 5)  # how much larger one arm's clusters may be than control's
NOTHING = Fraction(1, 2**40)  # a baseline below this part of the totals it was made from is none
REASONS = {
    "no_values": "the arm has no unit with a value",
    "too_few_units": "an arm has one unit, which has no spread",
    "unknown_spread": "an arm's standard deviation is not given, so there is no error",
    "uneven_clusters": "its clusters are over 20% larger or smaller than control's, "
    "and may differ in more than their arm",
    "nonpositive_site_denominator": "the site's denominator would be zero or less",
    "nonpositive_baseline": "without treatment the site's total would be zero or less, "
    "so the gain is no share of it",
    "zero_variance": "the values of each arm are all the same, so there is no error",
}
# What the numbers take for granted: the words of `Impact.assumes`.
ASSUMED = {
    "only_enrolled_react": "people outside the experiment do not react: what they did is in the "
    "site's total as it was, and any effect on them would come on top",
    "same_days": "it is about the days measured, and says nothing of other days",
    "trigger_unaffected": "the trigger fires alike in every arm, and the units it never fired for "
    "do not react",
    "clusters_fully_enrolled": "everyone in a treated cluster is enrolled: with some missing, the "
    "lift of a gain is too small, and a ratio can be wrong either way",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class SitewideRow:
    """One treatment arm given to every enrolled unit, against nobody treated."""

    metric: str
    arm: str
    site_total: float | None  # what the site had: a mean's total, or a ratio of two totals
    baseline: float | None = None  # what it would have had with nobody treated,
    diff: float | None = None  # and the gain over that, in the total's own units
    diff_lower: float | None = None
    diff_upper: float | None = None
    lift: float | None = None  # the gain over the baseline
    lift_lower: float | None = None
    lift_upper: float | None = None
    confidence: float
    reason: str | None = None  # why a number is missing, a word of REASONS
    shipped: float | None = None  # baseline and gain together
    diff_se: float | None = None
    lift_se: float | None = None
    diff_df: float | None = None  # of the Student-t reference, as `incr.analyze` has it
    lift_df: float | None = None
    n_control: int
    n_treatment: int
    n_enrolled: int  # of all arms: the units the gain is counted for
    clusters: int | None = None  # of all arms


@dataclass(frozen=True, slots=True, kw_only=True)
class Part:
    """One column of the metric: the outcome, or a ratio's numerator or denominator."""

    arm: str
    column: str
    site_total: float
    baseline: float
    shipped: float
    unit_diff: float  # treatment less control, per unit
    unit_diff_se: float | None  # None: no value differs from another, or an arm's spread is unknown
    share: (
        float | None
    )  # of the site's total, what the enrolled units had; None: it is not positive


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Impact(Printed):
    """The gain by treatment arm, and what it takes for granted."""

    rows: tuple[SitewideRow, ...]
    parts: tuple[Part, ...]
    first_day: date | None  # the days counted; None: those of the site's total you gave
    last_day: date | None
    assumes: tuple[str, ...]  # words of ASSUMED
    sample_ratio: SampleRatio  # as `incr.analyze` checks the same data
    notes: tuple[Note, ...] = ()
    backend: str | None = None

    def to_frame(
        self, of: str = "rows", detail: str = "default", backend: str | None = None
    ) -> Any:
        """The `rows` or their `parts` as a dataframe, in the data's own library by default.

        The rows have twelve columns; `detail="full"` has every one.
        """
        check_choice("of", of, ("rows", "parts"))
        check_choice("detail", detail, ("default", "full"))
        names = list(Part.__dataclass_fields__) if of == "parts" else self._names(detail)
        return as_frame(getattr(self, of), names, backend or self.backend)

    def row(self, *, arm: object = None) -> SitewideRow:
        """The row of a treatment arm, which may be left out when there is one."""
        rows = {row.arm: row for row in self.rows}
        if arm is None and len(rows) == 1:
            return self.rows[0]
        name = label(arm)
        if name not in rows:
            code = "missing_option" if arm is None else "invalid_option"
            route = f"result.row(arm=<one of {', '.join(map(repr, rows))}>)"
            refuse(code, field="arm", value=arm, allowed=tuple(rows), route=route)
        return rows[name]

    @staticmethod
    def _names(detail: str = "default") -> list[str]:
        names = list(SitewideRow.__dataclass_fields__)
        return names if detail == "full" else names[: names.index("reason") + 1]

    def _parts(self) -> list[Piece]:
        """The rows, and under them what a reader must grant before using them."""
        lines, units = as_told(self.rows, self._names()), self.rows[0].n_enrolled
        days = "on the days site_total= covers, which must be those of the units' values"
        if self.first_day is not None:
            days = f"from {self.first_day} to {self.last_day}"
        lines += [
            f"diff: the gain had all {units:,} enrolled units had the arm, {days}",
            "lift: that gain as a share of the baseline, in which nobody was treated",
        ]
        seen = {part.column: part.share for part in self.parts if part.share is not None}
        lines += [
            f"the enrolled units had {share:.1%} of the site's {column}"
            for column, share in seen.items()
        ]
        lines += [f"assumed: {ASSUMED[word]}" for word in self.assumes]
        lines.append("the intervals are not corrected for other metrics, arms or looks")
        if self.sample_ratio.finding != "unavailable":
            lines.append(f"arm sizes: {self.sample_ratio.said}")
        lines += [f"note: {note.message}" for note in self.notes]
        said = dict.fromkeys(row.reason for row in self.rows if row.reason)
        return [*lines, *(f"{reason}: {REASONS[reason]}" for reason in said)]


def impact(
    data: object,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    site_total: float | Mapping[str, float] | None = None,
    **given: Unpack[Given],
) -> Impact:
    """What the whole site would have gained had each treatment arm gone to every enrolled unit.

    From an `incr.Exposures` the site's totals are read from the events behind its measures, which
    must be totals or counts without `days=` or `band=`; the days are those from `start` to `end`.
    For any other data `incr.analyze` takes, or a two-arm `Result` of a mean, `site_total` is the
    total you know, over the days the units' own values cover: a number, or for a ratio one for
    each column, `{"revenue": 5e6, "sessions": 8e5}`.

    `spec`, or its keywords, are those of `incr.analyze`; `metric` names one of its metrics, a mean
    or a ratio. A covariate, roles and margins are not used.
    """
    days = (None, None)
    if isinstance(data, Result):
        for name, value in {"spec": spec, **given}.items():
            if value is not None:
                route, reason = f"without {name}=", "the result carries its spec"
                refuse("conflicting_option", field=name, value=value, route=route, reason=reason)
        spec, asked = data.spec, _metric(data.spec, metric)
        found, totals = _of_result(data, asked), _given(site_total, asked)
        return _answer(asked, found, totals, days, spec.alpha)
    spec = (spec or Spec()).adding(**given)
    if isinstance(data, Summary) and spec.metrics is None:
        spec = spec.adding(metrics=data.metrics)
    asked = _metric(spec, metric)
    spec = _asked(data, spec, asked)
    if source_of(data) == "exposures":
        if site_total is not None:
            route, reason = "without site_total=", "the exposures give it, for their own days"
            value = site_total
            refuse(
                "conflicting_option", field="site_total", value=value, route=route, reason=reason
            )
        reading, totals, days = _units.require(data.kind, "site")(data, spec)
    else:
        totals = _given(site_total, asked)
        reading = read(data, spec)
    return _answer(asked, _of_reading(reading, asked, spec.exposed), totals, days, spec.alpha)


# What is asked


def _metric(spec: Spec, name: str | None) -> Metric:
    """The metric named, which a spec with one need not be told, if it has a total at all (§5)."""
    metrics = {metric.name: metric for metric in spec.metrics or ()}
    if name is None and len(metrics) == 1:
        name = next(iter(metrics))
    if name not in metrics:
        code = "missing_option" if name is None or not metrics else "unknown_metric"
        listed = f"metric=<one of {', '.join(map(repr, metrics))}>"
        route = listed if metrics else "metrics=[incr.mean('<column>')]"
        refuse(code, field="metric", value=name, allowed=tuple(metrics), route=route)
    metric = metrics[name]
    if metric.kind not in ("mean", "ratio"):
        route = "incr.mean(<how many each unit has, such as incr.measure.count(...)>)"
        _unsummed("metric", metric.kind, route, "its values do not add up to a total of the site")
    for name in ("cap", "floor", "days", "band"):
        if (value := getattr(metric, name)) is not None:
            route = f"{written(metric)} without {name}="
            _unsummed(name, value, route, "the site's total has no such limit")
    if spec.design.kind == "interleaved":
        route = "incr.sitewide.impact(<an ordinary experiment on the winner>)"
        reason = "the effect inside one merged list is not the effect of a rollout"
        _unsummed("design", spec.design.kind, route, reason)
    if spec.design.kind != "randomized":
        route = (
            "incr.analyze(data, spec), whose diff you multiply by the units or windows of the site"
        )
        reason = "it scales the plain difference between arms drawn at random"
        _unsummed("design", spec.design.kind, route, reason)
    if spec.sequential is not None:
        route = (
            "incr.sitewide.impact(<the table or exposures>, <the spec without sequential=>), only "
        )
        route += "if the experiment ran to an end fixed beforehand, whatever its looks said"
        reason = "its interval is for one look, and too narrow for a plan of several"
        _unsummed("sequential", spec.sequential.method, route, reason)
    for name in ("by", "trend"):
        if (value := getattr(spec, name)) is not None:
            _unsummed(name, value, f"without {name}=", "the site has one total")
    return metric


def _unsummed(field: str, value: object, route: str, reason: str) -> NoReturn:
    refuse("unsupported", field=field, value=value, route=route, reason=reason)


def _asked(data: object, spec: Spec, metric: Metric) -> Spec:
    """The spec for the sums: the metric's own columns, without what judges it."""
    clustered = spec.design.cluster is not None and metric.kind == "ratio"
    if isinstance(data, Summary):
        if clustered:
            reason = "its sums leave out how the sizes of clusters vary with a ratio's columns"
            route = "data=<the table, or the exposures, the summary was made of>"
            refuse("unsupported", field="data", value="Summary", route=route, reason=reason)
        return spec.replace(metrics=[metric])
    plain = replace(
        metric,
        columns=metric.measured,
        covariate_missing="refuse",
        role=None,
        margin_lift=None,
        margin_diff=None,
        prior=None,
    )
    asked = [plain]
    if clustered:
        if metric.missing == "skip":
            route = f"{written(metric)} with missing='zero'"
            reason = "with clusters both columns must have the same units"
            refuse("unsupported", field="missing", value="skip", route=route, reason=reason)
        # The sums of a ratio over clusters have no sizes; those of each column by itself do.
        asked += [
            replace(plain, name=f"({name})", kind="mean", columns=(name,))
            for name in metric.measured
        ]
    return spec.replace(metrics=asked)


def _given(site_total: object, metric: Metric) -> dict[str, float]:
    """The totals you gave, by column."""
    names = metric.measured
    listed = f"{{{', '.join(f'{name!r}: <its total>' for name in names)}}}"
    route = f"site_total={listed if len(names) > 1 else '<the total of the whole site>'}"
    if site_total is None:
        reason = "the data has the enrolled units alone"
        refuse("missing_option", field="site_total", value=None, route=route, reason=reason)
    held = site_total if isinstance(site_total, Mapping) else dict.fromkeys(names[:1], site_total)
    if held.keys() != set(names):
        reason = "it needs one total for each column of the metric"
        refuse("invalid_option", field="site_total", value=site_total, route=route, reason=reason)
    return {name: check_number("site_total", held[name], route=route) for name in names}


# What is known of each arm (§3.1)


class _Arm(NamedTuple):
    """One arm's means per unit, by column of the metric, and how far they may be off."""

    units: int
    repeats: int  # what was drawn on its own: units, or clusters
    df: float  # the degrees of freedom of `spread`
    means: tuple[Fraction, ...]
    spread: tuple[tuple[Fraction, ...], ...]  # the covariances of those means
    # By column, the standard deviations and the means that were taken from each other for it, of
    # whole clusters where those were drawn.
    # Empty: `spread` is none, or judged already.
    sizes: tuple[tuple[Fraction, Fraction], ...] = ()


class _Found(NamedTuple):
    """What an answer needs of any kind of data."""

    control: str
    arms: dict[str, _Arm | None]  # by label, control too; None: no unit has a value
    clustered: bool
    triggered: bool
    sizes: SampleRatio
    notes: tuple[Note, ...]
    backend: str | None


def _of_reading(reading: Reading, metric: Metric, exposed: str | None) -> _Found:
    clustered, triggered = reading.arms.clusters is not None, reading.trigger is not None
    enrolled = reading.trigger.arms if triggered else reading.arms  # whose gain it is
    arms = {arm: _arm(reading, metric, arm, clustered=clustered) for arm in reading.arms.units}
    notes = _told(reading.notes, metric) + _left_out(metric, arms, enrolled)
    sizes = check_all(reading.arms, reading.trigger)
    notes += notes_on(sizes, reading.arms, exposed)
    return _Found(reading.control, arms, clustered, triggered, sizes, tuple(notes), reading.backend)


def _arm(reading: Reading, metric: Metric, arm: str, *, clustered: bool) -> _Arm | None:
    """An arm from its sums; over clusters each mean is a total over a total of sizes."""
    held = reading.moments.get(Slice(metric.name, arm))
    if held is None or not held.n:
        return None
    columns = range(len(metric.measured))
    if held.n < 2 or math.isnan(held.c2[0][0]):  # no spread to read: `_untested` says why
        none = ((Fraction(0),) * len(columns),) * len(columns)
        means, repeats = tuple(exact_mean(held, j) for j in columns), int(held.n < 2)
        return _Arm(held.units or held.n, repeats, 0, means, none)
    if not clustered:
        means = tuple(exact_mean(held, j) for j in columns)
        spread = [[Fraction(covariance(held, j, k)) / held.n for k in columns] for j in columns]
        sizes = tuple((_sd(held, j), abs(one)) for j, one in enumerate(means))
        return _Arm(held.n, held.n, held.n - 1, means, tuple(map(tuple, spread)), sizes)
    alone = [held]
    if metric.kind == "ratio":
        alone = [reading.moments[Slice(f"({name})", arm)] for name in metric.measured]
    size = alone[0].names.index(SIZE)
    of_size = Fraction(covariance(alone[0], size, size))
    with_size = [Fraction(covariance(one, 0, size)) for one in alone]
    each = exact_mean(alone[0], size)
    means = tuple(exact_mean(one) / each for one in alone)

    def moved(j: int, k: int) -> Fraction:
        both = Fraction(covariance(held, j, k) if len(alone) > 1 else covariance(held))
        terms = [both, -means[k] * with_size[j], -means[j] * with_size[k]]
        return (sum(terms) + means[j] * means[k] * of_size) / (held.n * each**2)

    spread = tuple(tuple(moved(j, k) for k in columns) for j in columns)
    sizes = tuple(
        ((_sd(alone[j]) + abs(one) * _sd(alone[0], size)) / abs(each), 2 * abs(one))
        for j, one in enumerate(means)
    )
    return _Arm(held.units, held.n, held.n - 1, means, spread, sizes)


def _sd(held: Moments, column: int = 0) -> Fraction:
    return Fraction(math.sqrt(covariance(held, column, column)))


def _settled(terms: Sequence[Fraction]) -> Fraction:
    """A sum of totals, zero where only their rounding is left (§7)."""
    total = sum(terms)
    return total if abs(total) > NOTHING * sum(map(abs, terms)) else Fraction(0)


def _told(notes: Sequence[Note], metric: Metric) -> list[Note]:
    """What is already known of this metric's data; units without a value have a note of ours."""
    known = [note for note in notes if note.metric in (None, metric.name)]
    return [note for note in known if note.code != "window_not_over"]


def _left_out(metric: Metric, arms: Mapping[str, _Arm | None], enrolled: Arms) -> list[Note]:
    """A note on enrolled units without a value: the gain is not counted for them."""
    left = {arm: n - (arms[arm].units if arms[arm] else 0) for arm, n in enrolled.units.items()}
    if not any(left.values()):
        return []
    gone, units = sum(left.values()), sum(enrolled.units.values())
    message = f"{gone:,} of {units:,} enrolled units have no value, such as those that entered "
    message += "after the last event; the gain leaves them out"
    details = {"left_out": left, "units": dict(enrolled.units)}
    return [Note("units_left_out", message, metric.name, details=details)]


def _of_result(result: Result, metric: Metric) -> _Found:
    """Both arms from the row of a mean: its difference and error are all that is needed."""
    rows, design = [row for row in result.rows if row.metric == metric.name], result.spec.design
    row, sizes = rows[0], result.sample_ratio
    lacks = {
        "several arms, whose errors a row does not tell apart": len(rows) > 1,
        "a ratio, whose two columns a row does not show": metric.kind == "ratio",
        "clusters, and a row lacks the reference of its difference": design.cluster is not None,
        "a covariate, and the site's total is not adjusted": metric.adjusted,
        "no difference with an error, or no counts": None in (row.n_control, row.control, row.diff),
    }
    if reason := next((why for why, lacking in lacks.items() if lacking), None):
        route = "data=<the table, summary or exposures the result was made of>"
        value = metric.name
        refuse("unsupported", field="data", value=value, route=route, reason=f"it has {reason}")
    base, change = Fraction(row.control), Fraction(row.diff)
    # Only the sum of both arms' variances matters: control holds it, with the reference of both.
    variance, df = Fraction(row.diff_se or 0.0) ** 2, _df_of_diff(row)
    one, other = row.n_control, row.n_treatment
    arms = {
        row.control_arm: _Arm(one, one, df, (base,), ((variance,),)),
        row.arm: _Arm(other, other, df, (base + change,), ((Fraction(0),),)),
    }
    triggered, notes = sizes.picked is not None, _told(result.notes, metric)
    if sizes.counts and not triggered:
        notes += _left_out(metric, arms, Arms(sizes.counts))
    return _Found(row.control_arm, arms, False, triggered, sizes, tuple(notes), result.backend)


def _df_of_diff(row: ResultRow) -> float:
    """The degrees of freedom of a difference, read back from its interval: a row states those of
    the effect it shows, often the lift.
    """
    sizes = row.n_control - 1, row.n_treatment - 1
    if not row.diff_se:
        return min(sizes)
    quantile = (row.diff_upper - row.diff_lower) / 2.0 / row.diff_se
    found = float(special.stdtridf((1.0 + row.confidence) / 2.0, quantile))
    return min(sum(sizes), max(min(sizes), found))  # Welch's lie between these


# The gain (§3.2 to §3.4)


def _answer(
    metric: Metric,
    found: _Found,
    totals: Mapping[str, float],
    days: tuple[date | None, date | None],
    alpha: float,
) -> Impact:
    """The rows of all treatment arms, and what goes with them."""
    arms = {arm: one for arm, one in found.arms.items() if one is not None}
    clusters = sum(one.repeats for one in arms.values()) if found.clustered else None
    notes = list(found.notes)
    if clusters is not None:
        if least := next((arm for arm, one in arms.items() if one.repeats < 2), None):
            reason = "the error is read from how the clusters of an arm differ"
            route = "data with two or more clusters in every arm"
            refuse("too_few_clusters", field="cluster", value=least, route=route, reason=reason)
        if clusters < FEW_CLUSTERS:
            message = f"with {clusters} clusters in all arms, intervals can be too narrow"
            details = {"clusters": clusters}
            notes.append(Note("few_clusters", message, metric.name, details=details))
    if found.control not in arms:
        route = f"values of {metric.name!r} for units of {found.control!r}"
        reason = "no unit of it has a value"
        value = found.control
        refuse("too_few_arms", field="control", value=value, route=route, reason=reason)
    site = [Fraction(totals[name]) for name in metric.measured]
    if days[0] is None:  # totals read from the events hold those of the units
        notes += _too_small(metric, site, arms)
    rows, parts = [], []
    for arm in found.arms:
        if arm != found.control:
            row, own = _scaled(metric, site, arms, found.control, arm, alpha, clusters)
            rows.append(row)
            parts += own
    assumes = ["only_enrolled_react", "same_days"]
    assumes += ["trigger_unaffected"] if found.triggered else []
    assumes += ["clusters_fully_enrolled"] if found.clustered else []
    return Impact(
        rows=tuple(rows),
        parts=tuple(parts),
        first_day=days[0],
        last_day=days[1],
        assumes=tuple(assumes),
        sample_ratio=found.sizes,
        notes=tuple(notes),
        backend=found.backend,
    )


def _too_small(metric: Metric, site: Sequence[Fraction], arms: Mapping[str, _Arm]) -> list[Note]:
    """A note on each total you gave that is less than what the enrolled units alone had."""
    notes = []
    for j, column in enumerate(metric.measured):
        enrolled = sum(one.units * one.means[j] for one in arms.values())
        if _settled([enrolled, -site[j]]) <= 0:
            continue
        held, given = as_float(enrolled), as_float(site[j])
        message = f"the enrolled units alone had {held:,.6g} of {column!r}, more than site_total= "
        message += (
            f"says the whole site had, {given:,.6g}. Unless {column!r} can be below zero, one "
        )
        message += "of the two is wrong: site_total= leaves out days or people or is in another "
        message += "unit, or the units' values cover more than the experiment's days"
        details = {"column": column, "enrolled_total": held, "site_total": given}
        notes.append(Note("site_total_too_small", message, metric.name, details=details))
    return notes


def _scaled(
    metric: Metric,
    site: Sequence[Fraction],
    arms: Mapping[str, _Arm],
    control: str,
    arm: str,
    alpha: float,
    clusters: int | None,
) -> tuple[SitewideRow, list[Part]]:
    """One arm given to all units of `arms`, which are control and every arm with a value."""
    now, target = _of_site(site), arms.get(arm)
    row = SitewideRow(
        metric=metric.name,
        arm=arm,
        site_total=None if now is None else as_float(now),
        confidence=1.0 - alpha,
        n_control=arms[control].units,
        n_treatment=target.units if target else 0,
        n_enrolled=sum(one.units for one in arms.values()),
        clusters=clusters,
    )
    if target is None:
        return replace(row, reason="no_values"), []
    baseline, shipped, parts = [], [], []
    for j, column in enumerate(metric.measured):
        without, given, part = _part(j, column, site[j], arms, control, arm)
        baseline.append(without)
        shipped.append(given)
        parts.append(part)
    if min((*baseline[1:], *shipped[1:]), default=1) <= 0:
        return replace(row, reason="nonpositive_site_denominator"), parts
    without, given = _of_site(baseline), _of_site(shipped)
    row = replace(row, baseline=as_float(without), shipped=as_float(given))
    if reason := _untested(arms, control, arm, clustered=clusters is not None):
        return replace(row, reason=reason), parts
    points = {"diff": given - without}
    if without > 0:
        points["lift"] = given / without - 1
    found = {}
    for scale, point in points.items():
        slopes = {
            name: _slopes(
                scale, -one.units, row.n_enrolled * (name == arm) - one.units, baseline, shipped
            )
            for name, one in arms.items()
            if name != control
        }
        found |= _around(scale, point, slopes, arms, control, alpha)
    reason = None if found["diff_se"] else "zero_variance"
    return replace(row, reason=reason if without > 0 else "nonpositive_baseline", **found), parts


def _of_site(totals: Sequence[Fraction]) -> Fraction | None:
    """The metric of the whole site: its total, or one total over the other if that is not zero."""
    if len(totals) == 1:
        return totals[0]
    return totals[0] / totals[1] if totals[1] else None


def _part(
    j: int, column: str, site: Fraction, arms: Mapping[str, _Arm], control: str, arm: str
) -> tuple[Fraction, Fraction, Part]:
    """A column's total with nobody treated, with the arm given to all, and both as a `Part`."""
    base, target = arms[control], arms[arm]
    units = sum(one.units for one in arms.values())
    terms = [site]
    for one in arms.values():  # every arm's effect is in the site's total
        terms += [-one.units * one.means[j], one.units * base.means[j]]
    baseline = _settled(terms)
    shipped = _settled([*terms, units * target.means[j], -units * base.means[j]])
    enrolled = sum(one.units * one.means[j] for one in arms.values())
    alone = [Fraction(at == j) for at in range(len(base.means))]
    told = min(base.repeats, target.repeats) > 1  # else an arm's spread is not known, and reads 0
    part = Part(
        arm=arm,
        column=column,
        site_total=as_float(site),
        baseline=as_float(baseline),
        shipped=as_float(shipped),
        unit_diff=as_float(target.means[j] - base.means[j]),
        unit_diff_se=root(_variance(base, alone) + _variance(target, alone)) if told else None,
        share=as_float(enrolled / site) if site > 0 else None,
    )
    return baseline, shipped, part


def _untested(arms: Mapping[str, _Arm], control: str, arm: str, *, clustered: bool) -> str | None:
    """Why there is no error, or none to trust (§4)."""
    least = min(one.repeats for one in arms.values())
    if least < 2:
        return "too_few_units" if least else "unknown_spread"
    ours, theirs = (Fraction(arms[name].units, arms[name].repeats) for name in (control, arm))
    uneven = clustered and abs(ours - theirs) > UNEVEN * min(ours, theirs)
    return "uneven_clusters" if uneven else None


def _slopes(
    scale: str, b: int, s: int, baseline: Sequence[Fraction], shipped: Sequence[Fraction]
) -> tuple[Fraction, Fraction]:
    """How the gain, or its share of the baseline, moves with one arm's effect on each column, when
    that effect moves the baseline by `b` and the shipped total by `s` (§3.3).
    """
    # A mean is a ratio over a denominator of 1, on which no arm has an effect.
    (b0, b1), (s0, s1) = ((*held, Fraction(1))[:2] for held in (baseline, shipped))
    if scale == "diff":
        return s / s1 - b / b1, b * b0 / b1**2 - s * s0 / s1**2
    return (b1 / s1) * (s * b0 - b * s0) / b0**2, (s0 / b0) * (b * s1 - s * b1) / s1**2


def _around(
    scale: str,
    point: Fraction,
    slopes: Mapping[str, Sequence[Fraction]],
    arms: Mapping[str, _Arm],
    control: str,
    alpha: float,
) -> dict[str, float | None]:
    """A number, its error and interval by the names of `SitewideRow`, from how it moves with each arm's
    effect (§3.3, §3.4).
    """
    # Every effect is measured from the same control, whose own error enters with their sum.
    weights = {**slopes, control: [-sum(own) for own in zip(*slopes.values(), strict=True)]}
    parts = {name: _variance(arms[name], own) for name, own in weights.items()}
    variance = sum(parts.values())
    value, se = as_float(point), root(variance)
    if se is None:
        return {scale: value, f"{scale}_se": None}
    # Satterthwaite: each part has the units, or the clusters, of one arm behind it.
    df = float(variance**2 / sum(part**2 / Fraction(arms[name].df) for name, part in parts.items()))
    lower, upper = interval(value, se, df, alpha / 2.0)
    ends = {f"{scale}_lower": lower, f"{scale}_upper": upper}
    return {scale: value, f"{scale}_se": se, f"{scale}_df": df, **ends}


def _variance(arm: _Arm, weights: Sequence[Fraction]) -> Fraction:
    """The variance of a weighted sum of an arm's means, 0 where only rounding is left."""
    pairs = product(range(len(arm.means)), repeat=2)
    total = sum(weights[j] * weights[k] * arm.spread[j][k] for j, k in pairs)
    if not arm.sizes:
        return total
    columns = [
        (abs(by) * sd, abs(by) * level) for by, (sd, level) in zip(weights, arm.sizes, strict=False)
    ]
    least = leftover(*map(sum, zip(*columns, strict=True))) / arm.repeats
    return total if total > least else Fraction(0)
