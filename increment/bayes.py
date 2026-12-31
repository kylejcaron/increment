"""A prior on a metric's effect, and what follows from it once the data is in.

The row's estimate is taken as Normal around the true effect, with its error as known. Updated by
that, every prior here is a mixture of Normal distributions, so one class answers every question.
Section numbers are those of docs/development/methods/bayes.md.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass
from typing import ClassVar, NamedTuple

import numpy as np
from scipy import special
from scipy.optimize import brentq

from increment.cells import REASONS as OF_ROWS
from increment.cells import Note, Row, Test
from increment.compare import UNRELIABLE, log_ratio, mean_of
from increment.errors import check_choice, check_fraction, check_number, keep, refuse
from increment.metrics import Metric, written
from increment.moments import bernoulli
from increment.result import Result, ResultRow, result_row
from increment.spec import Spec
from increment.tables import as_html

__all__ = ["Mixture", "Normal", "Posterior", "StudentT", "posterior"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


SCALES = ("lift", "log_ratio", "diff")
STEP = 1.0 / 16.0  # between the Normals a Student-t is summed over: enough for every digit (§12.3)
DROP = 100.0  # how far the logarithm of a weight may lie below the largest
FLAT = 1e-6  # density at a quantile, for its tail and the width, below which it is no one's (§12.3)
FEW = 30  # units in an arm below which the error is too rough to be taken as known

# Words of `posterior_reason` that name the way out -> that way.
WAYS = {
    "needs_on_lift": "prior=incr.bayes.<...>(..., on='lift')",
    "needs_on_diff": "prior=incr.bayes.<...>(..., on='diff')",
    "needs_one_covariate": "covariate='<one column of numbers>'",
}
# Every word of `posterior_reason` that is not one of `Row.reason`.
REASONS = {
    "needs_on_lift": "this row has an error for its lift alone: give the prior on='lift'",
    "needs_on_diff": "this row has an error for its difference alone: give the prior on='diff'",
    "needs_one_covariate": "several covariates, or a category, are adjusted for by a regression, "
    "which takes no prior: name one column of numbers",
    "two_humps": "the prior and the data disagree so much that the posterior has two humps with "
    "nothing between them, and one of its numbers would lie there",
    "margin_needs_on_lift": "the margin is a margin_lift and the prior is on the difference, so "
    "there is no chance_no_worse: give the prior on='lift'",
    "margin_needs_on_diff": "the margin is a margin_diff and the prior is on the lift, so there is "
    "no chance_no_worse: give the prior on='diff'",
}


# Declared before the data


@dataclass(frozen=True, slots=True)
class Prior:
    """What a prior has beside its shape: the scale of the effect it is about.

    `on` is "lift" (treatment over control, minus one), "log_ratio" (the logarithm of treatment
    over control) or "diff" (treatment minus control, in the metric's units).
    """

    _: KW_ONLY
    on: str = "lift"

    kind: ClassVar[str] = "prior"

    def to_dict(self) -> dict[str, object]:
        """The prior as plain data, under the name of its shape."""
        return {"shape": type(self).__name__, **asdict(self)}


@dataclass(frozen=True, slots=True)
class Normal(Prior):
    """The effect is probably near `mean`: within one `sd` of it two times in three."""

    mean: float
    sd: float

    def __post_init__(self) -> None:
        check_choice("on", self.on, SCALES)
        keep(self, mean=check_number("mean", self.mean), sd=_positive("sd", self.sd))

    def updated(self, point: float, se: float) -> "Parts":
        """The prior's Normals once an estimate is in."""
        return _update(Parts(np.ones(1), np.array([self.mean]), np.array([self.sd])), point, se)


@dataclass(frozen=True, slots=True)
class StudentT(Prior):
    """The effect is probably within `scale` of zero, and now and then far from it.

    The fewer the degrees of freedom `df`, the likelier a far one: 4 is usual, 200 the most.
    """

    df: float
    scale: float

    def __post_init__(self) -> None:
        check_choice("on", self.on, SCALES)
        keep(self, df=_positive("df", self.df), scale=_positive("scale", self.scale))
        if self.df > 200.0:
            route = f"incr.bayes.Normal(0.0, {self.scale:g})"
            reason = "with this many degrees of freedom it is a Normal"
            refuse("out_of_range", field="df", value=self.df, route=route, reason=reason)

    def updated(self, point: float, se: float) -> "Parts":
        """The sum of the Normals that a Student-t is, over how wide each of them is (§2.6).

        `v` is the logarithm of the estimate's variance over the prior's, for one of them.
        """
        squares = math.log(self.df) + 2.0 * (math.log(self.scale) - math.log(se))
        z = point / se
        far = 2.0 * math.log(abs(z)) if z else -math.inf
        low = math.log(self.df + 1.0) - np.logaddexp(squares, far) - 2.0 * DROP / (self.df + 1.0)
        v = np.arange(low, math.log(self.df + 2.0 * DROP) - squares, STEP)
        kept = special.expit(-v)  # the estimate's share of the updated centre
        weights = self.df * v - np.logaddexp(0.0, -v) - np.exp(squares + v)
        weights -= z * z * special.expit(v)
        return Parts(special.softmax(weights / 2.0), point * kept, se * np.sqrt(kept))


@dataclass(frozen=True, slots=True)
class Mixture(Prior):
    """The effect comes from one of several Normals, such as many small effects and a few large.

    `weights` are the chances of each and sum to 1; `means` and `sds` are theirs, in that order.
    """

    weights: Sequence[float]
    means: Sequence[float]
    sds: Sequence[float]

    def __post_init__(self) -> None:
        checked = {}
        for name, above in (("weights", 0.0), ("means", -math.inf), ("sds", 0.0)):
            given = getattr(self, name)
            if not isinstance(given, list | tuple) or not 0 < len(given) == len(self.weights):
                route = f"{name}=[<a number for each Normal>]"
                refuse("invalid_option", field=name, value=given, route=route)
            checked[name] = tuple(check_number(name, one, above=above) for one in given)
        check_choice("on", self.on, SCALES)
        keep(self, **checked)
        total = math.fsum(self.weights)
        if abs(total - 1.0) > 1e-9:
            route = "weights=<the same divided by their sum>"
            refuse("out_of_range", field="weights", value=total, allowed="a sum of 1", route=route)

    def updated(self, point: float, se: float) -> "Parts":
        """The prior's Normals once an estimate is in."""
        return _update(Parts(*map(np.array, (self.weights, self.means, self.sds))), point, se)


SHAPES = {shape.__name__: shape for shape in (Normal, StudentT, Mixture)}


def load(saved: Mapping[str, object]) -> Prior:
    """The prior `to_dict` described."""
    given = {name: item for name, item in saved.items() if name not in ("shape", "kind")}
    return SHAPES[saved["shape"]](**given)


def _positive(name: str, value: object) -> float:
    return check_number(name, value, above=0.0)


def check(spec: Spec) -> None:
    """Refuse the metrics no posterior exists for, whatever the data (§7.2)."""
    for metric in spec.metrics or ():
        if metric.prior is None:
            continue
        call = written(metric)
        if getattr(spec.design, "cluster", None) is not None:
            route = f"{call} without prior="
            reason = "a prior needs an error that is known, and over clusters it is a rough one"
            refuse("unsupported", field="prior", value=metric.prior, route=route, reason=reason)
        if metric.method is not None:
            route = f"{call} without method= or without prior="
            reason = "a posterior rests on the large-sample error, not on the exact test"
            refuse("unsupported", field="method", value=metric.method, route=route, reason=reason)


# The updated law


class Parts(NamedTuple):
    """A mixture of Normals: weights that sum to 1, centres and standard deviations."""

    weights: np.ndarray
    means: np.ndarray
    sds: np.ndarray


def _update(prior: Parts, point: float, se: float) -> Parts:
    """Each Normal drawn to the estimate, and weighted by how likely it made it (§2.2, §2.3)."""
    weights, means, sds = prior
    total = np.hypot(sds, se)
    ours, theirs = sds / total, se / total
    # Less the nearest one's square, taken as a product: a square alone can pass the largest float.
    away = np.abs((point - means) / total)
    fit = np.log(weights) - np.log(total) - (away - away.min()) * (away + away.min()) / 2.0
    # The larger deviation may be 1e300: its share is squared, never itself.
    return Parts(special.softmax(fit), point * ours**2 + means * theirs**2, sds * theirs)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Posterior:
    """What is believed of one row's effect: the prior, updated by the row's estimate.

    It answers on `scale`: "lift", or "diff" in the metric's units. `better` is the metric's good
    side, None when it declares none.
    """

    scale: str
    better: str | None
    logs: bool  # whether the parts are of the logarithm of the ratio
    parts: Parts

    def below(self, value: float) -> float:
        """The chance that the effect is below a value."""
        return self._chance(-math.inf, self._at(value))

    def above(self, value: float) -> float:
        """The chance that the effect is above a value."""
        return self._chance(self._at(value), math.inf)

    def between(self, low: float, high: float) -> float:
        """The chance that the effect is between two values."""
        return self._chance(self._at(low), self._at(high))

    def quantile(self, share: float) -> float | None:
        """The value that the effect is below with this chance; 0.5 gives the median.

        None where the posterior has two humps apart and any value between them would do.
        """
        share = check_fraction("share", share, 0.5)
        return self._end(share) if share <= 0.5 else self._end(1.0 - share, above=True)

    def loss(self) -> float:
        """The loss to expect from shipping: the effect where it is on the bad side, else 0."""
        if self.better is None:
            route, reason = (
                "better='higher' or better='lower'",
                "a loss needs the metric's good side",
            )
            refuse("missing_option", field="better", value=None, route=route, reason=reason)
        side = 1.0 if self.better == "higher" else -1.0
        weights, means, sds = self.parts
        z = side * means / sds  # how far each centre is on the good side
        tail = special.ndtr(-z)
        if self.logs:
            grown = np.exp(means + sds * sds / 2.0)
            parts = side * (tail - grown * special.ndtr(-z - side * sds))
        else:
            parts = sds * (np.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi) - z * tail)
        return float(np.maximum(weights @ parts, 0.0))

    def __repr__(self) -> str:
        middle, low, high = self._ends()
        said, chance = self._said()
        return f"Posterior({self.scale}: median {middle}, 95% between {low} and {high}, {said} {chance:.3f})"

    def _repr_html_(self) -> str:
        """The same for a notebook, as a table."""
        said, chance = self._said()
        names = ["scale", "median", "lower", "upper", said]
        return as_html([[names, [self.scale, *self._ends(), f"{chance:.3f}"]], "95% interval"])

    def _ends(self) -> list[str]:
        """The median and the ends of the 95% interval as text."""
        ends = map(self.quantile, (0.5, 0.025, 0.975))
        return ["none" if one is None else f"{one:.4g}" for one in ends]

    def _said(self) -> tuple[str, float]:
        """The chance that says most, in words and as a number."""
        chance = self.below(0.0) if self.better == "lower" else self.above(0.0)
        return f"chance {'higher' if self.better is None else 'better'}", chance

    def _at(self, value: float) -> float:
        """A value on the scale of the parts; no lift is below -1."""
        value = check_number("value", value)
        if not self.logs:
            return value
        return math.log1p(value) if value > -1.0 else -math.inf

    def _chance(self, low: float, high: float) -> float:
        weights, means, sds = self.parts
        one, other = (low - means) / sds, (high - means) / sds
        # From the nearer tail, so that a chance of 1e-20 is not lost beside 1.
        upper = one > 0.0
        chances = special.ndtr(np.where(upper, -one, other))
        chances -= special.ndtr(np.where(upper, -other, one))
        return float(np.clip(weights @ chances, 0.0, 1.0))

    def _end(self, tail: float, *, above: bool = False) -> float | None:
        """The value with this chance beyond it; None where no one value has it."""
        side = -1.0 if above else 1.0
        weights, means, sds = self.parts

        def spare(value: float) -> float:
            return float(weights @ special.ndtr((value - side * means) / sds)) - tail

        ends = side * means + sds * special.ndtri(tail)  # each part's own: the answer lies between
        low, high = float(ends.min()), float(ends.max())
        found = low if spare(low) >= 0.0 else high
        if spare(low) < 0.0 < spare(high):
            found = brentq(spare, low, high, xtol=1e-14 * (high - low) + 1e-300, rtol=1e-15)
            z = (found - side * means) / sds
            density = float(weights @ (np.exp(-z * z / 2.0) / sds))
            if density * (high - low + sds.max()) < FLAT * tail:
                return None
        return float(np.expm1(side * found)) if self.logs else side * found


# From a row to its posterior


def add(row: Row, metric: Metric, test: Test) -> dict[str, object]:
    """The columns of full detail that a prior adds to a row, on the scale `posterior_scale` names.

    The interval leaves out as much as the row's own does; its ends are both given, also where a
    selected one-sided row opens one. Without `better=` nothing says what is better, or a loss.
    """
    names = "posterior", "posterior_lower", "posterior_upper", "chance_higher"
    shown = dict.fromkeys((*names, "chance_better", "expected_loss"))
    shown["posterior_scale"] = _shown_on(metric.prior)
    if test.null:
        shown["chance_no_worse"] = None
    with np.errstate(all="ignore"):  # what no float holds is a reason below
        found = _posterior(result_row(row, ""), metric)
        if isinstance(found, str):
            return shown | {"posterior_reason": found}
        spent, reason = test.spent(tested=True), None
        if not row.diff or row.diff.confidence != 1.0 - spent:  # it was not tested on that
            spent = test.spent()
        tail = spent / 2.0
        good = found.above if found.better == "higher" else found.below
        ends = found._end(0.5), found._end(tail), found._end(tail, above=True)
        numbers = dict(zip(names, (*ends, found.above(0.0)), strict=True))
        if found.better is not None:
            numbers |= {"chance_better": good(0.0), "expected_loss": found.loss()}
        if None in ends:
            reason = "two_humps"
        if test.null and test.scale == found.scale:
            numbers["chance_no_worse"] = good(test.null)
        elif test.null:
            reason = f"margin_needs_on_{test.scale}"
    for name, value in numbers.items():
        if value is not None and not math.isfinite(value):
            numbers[name], reason = None, "not_representable"
    return shown | numbers | ({"posterior_reason": reason} if reason else {})


def remarks(rows: Iterable[Row]) -> list[Note]:
    """A note per metric whose posterior rests on fewer than FEW units in an arm.

    None for a quantile, whose error comes from an interval that allows for how few they are.
    """
    least: dict[str, int] = {}
    for row in rows:
        counts = row.n_control, row.n_treatment
        found = row.extra.get("posterior_lower") is not None and row.method != "order_statistic"
        if found and None not in counts:
            least[row.key.metric] = min(*counts, least.get(row.key.metric, FEW))
    return [
        Note(
            "few_units_posterior",
            f"with {n} units in an arm its posterior can be too sure: it takes the error as known",
            metric,
            details={"units": n},
        )
        for metric, n in least.items()
        if n < FEW
    ]


def posterior(
    result: Result,
    *,
    metric: str | None = None,
    arm: object = None,
    segment: object = None,
    date: object = None,
    estimand: str | None = None,
) -> Posterior:
    """The posterior behind a row, for any question its columns do not answer.

    The keywords are those of `Result.row`. A loaded result serves too.
    """
    row = result.row(metric=metric, arm=arm, segment=segment, date=date, estimand=estimand)
    declared = next((one for one in result.spec.metrics if one.name == row.metric), None)
    if declared is None or declared.prior is None:
        route = "a metric declared with prior=incr.bayes.Normal(<mean>, <sd>)"
        refuse("missing_option", field="prior", value=None, route=route)
    found = _posterior(row, declared)
    if isinstance(found, str):
        route = WAYS.get(found, "a row that has an effect")
        why = {
            "reason": (OF_ROWS | REASONS).get(found, found),
            "details": {"posterior_reason": found},
        }
        refuse("unsupported", field="metric", value=row.metric, route=route, **why)
    return found


def _posterior(row: ResultRow, metric: Metric) -> Posterior | str:
    """The updated prior, or why there is none, a word of `posterior_reason`."""
    if row.method == "regression":
        return "needs_one_covariate"
    prior = metric.prior
    estimate = _estimate(row, prior.on)
    if estimate is None:
        for other in ("lift", "diff"):
            if _estimate(row, other):
                return f"needs_on_{other}"
        if row.reason == "weak_denominator":  # its error is withheld, not zero
            return row.reason
        return "zero_variance" if row.diff is not None else row.reason
    logs, parts = prior.on == "log_ratio", prior.updated(*estimate)
    return Posterior(_shown_on(prior), metric.better, logs, parts)


def _shown_on(prior: Prior) -> str:
    return "diff" if prior.on == "diff" else "lift"


def _estimate(row: ResultRow, on: str) -> tuple[float, float] | None:
    """The row's estimate and its error on a prior's scale; None where it has none (§3)."""
    if on == "diff":
        found = row.diff, row.diff_se
    elif "_lift_delta_se" in row.extra:  # its interval is a set, and the error stands beside it
        found = (row.lift, row.extra["_lift_delta_se"]) if on == "lift" else (None, None)
    else:
        by_counts = row.method == "exact" and row.log_lift_se is None
        ratio, se = _of_counts(row) if by_counts else (row.lift, row.log_lift_se)
        if None in (ratio, se):
            return None
        found = (math.log1p(ratio), se) if on == "log_ratio" else (ratio, (1.0 + ratio) * se)
    return found if all(found[1:]) and found[0] is not None else None


def _of_counts(row: ResultRow) -> tuple[float | None, float | None]:
    """The large-sample lift and error of a conversion that was tested exactly (§3)."""
    counts = (
        (row.n_control, row.successes_control),
        (row.n_treatment, row.successes_treatment),
    )
    if None in counts[0] + counts[1] or min(counts)[0] < 2:
        return None, None
    one, other = (mean_of(bernoulli("", *arm)) for arm in counts)
    se = math.hypot(one.log_se, other.log_se)
    if not (one.log_se and other.log_se) or se >= UNRELIABLE:
        return None, None
    return math.expm1(log_ratio(other.value / one.value)), se
