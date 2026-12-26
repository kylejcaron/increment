"""Do units ranked by a model of the effect gain more, among units the model never saw?

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from incr.errors import check_choice, check_count
from incr.numerics import critical, p_value
from incr.observational.targeting.clusters import Held, Reading, Sure, resampled
from incr.observational.targeting.model import Known, welch
from incr.observational.targeting.options import declared, drawing, recipe_of
from incr.observational.targeting.sample import Question, asked
from incr.observational.targeting.scores import Judged, by_id, judge
from incr.spec import Spec
from incr.tables import aligned, as_frame, as_text

REASONS = {
    "empty_group": "nobody is in the group: many units have the same prediction",
    "empty_arm": "an arm has nobody there",
    "too_few_units": "an arm has fewer than two units there",
    "too_few_clusters": "an arm has fewer than two clusters there, or none once one is left out",
    "no_variation": "the values do not vary, so there is no error",
    "tied_predictions": "every unit has the same prediction, so there is no ranking",
    "uneven_draws": "some draws of clusters leave an arm without any there: groups=<fewer>",
    "too_few_draws": "the interval needs more draws of clusters at this level: draws=<more>",
    "not_representable": "it is too large a number to hold",
}
WORDS = {
    "confirmed": "units ranked higher do gain more",
    "inconclusive": "it is not shown that units ranked higher gain more",
    "unavailable": "the ranking could not be tested",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Number:
    """An estimate from the units held out; None where it lacks a value, and `reason` says why."""

    value: float | None
    lower: float | None = None
    upper: float | None = None
    confidence: float | None = None
    se: float | None = None
    p_value: float | None = None  # of a ranking alone: that it is above 0
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Group:
    """Units with predictions of about the same size, and the effect measured among them."""

    group: int  # 1 has the lowest predictions
    n: int
    predicted: float | None  # the mean prediction
    effect: float | None
    effect_lower: float | None
    effect_upper: float | None
    confidence: float | None  # such that all groups' intervals hold together
    se: float | None
    clusters: int | None
    reason: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Profile:
    """A covariate's mean in the top group and in the bottom one; of a level, its share."""

    covariate: str
    most: float | None
    least: float | None
    diff: float | None
    diff_lower: float | None
    diff_upper: float | None
    confidence: float | None
    se: float | None
    clusters: int | None
    reason: str | None


@dataclass(frozen=True, slots=True, repr=False)
class Validation:
    """What the units held out say of a ranking by a model fitted on the others."""

    metric: str
    control: str
    treatment: str
    finding: str  # "confirmed", "inconclusive" or "unavailable"
    alpha: float
    average: Number  # the average effect
    autoc: Number  # the test: how much more the top of the ranking gains, over all cuts
    qini: Number  # the same, with each cut weighted by its share of units; decides nothing
    groups: tuple[Group, ...]
    profile: tuple[Profile, ...]
    fitted_on: int  # units
    held_out: int
    clusters: int | None  # held out
    left_out: int  # of those held out, without a chance of both arms
    unseen: int  # units with a level that a model of the choice or the outcome never saw
    adjusted_for: tuple[str, ...] | None  # by units that chose their arm; None when it was drawn
    backend: str | None = None  # the library the data came in

    def to_frame(self, table: str = "groups", backend: str | None = None) -> object:
        """The groups as a dataframe, or with `table="profile"` who is in the top and the bottom."""
        check_choice("table", table, ("groups", "profile"))
        rows = getattr(self, table)
        return as_frame(rows, _names(rows), backend or self.backend)

    def __repr__(self) -> str:
        lines = [
            f"does a ranking by the predicted effect of {self.treatment!r} on {self.metric!r} hold?",
            *self.evidence(),
            f"average effect among them: {_shown(self.average)}",
            *aligned(as_text(self.groups, _names(self.groups))),
            f"who they are: group {len(self.groups)} against group 1",
            *aligned(as_text(self.profile, _names(self.profile))),
        ]
        reasons = {row.reason for row in (self.average, self.autoc, *self.groups, *self.profile)}
        lines += [f"{reason}: {REASONS[reason]}" for reason in REASONS if reason in reasons]
        return "\n".join(lines)

    def evidence(self) -> list[str]:
        """On whom the ranking was checked, and what came of it."""
        over = "" if self.clusters is None else f" in {self.clusters} clusters"
        who = f"fitted on {self.fitted_on} units, measured on {self.held_out} others{over}"
        if self.left_out:
            who += f"; {self.left_out} without a chance of both arms are left out"
        p = f"no p-value ({self.autoc.reason})"
        if self.autoc.p_value is not None:
            p = f"p = {self.autoc.p_value:.3g}, tested at {self.alpha:g}"
        lines = [who, f"{self.finding}: {WORDS[self.finding]} ({p})"]
        if self.adjusted_for is not None:
            named = ", ".join(map(repr, self.adjusted_for))
            says = f"this is not an experiment: units chose their arm, and it holds only if {named}"
            verb = "explain" if len(self.adjusted_for) > 1 else "explains"
            lines.append(f"{says} {verb} every reason for the choice that also moves the outcome")
        if self.unseen:
            says = f"{self.unseen} units have a level of a category that a model never saw"
            lines.append(f"{says}: it counted as the commonest one")
        return lines


def _names(rows: Sequence[Group] | Sequence[Profile]) -> list[str]:
    """The columns of a table, without those that are empty."""
    kind = Group if isinstance(rows[0], Group) else Profile
    names = list(kind.__dataclass_fields__)
    empty = [one for one in ("clusters", "reason") if all(getattr(r, one) is None for r in rows)]
    return [name for name in names if name not in empty]


def _shown(one: Number) -> str:
    if one.value is None or one.lower is None:
        return f"{'unavailable' if one.value is None else f'{one.value:.4g}'} ({one.reason})"
    ends = f"from {one.lower:.4g} to {one.upper:.4g}"
    return f"{one.value:.4g}, {one.confidence:.4g} interval {ends}"


def validate(
    data: object,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    vary_by: Sequence[str],
    adjust: Sequence[str] = (),
    knots: Mapping[str, int | Sequence[float]] | None = None,
    groups: int = 5,
    weigh: str = "units",
    draws: int | None = None,
    seed: int | None = None,
    **given: object,
) -> Validation:
    """Whether the ranking of a model holds among units it never saw.

    The arguments of `fit` make the model, on the half of the units whose id has an even hash; every
    number comes from the other half, cut into `groups` by predicted effect. Units that chose their
    arm (`design=incr.Observational(...)`) are weighed by models of that choice and of the outcome.
    With clusters, whole ones are split, and `draws` of them with a `seed` give the intervals.
    """
    groups, recipe = check_count("groups", groups, least=2), recipe_of(vary_by, adjust, knots)
    spec = declared(spec, metric, recipe, weigh, given)
    draws, seed = drawing(spec.design, draws, seed)
    question = asked(data, spec, recipe, weigh)
    sample = question.sample
    found = judge(sample, recipe, question.design, by_id(sample))
    return checked(question, found, groups, draws, seed)


def checked(question: Question, judged: Judged, groups: int, draws: int, seed: int) -> Validation:
    """Every number of §5, or over clusters of §6."""
    profile = _profile(judged.sample.known, question.recipe.vary_by + question.recipe.adjust)
    drawn, alpha = question.design.kind == "randomized", question.alpha
    if judged.sample.cluster is None:
        numbers, tables = _by_unit(judged, profile, groups, alpha, drawn=drawn)
    else:
        held = Held(judged, groups, [column for _, column in profile], drawn=drawn)
        numbers, tables = _by_cluster(held, [name for name, _ in profile], alpha, draws, seed)
    autoc = numbers[1]
    finding = "unavailable"
    if autoc.p_value is not None:
        finding = "confirmed" if autoc.p_value < alpha else "inconclusive"
    clusters = None if judged.sample.cluster is None else len(judged.sample.groups()[0])
    names = (question.metric.name, *question.arms)
    held_out = len(judged.predicted)
    counts = judged.fitted_on, held_out, clusters, judged.left_out, judged.unseen
    source = getattr(question.design, "adjust", None), question.backend
    return Validation(*names, finding, alpha, *numbers, *tables, *counts, *source)


def _profile(known: Known, names: Sequence[str]) -> list[tuple[str, np.ndarray]]:
    """What to compare between the top and the bottom: numbers, and every level that is there."""
    found = []
    for name in names:
        x, levels = known.x[name], known.levels.get(name)
        if levels is None:
            found.append((name, x))
        else:
            found += [(f"{name}={levels[at]}", (x == at) * 1.0) for at in np.unique(x)]
    return found


# Without clusters (§5)


def _by_unit(
    judged: Judged, profile: list[tuple[str, np.ndarray]], groups: int, alpha: float, *, drawn: bool
) -> tuple[tuple[Number, ...], tuple[tuple, tuple]]:
    s, sample = judged.predicted, judged.sample
    y = sample.y - sample.y[0]
    edges = np.quantile(s, np.arange(1, groups) / groups)
    group = np.searchsorted(edges, s)

    def effect(inside: np.ndarray) -> tuple[float, float]:
        if drawn:
            return welch(y[inside & sample.treated], y[inside & ~sample.treated])
        says, n = judged.says[inside], int(inside.sum())
        se = float(says.std(ddof=1)) / math.sqrt(n) if n > 1 else math.nan
        return float(says.mean()) if n else math.nan, se

    average = _number(*effect(np.ones(len(s), dtype=bool)), alpha)
    m = len(s)
    ranks = [_rank(s, judged.says, u) for u in (np.ones(m), np.arange(1, m + 1) / m)]
    rows = []
    for g in range(groups):
        inside = group == g
        one, n = _number(*effect(inside), alpha / groups), int(inside.sum())
        reason = "empty_group" if not n else one.reason
        predicted = float(s[inside].mean()) if n else None
        rows.append(_group(g, n, predicted, one, None, reason))
    top, low, people = group == groups - 1, group == 0, []
    for name, x in profile:
        one = _number(*welch(x[top], x[low]), alpha / len(profile))
        reason = one.reason if top.any() and low.any() else "empty_group"
        ends = [float(x[side].mean()) if side.any() else None for side in (top, low)]
        people.append(_person(name, *ends, one, None, reason))
    return (average, *ranks), (tuple(rows), tuple(people))


def _number(value: float, se: float, alpha: float) -> Number:
    """An estimate with its Normal interval."""
    if math.isnan(se):
        return Number(value=_or_none(value), reason="too_few_units")
    if math.isinf(se):
        return Number(value=_or_none(value), reason="not_representable")
    half = critical(alpha / 2.0, None) * se
    return Number(
        value=value, lower=value - half, upper=value + half, confidence=1.0 - alpha, se=se
    )


def _rank(s: np.ndarray, says: np.ndarray, u: np.ndarray) -> Number:
    """The area under how much more the top of a ranking gains, with a test that it is above 0."""
    m, order = len(s), np.argsort(-s, kind="stable")
    weight = (np.cumsum((u / np.arange(1, m + 1))[::-1])[::-1] - u.mean()) / m
    weight -= weight.mean()
    block = np.cumsum(np.diff(s[order], prepend=s[order[0]]) != 0)
    shared = (np.bincount(block, weight) / np.bincount(block))[block]
    moves = m * shared * says[order]
    value, se = float(moves.mean()), float(moves.std(ddof=1)) / math.sqrt(m)
    if block[-1] == 0:
        return Number(value=value, reason="tied_predictions")
    if not se > 0.0:
        return Number(value=value, reason="no_variation")
    return Number(value=value, se=se, p_value=p_value(value / se, None, "greater"))


# Over clusters (§6)


def _by_cluster(
    held: Held, names: list[str], alpha: float, draws: int, seed: int
) -> tuple[tuple[Number, ...], tuple[tuple, tuple]]:
    once = np.ones(held.count, dtype=np.int64)
    known, sure = held.read(once), resampled(held, alpha, draws, seed)
    mean = held.average()
    average = Number(value=_or_none(mean.value), reason=mean.reason)
    if mean.reason is None:
        half = critical(alpha / 2.0, mean.df) * mean.se
        ends = {"lower": mean.value - half, "upper": mean.value + half}
        average = Number(value=mean.value, **ends, confidence=1.0 - alpha, se=mean.se)
    numbers = [average, *(_sure_number(*one, alpha) for one in zip(known[:2], sure, strict=False))]
    group, g = held.cut(held.w), held.groups
    rows, people = [], []
    for at in range(g):
        inside, one = group == at, _sure_number(known[2 + at], sure[2 + at], alpha / g)
        n = int(inside.sum())
        predicted = float(np.average(held.predicted[inside], weights=held.w[inside])) if n else None
        rows.append(_group(at, n, predicted, one, known[2 + at].clusters, one.reason))
    for at, (name, x) in enumerate(zip(names, held.profile, strict=True), start=2 + g):
        one = _sure_number(known[at], sure[at], alpha / len(names))
        sides = (group == g - 1, group == 0)
        ends = [float(np.average(x[i], weights=held.w[i])) if i.any() else None for i in sides]
        people.append(_person(name, *ends, one, known[at].clusters, one.reason))
    return tuple(numbers), (tuple(rows), tuple(people))


def _sure_number(known: Reading, sure: Sure, alpha: float) -> Number:
    confidence = None if sure.lower is None else 1.0 - alpha
    ends = {"lower": sure.lower, "upper": sure.upper, "confidence": confidence}
    value = _or_none(known.value)
    return Number(value=value, **ends, se=sure.se, p_value=sure.p, reason=sure.reason)


def _or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _group(
    at: int, n: int, predicted: float | None, one: Number, clusters: int | None, reason: str | None
) -> Group:
    ends = {"effect": one.value, "effect_lower": one.lower, "effect_upper": one.upper}
    ends |= {"confidence": one.confidence, "se": one.se, "reason": reason, "clusters": clusters}
    return Group(group=at + 1, n=n, predicted=predicted, **ends)


def _person(
    name: str,
    most: float | None,
    least: float | None,
    one: Number,
    clusters: int | None,
    reason: str | None,
) -> Profile:
    ends = {"diff": one.value, "diff_lower": one.lower, "diff_upper": one.upper}
    ends |= {"confidence": one.confidence, "se": one.se, "reason": reason, "clusters": clusters}
    return Profile(covariate=name, most=most, least=least, **ends)
