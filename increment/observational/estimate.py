"""Every arm's mean over one population, from units that chose their arm, and the cells made of it.

A weight stands for all units like the one that has it, whichever arm those chose; a model of the
outcome takes off what the covariates predict. Section numbers are those of
pilot/features/observational/method.md.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from fractions import Fraction
from functools import partial
from typing import NamedTuple

import numpy as np

from increment import compare
from increment.cells import Cell, Key, Reading, Row, Slice, Test
from increment.columns import among
from increment.design import Observational
from increment.errors import refuse
from increment.metrics import Metric
from increment.numerics import rounded, scaled_root
from increment.observational.cohort import (
    Cohort,
    Told,
    TooFew,
    check_balance,
    check_clusters,
    check_overlap,
    without_gaps,
)
from increment.observational.covariates import Encoding, covariates
from increment.observational.models import (
    RIDGE,
    FittedLearner,
    Logistic,
    Ridge,
    by_hash,
    by_pattern,
    cross_fitted,
    deal,
)

FOLDS = 5  # when `folds` is not given
ARMS = ("control", "treatment")  # as the columns of a row end
# Below this share of an arm's units, weights worth fewer leave intervals that hold less than 93% of
# the time instead of 95%.
UNEVEN = {"iptw": 0.8, "aipw": 0.4}
TRAINING = 10  # units of an arm for each coefficient, below which they do too


class Propensities(NamedTuple):
    """What the models of the choice say of each unit; no outcome is in it."""

    q: np.ndarray  # the chance of each treatment against control alone, by unit and treatment
    models: list[FittedLearner]  # of the default propensity on all units, else none
    unseen: np.ndarray  # units with a level a model did not know
    fold: np.ndarray | None  # None under "iptw", where each unit is judged by a model that saw it


class TreatmentEffect(NamedTuple):
    """A treatment against control: the change, control's mean, and what each unit moves them by."""

    change: float
    base: float
    treated: float | None
    # the treatment's mean over the same units; None where the method has none
    moves: np.ndarray  # the change's influence, 0 for units it does not rest on
    moves_base: np.ndarray
    rests_on: np.ndarray  # the units the change rests on
    base_rests_on: np.ndarray
    # The root of the sum of squares of what the outcomes of each unit, or cluster, themselves add to
    # the change: were they one number but for their rounding, alike in all of a cluster, the
    # change's error would be theirs times this.
    level: float


def cells(reading: Reading, metric: Metric, design: Observational) -> list[Cell]:
    """A metric's cells, all arms in one population."""
    arms = [reading.control, *(arm for arm in reading.arms.units if arm != reading.control)]
    sums = [reading.moments.get(Slice(metric.name, arm)) for arm in arms]
    keys = [Key(metric.name, arm) for arm in arms]
    # An arm without an estimate of its own does not take the others with it.
    lost = {a: compare.fault(keys[a], "mean", sums[0], sums[a]) for a in range(1, len(arms))}
    lost = {a: reason for a, reason in lost.items() if reason}
    found: dict[int, Cell] = {}
    values, notes = reading.values(metric, None), []
    kept = {} if reading.payload is None else reading.payload
    while not found and len(lost) < len(keys) - 1:
        used = [a for a in range(len(arms)) if a not in lost]
        cohort = _cohort(reading, metric, design, values, [arms[a] for a in used])
        # What is said of all units holds for every metric, and is then said once.
        told = Told(None if len(cohort.y) == len(reading.units.arm) else metric.name)
        try:
            made = _compared(cohort, metric, design, told, kept)
        except TooFew as thin:
            fails = used[1:] if 0 in thin.arms else [used[a] for a in thin.arms]
            lost |= dict.fromkeys(fails, "too_few_units")
        else:
            found, notes = dict(zip(used[1:], made, strict=True)), told.notes
    whole = [found.get(a) or compare.unavailable(keys[a], lost[a]) for a in range(1, len(arms))]
    whole = [replace(cell, cut=partial(_named, cell.cut, design.method)) for cell in whole]
    return [replace(whole[0], notes=(*notes, *whole[0].notes)), *whole[1:]]


def _cohort(
    reading: Reading,
    metric: Metric,
    design: Observational,
    values: Mapping[str, np.ndarray],
    used: list[str],
) -> Cohort:
    """The units of these arms with a value of the metric."""
    arm = among(reading.units.arm, used)
    rows = np.flatnonzero((arm < len(used)) & ~np.isnan(values[metric.outcome]))
    held = covariates(design.adjust, {name: values[name][rows] for name in design.adjust})
    ids, cluster, labels = reading.units.id, reading.units.cluster, ()
    if cluster is not None:
        labels, cluster = np.unique(cluster[rows].astype(str), return_inverse=True)
    ids = None if ids is None else ids[rows]
    own = arm[rows], values[metric.outcome][rows], held
    return Cohort(tuple(used), *own, ids, cluster, tuple(map(str, labels)))


def _named(cut: Callable[[Test], Row], method: str, test: Test) -> Row:
    """The row under the name of the method that gave its estimate, whichever test it had."""
    return replace(cut(test), method=method)


def _compared(
    everyone: Cohort, metric: Metric, design: Observational, told: Told, kept: dict
) -> list[Cell]:
    """A cell for each arm but control; `kept` holds the chances fitted on all units before."""
    cohort, gated = without_gaps(everyone, design, told)
    origin = float(np.median(cohort.y))
    chances = kept.get(cohort.arms) if told.metric is None else None
    if chances is None:
        chances = _chances(cohort, design)
    if told.metric is None:
        kept[cohort.arms] = chances
    unseen, outcome = chances.unseen.copy(), {}
    if design.method != "iptw":
        outcome = _outcomes(cohort, design, origin, chances.fold, unseen)
        _check_training(cohort, chances.fold, told)
    if units := int(unseen.sum()):
        message = f"{units} units have a level of a category that a model never saw; it counted as"
        told.note("unseen_levels", f"{message} the commonest one", units=units)
    p, q, models = _marginal(chances.q), chances.q, chances.models
    inside = _inside(p, design.min_overlap)
    if not inside.all():
        check_overlap(cohort, design, p, inside)
        whose = f"a fitted chance of at least {design.min_overlap:g} of every arm"
        told.left_out(cohort, inside, whose)
        cohort, gated, p = cohort.rows(inside), gated.rows(inside), p[inside]
        outcome = {a: one[inside] for a, one in outcome.items()}
        # The correction for having fitted the chances is for all units only, as today (§2.1).
        q, models = q[inside], []
    weights = [(cohort.arm == a) / p[:, a] for a in range(len(cohort.arms))]
    treatments = range(1, len(cohort.arms))
    for a in treatments:
        check_balance(gated, cohort, a, weights[a] + weights[0], design, told)
        check_clusters(cohort, a, told)
    if design.method == "dml":
        contrasts = _slopes(cohort, q, outcome, weights[0], origin)
        message = (
            "dml weighs units by how uncertain their choice was: where the effect differs between "
            "units, this is not the average effect; it has no mean of either arm, so"
        )
        told.note("weighted_effect", f"{message} none is shown")
    else:
        contrasts = _means(cohort, q, models, outcome, weights, p, origin)
        if design.method == "iptw" and not models:
            message = (
                "the interval takes the fitted chances as known, so it is often wider than need be"
            )
            told.note("chances_taken_as_known", message)
    shares = [{}] * len(weights) if design.method == "dml" else _weighing(cohort, weights)
    # Trimmed, the largest weights are gone, and the error is not too small (its report, §3).
    if design.method != "dml" and inside.all():
        _check_weights(cohort, shares, UNEVEN[design.method], told)
    found = []
    for a, one in zip(treatments, contrasts, strict=True):
        extra: dict[str, object] = {"population": "; ".join(told.who) or "every unit with a value"}
        for arm, at in zip(ARMS, (0, a), strict=True):
            extra |= {f"{name}_{arm}": value for name, value in shares[at].items()}
        found.append(_cell(cohort, metric, a, one, extra))
    return found


# The models


def _chances(cohort: Cohort, design: Observational) -> Propensities:
    """The chance of every treatment against control, for all units (§2.1, §2.2)."""
    treatments = range(1, len(cohort.arms))
    make = partial(FittedLearner, "propensity", design.propensity or Logistic)
    unseen, held = np.zeros(len(cohort.y), dtype=bool), cohort.held
    ways = [((cohort.arm == a).astype(float), cohort.pair(a)) for a in treatments]
    if design.method != "iptw":
        fold = _folds(cohort, FOLDS if design.folds is None else design.folds)
        q = [cross_fitted(make, held, chose, learn, fold, unseen) for chose, learn in ways]
        return Propensities(np.column_stack(q), [], unseen, fold)
    if design.missing == "pattern" and held.gaps.any():
        q = [by_pattern(make, held, chose, learn, unseen) for chose, learn in ways]
        return Propensities(np.column_stack(q), [], unseen, None)
    models = [make(held.rows(learn), chose[learn]) for chose, learn in ways]
    for model in models:
        unseen |= model.encoding.unseen(held.x)
    q = np.column_stack([model.predict(held.x) for model in models])
    return Propensities(q, models if design.propensity is None else [], unseen, None)


def _outcomes(
    cohort: Cohort, design: Observational, origin: float, fold: np.ndarray, unseen: np.ndarray
) -> dict[int, np.ndarray]:
    """The outcome less `origin` that each unit's covariates predict, by arm; under "dml" -a is for
    arm a and control together (§2.2, §2.3).
    """
    # A model of your own sees the outcome itself; ours sees it about the median, so that an
    # effect small beside the outcome keeps its digits (§11).
    own = design.outcome is not None
    y, less = (cohort.y, origin) if own else (cohort.y - origin, 0.0)
    make, arms = partial(FittedLearner, "outcome", design.outcome or Ridge), range(len(cohort.arms))
    learn = {a: cohort.arm == a for a in arms}
    if design.method == "dml":
        learn = {0: learn[0]} | {-a: cohort.pair(a) for a in arms if a}
    return {
        a: cross_fitted(make, cohort.held, y, rows, fold, unseen) - less
        for a, rows in learn.items()
    }


def _folds(cohort: Cohort, k: int) -> np.ndarray:
    """Each unit's fold, by a hash of its id or its whole cluster, never by the rows' order (§9)."""
    member, keys, arms = cohort.cluster, cohort.labels, len(cohort.arms)
    alone = member is None or np.bincount(member).max() == 1
    if alone and cohort.ids is not None:
        member, keys = np.arange(len(cohort.y)), [str(one) for one in cohort.ids.tolist()]
    if member is None:
        route = "unit='<the column of unit ids>' or method='iptw'"
        reason = "units are split by their ids, so that the order of the rows changes nothing"
        refuse("missing_option", field="unit", value=None, route=route, reason=reason)
    units = np.bincount(member * arms + cohort.arm, minlength=len(keys) * arms)
    return deal(units.reshape(-1, arms), by_hash(keys), k)[member]


def _check_training(cohort: Cohort, fold: np.ndarray, told: Told) -> None:
    """Note models that learned from few units of an arm for the coefficients they fit."""
    arms = len(cohort.arms)
    held = np.bincount(fold * arms + cohort.arm, minlength=arms * (fold.max() + 1)).reshape(
        -1, arms
    )
    learned = int((cohort.sizes() - held.max(axis=0)).min())
    fitted = len(Encoding(cohort.held).columns) + 1
    if learned < TRAINING * fitted:
        message = f"models learned from as few as {learned} units of an arm, for {fitted}"
        message += " coefficients: with so few, intervals can be too narrow"
        told.note("small_training", message, units=learned, coefficients=fitted)


def _inside(p: np.ndarray, least: float) -> np.ndarray:
    """Which units have at least this chance of every arm; one exactly at it has (§2.4)."""
    if p.shape[1] == 2:  # both ends are asked of one number, as 1 - 0.8 is less than 0.2
        return (p[:, 1] >= least) & (p[:, 1] <= 1.0 - least)
    return (p >= least).all(axis=1)  # a NaN is not


def _marginal(q: np.ndarray) -> np.ndarray:
    """The chance of every arm, control first, from each treatment's against control (§2.1)."""
    if q.shape[1] == 1:
        return np.column_stack([1.0 - q[:, 0], q[:, 0]])
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = np.log(q) - np.log1p(-q)
        total = np.logaddexp.reduce(odds, axis=1, initial=0.0)
        p = np.exp(np.column_stack([-total, odds - total[:, None]]))
    certain = np.isinf(odds) & (odds > 0)
    p[:, 1:][certain & (certain.sum(axis=1) == 1)[:, None]] = 1.0
    return p


# From the models to the contrasts


def _weighted_mean(w: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """The mean as a value and what is to be added to it, so that a constant stays exactly so."""
    anchor = float(v[np.flatnonzero(w)[0]])
    return anchor, float((w * (v - anchor)).sum() / w.sum())


def _arm_mean(
    w: np.ndarray, y: np.ndarray, predicted: np.ndarray
) -> tuple[tuple[float, ...], np.ndarray]:
    """An arm's mean over everyone, in parts, and what each unit moves it by (§2.1, §2.2).

    It is the mean of the predictions and the weighted mean of what they miss; where nothing is
    predicted, the weighted mean of the outcome.
    """
    missed = y - predicted
    level, rest = _weighted_mean(np.ones(len(y)), predicted), _weighted_mean(w, missed)
    moves = (predicted - level[0]) - level[1]
    moves += len(y) * w / w.sum() * ((missed - rest[0]) - rest[1])
    return (*level, *rest), moves


def _length(cohort: Cohort, w: np.ndarray) -> float:
    """The root of the sum of squares of the weights that units have, or whole clusters."""
    own = w if cohort.cluster is None else np.bincount(cohort.cluster, w)
    return math.sqrt(float(own @ own))


def _means(
    cohort: Cohort,
    q: np.ndarray,
    models: list[FittedLearner],
    outcome: Mapping[int, np.ndarray],
    weights: list[np.ndarray],
    p: np.ndarray,
    origin: float,
) -> list[TreatmentEffect]:
    """Every arm's mean over the same population, each against control's."""
    y, everyone = cohort.y - origin, np.ones(len(cohort.y), dtype=bool)
    nothing = np.zeros(len(y))
    parts, moves = zip(
        *(_arm_mean(w, y, outcome.get(a, nothing)) for a, w in enumerate(weights)),
        strict=True,
    )
    if models:
        moves = _with_fitting(cohort, q, models, p, np.column_stack(moves)).T
    # Weights taken as known rest a change on its own two arms, every other error on everyone.
    known = not (models or outcome)
    found, sizes = [], [_length(cohort, w) / float(w.sum()) for w in weights]
    for a in range(1, len(weights)):
        change = math.fsum((*parts[a], *(-part for part in parts[0])))
        on = cohort.pair(a) if known else everyone
        base, treated = (math.fsum((origin, *parts[b])) for b in (0, a))
        level = math.hypot(base * sizes[0], treated * sizes[a])
        found.append(
            TreatmentEffect(change, base, treated, moves[a] - moves[0], moves[0], on, on, level)
        )
    return found


def _with_fitting(
    cohort: Cohort, q: np.ndarray, models: list[FittedLearner], p: np.ndarray, moves: np.ndarray
) -> np.ndarray:
    """The influences with what each unit moves the means by through the chances that were fitted
    on it too (§2.1 step 6).
    """
    total = moves.copy()
    for b, model in enumerate(models, start=1):
        z = model.learner.columns(model.encoding.design(cohort.held.x))
        chance, own = q[:, b - 1], cohort.pair(b)
        inner = z.T @ (z * (own * chance * (1.0 - chance))[:, None])
        inner += np.diag([0.0, *[2.0 * RIDGE] * (z.shape[1] - 1)])
        is_b = np.arange(moves.shape[1]) == b
        slope = -z.T @ (moves * (is_b - p[:, [b]]))
        through = z @ (np.linalg.pinv(inner, hermitian=True) @ slope)
        added = through * (own * ((cohort.arm == b) - chance))[:, None]
        total += added - added.mean(axis=0)
    return total


def _slopes(
    cohort: Cohort, q: np.ndarray, outcome: Mapping[int, np.ndarray], w: np.ndarray, origin: float
) -> list[TreatmentEffect]:
    """Each treatment's slope of the outcome on its own surprise (§2.3), beside control's mean."""
    y, n = cohort.y - origin, len(cohort.y)
    level, moves_base = _arm_mean(w, y, outcome[0])
    base, found = math.fsum((origin, *level)), []
    for a in range(1, len(cohort.arms)):
        on = cohort.pair(a)
        surprise = np.where(on, (cohort.arm == a) - q[:, a - 1], 0.0)
        missed = y - outcome[-a]
        size = float(surprise @ surprise)
        change = float(surprise @ missed) / size
        moves = n / size * surprise * (missed - change * surprise)
        everyone = np.ones(n, dtype=bool)
        level = max(abs(base), abs(base + change)) * _length(cohort, np.abs(surprise)) / size
        found.append(TreatmentEffect(change, base, None, moves, moves_base, on, everyone, level))
    return found


def _weighing(cohort: Cohort, weights: list[np.ndarray]) -> list[dict[str, float]]:
    """How many units, or clusters, of equal weight would say as much, and the largest one's share
    of the weight; by arm (§10).
    """
    found = []
    for w in weights:
        own = w if cohort.cluster is None else np.bincount(cohort.cluster, w)
        own = own / own.max()
        size = min(own.sum() ** 2 / (own @ own), np.count_nonzero(own))
        found.append({"effective_n": float(size), "largest_weight": float(1.0 / own.sum())})
    return found


def _check_weights(
    cohort: Cohort, shares: list[dict[str, float]], least: float, told: Told
) -> None:
    """Note an arm whose weights are worth few of its units, or clusters."""
    for a, (arm, held) in enumerate(zip(cohort.arms, shares, strict=True)):
        of = cohort.sizes()[a]
        if cohort.cluster is not None:
            of = np.count_nonzero(cohort.by_cluster(a))
        if held["effective_n"] < least * of:
            what = "units" if cohort.cluster is None else "clusters"
            worth = f"its weights are worth {held['effective_n']:.0f} of its {of} {what}"
            message = f"{worth}: some count for many, and intervals can be too narrow"
            told.note("uneven_weights", message, arm, effective_n=held["effective_n"], n=int(of))


# From a contrast to a cell (§4)


def _cell(
    cohort: Cohort, metric: Metric, a: int, one: TreatmentEffect, extra: Mapping[str, object]
) -> Cell:
    """An arm against control, from their joint error (§4.1, §4.2)."""
    key, (joint, df) = Key(metric.name, cohort.arms[a]), _joint(cohort, one)
    sizes, clusters, successes = cohort.sizes(), None, None
    if cohort.cluster is not None:
        clusters = tuple(int(np.count_nonzero(cohort.by_cluster(b))) for b in (0, a))
    plain = [cohort.y[cohort.arm == b] for b in (0, a)]
    if metric.kind == "conversion":
        successes = tuple(int(own.sum()) for own in plain)
    extra = {
        **extra,
        **{f"unadjusted_{n}": float(y.mean()) for n, y in zip(ARMS, plain, strict=True)},
    }
    if metric.prior is not None:  # it needs an error of the lift, which Fieller's set has not
        extra = {**extra, "_lift_delta_se": _lift_error(joint)}
    known = Row(
        key=key,
        method="",  # named with the design's by `_named`
        n_control=int(sizes[0]),
        n_treatment=int(sizes[a]),
        clusters=clusters,
        successes=successes,
        control=None if one.treated is None else one.base,
        treatment=one.treated,
        extra=extra,
    )
    if joint[2] <= rounded(Fraction(one.level)):
        return compare.unavailable(key, "zero_variance")
    diff = compare.Estimate(one.change, scaled_root(joint[2]), df)
    return Cell(key, partial(compare.joint_row, known, joint, df, diff))


def _lift_error(joint: tuple[Fraction, ...]) -> float | None:
    """The standard error of the change over control's mean by the delta method; None where that
    mean is within four errors of zero (§4.5).
    """
    change, base, var_change, var_base, cov = joint
    if base <= 0 or base**2 <= 16 * var_base:
        return None
    lift = change / base
    variance = (var_change - 2 * lift * cov + lift**2 * var_base) / base**2
    return scaled_root(variance) if variance > 0 else 0.0


def _joint(cohort: Cohort, one: TreatmentEffect) -> tuple[tuple[Fraction, ...], float | None]:
    """The change and control's mean, their variances and their covariance, over units or whole
    clusters (§4.1); and the degrees of freedom of clusters, None for Normal.
    """
    moves, base = one.moves / len(cohort.y), one.moves_base / len(cohort.y)
    factors, df = [1.0, 1.0], None
    if cohort.cluster is not None:
        counts = [len(np.unique(cohort.cluster[on])) for on in (one.rests_on, one.base_rests_on)]
        factors, df = [k / (k - 1) for k in counts], float(min(counts) - 1)
        moves, base = (np.bincount(cohort.cluster, own) for own in (moves, base))
    # Divided by the largest and multiplied back, so that no square leaves the floats.
    size = float(max(np.abs(moves).max(), np.abs(base).max())) or 1.0
    moves, base = moves / size, base / size
    cov = math.sqrt(factors[0] * factors[1]) * float(moves @ base)
    squares = factors[0] * float(moves @ moves), factors[1] * float(base @ base), cov
    errors = (Fraction(size) ** 2 * Fraction(own) for own in squares)
    return (Fraction(one.change), Fraction(one.base), *errors), df
