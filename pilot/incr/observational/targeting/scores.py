"""Units kept from the model they are judged by, and what each of them says of the effect.

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NoReturn
from zlib import crc32

import numpy as np

from incr.design import Observational
from incr.errors import refuse
from incr.observational.cohort import TooFew
from incr.observational.models import Logistic, Model, Ridge, deal, place_mixed
from incr.observational.targeting.model import Model as EffectModel
from incr.observational.targeting.model import Recipe, fit_model
from incr.observational.targeting.sample import Sample

FOLDS, SEED = 5, 0  # of the models of the choice and the outcome, among the units held out


# Who is kept from what (§3, §8)


def by_id(sample: Sample) -> np.ndarray:
    """The half whose id, or whose cluster's, has an odd hash: the same whatever the order."""
    if sample.cluster is None:
        sample.keys()  # refuses units without ids
        return _odd(sample.ids)
    return _odd(sample.labels)[sample.cluster]


def _odd(keys: np.ndarray) -> np.ndarray:
    return np.array([crc32(key.encode()) % 2 == 1 for key in keys.tolist()], dtype=bool)


def by_seed(sample: Sample, seed: int) -> np.ndarray:
    """Half of each arm's units, or clusters, drawn with a seed."""
    units, order, place = _shuffled(sample, seed)
    pure, side = np.count_nonzero(units, axis=1) == 1, np.zeros(len(units), dtype=np.int64)
    for held in units.T:
        own = order[pure[order] & (held[order] > 0)]
        side[own[: round(len(own) / 2)]] = 1
    place_mixed(units, order, side, 2)
    return side[place] == 1


def folds_of(sample: Sample, k: int, seed: int) -> np.ndarray:
    """The fold of each unit, each fold with its share of both arms and clusters kept whole."""
    units, order, place = _shuffled(sample, seed)
    try:
        return deal(units, order, k)[place]
    except TooFew:
        _too_few(f"for {k} folds", "folds=<fewer>, or more units")


def _shuffled(sample: Sample, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Units by key and arm, the keys in the order drawn (control's, treatment's, then those that
    hold both), and each unit's key.
    """
    keys, place = sample.keys()
    units = np.bincount(place * 2 + sample.treated, minlength=2 * len(keys)).reshape(-1, 2)
    mixed = units.all(axis=1)
    rng, order = np.random.default_rng(seed), []
    for own in (~mixed & (units[:, 0] > 0), ~mixed & (units[:, 1] > 0), mixed):
        order.append(np.flatnonzero(own))
        rng.shuffle(order[-1])
    return units, np.concatenate(order), place


def check_arms(treated: np.ndarray, part: str, least: int = 2) -> None:
    """Refuse a part of the units without so many of each arm."""
    if min(np.count_nonzero(treated), np.count_nonzero(~treated)) < least:
        _too_few(part, "more units, or incr.analyze for the average effect")


def _too_few(part: str, route: str) -> NoReturn:
    reason = f"an arm has too few units {part}"
    refuse("too_few_units", field="data", value=None, route=route, reason=reason)


# What a unit says (§4)


def of_drawn(y: np.ndarray, treated: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The outcome against the average, on the side of the unit's arm: on average its effect."""
    share = np.average(treated, weights=w)
    centred = y - y[0]
    side = (treated - share) / (share * (1.0 - share))
    return (centred - np.average(centred, weights=w)) * side


def of_chosen(
    sample: Sample, design: Observational, fold: np.ndarray, wanted: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the units of the folds wanted say, by models of the choice and of the outcome from the
    other folds; which had a chance of both arms; and which had a level a model never saw.
    """
    y, held, treated = sample.y, sample.held, sample.treated
    says, chance = np.full(len(y), np.nan), np.full(len(y), np.nan)
    unseen = np.zeros(len(y), dtype=bool)
    for f in wanted:
        here, found = fold == f, []
        ways = [("propensity", design.propensity or Logistic, treated * 1.0, fold != f)]
        ways += [
            ("outcome", design.outcome or Ridge, y, (fold != f) & a) for a in (treated, ~treated)
        ]
        for role, make, target, learn in ways:
            model = Model(role, make, held.rows(learn), target[learn])
            found.append(model.predict(held.x[here]))
            unseen[here] |= model.encoding.unseen(held.x[here])
        e, if_treated, if_not = found
        chance[here] = e
        with np.errstate(divide="ignore", invalid="ignore"):  # a certain arm is left out below
            says[here] = (
                if_treated
                - if_not
                + np.where(
                    treated[here], (y[here] - if_treated) / e, -(y[here] - if_not) / (1.0 - e)
                )
            )
    inside = (chance >= design.min_overlap) & (chance <= 1.0 - design.min_overlap)
    asked = ~np.isnan(chance)
    if not inside[asked].all() and not design.trim:
        out = int((asked & ~inside).sum())
        details = {"outside": out, "units": int(asked.sum())}
        route = "trim=True, for an answer about the other units, or a smaller min_overlap="
        reason = "some units had almost no chance of one of the arms, so it has nobody like them"
        value = design.min_overlap
        refuse(
            "no_overlap",
            field="min_overlap",
            value=value,
            route=route,
            reason=reason,
            details=details,
        )
    return says, inside, unseen


def check_whole(sample: Sample, inside: np.ndarray, *, whole: bool) -> None:
    """Refuse to leave out a part of a cluster where a rule treats whole ones."""
    if not whole or inside.all():
        return
    if np.intersect1d(sample.cluster[inside], sample.cluster[~inside]).size:
        route = "deploy='units' or a smaller min_overlap="
        reason = "trimming leaves out some units of a cluster, and a rule treats it whole or not"
        refuse("no_overlap", field="trim", value=True, route=route, reason=reason)


@dataclass(frozen=True, slots=True, eq=False)
class Judged:
    """Units a model never saw, with its prediction and what they say themselves."""

    sample: Sample
    predicted: np.ndarray
    says: np.ndarray
    model: EffectModel
    fitted_on: int
    left_out: int  # without a chance of both arms
    unseen: int  # with a level that a model of the choice or the outcome never saw


def fit_on(sample: Sample, recipe: Recipe) -> EffectModel:
    """The model of the effect on all of these units."""
    check_arms(sample.treated, "to fit a model on")
    cluster = None if sample.cluster is None else sample.groups()[1]
    if cluster is not None and not cluster.any():
        _too_few("to fit a model on: they are all in one cluster", "more clusters")
    return fit_model(sample.y, sample.treated, sample.known, recipe, sample.weights(), cluster)


def judge(
    sample: Sample,
    recipe: Recipe,
    design: object,
    aside: np.ndarray,
    learn: np.ndarray | None = None,
    *,
    whole: bool = False,
) -> Judged:
    """Fit on the units not set aside (those of `learn`, if given) and read off the others."""
    train = ~aside if learn is None else ~aside & learn
    check_arms(sample.treated[train], "in the half that the model is fitted on")
    check_arms(sample.treated[aside], "in the half that is held out")
    model, held = fit_on(sample.rows(train), recipe), sample.rows(aside)
    unseen = left = 0
    if design.kind == "randomized":
        says = of_drawn(held.y, held.treated, held.weights())
    else:
        if held.cluster is None:
            fold = folds_of(held, design.folds or FOLDS, SEED)
            says, inside, new = of_chosen(held, design, fold, range(design.folds or FOLDS))
        else:  # whole clusters are drawn again below, with the models as they are
            found = of_chosen(sample.rows(train | aside), design, aside[train | aside] * 1, [1])
            says, inside, new = (one[aside[train | aside]] for one in found)
        check_whole(held, inside, whole=whole)
        held, says, unseen, left = (
            held.rows(inside),
            says[inside],
            int(new.sum()),
            int((~inside).sum()),
        )
        if not 0 < np.count_nonzero(held.treated) < len(held.y):
            _too_few(
                "once those without a chance of both arms are left out", "a smaller min_overlap="
            )
    predicted = model.predictor.predict(held.known)
    return Judged(held, predicted, says, model, int(train.sum()), left, unseen)
