"""Whom to treat: a cut of the predicted effect, and what it was worth on units kept from the model.

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from os import PathLike

import numpy as np

from incr.columns import as_labels, open_table
from incr.errors import check_count, check_number, refuse
from incr.observational.targeting.clusters import EPS
from incr.observational.targeting.model import Predictor
from incr.observational.targeting.options import by_clusters, declared, drawing, recipe_of
from incr.observational.targeting.sample import (
    Question,
    Sample,
    asked,
    known_of,
    named,
)
from incr.observational.targeting.scores import (
    Judged,
    by_id,
    by_seed,
    check_arms,
    check_whole,
    fit_on,
    folds_of,
    judge,
    of_chosen,
    of_drawn,
)
from incr.observational.targeting.validate import Validation, checked
from incr.result import as_plain, from_plain
from incr.spec import Spec, write_file
from incr.tables import aligned, as_text

GROUPS = 5  # of the check behind a rule
HOLDS = "targeting_rule"  # what a saved file says it holds


@dataclass(frozen=True, slots=True, kw_only=True)
class Share:
    """A share that could be treated, judged on the units the choice was made with."""

    fraction: float
    reached: float  # the share treated: equal predictions, and whole clusters, stay together
    net_benefit: float  # per unit, treated or not: what the treated gain less their cost
    chosen: bool


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Rule:
    """Whom to treat, and the evidence."""

    metric: str
    control: str
    treatment: str
    finding: str  # "target", or "treat_alike" when the ranking is not confirmed
    fraction: float  # the share asked for
    reached: float  # the share of the units held out that it treats
    effect: float | None  # on those it treats, among the units held out; None unless confirmed
    gain: float | None  # how much more than the average effect that is
    cutoff: float | None  # the least prediction that is treated; None: nobody
    whole_clusters: bool  # whether clusters are treated whole
    weigh_clusters: bool  # whether clusters count alike in the share
    cluster: str | None  # their column
    predictor: Predictor
    validation: Validation
    shares: tuple[Share, ...] = ()  # those it was chosen from; empty when it was given
    cost: float = 0.0
    chosen_on: int | None = None  # units the share was chosen on
    seed: int | None = None

    def predict(self, data: object, *, unconfirmed: bool = False) -> np.ndarray:
        """Which units of a table to treat, true or false in the order of its rows.

        It needs the covariates of `vary_by`, and for whole clusters their column: the same share of
        the clusters in this table is treated. Refused while the ranking is not confirmed.
        """
        if self.finding != "target" and not unconfirmed:
            reason = f"it is not shown that units with a higher predicted effect on {self.metric!r}"
            reason += " gain more, so nothing says that this rule beats treating everybody alike"
            route = "unconfirmed=True to apply it all the same"
            refuse("unsupported", field="unconfirmed", value=False, route=route, reason=reason)
        predicted = self.predictor.predict(known_of(data, self.predictor))
        if self.whole_clusters:
            column = as_labels(named(open_table(data), self.cluster)).astype(str)
            place = np.unique(column, return_inverse=True)[1]
            return whole(predicted, place, self.fraction, alike=self.weigh_clusters)
        if self.fraction in (0.0, 1.0) or self.cutoff is None:
            return np.full(len(predicted), self.fraction == 1.0)
        return predicted >= self.cutoff

    def save(self, path: str | PathLike) -> None:
        """Write the rule, with its evidence, to a file that `incr.load` reads."""
        write_file(path, HOLDS, as_plain(self))

    def __repr__(self) -> str:
        what = f"the {100 * self.fraction:.4g}% of units"
        if self.whole_clusters:
            of = "clusters" if self.weigh_clusters else "units"
            what = f"whole clusters, up to {100 * self.fraction:.4g}% of the {of},"
        head = f"treat {what} with the highest predicted effect of {self.treatment!r}"
        head += f" on {self.metric!r}"
        lines = [head, *self.validation.evidence()]
        if self.finding != "target":
            lines.insert(1, "do not act on it: treat everybody alike, by the average effect")
        elif self.effect is None:
            lines.append("nobody among them is treated")
        else:
            lines.append(
                f"effect among the {100 * self.reached:.4g}% of them it treats: {self.effect:.4g},"
                f" which is {self.gain:.4g} more than the average effect"
            )
            why = (
                "points without an interval: the same units confirmed the ranking, so both run high"
            )
            lines.append(f"{why} when p is close to {self.validation.alpha:g}")
        if self.shares:
            cost = f" at a cost of {self.cost:.4g} a unit" if self.cost else ""
            lines.append(f"the share was chosen on {self.chosen_on} other units{cost}:")
            lines += aligned(as_text(self.shares, list(Share.__dataclass_fields__)))
            if max(one.net_benefit for one in self.shares) <= 0.0:
                lines.append(
                    "no share gains more than it costs: treating nobody is as good or better"
                )
        return "\n".join(lines)


def rule(  # noqa: PLR0913
    data: object,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    vary_by: Sequence[str],
    adjust: Sequence[str] = (),
    knots: Mapping[str, int | Sequence[float]] | None = None,
    fraction: float | Sequence[float],
    cost: float | None = None,
    folds: int | None = None,
    weigh: str = "units",
    deploy: str | None = None,
    draws: int | None = None,
    seed: int | None = None,
    **given: object,
) -> Rule:
    """A rule that treats the units with the highest predicted effect, judged on others.

    The model and its check are those of `validate`; the rule stands only if the ranking is
    confirmed. A single `fraction` must be settled before any result is seen. From a list of them
    the best is chosen on one half of the units, drawn with `seed`, by `folds` models, for what the
    treated gain less a `cost` per unit; the rule is then judged once on the other half.
    `deploy="clusters"` treats whole clusters, the default where they were drawn.
    """
    shares, several = _shares(fraction)
    recipe = recipe_of(vary_by, adjust, knots)
    if several and seed is None:
        reason, route = "the share is chosen on units drawn with it", "seed=<a whole number>"
        refuse("missing_option", field="seed", value=None, route=route, reason=reason)
    for name, value in (("cost", cost), ("folds", folds)):
        if value is not None and not several:
            route = f"fraction=[<shares to choose from>] or without {name}="
            refuse("conflicting_option", field=name, value=value, route=route)
    cost = 0.0 if cost is None else check_number("cost", cost)
    folds = 5 if folds is None else check_count("folds", folds, least=2)
    spec = declared(spec, metric, recipe, weigh, given)
    if spec.metrics[0].better == "lower":
        route = "metrics=[incr.mean('<the column with its sign turned round>')]"
        reason, value = "a rule looks for the units whose metric rises most", spec.metrics[0].name
        refuse("unsupported", field="better", value=value, route=route, reason=reason)
    treats_whole = by_clusters(deploy, spec.design)
    draws, seed_used = drawing(spec.design, draws, seed, picks=several)
    question = asked(data, spec, recipe, weigh)
    sample = question.sample
    if several:
        aside = by_seed(sample, seed_used)
        table, learn = _chosen(question, aside, shares, cost, folds, seed_used, whole=treats_whole)
        share = next(one.fraction for one in table if one.chosen)
        judged = judge(sample, recipe, question.design, aside, learn, whole=treats_whole)
        chosen = {"shares": table, "cost": cost, "chosen_on": int(learn.sum())}
    else:
        share, chosen = shares[0], {}
        judged = judge(sample, recipe, question.design, by_id(sample), whole=treats_whole)
    check = checked(question, judged, GROUPS, draws, seed_used)
    treated, reached, cutoff = _cut(judged.sample, judged.predicted, share, whole_ones=treats_whole)
    effect = gain = None
    if check.finding == "confirmed" and treated.any():
        effect, gain = _worth(question, judged, treated)
    return Rule(
        metric=question.metric.name,
        control=question.arms[0],
        treatment=question.arms[1],
        finding="target" if check.finding == "confirmed" else "treat_alike",
        fraction=share,
        reached=reached,
        effect=effect,
        gain=gain,
        cutoff=cutoff,
        whole_clusters=treats_whole,
        weigh_clusters=sample.alike,
        cluster=getattr(question.design, "cluster", None),
        predictor=judged.model.predictor,
        validation=check,
        seed=seed,
        **chosen,
    )


def load(saved: object) -> Rule:
    """The rule in the body of a saved file; ValueError when it is not one that `rule` made."""
    found = from_plain(saved, Rule, "the rule")
    if (found.finding == "target") != (found.validation.finding == "confirmed"):
        raise ValueError("the rule contradicts its own evidence")
    predictor = found.predictor
    width = sum(len(term.names) for term in predictor.terms)
    if not width == len(predictor.centre) == len(predictor.slopes):
        raise ValueError("the model of the rule lacks a column, or has one too many")
    if not 0.0 <= found.fraction <= 1.0 or found.whole_clusters and found.cluster is None:
        raise ValueError("the rule does not say whom to treat")
    if not found.whole_clusters and (found.cutoff is None) != (found.fraction == 0.0):
        raise ValueError("the rule has a share without a cutoff, or a cutoff without a share")
    return found


def _shares(given: object) -> tuple[list[float], bool]:
    """The shares asked for, in order, and whether one is to be chosen."""
    several = isinstance(given, Sequence) and not isinstance(given, str)
    listed = list(given) if several else [given]
    allowed = "a share from 0 to 1, or a list of different ones"
    wrong = [one for one in listed if isinstance(one, bool) or not isinstance(one, Real)]
    if wrong or not listed or len({*listed}) < len(listed):
        value = wrong[0] if wrong else given
        refuse(
            "invalid_option", field="fraction", value=value, allowed=allowed, route="fraction=0.4"
        )
    for one in listed:
        if not 0.0 <= one <= 1.0:
            route = "fraction=0.4"
            refuse("out_of_range", field="fraction", value=one, allowed=allowed, route=route)
    return sorted(map(float, listed)), several


# The cut (§7)


def _cut(
    sample: Sample, predicted: np.ndarray, share: float, *, whole_ones: bool
) -> tuple[np.ndarray, float, float | None]:
    """Who is treated, their share of the weight and the least prediction among them."""
    w = sample.weights()
    if whole_ones:
        treated = whole(predicted, sample.groups()[1], share, alike=sample.alike)
        return treated, float(w[treated].sum() / w.sum()), None
    if share == 0.0:
        return np.zeros(len(predicted), dtype=bool), 0.0, None
    if sample.cluster is None:
        least = float(np.quantile(predicted, 1.0 - share))
    else:
        order = np.argsort(predicted, kind="stable")
        reached = np.cumsum(w[order]) / w.sum() * (1.0 + (4 * len(w) + 8) * EPS)
        least = float(predicted[order][min(np.searchsorted(reached, 1.0 - share), len(w) - 1)])
    treated = predicted >= least
    return treated, float(w[treated].sum() / w.sum()), least


def whole(predicted: np.ndarray, place: np.ndarray, share: float, *, alike: bool) -> np.ndarray:
    """Clusters from the highest mean prediction on, ids in order among equals, until one does not
    fit the share; `place` numbers them in the order of their ids.
    """
    sizes = np.bincount(place)
    score = np.bincount(place, predicted) / sizes
    # Without the last digits, where rounding would settle a tie that is for the ids to settle.
    score = np.round(score / (np.abs(score).max() or 1.0), 12)
    order = np.argsort(-score, kind="stable")
    mass = np.ones(len(sizes)) if alike else sizes
    fits = np.cumsum(mass[order]) / mass.sum() <= share
    chosen = np.zeros(len(sizes), dtype=bool)
    chosen[order[fits]] = True
    return chosen[place]


def _worth(question: Question, judged: Judged, treated: np.ndarray) -> tuple[float, float]:
    """The effect among the treated, and how much more they gain than all."""
    sample, w = judged.sample, judged.sample.weights()
    gain = np.average(judged.says[treated], weights=w[treated]) - np.average(judged.says, weights=w)
    if question.design.kind != "randomized":
        return float(np.average(judged.says[treated], weights=w[treated])), float(gain)
    least = 2 if sample.cluster is None else 1
    check_arms(sample.treated[treated], "among those the rule treats", least)
    y, arm = sample.y[treated] - sample.y[0], sample.treated[treated]
    means_of = [np.average(y[own], weights=w[treated][own]) for own in (arm, ~arm)]
    return float(means_of[0] - means_of[1]), float(gain)


# Choosing the share (§7)


def _chosen(
    question: Question,
    aside: np.ndarray,
    shares: list[float],
    cost: float,
    k: int,
    seed: int,
    *,
    whole: bool,
) -> tuple[tuple[Share, ...], np.ndarray]:
    """What each share is worth on the units not set aside, each judged by a model of the others;
    and which of all units that was done with.
    """
    inner, design = question.sample.rows(~aside), question.design
    fold, learn = folds_of(inner, k, seed), ~aside
    says = None
    if design.kind != "randomized":
        says, inside, _ = of_chosen(inner, design, fold, range(k))
        check_whole(inner, inside, whole=whole)
        learn[~aside] = inside
        inner, fold, says = inner.rows(inside), fold[inside], says[inside]
    w, treated = inner.weights(), np.zeros((len(shares), len(inner.y)), dtype=bool)
    worth = np.empty(len(inner.y))
    for f in range(k):
        here = fold == f
        check_arms(inner.treated[here], f"in fold {f + 1} of {k}")
        part = inner.rows(here)
        predicted = fit_on(inner.rows(~here), question.recipe).predictor.predict(part.known)
        own = of_drawn(part.y, part.treated, w[here]) if says is None else says[here]
        worth[here] = own - cost
        for at, share in enumerate(shares):
            treated[at, here] = _cut(part, predicted, share, whole_ones=whole)[0]
    benefit = [float(np.average(np.where(own, worth, 0.0), weights=w)) for own in treated]
    best = int(np.argmax(benefit))
    rows = zip(shares, treated, benefit, strict=True)
    return tuple(
        Share(
            fraction=share,
            reached=float(w[own].sum() / w.sum()),
            net_benefit=gain,
            chosen=at == best,
        )
        for at, (share, own, gain) in enumerate(rows)
    ), learn
