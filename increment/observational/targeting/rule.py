"""Whom to treat: a cut of the predicted effect, and what it gains on units kept from the model.

Section numbers are those of docs/development/methods/cate_targeting.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from numbers import Real
from os import PathLike
from typing import NamedTuple

import numpy as np

from increment.columns import as_labels, open_table
from increment.errors import check_number, refuse
from increment.least_squares import ROUNDING
from increment.observational.targeting.evidence import (
    FOLDS,
    HeldGroup,
    apart,
    blocks,
    fit_on,
    judged,
)
from increment.observational.targeting.model import Predictor
from increment.observational.targeting.options import declared, recipe_of
from increment.observational.targeting.sample import Question, asked, named, scores_of
from increment.observational.targeting.validate import Validation, checked, halves, table_of
from increment.result import as_plain, from_plain
from increment.spec import Spec, write_file
from increment.tables import Piece, Printed, as_frame, as_text

HOLDS = "targeting_rule"  # what a saved file says it holds


@dataclass(frozen=True, slots=True, kw_only=True)
class Share:
    """A share that could be treated, judged on the units the choice was made with."""

    fraction: float
    reached: float  # the share treated: units with equal predictions, and clusters, stay together
    net_benefit: float  # per unit, treated or not: what the treated gain less their cost
    chosen: bool


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Rule(Printed):
    """Whom to treat, and the evidence: the effect on them, on the others and on everybody."""

    fraction: float  # the share asked for, never exceeded
    cost: float  # of treating a unit, in the metric's units
    cutoff: float | None  # treated from this prediction on; None: everybody, or nobody
    cluster: str | None  # the column of the clusters that are treated whole
    predictor: Predictor
    validation: Validation  # on units held out; its groups are those not treated and those treated
    shares: tuple[Share, ...] = ()  # those it was chosen from; empty when it was given
    chosen_on: int | None = None  # units the share was chosen on

    @property
    def treated(self) -> HeldGroup:
        """The effect on those it treats among the units held out."""
        return self.validation.groups[1]

    @property
    def others(self) -> HeldGroup:
        """The effect on those it does not treat."""
        return self.validation.groups[0]

    @property
    def everybody(self) -> HeldGroup:
        """The effect on all units held out."""
        return self.validation.average

    @property
    def finding(self) -> str:
        """What the evidence says to do (§7.2).

        "target": treat those the rule picks. "treat_nobody": they are shown to lose, or to gain
        less than the cost. "inconclusive": the ranking holds, but not that they gain more than the
        cost. "treat_alike": the ranking is not confirmed. "unavailable": the comparison is flawed.
        """
        if self.validation.flaw:
            return "unavailable"
        if self.fraction == 0.0:
            return "treat_nobody"
        if self.others.n and self.validation.finding != "confirmed":
            return "treat_alike"
        return {1: "target", -1: "treat_nobody", 0: "inconclusive"}[_side(self.treated, self.cost)]

    def predict(self, data: object, *, unconfirmed: bool = False) -> np.ndarray:
        """Which units of a table to treat, true or false in the order of its rows.

        It needs the covariates of `vary_by`, and where whole clusters are treated their column. It
        follows the finding: nobody when that is "treat_nobody", and refused unless it is "target".
        With `unconfirmed=True` it picks by the cut whatever was found. A level that no unit of the
        fit had counts as the commonest one, with a warning.
        """
        if self.finding not in ("target", "treat_nobody") and not unconfirmed:
            route = "unconfirmed=True to apply it all the same"
            reason = self._verdict()
            refuse("unsupported", field="unconfirmed", value=False, route=route, reason=reason)
        score = scores_of(data, self.predictor)
        if self.finding == "treat_nobody" and not unconfirmed:
            return np.zeros(len(score), dtype=bool)
        if self.cluster is not None:
            place = np.unique(
                as_labels(named(open_table(data), self.cluster)).astype(str), return_inverse=True
            )[1]
            score = _by_cluster(score, place)
        if self.cutoff is None:
            return np.full(len(score), self.treated.n > 0)
        return score >= self.cutoff

    def save(self, path: str | PathLike) -> None:
        """Write the rule, with its evidence, to a file that `incr.load` reads."""
        write_file(path, HOLDS, as_plain(self))

    def to_frame(self, backend: str | None = None) -> object:
        """The effect on the treated, the others and everybody as a dataframe."""
        names = [name for name in HeldGroup.__dataclass_fields__ if name != "predicted"]
        rows = [self.treated, self.others, self.everybody]
        return as_frame(rows, names, backend or self.validation.backend)

    def _parts(self) -> list[Piece]:
        what = "those" if self.cluster is None else f"the whole clusters of {self.cluster!r}"
        head = f"treat at most {100 * self.fraction:.4g}% of units: {what} with the highest"
        about = self.validation
        lines: list[Piece] = [
            f"{head} predicted effect of {about.treatment!r} on {about.metric!r}",
            f"{self.finding}: {self._verdict()}",
            *about.evidence(),
            *table_of([self.treated, self.others, self.everybody]),
            *self._beside(),
        ]
        if self.shares:
            cost = f" at a cost of {self.cost:.4g} a unit" if self.cost else ""
            lines.append(f"the share was chosen on {self.chosen_on} other units{cost}:")
            lines.append(as_text(self.shares, list(Share.__dataclass_fields__)))
        return [*lines, *about.cautions()]

    def _verdict(self) -> str:
        """The finding in words."""
        cost = f" the cost of {self.cost:.4g}" if self.cost else ""
        if self.finding == "unavailable":
            return f"do not act on it: {self.validation.flaw}"
        if self.finding == "treat_alike":
            return (
                "it is not shown that ranking units helps, so treat everybody alike, by the average"
            )
        if self.fraction == 0.0:
            return "no share gained more than it cost where the share was chosen, so treat nobody"
        if self.finding == "target":
            return f"those it treats gain{' more than' + cost if cost else ''}"
        if self.finding == "treat_nobody":
            loses = self.treated.effect_upper < min(0.0, self.cost)
            worse = "the treatment harms them" if loses else f"they gain less than{cost}"
            return f"treat nobody, not even those with the highest predicted effect: {worse}"
        if not self.treated.n:
            return (
                "it treats nobody, as more units than that share have the same, highest prediction"
            )
        return f"it is not shown that those it treats gain{' more than' + cost if cost else ''}"

    def _beside(self) -> list[str]:
        """What the finding leaves open: the others, the share reached, and how far to trust it."""
        lines = []
        if self.cluster is None and 0.0 < self.treated.share < self.fraction - 0.005:
            lines.append(
                f"it treats {100 * self.treated.share:.3g}% and not {100 * self.fraction:.4g}%: "
                "the next ones all have the same prediction"
            )
        if self.finding != "target":
            return lines
        if self.others.n:
            than, lose = "", "the treatment harms the others"
            if self.cost:
                than = " more than the cost"
                lose = "the others gain less than the cost: treating them as well loses"
            lines.append(
                {
                    1: f"the others gain{than} too: treating everybody gains more, if you can",
                    -1: lose,
                    0: f"it is not shown whether the others gain{than} or lose",
                }[_side(self.others, self.cost)]
            )
            lines.append(
                "a confirmed ranking looks better than it is: in a small experiment the treated "
                "can seem to gain two or three times as much above the average as they do. A new "
                "experiment on them settles it"
            )
        return lines


def _side(group: HeldGroup, cost: float) -> int:
    """1 when the effect is shown to be above the cost, -1 when below, 0 when neither."""
    if group.effect_lower is None:
        return 0
    return int(group.effect_lower > cost) - int(group.effect_upper < cost)


def rule(
    data: object,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    vary_by: Sequence[str],
    adjust: Sequence[str] = (),
    fraction: float | Sequence[float],
    cost: float = 0.0,
    **given: object,
) -> Rule:
    """A rule that treats the units with the highest predicted effect, judged on others.

    It treats at most `fraction` of the units: the model is fitted on one half of them, and the
    other half says whether the ranking holds and whether those it treats gain more than `cost`. A
    single `fraction` must be settled before any result is seen. From a list of them, and nobody,
    the best is chosen by the first half alone, for what the treated gain less the cost. Where
    clusters were assigned, whole ones are treated, by their mean prediction.
    """
    shares, several = _shares(fraction)
    recipe, cost = recipe_of(vary_by, adjust), check_number("cost", cost)
    spec = declared(spec, metric, recipe, given)
    if spec.metrics[0].better == "lower":
        route = "metrics=[incr.mean('<the column with its sign turned round>')]"
        reason, value = "a rule looks for the units whose metric rises most", spec.metrics[0].name
        refuse("unsupported", field="better", value=value, route=route, reason=reason)
    question = asked(data, spec, recipe)
    whole = question.sample.clustered and question.design.kind == "randomized"
    aside = question.sample.dealt(2) == 1
    learn, table = ~aside, ()
    if several:
        table, learn = _chosen(question, learn, shares, cost, whole=whole)
    share = next((one.fraction for one in table if one.chosen), shares[0])
    model, held = halves(question, learn, aside)
    if whole:  # they are ranked as they are treated
        held = replace(held, predicted=_by_cluster(held.predicted, held.sample.cluster))
    treated, cutoff = _cut(held.predicted, share)
    names, alpha = ("others", "treated"), question.alpha
    check = checked(question, held, int(learn.sum()), treated * 1, names, alpha)
    return Rule(
        fraction=share,
        cost=cost,
        cutoff=cutoff,
        cluster=question.design.cluster if whole else None,
        predictor=model.predictor,
        validation=check,
        shares=table,
        chosen_on=int(learn.sum()) if several else None,
    )


def load(saved: object) -> Rule:
    """The rule in the body of a saved file; ValueError when it is not one that `rule` made."""
    found = from_plain(saved, Rule, "the rule")
    predictor = found.predictor
    width = sum(len(term.names) for term in predictor.terms)
    if not width == len(predictor.centre) == len(predictor.slopes):
        raise ValueError("the model of the rule lacks a column, or has one too many")
    if not 0.0 <= found.fraction <= 1.0:
        raise ValueError("the share to treat is not between 0 and 1")
    if (found.cutoff is None) == (0 < found.treated.n < found.everybody.n):
        raise ValueError("the rule has a share without a cutoff, or a cutoff without a share")
    return found


def _shares(given: object) -> tuple[list[float], bool]:
    """The shares asked for, in order, and whether one is to be chosen; nobody always may be."""
    several = isinstance(given, Sequence) and not isinstance(given, str)
    listed = list(given) if several else [given]
    allowed = "a share above 0 and up to 1, or a list of different ones"
    refusal = {"field": "fraction", "allowed": allowed, "route": "fraction=0.4"}
    wrong = [one for one in listed if isinstance(one, bool) or not isinstance(one, Real)]
    if wrong or not listed or len({*listed}) < len(listed):
        refuse("invalid_option", value=wrong[0] if wrong else given, **refusal)
    for one in listed:
        if not 0.0 <= one <= 1.0 or (one == 0.0 and not several):
            refuse("out_of_range", value=one, **refusal)
    return sorted({*map(float, listed), *([0.0] if several else [])}), several


def _by_cluster(predicted: np.ndarray, cluster: np.ndarray) -> np.ndarray:
    """The mean prediction of each unit's cluster."""
    return (np.bincount(cluster, predicted) / np.maximum(np.bincount(cluster), 1))[cluster]


class _Cut(NamedTuple):
    treated: np.ndarray
    cutoff: float | None


def _cut(predicted: np.ndarray, share: float) -> _Cut:
    """The units with the highest predictions, up to the first that no longer fit the share: those
    with the same one, and the units of a cluster, stay together (§7.1).
    """
    order, block = blocks(predicted)
    fits = np.cumsum(np.bincount(block)) <= share * len(block) * (1.0 + ROUNDING)
    taken = int(np.count_nonzero(fits[block]))
    treated = np.zeros(len(predicted), dtype=bool)
    treated[order[:taken]] = True
    if not 0 < taken < len(order):
        return _Cut(treated, None)
    # Halfway to the next one, so that no rounding of a new table moves a unit across.
    last, after = predicted[order[taken - 1]], predicted[order[taken]]
    return _Cut(treated, float(after + (last - after) / 2.0))


def _chosen(
    question: Question, learn: np.ndarray, shares: list[float], cost: float, *, whole: bool
) -> tuple[tuple[Share, ...], np.ndarray]:
    """What each share is worth on the units to learn from, each predicted by a model of the others
    among them; and which of all units that was done with (§7.3).
    """
    sample = question.sample.rows(learn)
    k = max(2, min(FOLDS, sample.fewest()))
    predicted = np.empty(len(sample.y))
    for here, others in apart(sample, k):
        model = fit_on(sample.rows(others), question.recipe)
        predicted[here] = model.predictor.predict(sample.known.rows(here))
    if whole:
        predicted = _by_cluster(predicted, sample.cluster)
    held = judged(sample, predicted, question.design, np.zeros(len(predicted), dtype=bool))
    worth = []
    for share in shares:
        inside = _cut(held.predicted, share).treated
        effect = held.effect("treated", inside, question.alpha).effect
        reached = float(inside.mean())
        worth.append((share, reached, 0.0 if effect is None else reached * (effect - cost)))
    best = int(np.argmax([benefit for *_, benefit in worth]))
    table = tuple(
        Share(fraction=share, reached=reached, net_benefit=benefit, chosen=at == best)
        for at, (share, reached, benefit) in enumerate(worth)
    )
    return table, learn
