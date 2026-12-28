"""Do units ranked by a model of the effect gain more, among units the model never saw?

Section numbers are those of docs/development/methods/cate_targeting.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from increment.cells import Note
from increment.compare import FEW_CLUSTERS, UNBALANCED
from increment.errors import check_choice, check_count
from increment.numerics import SKEWED_GAP, gap_skewness, p_value
from increment.observational.targeting.evidence import (
    HeldGroup,
    HeldOut,
    blocks,
    difference,
    fit_on,
    judged,
)
from increment.observational.targeting.model import EffectModel
from increment.observational.targeting.options import declared, recipe_of
from increment.observational.targeting.sample import Question, Sample, asked
from increment.sample_ratio import SampleRatio
from increment.segments import FEW
from increment.spec import Spec
from increment.tables import Piece, Printed, as_frame, as_text, as_told

REASONS = {
    "empty_group": "nobody is in the group: many units have the same prediction",
    "empty_arm": "an arm has nobody there",
    "too_few_units": "an arm has fewer than two units there",
    "too_few_clusters": "an arm has fewer than two clusters there",
    "no_variation": "the values do not vary, so there is no error",
    "tied_predictions": "every unit has the same prediction, so there is no ranking",
    "not_representable": "it is too large a number to hold",
}
WORDS = {
    "confirmed": "units ranked higher do gain more",
    "inconclusive": "it is not shown that units ranked higher gain more",
    "unavailable": "the ranking could not be tested",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Profile:
    """A covariate's mean in the highest and the lowest group; of a level, its share."""

    covariate: str
    highest: float
    lowest: float


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Validation(Printed):
    """What the units held out say of a ranking by a model fitted on the others."""

    metric: str
    control: str
    treatment: str
    alpha: float
    p_value: float | None  # that the ranking is no better than chance
    reason: str | None  # why there is none
    average: HeldGroup  # everybody
    groups: tuple[HeldGroup, ...]  # from the lowest predictions to the highest
    profile: tuple[Profile, ...]
    fitted_on: int  # units
    left_out: int  # of those held out, without a chance of both arms
    unseen: int  # units held out with a level that a model never saw
    adjusted_for: tuple[str, ...] | None  # by units that chose their arm; None when it was drawn
    arm_sizes: SampleRatio
    notes: tuple[Note, ...]
    backend: str | None = None  # the library the data came in

    @property
    def flaw(self) -> str | None:
        """What makes the comparison itself doubtful, whatever its p-value."""
        if self.arm_sizes.finding == "mismatch":
            return "the arm sizes do not fit the planned shares"
        moved = any(note.code == "covariate_imbalance" for note in self.notes)
        return (
            "the arms differ in a covariate, which the treatment may have moved" if moved else None
        )

    @property
    def finding(self) -> str:
        """ "confirmed", "inconclusive", or "unavailable" when it could not be tested fairly."""
        if self.p_value is None or self.flaw:
            return "unavailable"
        return "confirmed" if self.p_value < self.alpha else "inconclusive"

    def to_frame(self, table: str = "groups", backend: str | None = None) -> object:
        """The groups as a dataframe, or with `table="profile"` who is in the top and the bottom."""
        check_choice("table", table, ("groups", "profile"))
        rows = getattr(self, table)
        return as_frame(rows, _names(rows), backend or self.backend)

    def _parts(self) -> list[Piece]:
        shown = [group.group for group in self.groups if group.n]
        return [
            f"does a ranking by the predicted effect of {self.treatment!r} on {self.metric!r} hold?",
            *self.evidence(),
            *table_of((*self.groups, self.average)),
            f"who they are: means in group {shown[-1]}, the highest, and in group {shown[0]}",
            as_text(self.profile, _names(self.profile)),
            *self.cautions(),
        ]

    def evidence(self) -> list[str]:
        """On whom the ranking was checked, and what came of it."""
        clusters = self.average.clusters
        over = "" if clusters is None else f" in {clusters} clusters"
        who = f"fitted on {self.fitted_on} units, measured on {self.average.n} others{over}"
        if self.left_out:
            who += f"; {self.left_out} without a chance of both arms are left out"
        because = self.flaw or REASONS.get(self.reason)
        if because is None:
            because = f"p = {self.p_value:.3g}, tested at {self.alpha:g}"
        lines = [who, f"{self.finding}: {WORDS[self.finding]} ({because})"]
        if self.adjusted_for is not None:
            named = ", ".join(map(repr, self.adjusted_for))
            verb = "explain" if len(self.adjusted_for) > 1 else "explains"
            says = f"this is not an experiment: units chose their arm, and it holds only if {named}"
            says += f" {verb} every reason for the choice that also moves the outcome, and every"
            lines.append(f"{says} covariate was known before the choice")
        if self.unseen:
            says = f"{self.unseen} units have a level of a category that a model never saw"
            lines.append(f"{says}: it counted as the commonest one")
        return lines

    def cautions(self) -> list[str]:
        """The arm sizes and the notes, as `analyze` prints them."""
        return told(self.arm_sizes, self.notes)


def told(arm_sizes: SampleRatio, notes: Sequence[Note]) -> list[str]:
    """The arm sizes, where a plan was given to check them against, and the notes."""
    sizes = [] if arm_sizes.finding == "unavailable" else [f"arm sizes: {arm_sizes.said}"]
    return [*sizes, *(f"note: {note.message}" for note in notes)]


def _names(rows: Sequence[object]) -> list[str]:
    """The columns of a table, without those that are empty."""
    names = type(rows[0]).__dataclass_fields__
    return [name for name in names if any(getattr(row, name) is not None for row in rows)]


def table_of(rows: Sequence[HeldGroup]) -> list[Piece]:
    """Effects as a table, and what the reasons in it mean."""
    found = {row.reason for row in rows}
    lines = [f"{reason}: {REASONS[reason]}" for reason in REASONS if reason in found]
    return [*as_told(rows, _names(rows)), *lines]


def validate(
    data: object,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    vary_by: Sequence[str],
    adjust: Sequence[str] = (),
    groups: int = 5,
    **given: object,
) -> Validation:
    """Whether the ranking of a model holds among units it never saw.

    The arguments of `fit` make the model, on half of the units, which their ids decide; every
    number comes from the other half, cut into `groups` by predicted effect. Units that chose their
    arm (`design=incr.Observational(...)`) are weighed by models of that choice and of the outcome.
    Clusters are kept whole.
    """
    groups, recipe = check_count("groups", groups, least=2), recipe_of(vary_by, adjust)
    question = asked(data, declared(spec, metric, recipe, given), recipe)
    aside = question.sample.dealt(2) == 1
    _, held = halves(question, ~aside, aside)
    group, names = _cut(held.predicted, groups), [str(at + 1) for at in range(groups)]
    return checked(question, held, int((~aside).sum()), group, names, question.alpha / groups)


def halves(question: Question, learn: np.ndarray, aside: np.ndarray) -> tuple[EffectModel, HeldOut]:
    """The model of the units to learn from, and what the units aside say of it."""
    sample = question.sample
    model, other = fit_on(sample.rows(learn), question.recipe), sample.rows(aside)
    known, predictor = other.known, model.predictor
    return model, judged(other, predictor.predict(known), question.design, predictor.unseen(known))


def checked(
    question: Question,
    held: HeldOut,
    fitted_on: int,
    group: np.ndarray,
    names: Sequence[str],
    alpha: float,
) -> Validation:
    """Every number of §5; `group` is the place in `names` of the group of each unit, the higher
    the higher its prediction, and `alpha` the level of a group's interval.
    """
    known = held.sample.known.columns(question.recipe.every)
    rows = tuple(held.effect(name, group == at, alpha) for at, name in enumerate(names))
    lowest, highest = group == group.min(), group == group.max()
    p, reason = held.ranking()
    return Validation(
        metric=question.metric.name,
        control=question.arms[0],
        treatment=question.arms[1],
        alpha=question.alpha,
        p_value=p,
        reason=reason,
        average=held.effect("everybody", np.ones(len(group), dtype=bool), question.alpha),
        groups=rows,
        profile=tuple(
            Profile(
                covariate=name, highest=float(x[highest].mean()), lowest=float(x[lowest].mean())
            )
            for name, x in known
        ),
        fitted_on=fitted_on,
        left_out=held.left_out,
        unseen=held.unseen,
        adjusted_for=getattr(question.design, "adjust", None),
        arm_sizes=question.arm_sizes,
        notes=(*moved(question), *_rough(question, held.sample, group, rows)),
        backend=question.backend,
    )


def _cut(predicted: np.ndarray, groups: int) -> np.ndarray:
    """The group of each unit, of about the same size; equal predictions stay together, in the
    group that their lowest place falls in.
    """
    order, block = blocks(predicted)
    n, group = len(order), np.empty(len(order), dtype=np.int64)
    below = n - np.cumsum(np.bincount(block))  # units with a lower prediction, by block
    group[order] = (below * groups // n)[block]
    return group


# What to beware of


def moved(question: Question) -> tuple[Note, ...]:
    """The reader's notes, and one for each covariate that differs between arms that were drawn: it was
    counted too late, or the assignment is broken (§6.1).
    """
    sample, found = question.sample, {}
    if question.design.kind != "randomized":
        return question.notes
    cluster = np.arange(len(sample.y)) if sample.cluster is None else sample.cluster
    cluster = np.unique(cluster, return_inverse=True)[1]
    columns = sample.known.columns(question.recipe.every)
    for name, x in columns:
        gap, se, df = difference(x, sample.treated, cluster)
        p = p_value(gap / se, df, "two-sided") if se and df > 0 else 1.0
        if p * len(columns) < UNBALANCED:
            found[name] = {"difference": gap, "se": se, "p_value": p}
    said = (
        "the arms differ by more than chance explains. Was it known before the experiment? What "
        "the treatment moved says nothing of whom to treat"
    )
    moved_ones = (
        Note(
            "covariate_imbalance",
            f"{name!r}: {said}",
            question.metric.name,
            details={"covariates": [name], **numbers},
        )
        for name, numbers in found.items()
    )
    return (*question.notes, *moved_ones)


def _rough(
    question: Question, sample: Sample, group: np.ndarray, rows: Sequence[HeldGroup]
) -> list[Note]:
    """Where the intervals of the groups hold less often than they say (§5.3)."""
    notes, metric, d = [], question.metric.name, sample.treated
    counts = {
        row.group: [int((d & (group == at)).sum()), int((~d & (group == at)).sum())]
        for at, row in enumerate(rows)
    }
    small = {name: n for name, n in counts.items() if 0 < sum(n) and min(n) < FEW}
    if small:
        message = f"an arm has fewer than {FEW} units in {len(small)} of the groups"
        notes.append(Note("small_segments", message, metric, details={"units": small}))
    clusters = min(row.clusters or FEW_CLUSTERS for row in rows if row.n)
    if clusters < FEW_CLUSTERS:
        message = (
            "with so few clusters intervals can be too narrow, most of all with few in one arm"
        )
        notes.append(Note("few_clusters", message, metric, details={"clusters": clusters}))
    if uneven := {name: {} for name, n in counts.items() if skewed(sample, *n)}:
        message = "skewed values and arms of unequal size: the intervals above are too narrow, and "
        message += "those of five groups may all hold only 50 to 80% of the time; the test of the "
        message += "ranking stands"
        notes.append(Note("skewed_segments", message, metric, details={"segments": uneven}))
    return notes


def skewed(sample: Sample, *units: int) -> bool:
    """Whether the values are too skewed for the interval of the difference of two arms with so
    many units, by the rule for segments.
    """
    d = sample.treated
    y = np.where(d, sample.y - sample.y[d].mean(), sample.y - sample.y[~d].mean())
    y = y / (np.abs(y).max() or 1.0)
    square = float((y * y).mean())
    if not square or not min(units):
        return False
    return gap_skewness(float((y**3).mean()) / square**1.5, *units) >= SKEWED_GAP
