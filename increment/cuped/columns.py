"""Covariates as columns of numbers: a number is one, a category has one for each level but one, and
gaps that `covariate_missing="indicator"` keeps have one of their own, where enough units have them
(cuped note §3.3).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from increment.columns import among

# Where the interval's coverage was simulated (§3.4): columns in all, and levels of one category.
MOST_COLUMNS, MOST_LEVELS = 203, 200
FEWEST = 2  # units a level needs in every arm
FEWEST_GAPS = 3  # units that share a gap; each of fewer would weigh half of its effect or more


class Unfit(Exception):
    """The covariates cannot be adjusted by: a word of `cells.REASONS`, and the numbers behind it."""

    def __init__(self, reason: str, **details: object) -> None:
        super().__init__(reason)
        self.reason, self.details = reason, details


@dataclass(frozen=True, slots=True, eq=False)
class Columns:
    """What the metric is regressed on."""

    x: np.ndarray  # by unit and column
    owners: list[str]  # the covariate behind each column; for gaps, those that share them
    dropped: list[str]  # covariates with the same value everywhere, which adjust nothing
    gaps: list[list[str]] = field(default_factory=list)
    # the covariates behind each of the last columns, which mark the units without a value
    filled: list[str] = field(default_factory=list)  # those with gaps that have no column

    def without(self, column: int) -> "Columns":
        """The same without a column of gaps, whose units keep the value they were filled with."""
        at = column - len(self.owners) + len(self.gaps)
        return replace(
            self,
            x=np.delete(self.x, column, axis=1),
            owners=self.owners[:column] + self.owners[column + 1 :],
            gaps=self.gaps[:at] + self.gaps[at + 1 :],
            filled=[*self.filled, *self.gaps[at]],
        )


def columns(covariates: Mapping[str, np.ndarray], arm: np.ndarray, *, marked: bool) -> Columns:
    """The columns of the units in the fit; `arm` numbers the arm of each.

    A number has NaN and a category None where there is no value; `marked` keeps such units.
    """
    found: list[tuple[str, np.ndarray]] = []
    gaps: dict[bytes, tuple[np.ndarray, list[str]]] = {}
    dropped = []
    for name, held in covariates.items():
        category = held.dtype == object
        gone = np.equal(held, None).astype(bool) if category else np.isnan(held)
        if gone.any() and not marked:
            raise Unfit("missing_covariate", covariate=name, units=int(gone.sum()))
        some = gone.any() and not gone.all()
        if some:
            gaps.setdefault(gone.tobytes(), (gone, []))[1].append(name)
        if category:
            own = _levels(name, held, gone, arm)
        else:
            if gone.any():
                # What fills a gap changes no estimate where the gap has an effect of its own.
                held = np.where(gone, held[~gone].mean() if some else 0.0, held)
            own = [held] if held.min() < held.max() else []
        found += [(name, column) for column in own]
        dropped += [] if own or some else [name]
    marked_gaps, filled = [], []
    for gone, names in gaps.values():
        if gone.sum() < FEWEST_GAPS:
            filled += names
        else:
            marked_gaps.append(names)
            found.append(("+".join(names), gone))
    if len(found) > MOST_COLUMNS:
        raise Unfit("too_many_covariates", covariate=None, columns=len(found), most=MOST_COLUMNS)
    x = np.empty((len(arm), len(found)), order="F")
    for at, (_, column) in enumerate(found):
        x[:, at] = column
    return Columns(x, [name for name, _ in found], dropped, marked_gaps, filled)


def _levels(name: str, held: np.ndarray, gone: np.ndarray, arm: np.ndarray) -> Sequence[np.ndarray]:
    """Whether a unit has each level of a category but the most common; a gap has none of them."""
    known = sorted(set(held[~gone].tolist()))  # so that a tie does not turn on the order of rows
    if len(known) < 2:
        return []
    level, arms = among(held, known), int(arm.max()) + 1  # a gap is placed after the last
    units = np.bincount(level * arms + arm, minlength=(len(known) + 1) * arms)
    units = units.reshape(-1, arms)[:-1]
    # A level is not named: a column of ids taken for a category must not be printed.
    rare = int((units.min(axis=1) < FEWEST).sum())
    if rare:
        raise Unfit("rare_category", covariate=name, levels=len(known), rare=rare)
    if len(known) > MOST_LEVELS:
        most = MOST_LEVELS - 1
        raise Unfit("too_many_covariates", covariate=name, columns=len(known) - 1, most=most)
    most = int(units.sum(axis=1).argmax())
    return [level == one for one in range(len(known)) if one != most]
