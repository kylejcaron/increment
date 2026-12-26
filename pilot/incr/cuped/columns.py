"""Covariates as columns of numbers: a number is one, a category has one for each level but one, and
gaps that `covariate_missing="indicator"` keeps have one of their own (cuped note §3.3).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# Where the interval's coverage was simulated (§3.4): columns in all, and levels of one category.
MOST_COLUMNS, MOST_LEVELS = 203, 200
FEWEST = 2  # units a level needs in every arm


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
        if category:
            own = _levels(name, held, arm)
        else:
            if gone.any():
                # What fills a gap changes no estimate, as the gap has an effect of its own.
                held = np.where(gone, 0.0 if gone.all() else held[~gone].mean(), held)
                gaps.setdefault(gone.tobytes(), (gone, []))[1].append(name)
            own = [held] if held.min() < held.max() else []
        found += [(name, column) for column in own]
        dropped += [] if own else [name]
    found += [("+".join(names), gone) for gone, names in gaps.values() if not gone.all()]
    if len(found) > MOST_COLUMNS:
        raise Unfit("too_many_covariates", columns=len(found))
    x = np.empty((len(arm), len(found)), order="F")
    for at, (_, column) in enumerate(found):
        x[:, at] = column
    return Columns(x, [name for name, _ in found], dropped)


def _levels(name: str, held: np.ndarray, arm: np.ndarray) -> Sequence[np.ndarray]:
    """Whether a unit has each level of a category but the most common; a gap is a level too."""
    known = list(dict.fromkeys(held.tolist()))
    level, arms = numbered(held, known), int(arm.max()) + 1
    units = np.bincount(level * arms + arm, minlength=len(known) * arms).reshape(-1, arms)
    # A level is not named: a column of ids taken for a category must not be printed.
    rare = int((units.min(axis=1) < FEWEST).sum())
    if rare and len(known) > 1:
        raise Unfit("rare_category", covariate=name, levels=len(known), rare=rare)
    if len(known) > MOST_LEVELS:
        raise Unfit("too_many_covariates", covariate=name, levels=len(known))
    most = int(units.sum(axis=1).argmax())
    return [level == one for one in range(len(known)) if one != most]


def numbered(labels: np.ndarray, known: Sequence[str | None]) -> np.ndarray:
    """Labels as their places among the known ones."""
    place = {label: at for at, label in enumerate(known)}
    return np.fromiter(map(place.__getitem__, labels.tolist()), np.int64, len(labels))
