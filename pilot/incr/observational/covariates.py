"""The covariates that are to explain who chose which arm, as the columns a model is fitted on.

Section numbers are those of pilot/features/observational/method.md.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from incr.errors import refuse


@dataclass(frozen=True, slots=True, eq=False)
class Covariates:
    """One column per covariate, by unit: a number as it is, a category as its level's place."""

    names: tuple[str, ...]
    levels: tuple[int, ...]  # how many levels a category has; 0 for a number
    x: np.ndarray  # NaN where missing; an infinite value counts as missing too

    @property
    def gaps(self) -> np.ndarray:
        """Which values are missing."""
        return ~np.isfinite(self.x)

    def rows(self, kept: np.ndarray) -> "Covariates":
        """The covariates of some of the units."""
        return Covariates(self.names, self.levels, self.x[kept])

    def only(self, columns: np.ndarray) -> "Covariates":
        """Some of the covariates, picked by a mask."""
        at = np.flatnonzero(columns)
        names, levels = (tuple(one[j] for j in at) for one in (self.names, self.levels))
        return Covariates(names, levels, self.x[:, at])


def covariates(names: Sequence[str], values: Mapping[str, np.ndarray]) -> Covariates:
    """The columns `Reading.values` gave: floats, or a category as text with None where missing."""
    levels, x = [], np.empty((len(values[names[0]]), len(names)))
    for j, name in enumerate(names):
        held, known = values[name], []
        if held.dtype == object:
            known = sorted(set(held.tolist()) - {None})
            place = {None: np.nan} | {level: at for at, level in enumerate(known)}
            held = np.fromiter(map(place.__getitem__, held.tolist()), float, len(held))
        x[:, j] = held
        levels.append(len(known))
    return Covariates(tuple(names), tuple(levels), x)


def filled(held: Covariates) -> Covariates:
    """Gaps filled with the mean or the commonest level of all arms together, each marked by a
    column of its own (§8).
    """
    x, gaps = held.x.copy(), held.gaps
    marked = np.flatnonzero(gaps.any(axis=0))
    for j in marked:
        gone, known = gaps[:, j], x[~gaps[:, j], j]
        if not len(known):
            route = f"adjust=<the list without {held.names[j]!r}>"
            reason = "no unit has a value of it"
            refuse(
                "missing_values", field="adjust", value=held.names[j], route=route, reason=reason
            )
        # The first label where two levels are as common.
        x[gone, j] = np.bincount(known.astype(int)).argmax() if held.levels[j] else known.mean()
    names = (*held.names, *(f"{held.names[j]} missing" for j in marked))
    levels = (*held.levels, *(0 for _ in marked))
    return Covariates(names, levels, np.column_stack([x, gaps[:, marked]]))


class Encoding:
    """The columns one model sees: a number as it is, a category as a 0/1 column for each level
    its own training rows have, but for their commonest one (§3).
    """

    def __init__(self, held: Covariates) -> None:
        self.columns: list[tuple[int, int | None]] = []  # covariate, and level of a category
        self.seen: dict[int, np.ndarray] = {}
        for j, count in enumerate(held.levels):
            if not count:
                self.columns.append((j, None))
                continue
            sizes = np.bincount(_known(held.x[:, j]).astype(int), minlength=count)
            self.seen[j] = np.flatnonzero(sizes)
            first, *others = sorted(self.seen[j], key=lambda level: -sizes[level]) or [0]
            # Without another level a column of zeros stays, to carry the gaps.
            alone = [-1] if np.isnan(held.x[:, j]).any() else []
            self.columns += [(j, level) for level in others or alone]

    def design(self, x: np.ndarray) -> np.ndarray:
        """The columns of these rows; a missing category is NaN in each of its own."""
        if not self.seen:
            return x
        found = np.empty((len(x), len(self.columns)))
        for at, (j, level) in enumerate(self.columns):
            own = x[:, j]
            found[:, at] = own if level is None else np.where(np.isnan(own), np.nan, own == level)
        return found

    def unseen(self, x: np.ndarray) -> np.ndarray:
        """Rows with a level the training rows lack: they are scored as the commonest level."""
        found = np.zeros(len(x), dtype=bool)
        for j, seen in self.seen.items():
            found |= ~np.isnan(x[:, j]) & ~np.isin(x[:, j], seen)
        return found


def _known(column: np.ndarray) -> np.ndarray:
    return column[~np.isnan(column)]
