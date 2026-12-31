"""Checks an index on other users whose outcome is known.

The level and the tenths say whether the index still hits their mean outcome, over all and by
tenth. The weights fitted again say whether the same columns still carry the outcome alike.
"""

import math
from dataclasses import dataclass, replace
from itertools import compress
from typing import Any, NamedTuple

import numpy as np

from increment.errors import IncrementError, check_choice, refuse
from increment.numerics import critical
from increment.result import as_plain
from increment.surrogate.index import (
    MISSING,
    Index,
    Tenth,
    constant_columns,
    fit_rows,
    rank_keys,
    read_rows,
    tenths_by,
)
from increment.tables import Piece, Printed, Table, as_frame, as_text

REASONS = {
    "fitted_on_these_users": "these are the users the index was fitted on, so they agree with it",
    "refit_refused": (
        "these users cannot support the weights fitted again, so only the level and tenths show"
    ),
    "nonpositive_index_mean": "the index's mean over these users is zero or below, so no level",
    "constant_among_users": (
        "a column is the same for every one of these users, so its weight and the constant "
        "beside it are not compared"
    ),
}


class WeightChange(NamedTuple):
    """A weight beside the index's own: fitted again on these users, the change and its error."""

    column: str
    weight: float
    again: float | None
    change: float | None
    change_se: float | None
    reason: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class UsersCheck(Printed):
    """What the check on other users shows; `reason` says why there is no level, if none."""

    outcome: str
    users: int
    left_out: int
    level: float | None = None
    level_se: float | None = None
    weights: tuple[WeightChange, ...] = ()
    tenths: tuple[Tenth, ...] = ()
    alpha: float = 0.05
    reason: str | None = None

    def to_frame(self, of: str = "weights", backend: str | None = None) -> Any:
        """The weights beside the index's, or with `of="tenths"` the tenths, as a dataframe."""
        check_choice("of", of, ("weights", "tenths"))
        if of == "tenths":
            return as_frame(self.tenths, Tenth._fields, backend, Tenth)
        return as_frame(self.weights, WeightChange._fields, backend, WeightChange)

    def to_dict(self) -> dict[str, object]:
        """The check as plain data."""
        return as_plain(self)

    def _parts(self) -> list[Piece]:
        head = f"checked on {self.users} users of {self.outcome!r}"
        if self.left_out:
            head += f"; {self.left_out} left out for an empty value"
        if self.reason == "fitted_on_these_users":
            return [head, REASONS[self.reason]]
        z = critical(self.alpha / 2.0, None)
        label = f"{1.0 - self.alpha:.4g}"
        lines: list[Piece] = [
            head,
            "whether these users are like the ones the index was fitted on; "
            "whether it predicts effects is what check asks",
        ]
        if self.level is None:
            lines.append(REASONS[self.reason])
        else:
            low, high = self.level - z * self.level_se, self.level + z * self.level_se
            lines.append(
                f"level, mean outcome over mean index less one: {self.level:+.1%}, "
                f"{label} interval {low:+.1%} to {high:+.1%}"
            )
        lines += ["", "weights fitted again on these users beside the index's"]
        lines.append(self._weights_table(z))
        lines += [REASONS[why] for why in dict.fromkeys(one.reason for one in self.weights) if why]
        beyond = [
            abs(one.change) > z * one.change_se for one in self.weights if one.change is not None
        ]
        if beyond:
            compared = "" if self.weights[0].change is None else ", the constant included"
            lines.append(
                f"the change's {label} interval leaves out zero in {sum(beyond)} of {len(beyond)} "
                f"numbers{compared}; by chance about {self.alpha:.0%} of them would"
            )
        lines += ["", "users in tenths of the index: mean outcome beside mean index"]
        lines.append(as_text(self.tenths, ("users", "index", "outcome")))
        return lines

    def _weights_table(self, z: float) -> Table:
        """The weights, each change with its interval as the check's table shows its gaps."""
        table = as_text(self.weights, WeightChange._fields[:4])
        table[0].append(f"{1.0 - self.alpha:.4g} interval")
        for row, one in zip(table[1:], self.weights, strict=True):
            span = ""
            if one.change is not None:
                half = z * one.change_se
                span = f"{one.change - half:+.3g} to {one.change + half:+.3g}"
            row.append(span)
        return table


def check_users(index: Index, users: Any, *, missing: str = "refuse") -> UsersCheck:
    """Check `index` on other users: a table with a row per user, whose outcome is known.

    Give users other than those `index` was fitted on. Exactly the fitted users are named as such;
    a subset or a mix of them is checked as any other users. `missing="skip"` leaves out users with
    a gap in the outcome or a column.
    """
    if not isinstance(index, Index):
        route = "index=incr.surrogate.fit(...) or index=incr.surrogate.scored(...)"
        refuse("invalid_option", field="index", value=type(index).__name__, route=route)
    check_choice("missing", missing, MISSING)
    y, x, left_out = read_rows(
        users, index.outcome, index.short_term, index.covariate, missing, "users"
    )
    # A column the same for every user cannot be fitted again beside the constant; with fewer than
    # two users none is judged, and the refit names the columns it cannot make.
    free = ~constant_columns(x) if len(y) > 1 else np.ones(x.shape[1], dtype=bool)
    columns = tuple(compress(index.columns, free))
    short = int(free[: len(index.short_term)].sum())
    again = None
    try:
        again = fit_rows(y, x[:, free], index.outcome, columns, short, argument="users")
    except IncrementError as refused:
        if refused.field == "users":  # too few of them, as `fit` refuses them
            raise
    i = index.constant + x @ np.array(index.weights)
    found = UsersCheck(index.outcome, len(y), left_out)
    if again is not None and free.all() and index.units == len(y):
        # Compared as predictions: weights that differ only in rounding predict alike.
        if np.abs(again.constant + x @ again.weights - i).max() <= 1e-9 * np.abs(i).max():
            return replace(found, reason="fitted_on_these_users")
    level, level_se, reason = _level(index, y, x, i)
    tenths = tenths_by(("(index)",), rank_keys(i)[:, None], y, i)
    return replace(
        found,
        level=level,
        level_se=level_se,
        weights=_changes(index, again, free),
        tenths=tuple(one._replace(mean=one.index) for one in tenths),
        reason=reason,
    )


def _level(
    index: Index, y: np.ndarray, x: np.ndarray, i: np.ndarray
) -> tuple[float | None, float | None, str | None]:
    """The mean outcome over the mean index less one, its error, and why there is none."""
    mean_index = float(i.mean())
    if mean_index <= 0:
        return None, None, "nonpositive_index_mean"
    ratio = float(y.mean()) / mean_index
    a = np.r_[1.0, x.mean(axis=0) - (index.means or 0.0)]  # a scored column's weight has no error
    own = np.var(y - ratio * i, ddof=1) / len(y)
    error = math.sqrt(own + ratio**2 * (a @ np.array(index.covariance) @ a))
    return ratio - 1.0, error / mean_index, None


def _changes(index: Index, again: Index | None, free: np.ndarray) -> tuple[WeightChange, ...]:
    """Each weight beside the index's, with its change and error, or why it was not fitted."""
    refitted = iter([] if again is None else again._weighted())
    found = []
    for own, held in zip(index._weighted(), [True, *free], strict=True):
        one = next(refitted, None) if held else None
        # Where a column is dropped the constant is another number, so it is not compared either.
        if one is None or not (found or free.all()):
            why = "refit_refused" if held and one is None else "constant_among_users"
            found.append(WeightChange(own.column, own.weight, None, None, None, why))
        else:
            change = one.weight - own.weight, math.hypot(own.se, one.se)
            found.append(WeightChange(own.column, own.weight, one.weight, *change))
    return tuple(found)
