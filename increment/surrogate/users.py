"""Checks an index on other users whose outcome is known.

The level and the tenths say whether the index still hits their mean outcome, over all and by
tenth. The weights fitted again say whether the same columns still carry the outcome alike.
"""

import math
from dataclasses import dataclass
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
    fit_weights,
    rank_keys,
    read_rows,
    tenth_of,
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
    level: float | None
    level_se: float | None
    weights: tuple[WeightChange, ...]
    tenths: tuple[Tenth, ...]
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
        if self.level is None or self.level_se is None:
            lines.append(REASONS[self.reason])
        else:
            low, high = self.level - z * self.level_se, self.level + z * self.level_se
            lines.append(
                f"level, mean outcome over mean index less one: {self.level:+.1%}, "
                f"{label} interval {low:+.1%} to {high:+.1%}"
            )
        if self.weights:
            lines += ["", "weights fitted again on these users beside the index's"]
            lines.append(self._weights_table(z))
            for reason in dict.fromkeys(one.reason for one in self.weights if one.reason):
                lines.append(REASONS[reason])
            spans = [
                (one.change, one.change_se)
                for one in self.weights
                if one.change is not None and one.change_se is not None
            ]
            if spans:
                beyond = sum(abs(change) > z * se for change, se in spans)
                compared = "" if self.weights[0].change is None else ", the constant included"
                lines.append(
                    f"the change's {label} interval leaves out zero in {beyond} of {len(spans)} "
                    f"numbers{compared}; by chance about {self.alpha:.0%} of them would"
                )
        if self.tenths:
            lines += ["", "users in tenths of the index: mean outcome beside mean index"]
            lines.append(as_text(self.tenths, ("users", "index", "outcome")))
        return lines

    def _weights_table(self, z: float) -> Table:
        """The weights, each change with its interval as the check's table shows its gaps."""
        table = as_text(self.weights, WeightChange._fields[:4])
        table[0].append(f"{1.0 - self.alpha:.4g} interval")
        for row, one in zip(table[1:], self.weights, strict=True):
            span = ""
            if one.change is not None and one.change_se is not None:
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
    named = [(index.outcome, "outcome"), *((name, "short_term") for name in index.short_term)]
    named += [(name, "covariate") for name in index.covariate]
    values, kept = read_rows(users, named, missing, "users")
    y, x = values[kept, 0], values[kept, 1:]
    left_out = int((~kept).sum())
    # A column the same for every user cannot be fitted again beside the constant; with fewer than
    # two users none is judged, and the refit names the columns it cannot make.
    free = ~constant_columns(x) if len(y) > 1 else np.ones(x.shape[1], dtype=bool)
    short = int(free[: len(index.short_term)].sum())
    kept_names = tuple(name for name, keep in zip(index.columns, free, strict=True) if keep)
    fitted = _refit(y, x[:, free], index.outcome, kept_names, short)
    again, var_again = _refitted(fitted, free)
    own = np.r_[index.constant, index.weights]
    dropped = not free.all()
    i = index.constant + x @ np.array(index.weights)
    if not dropped and index.units == len(y) and fitted is not None:
        # Compared as predictions: weights that differ only in rounding predict alike.
        again_i = again[0] + x @ again[1:]
        if np.abs(again_i - i).max() <= 1e-9 * np.abs(i).max():
            return UsersCheck(
                outcome=index.outcome,
                users=len(y),
                left_out=left_out,
                level=None,
                level_se=None,
                weights=(),
                tenths=(),
                reason="fitted_on_these_users",
            )
    level, level_se, reason = _level(index, y, x, i)
    return UsersCheck(
        outcome=index.outcome,
        users=len(y),
        left_out=left_out,
        level=level,
        level_se=level_se,
        weights=_changes(index, own, again, var_again, free=free, refused=fitted is None),
        tenths=_index_tenths(i, y),
        reason=reason,
    )


def _level(
    index: Index, y: np.ndarray, x: np.ndarray, i: np.ndarray
) -> tuple[float | None, float | None, str | None]:
    """The mean outcome over the mean index less one, its error, and why there is none."""
    mean_index = float(i.mean())
    if mean_index <= 0:
        return None, None, "nonpositive_index_mean"
    r = float(y.mean()) / mean_index - 1.0
    a = np.r_[1.0, x.mean(axis=0) - _index_means(index)]
    own_var = np.var(y - (1.0 + r) * i, ddof=1) / len(y)
    level_var = own_var + (1.0 + r) ** 2 * (a @ np.array(index.covariance) @ a)
    return r, math.sqrt(level_var) / mean_index, None


def _changes(
    index: Index,
    own: np.ndarray,
    again: np.ndarray,
    var_again: np.ndarray,
    *,
    free: np.ndarray,
    refused: bool,
) -> tuple[WeightChange, ...]:
    """Each weight beside the index's, with its change and error, or why it was not fitted."""
    var_index = _variances(np.array(index.covariance), _index_means(index))
    dropped = not free.all()
    found = []
    for at, name in enumerate(("(constant)", *index.columns)):
        if at and not free[at - 1]:
            why = "constant_among_users"
        elif (at == 0 and dropped) or np.isnan(again[at]):
            why = "refit_refused" if refused else "constant_among_users"
        else:
            change = float(again[at] - own[at])
            se = math.sqrt(var_again[at] + var_index[at])
            found.append(WeightChange(name, float(own[at]), float(again[at]), change, se))
            continue
        found.append(WeightChange(name, float(own[at]), None, None, None, why))
    return tuple(found)


def _index_means(index: Index) -> np.ndarray:
    """Each column's mean over the users the index was fitted on."""
    return np.array(index.means) if index.means else np.zeros(len(index.columns))


def _refitted(fitted: tuple[np.ndarray, ...] | None, free: np.ndarray) -> tuple[np.ndarray, ...]:
    """Each weight fitted again and its variance; NaN where a column was dropped or refused."""
    again = np.full(len(free) + 1, np.nan)
    var_again = np.full(len(free) + 1, np.nan)
    if fitted is not None:
        constant, weights, covariance, means, _ = fitted
        where = np.r_[0, 1 + np.flatnonzero(free)]
        again[where] = np.r_[constant, weights]
        var_again[where] = _variances(covariance, means)
    return again, var_again


def _index_tenths(i: np.ndarray, y: np.ndarray) -> tuple[Tenth, ...]:
    """The users in tenths of the index, grouped by its rank as the table path groups them."""
    # An all-zero index has no rank; the table path groups every user together, without a warning.
    group = tenth_of(rank_keys(i)) if i.any() else np.zeros(len(i), dtype=int)
    found = []
    for number in np.unique(group):
        inside = group == number
        mean_index = float(i[inside].mean())
        found.append(
            Tenth("(index)", int(inside.sum()), mean_index, float(y[inside].mean()), mean_index)
        )
    return tuple(found)


def _refit(
    y: np.ndarray, x: np.ndarray, outcome: str, names: tuple[str, ...], short: int
) -> tuple[np.ndarray, ...] | None:
    """The weights fitted again on these users, or None when the fit is unsupported."""
    try:
        return fit_weights(y, x, outcome, names, short, argument="users")
    except IncrementError as refused:
        # Too few users for the refit stay refused, as `fit` refuses them.
        if refused.code != "unusable_model" or len(y) <= x.shape[1] + 1:
            raise
        return None


def _variances(covariance: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Each value's variance, the constant's taken at zero of the columns."""
    to_zero = np.r_[1.0, -means]
    found = np.diag(covariance).copy()
    found[0] = to_zero @ covariance @ to_zero
    return found
