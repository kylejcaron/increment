"""Checks an index on other users whose outcome is known.

The level and the tenths say whether the index still ranks them as it did. The weights fitted
again say whether the same columns still carry the outcome alike.
"""

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from increment.cells import REASONS
from increment.errors import IncrementError, check_choice
from increment.numerics import critical
from increment.result import as_plain
from increment.surrogate.index import MISSING, Index, fit_weights, rank_keys, read_rows, tenth_of
from increment.tables import Piece, Printed, as_frame, as_text


class WeightChange(NamedTuple):
    """A weight beside the index's own: fitted again on these users, the change and its error."""

    column: str
    weight: float
    again: float | None
    change: float | None
    change_se: float | None
    reason: str | None = None


class UsersTenth(NamedTuple):
    """The users in one tenth of the index: how many, and their mean outcome and mean index."""

    tenth: int
    users: int
    outcome: float
    index: float


@dataclass(frozen=True)
class UsersCheck(Printed):
    """What the check on other users shows; `reason` says why the level and tenths are absent."""

    outcome: str
    users: int
    left_out: int
    level: float | None
    level_se: float | None
    weights: tuple[WeightChange, ...]
    tenths: tuple[UsersTenth, ...]
    alpha: float = 0.05
    reason: str | None = None

    def to_frame(self, of: str = "weights", backend: str | None = None) -> Any:
        """The weights beside the index's, or with `of="tenths"` the tenths, as a dataframe."""
        check_choice("of", of, ("weights", "tenths"))
        if of == "tenths":
            return as_frame(self.tenths, UsersTenth._fields, backend, UsersTenth)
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
                f"level, mean outcome over mean index less one: {self.level:.4g}, "
                f"{label} interval {low:.4g} to {high:.4g}"
            )
        if self.weights:
            shown = WeightChange._fields[:5]
            lines += ["", "weights fitted again on these users beside the index's"]
            lines.append(as_text(self.weights, shown))
            for reason in dict.fromkeys(one.reason for one in self.weights if one.reason):
                lines.append(REASONS[reason])
            spans = [
                (one.change, one.change_se)
                for one in self.weights
                if one.change is not None
                and one.change_se is not None
                and one.column != "(constant)"
            ]
            if spans:
                beyond = sum(abs(change) > z * se for change, se in spans)
                lines.append(
                    f"the change's {label} interval leaves out zero in {beyond} of {len(spans)} "
                    f"weights; by chance about {self.alpha:.0%} of weights would"
                )
        if self.tenths:
            lines += ["", "users in tenths of the index: mean outcome beside mean index"]
            lines.append(as_text(self.tenths, UsersTenth._fields))
        return lines


def check_users(index: Index, users: Any, *, missing: str = "refuse") -> UsersCheck:
    """Check `index` on other users: a table with a row per user, whose outcome is known.

    Users the index was fitted on come back named as such, since they agree with it by
    construction. `missing="skip"` leaves out users with a gap in the outcome or a column.
    """
    check_choice("missing", missing, MISSING)
    named = [(index.outcome, "outcome"), *((name, "short_term") for name in index.short_term)]
    named += [(name, "covariate") for name in index.covariate]
    values, kept = read_rows(users, named, missing, "users")
    y, x = values[kept, 0], values[kept, 1:]
    left_out = int((~kept).sum())
    columns = index.columns
    # A column the same for every user cannot be fitted again beside the constant.
    free = ~(x == x[:1]).all(axis=0)
    short = int(free[: len(index.short_term)].sum())
    kept_names = tuple(name for name, keep in zip(columns, free, strict=True) if keep)
    again = np.full(len(columns) + 1, np.nan)
    var_again = np.full(len(columns) + 1, np.nan)
    fitted = _refit(y, x[:, free], index.outcome, kept_names, short)
    if fitted is not None:
        constant, weights, covariance, means, _ = fitted
        where = np.r_[0, 1 + np.flatnonzero(free)]
        again[where] = np.r_[constant, weights]
        var_again[where] = _variances(covariance, means)

    index_means = np.array(index.means) if index.means else np.zeros(len(columns))
    own = np.r_[index.constant, index.weights]
    var_index = _variances(np.array(index.covariance), index_means)
    dropped = not free.all()
    if not dropped and index.units == len(y) and np.allclose(again, own, rtol=1e-9, atol=0.0):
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

    i = index.constant + x @ np.array(index.weights)
    mean_index = float(i.mean())
    reason = None
    level: float | None = None
    level_se: float | None = None
    if mean_index > 0:
        r = float(y.mean()) / mean_index - 1.0
        a = np.r_[1.0, x.mean(axis=0) - index_means]
        own_var = np.var(y - (1.0 + r) * i, ddof=1) / len(y)
        level_var = own_var + (1.0 + r) ** 2 * (a @ np.array(index.covariance) @ a)
        level, level_se = r, math.sqrt(level_var) / mean_index
    else:
        reason = "nonpositive_index_mean"

    found = []
    for at, name in enumerate(("(constant)", *columns)):
        if np.isnan(again[at]) or (dropped and at == 0):
            why = "constant_among_users" if fitted is not None else "refit_refused"
            found.append(WeightChange(name, float(own[at]), None, None, None, why))
        else:
            change = float(again[at] - own[at])
            se = math.sqrt(var_again[at] + var_index[at])
            found.append(WeightChange(name, float(own[at]), float(again[at]), change, se))

    tenths = []
    if i.any():
        group = tenth_of(rank_keys(i))
        for number in np.unique(group):
            inside = group == number
            tenths.append(
                UsersTenth(
                    int(number) + 1,
                    int(inside.sum()),
                    float(y[inside].mean()),
                    float(i[inside].mean()),
                )
            )
    return UsersCheck(
        outcome=index.outcome,
        users=len(y),
        left_out=left_out,
        level=level,
        level_se=level_se,
        weights=tuple(found),
        tenths=tuple(tenths),
        reason=reason,
    )


def _refit(
    y: np.ndarray, x: np.ndarray, outcome: str, names: tuple[str, ...], short: int
) -> tuple[np.ndarray, ...] | None:
    """The weights fitted again on these users, or None when the fit is unsupported."""
    try:
        return fit_weights(y, x, outcome, names, short, argument="users")
    except IncrementError as refused:
        # Too few users stay refused, as `fit` refuses them: the level would have no error.
        if refused.code != "unusable_model" or len(y) <= x.shape[1] + 1:
            raise
        return None


def _variances(covariance: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Each value's variance, the constant's taken at zero of the columns."""
    to_zero = np.r_[1.0, -means]
    found = np.diag(covariance).copy()
    found[0] = to_zero @ covariance @ to_zero
    return found
