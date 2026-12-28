"""The models behind an adjusted comparison: the default ones, a user's own, and the folds that keep
a unit out of the models it is judged by.

Section numbers are those of docs/development/methods/observational.md.
"""

from collections.abc import Callable, Sequence
from typing import NoReturn, Protocol
from zlib import crc32

import numpy as np
from scipy import optimize, special

from increment.errors import refuse
from increment.observational.cohort import TooFew
from increment.observational.covariates import Covariates, Encoding

RIDGE = 1e-6  # keeps the coefficients finite when the covariates tell the arms apart
SCALED = "adjust=<columns divided or multiplied by a power of ten>"
MOST_PATTERNS, FEWEST = 20, 30  # patterns of gaps with a model of their own, and units of each


class Learner(Protocol):
    """What a model of your own does; a class, or a function without arguments, makes a new one."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> object:
        """Learn a column of numbers from a row of covariates each."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        """One number a row; for `propensity=` a chance, not a class.

        A classifier's `predict_proba`, one column for each of its `classes_`, is read instead.
        """


class _Linear:
    """A model linear in its columns, each brought to mean 0 and spread 1 (§2.6)."""

    def columns(self, x: np.ndarray) -> np.ndarray:
        """The intercept and the columns as the model sees them."""
        return np.column_stack([np.ones(len(x)), (x - self.mean) / self.spread])

    def _start(self, x: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            self.mean, spread = x.mean(axis=0), x.std(axis=0)
        fixed = spread == 0
        if not np.isfinite(spread).all() or (x[:, fixed] != x[:1, fixed]).any():
            reason = "the square of a covariate's values leaves the range of numbers"
            refuse("not_representable", field="adjust", value=None, route=SCALED, reason=reason)
        self.spread = np.where(fixed, 1.0, spread)
        return self.columns(x)


class Logistic(_Linear):
    """The chance of a one, by logistic regression."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """The coefficients the solver of 0.1 stops at, about 1e-6 short of the best (§11)."""
        z = self._start(x)

        def loss(b: np.ndarray) -> tuple[float, np.ndarray]:
            eta = z @ b
            value = np.logaddexp(0.0, eta).sum() - y @ eta + RIDGE * (b[1:] @ b[1:])
            slope = z.T @ (special.expit(eta) - y)
            slope[1:] += 2.0 * RIDGE * b[1:]
            return value, slope

        self.b = optimize.minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The fitted chance of each row."""
        return special.expit(self.columns(x) @ self.b)


class Ridge(_Linear):
    """The mean of a number, by least squares."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """The coefficients, about the mean of `y`, which then rounds nothing away."""
        z, self.centre = self._start(x), y.mean()
        inner = z.T @ z + np.diag([0.0, *[2.0 * RIDGE] * x.shape[1]])
        self.b = np.linalg.solve(inner, z.T @ (y - self.centre))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The fitted mean of each row."""
        return self.columns(x) @ self.b + self.centre


class FittedLearner:
    """A learner fitted on some units' covariates, encoded by what those units show."""

    def __init__(self, role: str, make: Callable[[], Learner], held: Covariates, y: np.ndarray):
        self.role, self.encoding, self.learner = role, Encoding(held), make()
        self.learner.fit(self.encoding.design(held.x), y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """One number a row; refused unless finite, and for a propensity a chance."""
        shown = self.encoding.design(x)
        if chances := getattr(self.learner, "predict_proba", None):
            classes = np.asarray(getattr(self.learner, "classes_", (0, 1)), dtype=float)
            by_class = np.asarray(chances(shown), dtype=float)
            if by_class.shape != (len(x), len(classes)):
                given = f"predict_proba gave an array of shape {by_class.shape} for {len(x)} rows"
                self._refuse(f"{given} and {len(classes)} classes")
            found = by_class @ classes  # the mean it expects: of a choice, the chance of a 1
        else:
            found = np.asarray(self.learner.predict(shown), dtype=float)
        if found.shape != (len(x),):
            self._refuse(f"predict gave an array of shape {found.shape} for {len(x)} rows")
        if wrong := int((~np.isfinite(found)).sum()):
            self._refuse(f"{wrong} of its {len(x)} predictions are not finite")
        if self.role == "propensity" and len(x) and not 0.0 <= found.min() <= found.max() <= 1.0:
            self._refuse("a prediction is not between 0 and 1")
        return found

    def _refuse(self, reason: str) -> NoReturn:
        own = not isinstance(self.learner, _Linear)
        route = SCALED
        if own:
            given = "one chance" if self.role == "propensity" else "one number"
            route = f"{self.role}=<a class whose predict gives {given} a row>"
        field, value = (self.role, type(self.learner).__name__) if own else ("adjust", "Logistic")
        code = "invalid_option" if own else "not_representable"
        refuse(code, field=field, value=value, route=route, reason=reason)


# Folds (§9)


def by_hash(keys: Sequence[str]) -> np.ndarray:
    """The places of the keys in an order that their text alone decides, whatever the rows'."""
    marks = [crc32(key.encode()) for key in keys]
    return np.lexsort((np.array(keys), np.array(marks)))


def deal(units: np.ndarray, order: np.ndarray, k: int) -> np.ndarray:
    """The fold of each key, dealt in an order so that every fold has its share of every arm.

    `units` counts each key's units by arm: a key is a unit, or a cluster that stays whole.
    """
    _check_each(np.count_nonzero(units, axis=0) >= k)
    fold = np.zeros(len(units), dtype=np.int64)
    mixed = np.count_nonzero(units, axis=1) > 1
    for held in units.T:
        own = order[~mixed[order] & (held[order] > 0)]
        fold[own] = np.arange(len(own)) % k
    place_mixed(units, order, fold, k)
    for f in range(k):
        _check_each(units[fold != f].any(axis=0))
    return fold


def place_mixed(units: np.ndarray, order: np.ndarray, fold: np.ndarray, k: int) -> None:
    """Put each key that holds several arms, in an order, into the fold that lacks them most; `fold`
    already has the place of every other key.
    """
    mixed = np.count_nonzero(units, axis=1) > 1
    totals = units.sum(axis=0)
    pure = [units[~mixed & (fold == f)].sum(axis=0) for f in range(k)]
    share = np.array(pure) / totals  # of an arm's units, by fold and arm
    for key in order[mixed[order]]:
        here = units[key] > 0
        part, now = units[key][here] / totals[here], share[:, here]
        # To a fold that lacks the most of its arms, there to the one furthest below its share.
        lacks = (now == 0.0).sum(axis=1)
        room = np.where(lacks == lacks.max(), ((1.0 / k - now) * part).sum(axis=1), -np.inf)
        fold[key] = room.argmax()
        share[fold[key], here] += part


def _check_each(arms: np.ndarray) -> None:
    if not arms.all():
        raise TooFew(np.flatnonzero(~arms).tolist())


def cross_fitted(
    make: Callable[[Covariates, np.ndarray], FittedLearner],
    held: Covariates,
    y: np.ndarray,
    learn: np.ndarray,
    fold: np.ndarray,
    unseen: np.ndarray,
) -> np.ndarray:
    """Every unit's prediction by a model that learned from the units of `learn` in other folds.

    `unseen` is marked where a category had a level its model did not know.
    """
    found = np.empty(len(y))
    for f in np.unique(fold):
        train, test = learn & (fold != f), fold == f
        model = make(held.rows(train), y[train])
        found[test] = model.predict(held.x[test])
        unseen[test] |= model.encoding.unseen(held.x[test])
    return found


def by_pattern(
    make: Callable[[Covariates, np.ndarray], FittedLearner],
    held: Covariates,
    y: np.ndarray,
    learn: np.ndarray,
    unseen: np.ndarray,
) -> np.ndarray:
    """Every unit's prediction by a model of the units that lack the same covariates, on the
    covariates they have (§8).
    """
    found, gaps = np.empty(len(y)), held.gaps
    patterns, own = np.unique(gaps, axis=0, return_inverse=True)
    sizes = np.bincount(own.ravel()[learn], minlength=len(patterns))
    if len(patterns) > MOST_PATTERNS or sizes.min() < FEWEST:
        details = {"patterns": len(patterns), "smallest": int(sizes.min())}
        route = "missing='indicator' or adjust=<fewer columns with gaps>"
        reason = f"missing='pattern' takes at most {MOST_PATTERNS} patterns of gaps, each with"
        reason += f" {FEWEST} units in every arm and control together"
        refuse(
            "unsupported",
            field="missing",
            value="pattern",
            route=route,
            reason=reason,
            details=details,
        )
    for at, pattern in enumerate(patterns):
        rows = own.ravel() == at
        train = rows & learn
        if pattern.all():
            found[rows] = y[train].mean()
            continue
        seen = held.only(~pattern)
        model = make(seen.rows(train), y[train])
        found[rows] = model.predict(seen.x[rows])
        unseen[rows] |= model.encoding.unseen(seen.x[rows])
    return found
