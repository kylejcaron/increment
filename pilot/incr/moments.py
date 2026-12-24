"""Mergeable pivot-centred moments of one metric's columns in one arm."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class Moments:
    """A unit count with the first and second sums of the columns about a pivot."""

    n: int
    pivot: tuple[float, ...]
    s1: tuple[float, ...]
    s2: tuple[tuple[float, ...], ...]

    @classmethod
    @np.errstate(over="ignore", invalid="ignore")
    def from_values(cls, values: ArrayLike, pivot: ArrayLike | None = None) -> "Moments":
        """Summarize an (n, k) array; without a pivot, centre on the middle row."""
        values = np.asarray(values, dtype=float)
        if pivot is None:
            # A row of the data keeps the sums small at any offset and a constant column's at zero;
            # the middle one is not an extreme when the rows arrive sorted.
            pivot = values[len(values) // 2] if len(values) else np.zeros(values.shape[1])
        centred = values - np.asarray(pivot, dtype=float)
        return _moments(len(values), pivot, centred.sum(axis=0), centred.T @ centred)

    @np.errstate(over="ignore", invalid="ignore")
    def __add__(self, other: "Moments") -> "Moments":
        """Merge two disjoint groups of units, re-pivoting on their joint mean if the pivots differ."""
        if not self.n or not other.n:
            return self if self.n else other
        if self.pivot != other.pivot:
            pivot = (self.n * self.mean + other.n * other.mean) / (self.n + other.n)
            self, other = self._about(pivot), other._about(pivot)
        return _moments(
            self.n + other.n, self.pivot, np.add(self.s1, other.s1), np.add(self.s2, other.s2)
        )

    def _about(self, pivot: np.ndarray) -> "Moments":
        """The same moments expressed about another pivot."""
        shift, s1 = np.subtract(self.pivot, pivot), np.asarray(self.s1)
        cross = np.outer(shift, s1)
        s2 = self.s2 + cross + cross.T + self.n * np.outer(shift, shift)
        return _moments(self.n, pivot, s1 + self.n * shift, s2)

    @property
    def mean(self) -> np.ndarray:
        """Column means."""
        return np.asarray(self.pivot) + np.asarray(self.s1) / self.n

    @property
    def cov(self) -> np.ndarray:
        """Covariance matrix of the columns (ddof 1)."""
        s1 = np.asarray(self.s1)
        return (self.s2 - np.outer(s1, s1) / self.n) / (self.n - 1)


def _moments(n: int, pivot: ArrayLike, s1: np.ndarray, s2: np.ndarray) -> Moments:
    """Moments with the arrays stored as tuples."""
    return Moments(
        n, tuple(np.asarray(pivot).tolist()), tuple(s1.tolist()), tuple(map(tuple, s2.tolist()))
    )
