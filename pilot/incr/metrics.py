"""Metrics: what to measure on each unit and the columns that hold it."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Metric:
    """A named metric; its columns are the outcome, a ratio's denominator, then any covariate."""

    name: str
    kind: str
    columns: tuple[str, ...]
    adjusted: bool


def _metric(kind: str, columns: tuple[str, ...], covariate: str | None, name: str | None) -> Metric:
    """A metric named after its columns unless a name is given, adjusted if it has a covariate."""
    adjusted = covariate is not None
    name = "/".join(map(str, columns)) if name is None else name
    return Metric(name, kind, (*columns, covariate) if adjusted else columns, adjusted)


def mean(column: str, *, covariate: str | None = None, name: str | None = None) -> Metric:
    """The mean of a column per unit."""
    return _metric("mean", (column,), covariate, name)


def ratio(
    numerator: str, denominator: str, *, covariate: str | None = None, name: str | None = None
) -> Metric:
    """The mean of the numerator over the mean of the denominator."""
    return _metric("ratio", (numerator, denominator), covariate, name)


def conversion(column: str, *, covariate: str | None = None, name: str | None = None) -> Metric:
    """The share of units for which a boolean or 0/1 column is true."""
    return _metric("conversion", (column,), covariate, name)
