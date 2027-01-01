"""The surrogate index: least squares of a long-term outcome on what a user did early on.

Formulas: docs/development/methods/surrogate.md.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from os import PathLike
from typing import Any, ClassVar, NamedTuple, NoReturn, cast

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table
from scipy.special import bdtrc

from increment import compare, pool
from increment.cells import Note
from increment.columns import open_table, read_numbers
from increment.design import label
from increment.errors import InvalidData, check_choice, check_text, refuse
from increment.least_squares import ROUNDING, independent, least_squares
from increment.metrics import conflict
from increment.moments import Moments, covariance, exact_mean, exact_sum, mean, weighted
from increment.numerics import critical
from increment.result import ResultRow, as_plain, from_plain
from increment.spec import write_file
from increment.surrogate.record import IndexCheck, times_said
from increment.surrogate.slope import Slope, at_lift
from increment.tables import Piece, Printed, as_frame, as_text, cell_text
from increment.words import way

HOLDS = "index"  # what a saved file says it holds
# What a calibrated row says beside the core's columns; None on every other long-term row.
CALIBRATION = (
    "slope",
    "uncalibrated",
    "uncalibrated_lower",
    "uncalibrated_upper",
    "beyond_checked",
)
MISSING = ("refuse", "skip")  # no "zero": an outcome not yet seen is no zero
TENTHS = 10
RANK_SCALE = 10**9  # the index's rank key, in billionths of its largest size


class Tenth(NamedTuple):
    """Past users alike in one column: about a tenth of them, more where many share a value."""

    column: str
    users: int
    mean: float  # of the column
    outcome: float  # their mean outcome
    index: float  # their mean index


@dataclass(frozen=True, slots=True)
class _Weight:
    column: str
    weight: float
    se: float
    mean: float | None  # over the past users fitted on
    spread: float | None  # their standard deviation


@dataclass(frozen=True, slots=True, repr=False)
class Index(Printed):
    """An outcome as a constant and a weighted sum of columns: `constant + weights @ columns`."""

    outcome: str
    short_term: tuple[str, ...]  # columns from after exposure
    covariate: tuple[str, ...]  # the index's own, from before exposure
    constant: float
    weights: tuple[float, ...]  # one per column of `columns`
    # Of the index at the past users' `means`, then of the weights; zeros for a scored column.
    covariance: tuple[tuple[float, ...], ...]
    units: int | None = None  # past users fitted on; None for a scored column
    left_out: int = 0  # past users with a gap, under missing="skip"
    tenths: tuple[Tenth, ...] = ()  # of each column, in order
    # Each column's mean over the past users, and their covariance; empty for a scored column.
    means: tuple[float, ...] = ()
    scatter: tuple[tuple[float, ...], ...] = ()
    check: IndexCheck | None = None  # how it did on past experiments, once checked

    kind: ClassVar[str] = HOLDS

    @property
    def columns(self) -> tuple[str, ...]:
        """The columns the index is made of, those from after exposure first."""
        return (*self.short_term, *self.covariate)

    @property
    def spreads(self) -> tuple[float, ...]:
        """Each column's standard deviation over the past users; empty for a scored column."""
        return tuple(math.sqrt(self.scatter[at][at]) for at in range(len(self.scatter)))

    def with_check(self, check: IndexCheck) -> "Index":
        """The index with the check of its gap on past experiments, which must be of this index.

        It replaces an earlier check: `index.with_check(index.check + later)` adds to one.
        """
        if not check.is_of(self):
            route = "index.with_check(incr.surrogate.check(index, <the past experiments>, ...))"
            conflict("check", check.outcome, route, "the check is of another index")
        return replace(self, check=check)

    def values(self, columns: Mapping[str, np.ndarray]) -> np.ndarray:
        """Each unit's `constant + weights @ columns`, from the columns by name."""
        parts = zip(self.columns, self.weights, strict=True)
        return sum((weight * columns[name] for name, weight in parts), self.constant)

    def places(self, names: Sequence[str]) -> tuple[tuple[int, float], ...]:
        """Each index column's place among `names`, with its weight, for `moments.weighted`."""
        return tuple(
            (names.index(column), weight)
            for column, weight in zip(self.columns, self.weights, strict=True)
        )

    def weighted_pair(
        self, pair: tuple[Moments, Moments], covariate: str | None
    ) -> tuple[Moments, Moments]:
        """Each arm's sums of the index, then of the covariate. The name is one no column has."""
        names = pair[0].names
        keep = () if covariate is None else (names.index(covariate),)
        weights = self.places(names)
        control, treatment = (weighted(arm, "", weights, self.constant, keep) for arm in pair)
        return control, treatment

    def weights_variance(
        self, pair: tuple[Moments, Moments], covariate: str | None
    ) -> tuple[float, float, float]:
        """What the weights' error adds to the variance of `treatment - (1 + lift) * control`,
        as `gap + 2 * cross * lift + base * lift**2`; zeros for an index with no error of its own.
        """
        if self.units is None:
            return 0.0, 0.0, 0.0
        control, treatment = adjusted_means(pair, covariate, self.columns)
        # The index's level does not move a difference: 0 for the constant.
        d = [0.0, *(compare.as_float(t - c) for c, t in zip(control, treatment, strict=True))]
        # About the past users' means, so that a column far from 0 keeps its error.
        past = zip(control, self.means, strict=True)
        a = [1.0, *(compare.as_float(m - Fraction(centre)) for m, centre in past)]
        v = self.covariance
        gap, cross, base = _form(d, v, d), _form(d, v, a), _form(a, v, a)
        return max(gap, 0.0), -cross, max(base, 0.0)

    def learned(self) -> Slope | None:
        """The slope the check learned, by which rows are calibrated; None where there is none."""
        fit = None if self.check is None else self.check.slope()
        return None if fit is None or fit.slope is None else fit

    def calibrated(
        self,
        control: Fraction,
        treatment: Fraction,
        variance: tuple[Fraction, Fraction, Fraction],
        level: float,
    ) -> tuple[Fraction, tuple[Fraction, ...], dict[str, float | bool]] | None:
        """A look's treatment value and its three numbers of variance, calibrated, and the columns
        that say so; None where no slope was learned or there is no effect on its scale.
        """
        fit = self.learned()
        if fit is None or (fit.scale == "lift" and min(control, treatment) <= 0):
            return None
        three = cast("tuple[float, float, float]", tuple(map(float, variance)))
        x = compare.as_float(treatment / control - 1) if fit.scale == "lift" else 0.0
        if at_lift(three, x) <= 0:
            return None
        done = fit.applied(control, treatment, three, math.inf)
        # A look reads on the Normal scale: widened for the history's degrees of freedom.
        rho = critical(level / 2.0, done.df) / critical(level / 2.0, None)
        widened = tuple(Fraction(rho * rho * one) for one in done.variance)
        columns = {"slope": fit.slope, "beyond_checked": fit.beyond(done.effect)}
        return Fraction(done.treatment), widened, columns

    def unsettled(self, metric: str, settles: float) -> Note | None:
        """A note where the slope is too poorly known for any look to give a finding: no more
        than `settles` of its standard errors from 0.
        """
        fit = self.learned()
        if fit is None or not fit.se or abs(fit.slope) / fit.se > settles:
            return None
        one_readout = not fit.lower <= 0.0 <= fit.upper
        way_out = (
            "one readout at the end, without sequential=, can: the slope's own interval leaves out 0"
            if one_readout
            else "only more past experiments can"
        )
        message = (
            "no look of this plan can give a finding, however many users arrive, as past "
            f"experiments pin the slope down too poorly for a look's wider interval; {way_out}"
        )
        details = {"settles": settles, "ratio": abs(fit.slope) / fit.se, "one_readout": one_readout}
        return Note("look_cannot_settle", message, metric, details=details)

    def extras(self, control: Moments | None) -> dict[str, float | str | None]:
        """The words on the inputs of a row: the column whose mean in control lies furthest from the
        past users', how far in their standard deviations, and the joint shift. The columns of
        calibration are empty here, for a calibrated row to fill.
        """
        name, shift = None, None
        if self.means and control is not None and control.n:
            past = zip(self.columns, self.means, self.spreads, strict=True)
            shifts = (
                (abs(mean(control, control.names.index(column)) - centre) / spread, column)
                for column, centre, spread in past
            )
            shift, name = max(shifts, key=lambda one: one[0])
        return {
            **dict.fromkeys(CALIBRATION),
            "furthest_input": name,
            "furthest_input_shift": shift,
            "inputs_shift": self.inputs_shift(control),
        }

    def inputs_shift(self, control: Moments | None) -> float | None:
        """How far control's means of the columns lie from the past users', all together, in the
        standard deviations of the sum that shows it most, less what chance alone gives.
        """
        if not (self.scatter and self.units) or control is None or control.n < 2:
            return None
        at = [control.names.index(column) for column in self.columns]
        delta = np.array([mean(control, one) for one in at]) - self.means
        held = np.array([[covariance(control, one, other) for other in at] for one in at])
        solved = np.linalg.solve(np.array(self.scatter), np.column_stack([delta, held]))
        chance = np.trace(solved[:, 1:]) / control.n + len(at) / self.units
        return math.sqrt(max(delta @ solved[:, 0] - chance, 0.0))

    def notes(self, metric: str, *, calibrated: bool) -> list[Note]:
        """What a row of this index rests on; `calibrated`, whether any of them uses the slope."""
        conditions = (
            f"the interval holds only if the change reaches {self.outcome!r} through these columns "
            "alone, the weights are what moving a column does, the outcome is a straight line in "
            "them and these users are like the history's"
        )
        if self.check is None:
            message = f"{conditions}; no past experiment has shown whether that held"
            notes = [Note("not_checked", message, metric)]
        else:
            pooled = self.check.pooled("lift")
            fit = self.learned() if calibrated else None
            if fit is not None:
                message = (
                    f"calibrated on {fit.experiments} past experiments, in which {times_said(fit)}; "
                    "it holds only if this change is like theirs in size and kind, those "
                    "experiments were not kept for their results, and these users are like the past "
                    f"ones; {self.check.said()}"
                )
                if fit.lower <= 0.0 <= fit.upper:
                    message += (
                        "; the slope's interval holds 0, so more users would not show an effect "
                        "through this index, and more past experiments might"
                    )
            else:
                message = f"{conditions}; {self.check.said()}"
                if self.check.outliers():
                    message += "; this row's interval does not allow for these gaps"
            details = {
                "experiments": pooled.experiments,
                "gap": None if pooled.mean is None else math.expm1(pooled.mean),
                "spread": pooled.spread,
                # as `outliers` counts
                "beyond": self.check.pooled(self.check._shown_scale()).beyond,
            }
            if fit is not None:
                details |= {"slope": fit.slope, "slope_lower": fit.lower}
                details |= {"slope_upper": fit.upper, "slope_spread": fit.spread}
            notes = [Note("checked", message, metric, details=details)]
        if self.units is None:
            message = "the error of the model that scored the column is not in the interval"
            notes.append(Note("own_model_error_not_counted", message, metric))
        return notes

    def apart(self, row: "ResultRow") -> list[str]:
        """What a calibrated row says of the past experiments under a verdict."""
        extra = row.extra
        if extra.get("slope") is None:
            return []
        keys = ("uncalibrated", "uncalibrated_lower", "uncalibrated_upper")
        point, low, high = (cell_text("effect", extra[key]) for key in keys)
        said = [f"{row.metric} without the past experiments: {point} ({low} to {high})."]
        if extra["beyond_checked"]:
            said.append(
                f"{row.metric}: this change moved the index further than any past experiment did in "
                "that direction, so the slope is not shown to hold for it."
            )
        return said

    def past(self, scale: str, gap: float, *, calibrated: bool) -> str:
        """What the past experiments say of the gap on its scale, and whether that reaches past the
        tipping gap `gap` on the side of the flip; or why they say nothing."""
        if calibrated:
            return (
                "the interval already allows for how far past experiments were from the prediction"
            )
        check = self.check
        lift = scale == "lift"
        count = 0 if check is None else check.pooled(scale).experiments
        if not count:
            on_other = check is not None and check.pooled("diff" if lift else "lift").experiments
            return (
                f"no past experiment has a gap of the {'lift' if lift else 'difference'}"
                if on_other
                else "no past experiment shows how large the gap has been"
            )
        if (ends := check.new_gap(scale)) is None:
            few = "one past experiment is" if count == 1 else f"{count} past experiments are"
            return f"{few} too few to show how large the gap has been"
        uneven, several = check.uneven()
        depends = bool(bdtrc(uneven - 1, several, check.alpha) < check.alpha)  # more than chance
        if ends[0] < gap if gap < 0 else ends[1] > gap:
            said = "that is enough to flip it"
        elif depends:  # the range is of average gaps, which can cancel
            said = (
                f"but in {uneven} of {several} of them the gap depends on the index, so it may be "
                "off by more"
            )
        elif several < pool.FEWEST:  # silence of the tenths is no reassurance
            said = (
                "that would not flip it, but too few of them can show whether the gap depends on "
                "the index"
            )
        else:
            said = "that would not flip it"
        low, high = (way(end, scale) for end in ends)
        return (
            f"for a change like those checked, allowing for what {count} past experiments cannot "
            f"rule out, a new experiment's {'ratio' if lift else 'difference'} lies between "
            f"{low} and {high} than it; {said}"
        )

    def to_dict(self) -> dict[str, object]:
        """The index as plain data."""
        return as_plain(self)

    def save(self, path: str | PathLike) -> None:
        """Write the index to a file that `incr.load` reads."""
        write_file(path, HOLDS, self.to_dict())

    def score(self, table: Any, name: str | None = None) -> Any:
        """The table with the index as one more column, `<outcome>_index` unless named.

        A dataframe comes back as one of the same library, with no value where a column has none,
        which pandas writes NaN.
        To an Ibis table an expression is added, and nothing is fetched.
        """
        name = f"{self.outcome}_index" if name is None else name
        check_text("name", name)
        lazy = is_ibis_table(table)
        frame = nw.from_native(table) if lazy else open_table(table, "table")
        held = frame.collect_schema()
        for column in self.columns:
            _check_column(held.names(), column, "table", "table")
        if name in held.names():
            conflict("name", name, "name='<another name>'", "the table already holds that column")
        if lazy:
            total = nw.lit(self.constant)
            for column, weight in zip(self.columns, self.weights, strict=True):
                if not (held[column].is_numeric() or held[column] == nw.Boolean):
                    _not_numeric("table", column, held[column])
                value = nw.col(column)
                if held[column] == nw.Boolean:  # PostgreSQL casts one to a whole number alone
                    value = value.cast(nw.Int32)
                total = total + value.cast(nw.Float64) * weight
            return frame.with_columns(total.fill_nan(None).alias(name)).to_native()
        total = self.values(
            {column: _numbers(frame, column, "table", "table") for column in self.columns}
        )
        added = nw.new_series(name, total, nw.Float64, backend=frame.implementation)
        return frame.with_columns(added.fill_nan(None)).to_native()

    def tenths_of(self, table: Any, arm: str, labels: Collection[str]) -> tuple[Any, str]:
        """The users in the arms `labels` with an outcome and an index, and the name of the column
        added with each one's tenth of the index, as `tenth_of` ranks them.
        """
        frame = nw.from_native(table) if is_ibis_table(table) else open_table(table, "table")
        held = frame.collect_schema()
        tenth, taken = "(tenth)", {one.lower() for one in held.names()}
        while tenth in taken:
            tenth += "_"
        arms = frame.lazy().select(arm).unique().collect()[arm].to_list()
        chosen = frame.filter(nw.col(arm).is_in([one for one in arms if label(one) in labels]))
        outcome, value = nw.col(self.outcome), nw.col(tenth)
        gone = outcome.is_null()
        if held[self.outcome].is_float():
            gone = gone | outcome.is_nan()
        scored = nw.from_native(self.score(chosen.to_native(), tenth))
        # In billionths of the largest, as `rank_keys`, over the users ranked.
        keyed = scored.filter(~gone, ~value.is_null()).with_columns(
            (value / value.abs().max() * RANK_SCALE + 0.5).floor().alias(tenth)
        )
        middle = value.rank("min").cast(nw.Int64) + value.rank("max").cast(nw.Int64) - 1
        tenths = ((TENTHS * middle) // (2 * nw.len())).alias(tenth)
        return keyed.with_columns(tenths).to_native(), tenth

    def to_frame(self, of: str = "weights", backend: str | None = None) -> Any:
        """The constant and the weights with their errors and each column's past mean and spread,
        or with `of="tenths"` the past users in tenths by each column, as a dataframe.
        """
        check_choice("of", of, ("weights", "tenths"))
        if of == "tenths":
            return as_frame(self.tenths, Tenth._fields, backend, Tenth)
        return as_frame(self._weighted(), tuple(_Weight.__dataclass_fields__), backend)

    def _weighted(self) -> list[_Weight]:
        names, values = ("(constant)", *self.columns), (self.constant, *self.weights)
        none = (None,) * len(self.columns)
        means, spreads = (None, *(self.means or none)), (None, *(self.spreads or none))
        errors = [float(np.sqrt(self.covariance[at][at])) for at in range(len(names))]
        # The covariance's first row is of the index at the past users' means.
        to_zero = np.array([1.0, *(-mean for mean in self.means or [0.0] * len(none))])
        errors[0] = float(np.sqrt(max(to_zero @ np.array(self.covariance) @ to_zero, 0.0)))
        return [
            _Weight(name, value, errors[at], means[at], spreads[at])
            for at, (name, value) in enumerate(zip(names, values, strict=True))
        ]

    def _parts(self) -> list[Piece]:
        made = ", ".join(map(repr, self.short_term))
        if self.covariate:
            made += f", and from before exposure {', '.join(map(repr, self.covariate))}"
        lines: list[Piece] = [f"surrogate index of {self.outcome!r} from {made}"]
        if self.units is None:
            lines.append("a column you scored, taken as it is")
        else:
            left = f"; {self.left_out} left out for an empty value" if self.left_out else ""
            lines.append(f"fitted on {self.units} past users{left}")
        shown = tuple(_Weight.__dataclass_fields__)
        lines.append(as_text(self._weighted(), shown if self.means else shown[:3]))
        if self.check is not None:
            lines.append(self.check.said())
        if self.tenths:
            lines.append("past users in tenths by each column: mean outcome beside mean index")
            lines.append(as_text(self.tenths, Tenth._fields))
        return lines


def adjusted_means(
    pair: tuple[Moments, Moments], covariate: str | None, columns: Sequence[str]
) -> list[list[Fraction]]:
    """Each arm's means of the columns, adjusted by the covariate, if any, as an outcome's are."""
    names = pair[0].names
    places = [names.index(column) for column in columns]
    means = [[exact_mean(arm, j) for j in places] for arm in pair]
    if covariate is None:
        return means
    at = names.index(covariate, 1)  # the first column may be named for the metric
    slopes = [cast(float, compare.slope(pair, at, j)) for j in places]
    own = [exact_mean(arm, at) for arm in pair]
    centre = (pair[0].n * own[0] + pair[1].n * own[1]) / (pair[0].n + pair[1].n)
    return [
        [m - Fraction(by) * (x - centre) for m, by in zip(row, slopes, strict=True)]
        for row, x in zip(means, own, strict=True)
    ]


def _form(a: Sequence[float], v: Sequence[Sequence[float]], b: Sequence[float]) -> float:
    """a' v b, rounded once from the products."""
    return exact_sum([a[i] * v[i][j] * b[j] for i in range(len(a)) for j in range(len(b))])


def fit(
    history: Any,
    *,
    outcome: str,
    short_term: Sequence[str],
    covariate: Sequence[str] | None = None,
    missing: str = "refuse",
) -> Index:
    """An index fitted on past users whose long-term outcome is known, by least squares.

    `history` is a dataframe with a row per user: `outcome`, the columns of `short_term` from after
    exposure, and any of `covariate` from before it. A gap refuses the call, or with
    `missing="skip"` leaves the user out. The errors of the weights do not assume equal variances.
    """
    check_text("outcome", outcome)
    short_term = _named("short_term", short_term)
    covariate = () if covariate is None else _named("covariate", covariate, empty=True)
    _check_apart(outcome, short_term, covariate)
    check_choice("missing", missing, MISSING)
    y, x, left_out = read_rows(history, outcome, short_term, covariate, missing, "history")
    columns = (*short_term, *covariate)
    return replace(fit_rows(y, x, outcome, columns, len(short_term)), left_out=left_out)


def scored(column: str, *, outcome: str) -> Index:
    """The index that is a column you scored, such as a model's prediction of `outcome`."""
    check_text("column", column)
    check_text("outcome", outcome)
    _check_apart(outcome, (column,), ())
    return Index(outcome, (column,), (), 0.0, (1.0,), ((0.0, 0.0), (0.0, 0.0)))


def load(saved: Mapping[str, object]) -> Index:
    """The index in the body of a saved file or spec; ValueError when it is not one."""
    if isinstance(saved, Mapping):
        saved = {name: item for name, item in saved.items() if name != "kind"}
    found = from_plain(saved, Index, "the index")
    columns, size = found.columns, len(found.columns) + 1
    if not found.short_term or len({found.outcome, *columns}) != size:
        raise ValueError("the columns of the index are none, or one is named twice")
    if len(found.weights) != size - 1 or [*map(len, found.covariance)] != [size] * size:
        raise ValueError("the index has a column without a weight, or a weight without an error")
    if any(found.covariance[at][at] < 0.0 for at in range(size)):
        raise ValueError("the index has a weight with a negative variance")
    fitted = 0 if found.units is None else size - 1
    if len(found.means) != fitted or [*map(len, found.scatter)] != [fitted] * fitted:
        raise ValueError("the index has a column without a mean, or a covariance of the wrong size")
    # `independent`, the test `fit` makes of its columns, reads one triangle only.
    scatter = np.array(found.scatter)
    symmetric = np.allclose(scatter, scatter.T, rtol=1e-12, atol=0.0)
    if fitted and not (symmetric and independent(scatter).all()):
        raise ValueError("the index has a column with no spread, or that the others already say")
    if found.check is not None and not found.check.is_of(found):
        raise ValueError("the check in the index is of another index")
    return found


def _named(field: str, given: object, *, empty: bool = False) -> tuple[str, ...]:
    """A list of columns' names."""
    listed = isinstance(given, Sequence) and not isinstance(given, str)
    names = tuple(given) if listed else (given,)
    wrong = [name for name in names if not (isinstance(name, str) and name.strip())]
    if not listed or wrong or not (names or empty):
        route = f"{field}=[<the names of columns>]"
        value = wrong[0] if wrong else given if isinstance(given, str) else None
        refuse("invalid_option", field=field, value=value, allowed="a list of names", route=route)
    return names


def _check_apart(outcome: str, short_term: tuple[str, ...], covariate: tuple[str, ...]) -> None:
    """Refuse a column that is named twice, or the outcome among them."""
    seen = {outcome}
    for field, names in (("short_term", short_term), ("covariate", covariate)):
        for name in names:
            if name in seen:
                route = f"{field}=[<columns other than the outcome, each named once>]"
                reason = "it is the outcome" if name == outcome else "it is named twice"
                conflict(field, name, route, reason)
            seen.add(name)


def _check_column(held: Sequence[str], name: str, field: str, argument: str) -> None:
    if name not in held:
        route = f"{argument}=<the table with a column {name!r}>"
        refuse("unknown_column", field=field, value=name, allowed=tuple(held), route=route)


def _numbers(frame: nw.DataFrame, name: str, field: str, argument: str) -> np.ndarray:
    """A column as floats, NaN where missing."""
    try:
        return read_numbers(frame[name], field)
    except InvalidData as refused:
        if "mend" in refused.details:  # numbers written badly, and how to mend them
            route = f"{argument}=<the table with {name!r} as numbers>"
            given = {"field": field, "value": name, "details": refused.details}
            refuse("not_numeric", **given, route=route)
    _not_numeric(field, name, frame[name].dtype, argument)


def _not_numeric(field: str, name: str, kind: object, argument: str = "table") -> NoReturn:
    if argument != "history" or field == "outcome":  # only a history's column is coded 0/1
        route = f"{argument}=<the table with {name!r} as numbers>"
    else:
        route = f"{argument}=<the table with a 0/1 column for each level of {name!r} but one>"
    details = {"type": str(kind)}
    refuse("not_numeric", field=field, value=name, route=route, details=details)


def read_rows(
    table: Any,
    outcome: str,
    short_term: tuple[str, ...],
    covariate: tuple[str, ...],
    missing: str,
    argument: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """The outcome and the columns of the users that have them all, and how many have not."""
    if is_ibis_table(table):
        route, reason = f"{argument}=<the table>.to_pyarrow()", "the rows are read in memory"
        refuse("unsupported", field=argument, value="an Ibis table", route=route, reason=reason)
    frame = open_table(table, argument)
    named = [(outcome, "outcome"), *((name, "short_term") for name in short_term)]
    named += [(name, "covariate") for name in covariate]
    for name, role in named:
        _check_column(frame.columns, name, role, argument)
    values = np.column_stack([_numbers(frame, *one, argument) for one in named])
    gone, infinite = np.isnan(values), np.isinf(values)
    kept = ~gone.any(axis=1)
    for wrong, refused in ((infinite, True), (gone, missing == "refuse")):
        if refused and wrong.any():
            at = int(np.flatnonzero(wrong.any(axis=0))[0])
            (name, role), route = named[at], 'missing="skip"'
            if wrong is infinite:
                empty = " or an empty one" if missing == "skip" else ""
                route = f"{argument}=<the table with a finite value{empty} in {name!r}>"
            details = {"rows": int(wrong[:, at].sum())}
            refuse("missing_values", field=role, value=name, route=route, details=details)
    return values[kept, 0], values[kept, 1:], int((~kept).sum())


def fit_rows(
    y: np.ndarray,
    x: np.ndarray,
    outcome: str,
    columns: tuple[str, ...],
    short: int,
    argument: str = "history",
) -> Index:
    """The index of an outcome on columns, of which the first `short` are from after exposure."""
    n, p = x.shape
    if n <= p + 1:
        reason = f"{n} users with every value are too few for {p} columns and a constant"
        route = f"{argument}=<more users>"
        refuse("unusable_model", field=argument, value=None, route=route, reason=reason)
    if (y == y[0]).all():
        route = f"{argument}=<users whose outcome varies> or outcome='<a column that varies>'"
        reason = "every past user has the same outcome"
        refuse("unusable_model", field="outcome", value=outcome, route=route, reason=reason)
    # Each column from its first value and then its mean, and about 1 at most: of a column far from
    # 0 its spread is judged and not its size, and a constant one is exactly 0.
    moved = x - x[0]
    mean = moved.mean(axis=0)
    spread = moved - mean
    size = np.abs(spread).max(axis=0)
    constant = size <= ROUNDING * np.abs(x).max(axis=0)  # within rounding: 0.1 + 0.2 is 0.3
    spread[:, constant], size[constant] = 0.0, 1.0
    z = np.column_stack([np.ones(n), spread / size])
    found = independent(z.T @ z)
    if not found.all():
        reason = "it is constant, or what the columns before it already say"
        _refuse_column(columns, short, int(np.flatnonzero(~found)[0]) - 1, reason)
    centred = y - y[0]
    largest = float(np.abs(centred).max()) or 1.0  # so that no square leaves the range of numbers
    fitted = least_squares(z, centred / largest)
    if fitted is None:
        route = "short_term=[<columns that are no copy of the outcome>]"
        reason = "the columns explain every value of the outcome"
        refuse("unusable_model", field="outcome", value=outcome, route=route, reason=reason)
    b, v, alone = fitted
    loads = np.abs(alone[:, 1:]).max(axis=0, initial=0.0)  # on each weight, the constant apart
    if (loads > 1e-9).any():
        reason = "one past user alone decides its weight, so its error cannot be estimated"
        _refuse_column(columns, short, int(loads.argmax()), reason)
    back = np.diag(np.concatenate([[largest], largest / size]))  # to the columns as they are
    back[0, 1:] = -(x[0] + mean) * largest / size
    coefficients = back @ b
    scatter = size[:, None] * (z[:, 1:].T @ z[:, 1:]) * size[None, :] / (n - 1)
    back[0, 1:] = 0.0  # its error is kept at the past users' means, not at 0
    covariance = back @ v @ back.T
    level, weights = float(y[0] + coefficients[0]), coefficients[1:]
    return Index(
        outcome=outcome,
        short_term=columns[:short],
        covariate=columns[short:],
        constant=level,
        weights=tuple(weights.tolist()),
        covariance=tuple(map(tuple, covariance.tolist())),
        units=n,
        tenths=tenths_by(columns, x, y, level + x @ weights),
        means=tuple((x[0] + mean).tolist()),
        scatter=tuple(map(tuple, scatter.tolist())),
    )


def _refuse_column(columns: tuple[str, ...], short: int, at: int, reason: str) -> NoReturn:
    """Refuse the column at `at`, of which the first `short` are from after exposure."""
    field, name = "short_term" if at < short else "covariate", columns[at]
    route = f"{field}=[<the columns without {name!r}>]"
    refuse("unusable_model", field=field, value=name, route=route, reason=reason)


def rank_keys(values: np.ndarray) -> np.ndarray:
    """The index in billionths of its largest size, rounded half up: totals that differ in their
    last digits share a rank, but for one on a rounding edge.
    """
    return np.floor(values / (np.abs(values).max() or 1.0) * RANK_SCALE + 0.5)


def tenth_of(values: np.ndarray) -> np.ndarray:
    """Each value's tenth by its middle rank; equal values share a rank, so a tenth may hold more."""
    ordered = np.sort(values)
    twice = np.searchsorted(ordered, values) + np.searchsorted(ordered, values, "right")
    return TENTHS * twice // (2 * len(values))


def tenths_by(
    columns: tuple[str, ...], x: np.ndarray, y: np.ndarray, index: np.ndarray
) -> tuple[Tenth, ...]:
    """Each column's past users in ten groups by its order, equal values by their middle rank."""
    found = []
    for name, column in zip(columns, x.T, strict=True):
        group = np.unique(tenth_of(column), return_inverse=True)[1]
        users = np.bincount(group)
        means = [(np.bincount(group, of) / users).tolist() for of in (column, y, index)]
        found += [Tenth(name, *row) for row in zip(users.tolist(), *means, strict=True)]
    return tuple(found)
