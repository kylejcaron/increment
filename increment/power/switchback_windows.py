"""Closed-form planning for per-window coin-flip switchbacks.

Each window is an independent Bernoulli draw. A series (one unit at unit grain,
or the whole shared schedule) is kept when it holds at least two treated and
two control windows. Power is conditional on a kept series times the probability
that at least one series is kept.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import logsumexp
from scipy.stats import nct, norm, t

from increment._unit_cycle import (
    PairWindowAdmissionRule,
    WindowAdmissionRule,
    pair_window_admission_rule,
    window_admission_rule,
    window_design_refusal_probability,
)
from increment.errors import CodedModel
from increment.estimation.contrast import WindowArmComparisons, WindowContrastStats
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.estimation.switchback_windows import (
    arm_spread,
    ratio_level,
    series_moments,
    window_arm_spread,
)
from increment.power._search import bisect_first_true
from increment.power._switchback_guards import (
    _check_delta,
    _check_target,
    _invalid,
    _require_null_reasons,
    _search_sign,
    relative_mde,
)
from increment.power._validation import _as_count
from increment.power.core import _pilot_variance_bound
from increment.semantics.assignment import BernoulliWindowOrder, SwitchbackAssignment

WindowUnavailableReason = Literal[
    "not_requested",
    "metadata_mismatch",
    "effect_outside_domain",
    "degenerate_zero_variance",
    "non_favorable_effect",
    "unattained",
    "unrepresentable",
    "numerical_resolution",
    "insufficient_expected_windows",
]


def _check_window_count(n: object, *, minimum: int, field: str = "n") -> int:
    count = _as_count(n)
    if count is None or not minimum <= count <= 2**53:
        _invalid(
            "n",
            f"{field} must be an integer in [{minimum}, 2**53]",
            field=field,
            value=n,
            constraint=f"integer in [{minimum}, 2**53], excluding bool",
        )
    return count


def _pooled_sd(arms: Sequence[tuple[int, Fraction]]) -> float:
    """Pooled SD of one arm's per-series spreads ``(n, s²)``, at its 80% upper bound."""
    df = sum(n - 1 for n, _ in arms)
    variance = sum(((n - 1) * s2 for n, s2 in arms), Fraction(0)) / df
    # The bound is linear in the variance: bound the exact value, then check the float range.
    bounded = variance * Fraction(_pilot_variance_bound(1.0, df))
    if bounded > sys.float_info.max:
        _invalid(
            "baseline",
            "The window spread is beyond the range a planning SD can represent.",
        )
    return math.sqrt(float(bounded))


_Series = tuple[tuple[Fraction, ...], tuple[Fraction, ...] | None]


def _is_row(value: object) -> bool:
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes))


def _exact_rows(rows: Sequence[Sequence[float]], field: str) -> list[tuple[Fraction, ...]]:
    """Each recorded row as exact fractions; a non-numeric or non-finite cell is a coded refusal."""
    if not isinstance(rows, Iterable) or not all(_is_row(row) for row in rows):
        _invalid(
            "baseline",
            "Recorded history must be a sequence of per-unit windows.",
            field=field,
            reason="history_shape",
        )

    def exact(value: Any) -> Fraction | None:
        if isinstance(value, (str, bytes, bool, np.bool_)):
            return None
        try:
            # Fraction keeps a NumPy integer's fixed-width numerator; convert before exact arithmetic.
            return Fraction(value.item() if isinstance(value, np.generic) else value)
        except (ValueError, TypeError, OverflowError):
            return None

    out: list[tuple[Fraction, ...]] = []
    for row in rows:
        cells: list[Fraction] = []
        for value in row:
            cell = exact(value)
            if cell is None:
                _invalid(
                    "baseline",
                    "Recorded history must hold finite numbers.",
                    field=field,
                    reason="invalid_history_value",
                )
            cells.append(cell)
        out.append(tuple(cells))
    return out


def _recorded_series(
    observed: Sequence[Sequence[float]], denominators: Sequence[Sequence[float]] | None
) -> list[_Series]:
    """Each unit's recorded windows as an exact ``(Y, D)`` series; ``D`` is None without denominators."""
    rows = _exact_rows(observed, "observed")
    width = len(rows[0]) if rows else 0
    if not width or any(len(row) != width for row in rows):
        _invalid(
            "baseline",
            "Recorded history needs at least one unit, and every unit the same window count.",
            field="observed",
            reason="history_shape",
        )
    if denominators is None:
        return [(row, None) for row in rows]
    dens = _exact_rows(denominators, "denominators")
    if [len(d) for d in dens] != [width] * len(rows):
        _invalid(
            "baseline",
            "Denominators must match the recorded history unit by window.",
            field="denominators",
            reason="history_shape",
        )
    return [(row, d) for row, d in zip(rows, dens, strict=True)]


def _mean_by_window(rows: Sequence[Sequence[Fraction]]) -> tuple[Fraction, ...]:
    return tuple(sum(column, Fraction(0)) / len(rows) for column in zip(*rows, strict=True))


def _roster_mean(units: Sequence[_Series]) -> _Series:
    """The roster-mean series: each window's mean across units, for Y and for D when given."""
    ys = _mean_by_window([y for y, _ in units])
    if units[0][1] is None:
        return ys, None
    return ys, _mean_by_window([d for _, d in units if d is not None])


def _check_windows_per_unit(sequence: BernoulliWindowOrder, windows_per_unit: int | None) -> None:
    """Unit grain needs windows per unit; a shared schedule is one series with none."""
    shared = sequence.independence_unit == "shared_block"
    if shared and windows_per_unit is not None:
        _invalid(
            "baseline",
            "A shared schedule has one series and no windows_per_unit.",
            field="windows_per_unit",
            value=windows_per_unit,
        )
    if not shared and windows_per_unit is None:
        _invalid(
            "baseline",
            "A unit-grain schedule needs windows_per_unit.",
            field="windows_per_unit",
        )


def _pilot_planning(stats: WindowContrastStats) -> tuple[float, float, float | None]:
    """Planning SDs and control level from one pilot contrast's window spreads.

    Each SD is the pooled spread at its 80% upper bound. The control level is the
    series-count weighted mean control outcome; a ratio metric records none.
    """
    if stats.forecast_column is not None:
        _invalid(
            "baseline",
            "A forecast-adjusted metric has no per-window planning model.",
            field="forecast_column",
            value=stats.forecast_column,
            route="Plan the unadjusted metric.",
        )
    spreads = window_arm_spread(stats.series, ratio=stats.aggregation == "ratio")
    counts = [s.treated.n + s.control.n for s in stats.series]
    total = sum(counts)
    level = sum(
        (
            Fraction(count, total) * s.control.mean_y
            for count, s in zip(counts, stats.series, strict=True)
        ),
        Fraction(0),
    )
    # Ratio metrics have no percent lift (guide: unsupported_construction), so no percent base.
    # A ratio baseline records no control level, so its relative fields read not_requested.
    mean_control = float(level) if level > 0 and stats.aggregation != "ratio" else None
    return (
        _pooled_sd([(n1, s1) for n1, s1, _, _ in spreads]),
        _pooled_sd([(n0, s0) for _, _, n0, s0 in spreads]),
        mean_control,
    )


_WindowSD = (
    Annotated[float, Field(ge=0, allow_inf_nan=False)]
    | dict[str, Annotated[float, Field(ge=0, allow_inf_nan=False)]]
)


def _arm_values(
    value: float | dict[str, float] | None, arms: tuple[str, ...] | None, field: str
) -> tuple[float, ...]:
    """The numbers a planning value carries, refusing a shape the schedule's arms do not match."""
    if value is None:
        return ()
    if arms is None:
        if isinstance(value, dict):
            _invalid(
                "baseline",
                f"{field} takes one value for the treated group, not one per arm.",
                field=field,
                value=value,
            )
        return (value,)
    if not isinstance(value, dict) or set(value) != set(arms):
        _invalid(
            "baseline",
            f"{field} takes one value per treated arm, keyed by the arms of the schedule.",
            field=field,
            value=value,
        )
    return tuple(value.values())


class SwitchbackWindowBaseline(CodedModel, BaseModel):
    """Per-window planning inputs: window SDs and the windows per unit.

    ``windows_per_unit`` is required at unit grain and absent for a shared
    schedule, where the number of windows is the planned count. ``sd_treated``
    defaults to ``sd_control`` when omitted.

    A several-arm schedule (one treatment probability per arm) carries mappings
    keyed by treated arm for ``sd_control``, ``sd_treated`` and ``mean_control``,
    and no ``treatment_group``. Each arm is planned on its own pair of windows,
    named by ``arm=`` when solving.

    The SD is the spread the variance uses at each grain: at unit grain, the spread of
    window values within one unit; at shared grain, the spread of the roster-mean window
    value; for a ratio metric, the contribution linearized at the arm's ratio across units.
    A pilot's SDs (``from_pilot``) are 80% upper bounds on the pooled spread, not point estimates.
    ``from_control_windows`` plans from recorded untreated windows, with the same bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    assignment: SwitchbackAssignment
    metric: str = Field(min_length=1)
    control_group: str = Field(min_length=1)
    treatment_group: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    windows_per_unit: int | None = Field(default=None, ge=4, strict=True)
    # The pilot metric's kind, which the planned metric's kind must match. Only a several-arm
    # pilot records it, so the two-arm baseline carries none.
    metric_kind: Literal["total", "ratio"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    sd_control: _WindowSD
    sd_treated: _WindowSD = Field(default_factory=lambda data: data["sd_control"])
    # Window-weighted mean control outcome of the pilot; percent-of-control results need it.
    mean_control: float | dict[str, float] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def __repr_args__(self) -> list[tuple[str | None, object]]:
        # Several-arm fields stay out of a two-arm repr, so the two-arm repr is unchanged.
        return [
            (name, value)
            for name, value in super().__repr_args__()
            if not (value is None and name == "metric_kind")
        ]

    @model_validator(mode="after")
    def _consistent(self) -> SwitchbackWindowBaseline:
        sequence = self.assignment.sequence
        if not isinstance(sequence, BernoulliWindowOrder):
            _invalid(
                "baseline",
                "Per-window planning needs a per-window coin-flip schedule.",
                field="assignment.sequence.scheme",
                value=sequence.scheme,
                route="Use SwitchbackBaseline for this schedule.",
            )
        _check_windows_per_unit(sequence, self.windows_per_unit)
        arms = self.treated_arms
        if arms is None:
            if self.treatment_group is None:
                _invalid(
                    "baseline",
                    "A two-arm baseline names its treated group.",
                    field="treatment_group",
                )
            if self.control_group == self.treatment_group:
                _invalid(
                    "baseline",
                    "Control and treatment groups must differ.",
                    field="treatment_group",
                    value=self.treatment_group,
                )
        else:
            if self.treatment_group is not None:
                _invalid(
                    "baseline",
                    "A several-arm baseline names its treated arms in the schedule, "
                    "not in treatment_group.",
                    field="treatment_group",
                    value=self.treatment_group,
                )
            if self.control_group in arms:
                _invalid(
                    "baseline",
                    "The control group must not be one of the treated arms.",
                    field="control_group",
                    value=self.control_group,
                )
        _arm_values(self.sd_control, arms, "sd_control")
        _arm_values(self.sd_treated, arms, "sd_treated")
        for level in _arm_values(self.mean_control, arms, "mean_control"):
            if not (math.isfinite(level) and level > 0):
                _invalid(
                    "baseline",
                    "The control level must be a finite positive mean.",
                    field="mean_control",
                    value=level,
                )
        return self

    @classmethod
    def from_pilot(
        cls,
        stats: WindowContrastStats | WindowArmComparisons,
        assignment: SwitchbackAssignment,
    ) -> SwitchbackWindowBaseline:
        """Planning SDs from a pilot's window spreads, each at its 80% upper bound.

        Each arm pools its series' spreads by degrees of freedom. The spreads are the ones
        the runtime variance uses; a ratio pilot whose mean denominator across units is
        zero in an arm must be refused before this call.

        A two-arm schedule takes one contrast. A several-arm schedule takes every treated
        arm's contrast against the same control; each arm's spreads, and its ratio across
        units, come from its own pair of windows. Windows per unit and the roster are the
        pilot's whole schedule, since every unit carries all its windows, not one pair's
        kept subset.
        """
        if isinstance(stats, WindowContrastStats):
            sd_treated, sd_control, mean_control = _pilot_planning(stats)
            return cls(
                assignment=assignment,
                metric=stats.metric,
                control_group=stats.control_group,
                treatment_group=stats.treatment_group,
                windows_per_unit=None
                if stats.independence_grain == "shared_block"
                else stats.n_cycles // stats.n_units,
                sd_treated=sd_treated,
                sd_control=sd_control,
                mean_control=mean_control,
            )
        rows = tuple(row for row in stats.comparisons if isinstance(row, WindowContrastStats))
        if len(rows) != len(stats.comparisons):
            _invalid(
                "baseline",
                "Every treated arm needs an estimable window pilot to plan from.",
                field="arms",
            )
        planning = {row.treatment_group: _pilot_planning(row) for row in rows}
        levels = {arm: values[2] for arm, values in planning.items()}
        known = {arm: level for arm, level in levels.items() if level is not None}
        shared = stats.independence_grain == "shared_block"
        return cls(
            assignment=assignment,
            metric=stats.metric,
            control_group=stats.control_group,
            windows_per_unit=None if shared else stats.windows,
            metric_kind="ratio" if rows[0].aggregation == "ratio" else "total",
            sd_treated={arm: values[0] for arm, values in planning.items()},
            sd_control={arm: values[1] for arm, values in planning.items()},
            mean_control=known if len(known) == len(levels) else None,
        )

    @classmethod
    def from_control_windows(
        cls,
        *,
        assignment: SwitchbackAssignment,
        metric: str,
        control: str,
        treatment: str,
        observed: Sequence[Sequence[float]],
        denominators: Sequence[Sequence[float]] | None = None,
        windows_per_unit: int | None = None,
    ) -> SwitchbackWindowBaseline:
        """Planning SD from recorded untreated windows, at its 80% upper bound.

        ``observed`` holds the untreated window values, units by windows, after washout.
        Each unit's history is cut into consecutive stretches of ``windows_per_unit`` windows,
        the remainder dropped, and the stretches pool by degrees of freedom. A shared schedule
        cuts the roster-mean series instead. A ratio metric passes ``denominators``; each
        stretch is linearized at its ratio of totals across units, as the analysis would.
        The stretch length defaults to the recorded window count. A law with several
        treatment arms refuses; its baseline comes from a pilot.
        """
        sequence = assignment.sequence
        if not isinstance(sequence, BernoulliWindowOrder):
            _invalid(
                "baseline",
                "Recorded history plans only a per-window coin-flip schedule.",
                field="assignment.sequence.scheme",
                value=sequence.scheme,
                route="Use SwitchbackBaseline for this schedule.",
                reason="non_window_law",
            )
        if sequence.multi_arm:
            _invalid(
                "baseline",
                "Untreated history plans a coin flip with one treatment arm, not several.",
                field="assignment.sequence.probability_treated",
                route=(
                    "Run a coin-flip pilot with every arm and plan each arm from "
                    "increment.workflows.planning_baseline."
                ),
                reason="several_arm_history",
            )
        series = _recorded_series(observed, denominators)
        history = len(series[0][0])
        planned = history if windows_per_unit is None else _as_count(windows_per_unit)
        if planned is None:
            _invalid(
                "baseline",
                "windows_per_unit must be an integer.",
                field="windows_per_unit",
                value=windows_per_unit,
                reason="invalid_plan_length",
            )
        if history < planned:
            _invalid(
                "baseline",
                "The recorded history is shorter than the planned windows per unit.",
                field="observed",
                value=history,
                constraint=f"at least windows_per_unit={planned} recorded windows",
                reason="history_shorter_than_plan",
            )
        if planned < 4:
            _invalid(
                "baseline",
                "A planned series needs at least four windows.",
                field="windows_per_unit",
                value=planned,
                constraint="integer >= 4",
                reason="fewer_than_four_windows",
            )
        shared = sequence.independence_unit == "shared_block"
        if shared:
            series = [_roster_mean(series)]
        weights = [Fraction(1, len(series))] * len(series)
        pooled: list[tuple[int, Fraction]] = []
        for k in range(history // planned):
            cut = slice(k * planned, (k + 1) * planned)
            arms = [
                series_moments([False] * planned, ys[cut], None if ds is None else ds[cut]).control
                for ys, ds in series
            ]
            level = None if denominators is None else ratio_level(arms, weights)
            if level is not None and not level.denominator:
                _invalid(
                    "baseline",
                    "A stretch's denominators sum to zero across units, so its ratio is undefined.",
                    field="denominators",
                    reason="zero_denominator",
                )
            pooled.extend((planned, arm_spread(arm, level)) for arm in arms)
        return cls(
            assignment=assignment,
            metric=metric,
            control_group=control,
            treatment_group=treatment,
            windows_per_unit=None if shared else planned,
            sd_control=_pooled_sd(pooled),
        )

    @property
    def planning_grain(self) -> Literal["unit", "shared_block"]:
        sequence = self.assignment.sequence
        return "shared_block" if sequence.independence_unit == "shared_block" else "unit"

    @property
    def treated_arms(self) -> tuple[str, ...] | None:
        """The treated arms of a several-arm schedule, sorted; None for a two-arm schedule."""
        sequence = self.assignment.sequence
        if isinstance(sequence, BernoulliWindowOrder) and isinstance(
            sequence.probability_treated, dict
        ):
            return tuple(sorted(sequence.probability_treated)) if sequence.multi_arm else None
        return None


class SwitchbackWindowPowerResult(CodedModel, BaseModel):
    """Immutable per-window power result; each null carries its reason.

    ``procedure`` is the rule the plan compiles for this arm, its level already split across the
    arms.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline: SwitchbackWindowBaseline
    arm: str | None = Field(default=None, exclude_if=lambda value: value is None)
    procedure: ContrastDecisionProcedure
    n: int | None = Field(ge=1, strict=True)
    df: float | None = Field(gt=0, allow_inf_nan=False)
    delta: float | None = Field(allow_inf_nan=False)
    standard_error: float | None = Field(gt=0, allow_inf_nan=False)
    power: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    admission_probability: float | None = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    n_unavailable_reason: WindowUnavailableReason | None = None
    df_unavailable_reason: WindowUnavailableReason | None = None
    delta_unavailable_reason: WindowUnavailableReason | None = None
    standard_error_unavailable_reason: WindowUnavailableReason | None = None
    power_unavailable_reason: WindowUnavailableReason | None = None
    admission_probability_unavailable_reason: WindowUnavailableReason | None = None
    mde_relative: float | None = Field(default=None, allow_inf_nan=False)
    mde_relative_unavailable_reason: WindowUnavailableReason | None = "not_requested"
    relative_bounds_probability: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    relative_bounds_probability_unavailable_reason: WindowUnavailableReason | None = "not_requested"

    @model_validator(mode="after")
    def _consistent(self) -> SwitchbackWindowPowerResult:
        _require_null_reasons(
            self,
            {
                "n": "n_unavailable_reason",
                "df": "df_unavailable_reason",
                "delta": "delta_unavailable_reason",
                "standard_error": "standard_error_unavailable_reason",
                "power": "power_unavailable_reason",
                "admission_probability": "admission_probability_unavailable_reason",
                "mde_relative": "mde_relative_unavailable_reason",
                "relative_bounds_probability": "relative_bounds_probability_unavailable_reason",
            },
        )
        return self


def _check_procedure(
    baseline: SwitchbackWindowBaseline, procedure: ContrastDecisionProcedure
) -> None:
    if baseline.metric != procedure.metric:
        _invalid(
            "plan",
            "Use the same unadjusted metric as the baseline.",
            field="metric",
            value=procedure.metric,
        )
    if procedure.forecast_column is not None:
        _invalid(
            "plan",
            "Plan the unadjusted metric; forecast columns are not modeled.",
            field="forecast_column",
            value=procedure.forecast_column,
            route="Plan the unadjusted metric.",
        )
    if procedure.reference is not None:
        _invalid(
            "plan",
            "Plan the unadjusted metric; references are not modeled.",
            field="reference",
            value=procedure.reference,
            route="Plan the unadjusted metric.",
        )


@dataclass(frozen=True, slots=True)
class _Pair:
    """One treated arm's window pair against control, with the inputs its planning reads.

    A two-arm schedule has one pair, whose control probability is 1 - p. A several-arm
    pair admits a series on the windows of its own arm or of control.
    """

    treatment_group: str
    probability: float
    control_probability: float
    sd_treated: float
    sd_control: float
    mean_control: float | None
    several: bool

    def rule(self, windows: int) -> WindowAdmissionRule | PairWindowAdmissionRule:
        if self.several:
            return pair_window_admission_rule(windows, self.probability, self.control_probability)
        return window_admission_rule(windows, self.probability)


def _pairs(baseline: SwitchbackWindowBaseline) -> tuple[_Pair, ...]:
    """The treated pairs of a baseline: one for two arms, one per arm for several."""
    sequence = baseline.assignment.sequence
    assert isinstance(sequence, BernoulliWindowOrder)
    sd_treated = baseline.sd_treated
    sd_control = baseline.sd_control
    levels = baseline.mean_control
    arms = baseline.treated_arms
    if arms is None:
        assert baseline.treatment_group is not None
        assert isinstance(sd_treated, float) and isinstance(sd_control, float)
        p = sequence.two_arm_probability()
        return (
            _Pair(
                baseline.treatment_group,
                p,
                1 - p,
                sd_treated,
                sd_control,
                levels if isinstance(levels, float) else None,
                several=False,
            ),
        )
    probabilities = sequence.probability_treated
    assert isinstance(probabilities, dict)
    assert isinstance(sd_treated, dict) and isinstance(sd_control, dict)
    control = 1 - math.fsum(probabilities.values())
    return tuple(
        _Pair(
            arm,
            probabilities[arm],
            control,
            sd_treated[arm],
            sd_control[arm],
            levels[arm] if isinstance(levels, dict) else None,
            several=True,
        )
        for arm in arms
    )


def _select_pair(baseline: SwitchbackWindowBaseline, arm: str | None) -> _Pair:
    """The pair a planning call reads: the two-arm pair, or the several-arm pair named by arm."""
    pairs = _pairs(baseline)
    if baseline.treated_arms is None:
        if arm is not None and arm != pairs[0].treatment_group:
            _invalid(
                "arm",
                f"The baseline's treated arm is {pairs[0].treatment_group!r}, not {arm!r}.",
                field="arm",
                value=arm,
                reason="unknown_arm",
            )
        return pairs[0]
    if arm is None:
        _invalid(
            "arm",
            "A several-arm baseline plans one treated arm at a time; name the arm with arm=.",
            field="arm",
            value=None,
            reason="several_arms_need_arm",
        )
    for pair in pairs:
        if pair.treatment_group == arm:
            return pair
    _invalid(
        "arm",
        f"{arm!r} is not a treated arm of this baseline.",
        field="arm",
        value=arm,
        reason="unknown_arm",
    )


def _series_plan(
    n: int, baseline: SwitchbackWindowBaseline, pair: _Pair
) -> tuple[float, float, int]:
    """Admission probability B, mean kept series K-bar, and windows per series T.

    Unit grain has n independent series of T windows; a shared schedule is one
    series of n windows, so B = A and K-bar = 1.
    """
    shared = baseline.planning_grain == "shared_block"
    windows = n if shared else baseline.windows_per_unit
    assert windows is not None
    series = 1 if shared else n
    rule = pair.rule(windows)
    admission = -math.expm1(series * rule.log_refusal)
    if not admission > 0:
        _invalid(
            "n",
            "The admission probability underflows to zero for this design.",
            field="probability_treated",
            value=pair.probability,
            route="Use a treatment probability further from 0 and 1, or more windows per series.",
        )
    return admission, series * rule.probability / admission, windows


def _pair_variance(kept_units: float, pair: _Pair, windows: int) -> tuple[float, float | None]:
    """Variance and degrees of freedom of the arm-minus-control difference over kept series.

    With T windows per series, a = sd_arm^2 / (pT) and b = sd_control^2 / (qT), where q is
    control's window probability. V = (a + b) / N and df = N (a + b)^2 / (a^2 / (pT - 1) + b^2 / (qT - 1)).
    Returns df None when the variance is zero, so df is undefined.
    """
    p = pair.probability
    q = pair.control_probability
    a = pair.sd_treated**2 / (p * windows)
    b = pair.sd_control**2 / (q * windows)
    scale = a + b
    squares = a**2 / (p * windows - 1) + b**2 / (q * windows - 1)
    if not (scale > 0 and squares > 0):
        return 0.0, None
    return scale / kept_units, kept_units * scale**2 / squares


def _closed_form_variance(
    kept_units: float, baseline: SwitchbackWindowBaseline
) -> tuple[float, float | None]:
    """Variance and degrees of freedom of the two-arm window difference over kept series."""
    assert baseline.windows_per_unit is not None
    return _pair_variance(kept_units, _pairs(baseline)[0], baseline.windows_per_unit)


_MAX_SEARCH_COUNT = 2**20


def _grain_minimum(baseline: SwitchbackWindowBaseline) -> int:
    """Smallest count: four windows at shared grain, one unit at unit grain."""
    return 4 if baseline.planning_grain == "shared_block" else 1


# Shared by every solver except the effect solver, which reports its own percent-of-control value.
_MDE_NOT_REQUESTED: tuple[None, WindowUnavailableReason] = (None, "not_requested")


def _relative_bounds(
    n: int | None,
    admission: float | None,
    df: float | None,
    reason: WindowUnavailableReason | None,
    baseline: SwitchbackWindowBaseline,
    pair: _Pair,
    procedure: ContrastDecisionProcedure,
) -> tuple[float | None, WindowUnavailableReason | None]:
    """Admission times the noncentral-t upper tail at the control level's standardized mean.

    The standardized mean uses the kept-series control SD, sd_control over
    sqrt(K-bar q T), with q the control probability. A zero control SD gives 0.0
    when df exists; a null df stays null.
    """
    level = pair.mean_control
    if level is None:
        return None, "not_requested"
    if n is None or admission is None:
        return None, reason
    if df is None:
        return None, reason
    if pair.sd_control == 0:
        return 0.0, None
    _, kept, windows = _series_plan(n, baseline, pair)
    noncentrality = level * math.sqrt(kept * pair.control_probability * windows) / pair.sd_control
    if not math.isfinite(noncentrality):
        return None, "unrepresentable"
    two_sided = procedure.alternative == "two-sided"
    critical = t.isf(procedure.alpha / 2 if two_sided else procedure.alpha, df)
    value = admission * float(nct.sf(critical, df, noncentrality))
    if not math.isfinite(value):
        return None, "unrepresentable"
    if not 0.0 <= value <= 1.0:
        return None, "numerical_resolution"
    return value, None


def _window_result(
    baseline: SwitchbackWindowBaseline,
    procedure: ContrastDecisionProcedure,
    reason: WindowUnavailableReason | None,
    *,
    pair: _Pair,
    n: int | None,
    delta: float | None,
    admission: float | None,
    df: float | None,
    standard_error: float | None,
    power: float | None,
    mde: tuple[float | None, WindowUnavailableReason | None] = _MDE_NOT_REQUESTED,
) -> SwitchbackWindowPowerResult:
    """Keep each given value; every null field carries `reason`."""

    def tag(value: object) -> WindowUnavailableReason | None:
        return None if value is not None else reason

    bounds = _relative_bounds(n, admission, df, reason, baseline, pair, procedure)
    return SwitchbackWindowPowerResult(
        baseline=baseline,
        arm=pair.treatment_group if pair.several else None,
        procedure=procedure,
        n=n,
        delta=delta,
        admission_probability=admission,
        df=df,
        standard_error=standard_error,
        power=power,
        n_unavailable_reason=tag(n),
        delta_unavailable_reason=tag(delta),
        admission_probability_unavailable_reason=tag(admission),
        df_unavailable_reason=tag(df),
        standard_error_unavailable_reason=tag(standard_error),
        power_unavailable_reason=tag(power),
        mde_relative=mde[0],
        mde_relative_unavailable_reason=mde[1],
        relative_bounds_probability=bounds[0],
        relative_bounds_probability_unavailable_reason=bounds[1],
    )


@dataclass(frozen=True)
class _Closed:
    admission: float | None
    df: float | None
    standard_error: float | None
    power: float | None
    reason: WindowUnavailableReason | None


def _zero_variance(pair: _Pair) -> bool:
    """True when both arms have zero outcome SD, so the window difference has no variance.

    The test is the same at every count and treatment probability, so it is decided
    before the expected-window bound.
    """
    return pair.sd_treated == 0 and pair.sd_control == 0


def _closed_form(
    n: int,
    delta: float,
    baseline: SwitchbackWindowBaseline,
    procedure: ContrastDecisionProcedure,
    pair: _Pair,
) -> _Closed:
    """Closed-form values at a checked count; the caller has checked delta and procedure."""
    admission, kept, windows = _series_plan(n, baseline, pair)
    if _zero_variance(pair):
        return _Closed(admission, None, None, None, "degenerate_zero_variance")
    if pair.probability * windows < 2 or pair.control_probability * windows < 2:
        return _Closed(admission, None, None, None, "insufficient_expected_windows")
    variance, df = _pair_variance(kept, pair, windows)
    if df is None:
        # Sds so small that their squares underflow to zero also have no variance.
        return _Closed(admission, None, None, None, "degenerate_zero_variance")
    two_sided = procedure.alternative == "two-sided"
    critical = t.isf(procedure.alpha / 2 if two_sided else procedure.alpha, df)
    if two_sided:
        distance = abs(delta - procedure.null_abs)
    else:
        distance = _search_sign(procedure) * (delta - procedure.null_abs)
    standard_error = math.sqrt(variance)
    power = admission * float(norm.cdf(distance / standard_error - critical))
    return _Closed(admission, df, standard_error, power, None)


def _window_power(
    n: int,
    delta: float,
    baseline: SwitchbackWindowBaseline,
    procedure: ContrastDecisionProcedure,
    pair: _Pair,
    mde: tuple[float | None, WindowUnavailableReason | None] = _MDE_NOT_REQUESTED,
) -> SwitchbackWindowPowerResult:
    """Power at a checked count and effect; `mde` carries the percent-of-control effect."""
    closed = _closed_form(n, delta, baseline, procedure, pair)
    return _window_result(
        baseline,
        procedure,
        closed.reason,
        pair=pair,
        n=n,
        delta=delta,
        admission=closed.admission,
        df=closed.df,
        standard_error=closed.standard_error,
        power=closed.power,
        mde=mde,
    )


def switchback_window_power(
    n: int,
    delta: float,
    baseline: SwitchbackWindowBaseline,
    procedure: ContrastDecisionProcedure,
    *,
    arm: str | None = None,
) -> SwitchbackWindowPowerResult:
    """Closed-form power of a per-window switchback at n units (or n windows, shared).

    Power is B times the conditional power at the kept-series variance and df.
    When the expected windows per arm are below two, the t-reference is undefined
    and power, standard error and df are left unavailable. A several-arm baseline
    plans one treated arm per call, named by ``arm``. ``procedure`` is the compiled per-arm
    rule.
    """
    delta = _check_delta(delta)
    count = _check_window_count(n, minimum=_grain_minimum(baseline))
    _check_procedure(baseline, procedure)
    pair = _select_pair(baseline, arm)
    return _window_power(count, delta, baseline, procedure, pair)


def switchback_window_minimum_detectable_effect(
    n: int,
    baseline: SwitchbackWindowBaseline,
    procedure: ContrastDecisionProcedure,
    *,
    target_power: float,
    arm: str | None = None,
) -> SwitchbackWindowPowerResult:
    """Smallest favorable effect whose closed-form power reaches target_power at n.

    The effect sits where the normal approximation of conditional power meets
    target_power / B, with the t critical value of the kept-series df. With several
    arms and no ``arm``, every arm is solved: the first arm with no effect is reported,
    otherwise the arm whose effect lies furthest from the null.
    """
    arms = baseline.treated_arms
    if arm is None and arms is not None:
        results = [
            switchback_window_minimum_detectable_effect(
                n,
                baseline,
                procedure,
                target_power=target_power,
                arm=each,
            )
            for each in arms
        ]
        measured = [(abs(r.delta - procedure.null_abs), r) for r in results if r.delta is not None]
        if len(measured) < len(results):
            return next(r for r in results if r.delta is None)
        return max(measured, key=lambda item: item[0])[1]
    count = _check_window_count(n, minimum=_grain_minimum(baseline))
    _check_target(target_power)
    _check_procedure(baseline, procedure)
    pair = _select_pair(baseline, arm)
    closed = _closed_form(count, procedure.null_abs, baseline, procedure, pair)
    if closed.reason is not None:
        return _window_result(
            baseline,
            procedure,
            closed.reason,
            pair=pair,
            n=count,
            delta=None,
            admission=closed.admission,
            df=closed.df,
            standard_error=closed.standard_error,
            power=None,
            mde=relative_mde(pair.mean_control, None, closed.reason),
        )
    assert closed.admission is not None
    if closed.admission <= target_power:
        return _window_result(
            baseline,
            procedure,
            "unattained",
            pair=pair,
            n=count,
            delta=None,
            admission=closed.admission,
            df=closed.df,
            standard_error=closed.standard_error,
            power=None,
            mde=relative_mde(pair.mean_control, None, "unattained"),
        )
    assert closed.df is not None and closed.standard_error is not None
    two_sided = procedure.alternative == "two-sided"
    critical = t.isf(procedure.alpha / 2 if two_sided else procedure.alpha, closed.df)
    offset = critical - float(norm.isf(target_power / closed.admission))
    effect = procedure.null_abs
    if offset > 0:
        effect += _search_sign(procedure) * closed.standard_error * offset
    effect = _check_delta(effect)
    return _window_power(
        count,
        effect,
        baseline,
        procedure,
        pair,
        mde=relative_mde(pair.mean_control, effect, None),
    )


def switchback_window_required_size(
    delta: float | Mapping[str, float],
    baseline: SwitchbackWindowBaseline,
    procedure: ContrastDecisionProcedure,
    *,
    target_power: float,
    arm: str | None = None,
) -> SwitchbackWindowPowerResult:
    """Smallest count whose closed-form power at delta reaches target_power.

    Counts are searched by doubling from the grain minimum, then bisecting for the
    first count that reaches target_power. For a favorable effect power is
    nondecreasing in count. At unit grain, admission B and the expected kept units
    rise with n, so the variance falls and the t critical value falls with df. At
    shared grain, once the expected windows per arm are at least two, admission and
    df rise with T while the variance falls, so the critical value falls too. Counts
    below that bound never reach the target. Reaching the size cap returns no size,
    with reason unrepresentable. With several arms and no ``arm``, every arm is sized:
    the first arm with no size is reported, otherwise the arm needing the most units.
    """
    arms = baseline.treated_arms
    if arm is None and arms is not None:
        if isinstance(delta, Mapping):
            if set(delta) != set(arms):
                _invalid("delta", "Give one effect per treatment arm.", field="delta")
            effects = dict(delta)
        else:
            effects = dict.fromkeys(arms, delta)
        results = [
            switchback_window_required_size(
                effects[each],
                baseline,
                procedure,
                target_power=target_power,
                arm=each,
            )
            for each in arms
        ]
        sized = [(r.n, r) for r in results if r.n is not None]
        if len(sized) < len(results):
            return next(r for r in results if r.n is None)
        return max(sized, key=lambda item: item[0])[1]
    if isinstance(delta, Mapping):
        _invalid("delta", "Give one effect for the treated arm.", field="delta")
    _check_target(target_power)
    _check_procedure(baseline, procedure)
    pair = _select_pair(baseline, arm)
    shared = baseline.planning_grain == "shared_block"
    minimum = _grain_minimum(baseline)
    first = _window_power(minimum, _check_delta(delta), baseline, procedure, pair)
    assert first.delta is not None
    delta = first.delta

    def failed(reason: WindowUnavailableReason) -> SwitchbackWindowPowerResult:
        return _window_result(
            baseline,
            procedure,
            reason,
            pair=pair,
            n=None,
            delta=delta,
            admission=None,
            df=None,
            standard_error=None,
            power=None,
        )

    if first.power_unavailable_reason == "degenerate_zero_variance":
        return failed("degenerate_zero_variance")
    if procedure.alternative == "two-sided":
        favorable = delta != procedure.null_abs
    else:
        favorable = _search_sign(procedure) * (delta - procedure.null_abs) > 0
    if not favorable:
        return failed("non_favorable_effect")
    if not shared and first.power_unavailable_reason == "insufficient_expected_windows":
        return failed("insufficient_expected_windows")

    def accepts(count: int) -> bool:
        power = _closed_form(count, delta, baseline, procedure, pair).power
        return power is not None and power >= target_power

    low = high = minimum
    while not accepts(high):
        if high == _MAX_SEARCH_COUNT:
            return failed("unrepresentable")
        low, high = high + 1, min(2 * high, _MAX_SEARCH_COUNT)
    powered = bisect_first_true(low, high, accepts)
    return _window_power(powered, delta, baseline, procedure, pair)


# Inclusion-exclusion over arm subsets costs about 3**arms terms; ten arms keeps it near 6e4.
_WINDOW_DESIGN_MAX_ARMS = 10


def _design_refusal_bounds(
    windows: int, series: int, arm_probabilities: tuple[float, ...], control: float
) -> tuple[float, float]:
    """Bounds on the design refusal from each arm's pair refusal R_j.

    Arm j keeps no series with probability R_j**series, so the design refusal is at least the
    largest of these and at most their capped sum. Computed in log space.
    """
    log_refusals = np.array(
        [
            series * pair_window_admission_rule(windows, p, control).log_refusal
            for p in arm_probabilities
        ]
    )
    return math.exp(log_refusals.max()), min(1.0, math.exp(logsumexp(log_refusals)))


def window_schedule_refusal_probability(
    sequence: BernoulliWindowOrder, n: object, cycles_per_unit: object, arm: str | None = None
) -> float:
    """Probability that no series is kept under a per-window coin-flip schedule.

    Unit grain: n units, each with cycles_per_unit windows; shared grain: one series of n
    windows. A scalar law refuses by `window_admission_rule`. A per-arm mapping refuses by
    `pair_window_admission_rule` for the named arm against control, the mass left after the
    arms. With arm=None it is the design probability that some arm's pair refuses. Past
    _WINDOW_DESIGN_MAX_ARMS arms it refuses with bounds on that probability.
    """
    if sequence.independence_unit == "shared_block":
        windows = _check_window_count(n, minimum=4)
        if _as_count(cycles_per_unit) != 1:
            _invalid(
                "n",
                "Provide a cycle count of one for a shared schedule.",
                field="cycles_per_unit",
                value=cycles_per_unit,
            )
        series = 1
    else:
        windows = _check_window_count(cycles_per_unit, minimum=4, field="cycles_per_unit")
        series = _check_window_count(n, minimum=1)
    probability = sequence.probability_treated
    if isinstance(probability, dict):
        control = 1 - math.fsum(probability.values())
        if arm is None:
            if len(probability) > _WINDOW_DESIGN_MAX_ARMS:
                arm_probabilities = tuple(probability.values())
                lower, upper = _design_refusal_bounds(windows, series, arm_probabilities, control)
                _invalid(
                    "n",
                    "Refuse a design over more arms than the design refusal computes exactly.",
                    field="probability_treated",
                    value=arm_probabilities,
                    route="Name one treated arm with arm= for its pair refusal.",
                    reason="design_refusal_too_costly",
                    arms=len(probability),
                    max_arms=_WINDOW_DESIGN_MAX_ARMS,
                    lower=lower,
                    upper=upper,
                )
            return window_design_refusal_probability(
                windows, series, tuple(probability.values()), control
            )
        if arm not in probability:
            _invalid(
                "baseline",
                "Name a treated arm of the per-arm window probabilities.",
                field="arm",
                value=arm,
            )
        rule = pair_window_admission_rule(windows, probability[arm], control)
    else:
        rule = window_admission_rule(windows, sequence.two_arm_probability())
    return math.exp(series * rule.log_refusal)
