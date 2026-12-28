"""Plan a switchback from the study's plan: power, smallest effect and size.

Each solver compiles the baseline's metric's decision rule from ``plan`` and ``metrics`` as the
analysis compiles it, then solves under that rule: a paired-mean ``SwitchbackBaseline`` with the
noncentral-t moment model, a ``SwitchbackWindowBaseline`` with the per-window closed form, and a
pilot (``SwitchbackTrajectoryBaseline`` or ``SwitchbackConversionBaseline``) by a two-stage
simulation search.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, overload

from increment.power._planning_rule import planning_procedure
from increment.power._switchback_guards import _invalid
from increment.power.switchback import (
    SwitchbackBaseline,
    SwitchbackPowerResult,
    _checked_baseline,
    _two_arm_achieved_power,
    _two_arm_minimum_detectable_effect,
    _two_arm_required_blocks_or_units,
)
from increment.power.switchback_profile_search import (
    search_minimum_detectable_effect,
    search_required_size,
)
from increment.power.switchback_profiles import (
    SwitchbackConversionBaseline,
    SwitchbackTrajectoryBaseline,
    _size_axis_refusal,
)
from increment.power.switchback_windows import (
    SwitchbackWindowBaseline,
    SwitchbackWindowPowerResult,
    switchback_window_minimum_detectable_effect,
    switchback_window_power,
    switchback_window_required_size,
)

if TYPE_CHECKING:
    from increment._metric_specs import MetricsArg
    from increment.semantics.models import AnalysisPlan, Metric

type _Metrics = MetricsArg | Sequence[Metric] | None
type _Pilot = SwitchbackTrajectoryBaseline | SwitchbackConversionBaseline

_PILOT_ROUTE = (
    "Fixing stores or cycles needs a pilot: build a SwitchbackTrajectoryBaseline or "
    "SwitchbackConversionBaseline with from_pilot, or drop units= and cycles= to size in "
    "units or blocks."
)


def _refuse_size_axis(units: int | None, cycles: int | None) -> None:
    """A baseline answered in closed form has one size axis: refuse a fixed stores or cycles."""
    if units is not None or cycles is not None:
        name = "units" if units is not None else "cycles"
        _size_axis_refusal(
            "This baseline is sized in units or blocks by its closed form; it cannot fix "
            "stores or cycles.",
            field=name,
            value=units if units is not None else cycles,
            route=_PILOT_ROUTE,
        )


def _pilot(baseline: _Pilot) -> _Pilot:
    return type(baseline).model_validate(baseline)


def _moment_baseline(baseline: object, arm: str | None) -> SwitchbackBaseline:
    """A checked paired-mean baseline; it has one treated group, so ``arm`` must be unset."""
    checked = _checked_baseline(baseline)
    if arm is not None:
        _invalid(
            "arm",
            "arm= names a treated arm of a window-law baseline; this baseline has none.",
            field="arm",
            value=arm,
            reason="not_window_law",
        )
    return checked


@overload
def switchback_achieved_power(
    n: int,
    delta: float,
    baseline: SwitchbackBaseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
) -> SwitchbackPowerResult: ...


@overload
def switchback_achieved_power(
    n: int,
    delta: float,
    baseline: SwitchbackWindowBaseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    arm: str | None = None,
) -> SwitchbackWindowPowerResult: ...


def switchback_achieved_power(
    n: int,
    delta: float,
    baseline: SwitchbackBaseline | SwitchbackWindowBaseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    arm: str | None = None,
) -> SwitchbackPowerResult | SwitchbackWindowPowerResult:
    """Power of a switchback with n units or blocks at effect delta, under the study's plan.

    ``plan`` and ``metrics`` are the future study's plan and metric declarations; the baseline's
    metric is the one planned. ``plan=None`` plans as an analysis without a plan;
    ``metrics=None`` declares the baseline's metric alone. A ``SwitchbackWindowBaseline`` plans
    with the per-window closed form at n >= 1 units (unit grain) or n >= 4 windows (shared
    grain); with several arms, name one with ``arm``.
    """
    if isinstance(baseline, SwitchbackWindowBaseline):
        procedure = planning_procedure(baseline, plan, metrics=metrics)
        return switchback_window_power(n, delta, baseline, procedure, arm=arm)
    checked = _moment_baseline(baseline, arm)
    return _two_arm_achieved_power(
        n, delta, checked, planning_procedure(checked, plan, metrics=metrics)
    )


@overload
def switchback_minimum_detectable_effect(
    n: int,
    baseline: SwitchbackBaseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
) -> SwitchbackPowerResult: ...


@overload
def switchback_minimum_detectable_effect(
    n: int,
    baseline: SwitchbackWindowBaseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
    arm: str | None = None,
) -> SwitchbackWindowPowerResult: ...


@overload
def switchback_minimum_detectable_effect(
    n: int,
    baseline: _Pilot,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
    arm: str | None = None,
    cycles: int | None = None,
) -> SwitchbackPowerResult: ...


def switchback_minimum_detectable_effect(
    n: int,
    baseline: SwitchbackBaseline | SwitchbackWindowBaseline | _Pilot,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
    arm: str | None = None,
    cycles: int | None = None,
) -> SwitchbackPowerResult | SwitchbackWindowPowerResult:
    """Smallest favorable effect a switchback with n units or blocks detects at target_power.

    ``plan``, ``metrics`` and ``arm`` are read as in ``switchback_achieved_power``. With several
    window arms and no ``arm``, every arm is solved and the arm whose effect lies furthest from
    the null is reported.

    A pilot baseline is answered by simulation: ``n`` stores (blocks on a shared schedule), each
    running ``cycles`` cycles (the pilot's by default), and with no ``arm`` the effect every
    treatment arm detects. A shared schedule, and every other baseline, refuses ``cycles`` with
    ``power.switchback.size``.
    """
    if isinstance(baseline, (SwitchbackTrajectoryBaseline, SwitchbackConversionBaseline)):
        pilot = _pilot(baseline)
        return search_minimum_detectable_effect(
            pilot,
            planning_procedure(pilot, plan, metrics=metrics),
            n=n,
            cycles=cycles,
            target_power=target_power,
            arm=arm,
        )
    _refuse_size_axis(None, cycles)
    if isinstance(baseline, SwitchbackWindowBaseline):
        return switchback_window_minimum_detectable_effect(
            n,
            baseline,
            planning_procedure(baseline, plan, metrics=metrics),
            target_power=target_power,
            arm=arm,
        )
    checked = _moment_baseline(baseline, arm)
    return _two_arm_minimum_detectable_effect(
        n, checked, planning_procedure(checked, plan, metrics=metrics), target_power=target_power
    )


@overload
def switchback_required_blocks_or_units(
    delta: float,
    baseline: SwitchbackBaseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
) -> SwitchbackPowerResult: ...


@overload
def switchback_required_blocks_or_units(
    delta: float | Mapping[str, float],
    baseline: SwitchbackWindowBaseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
    arm: str | None = None,
) -> SwitchbackWindowPowerResult: ...


@overload
def switchback_required_blocks_or_units(
    delta: float | Mapping[str, float],
    baseline: _Pilot,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
    arm: str | None = None,
    units: int | None = None,
    cycles: int | None = None,
) -> SwitchbackPowerResult: ...


def switchback_required_blocks_or_units(
    delta: float | Mapping[str, float],
    baseline: SwitchbackBaseline | SwitchbackWindowBaseline | _Pilot,
    plan: AnalysisPlan | None = None,
    *,
    metrics: _Metrics = None,
    target_power: float = 0.8,
    arm: str | None = None,
    units: int | None = None,
    cycles: int | None = None,
) -> SwitchbackPowerResult | SwitchbackWindowPowerResult:
    """Smallest number of units or blocks reaching target_power at effect delta.

    ``plan``, ``metrics`` and ``arm`` are read as in ``switchback_achieved_power``. With several
    window arms and no ``arm``, delta is one effect for every arm or one per arm, and the arm
    needing the most units is reported.

    A pilot baseline is answered by simulation. On an independent schedule ``units`` fixes the
    stores and the answer is cycles per store; ``cycles`` fixes the cycles and the answer is
    stores; with neither, each store runs the pilot's cycles. A shared schedule answers in
    blocks. With no ``arm`` every treatment arm must reach the target. Giving both, or either
    on a shared schedule or another baseline, refuses with ``power.switchback.size``.
    """
    if isinstance(baseline, (SwitchbackTrajectoryBaseline, SwitchbackConversionBaseline)):
        pilot = _pilot(baseline)
        return search_required_size(
            pilot,
            planning_procedure(pilot, plan, metrics=metrics),
            delta=delta,
            target_power=target_power,
            arm=arm,
            units=units,
            cycles=cycles,
        )
    _refuse_size_axis(units, cycles)
    if isinstance(baseline, SwitchbackWindowBaseline):
        return switchback_window_required_size(
            delta,
            baseline,
            planning_procedure(baseline, plan, metrics=metrics),
            target_power=target_power,
            arm=arm,
        )
    if isinstance(delta, Mapping):
        _invalid("delta", "Give one effect for the treated arm.", field="delta")
    checked = _moment_baseline(baseline, arm)
    return _two_arm_required_blocks_or_units(
        delta,
        checked,
        planning_procedure(checked, plan, metrics=metrics),
        target_power=target_power,
    )


__all__ = [
    "switchback_achieved_power",
    "switchback_minimum_detectable_effect",
    "switchback_required_blocks_or_units",
]
