import math
import re
from collections import Counter
from pathlib import Path
from typing import Literal, cast

import pytest

from increment._literals import Alternative, Role
from increment._metric_specs import MetricSpec
from increment._switchback_metric_admission import (
    MULTI_ARM_ADMISSION,
    MultiArmDesign,
    admit_multi_arm_design,
    validate_switchback_metric_admission,
)
from increment.compatibility import _conservative_divide
from increment.errors import CodedError
from increment.semantics.assignment import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
from increment.switchback import UnitCycleTApproximation, _validated_unit_cycle_references

_IDENTIFICATION = "source.frame.switchback.identification"
_REASON = "multi_arm_design_not_evaluated"
_Grain = Literal["unit_cycle", "shared_block"]


def _window() -> SwitchbackWindow:
    return SwitchbackWindow(washout_steps=0, observation_steps=1)


def _assignment(
    treated: dict[str, int], *, periods: int, grain: _Grain = "unit_cycle"
) -> SwitchbackAssignment:
    return SwitchbackAssignment(
        periods_per_cycle=periods,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
        window=_window(),
    )


def _k6_assignment() -> SwitchbackAssignment:
    return _assignment({"B": 2, "C": 2}, periods=6)


def _row(
    *,
    control_count: int,
    treatment_counts: tuple[int, ...],
    grain: str,
    alternative: str,
    alpha: float,
    min_units: int,
    min_cycles: int,
    unbounded: bool,
) -> MultiArmDesign:
    return MultiArmDesign(
        control_count=control_count,
        treatment_counts=treatment_counts,
        periods_per_cycle=control_count + sum(treatment_counts),
        grain=grain,
        alternative=alternative,
        alpha=alpha,
        min_units=min_units,
        min_cycles=min_cycles,
        unbounded=unbounded,
    )


def test_design_outside_admission_table_refuses():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=0.025,
        min_units=4,
        min_cycles=14,
        unbounded=True,
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            _k6_assignment(),
            control="A",
            units=2,
            cycles=14,
            metric_tests={"orders": ("two-sided", 0.025, "primary")},
            table=(row,),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (_IDENTIFICATION, _REASON)
    assert caught.value.context["metric"] == "orders"
    assert caught.value.context["nearest_admitted"] == row


def test_design_inside_admission_table_is_admitted():
    row = MULTI_ARM_ADMISSION[0]
    treated = {f"T{i}": n for i, n in enumerate(row.treatment_counts)}
    admit_multi_arm_design(
        _assignment(treated, periods=row.periods_per_cycle, grain=cast(_Grain, row.grain)),
        control="A",
        units=row.min_units,
        cycles=row.min_cycles,
        metric_tests={"orders": (cast(Alternative, row.alternative), row.alpha, "primary")},
    )


def test_unevaluated_alpha_refuses():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=0.05,
        min_units=4,
        min_cycles=14,
        unbounded=True,
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            _k6_assignment(),
            control="A",
            units=10,
            cycles=14,
            metric_tests={"orders": ("two-sided", 0.02, "primary")},
            table=(row,),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (_IDENTIFICATION, _REASON)


def test_one_metric_outside_table_refuses_the_call():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="greater",
        alpha=0.05,
        min_units=4,
        min_cycles=14,
        unbounded=True,
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            _k6_assignment(),
            control="A",
            units=10,
            cycles=14,
            metric_tests={
                "orders": ("greater", 0.05, "primary"),
                "latency": ("less", 0.05, "guardrail"),
            },
            table=(row,),
        )
    assert caught.value.code == _IDENTIFICATION
    assert caught.value.context["metric"] == "latency"


def test_arm_names_do_not_change_admission():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=0.025,
        min_units=4,
        min_cycles=14,
        unbounded=True,
    )
    named = _assignment({"fast": 2, "slow": 2}, periods=6)
    for assignment, control in ((named, "control"), (_k6_assignment(), "A")):
        admit_multi_arm_design(
            assignment,
            control=control,
            units=10,
            cycles=14,
            metric_tests={"orders": ("two-sided", 0.025, "primary")},
            table=(row,),
        )


def test_design_above_grid_is_admitted_when_its_anchor_passed():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=0.025,
        min_units=10,
        min_cycles=28,
        unbounded=True,
    )
    admit_multi_arm_design(
        _k6_assignment(),
        control="A",
        units=50,
        cycles=28,
        metric_tests={"orders": ("two-sided", 0.025, "primary")},
        table=(row,),
    )


def test_design_above_grid_is_refused_when_its_anchor_failed():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=0.025,
        min_units=10,
        min_cycles=28,
        unbounded=False,
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            _k6_assignment(),
            control="A",
            units=50,
            cycles=28,
            metric_tests={"orders": ("two-sided", 0.025, "primary")},
            table=(row,),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (_IDENTIFICATION, _REASON)
    assert caught.value.context["nearest_admitted"] == row


def test_one_position_per_arm_design_is_admitted_when_its_cells_passed():
    row = _row(
        control_count=1,
        treatment_counts=(1, 1),
        grain="shared_block",
        alternative="greater",
        alpha=0.05,
        min_units=4,
        min_cycles=56,
        unbounded=False,
    )
    admit_multi_arm_design(
        _assignment({"B": 1, "C": 1}, periods=3, grain="shared_block"),
        control="A",
        units=4,
        cycles=56,
        metric_tests={"orders": ("greater", _conservative_divide(0.10, 2), "primary")},
        table=(row,),
    )


def test_guardrail_is_admitted_at_its_unsplit_level():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="greater",
        alpha=0.05,
        min_units=10,
        min_cycles=28,
        unbounded=False,
    )
    admit_multi_arm_design(
        _k6_assignment(),
        control="A",
        units=10,
        cycles=28,
        metric_tests={"latency": ("greater", 0.05, "guardrail")},
        table=(row,),
    )


def test_split_primary_level_is_admitted_within_one_ulp():
    level = _conservative_divide(0.05, 6)
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=level,
        min_units=10,
        min_cycles=28,
        unbounded=False,
    )
    assert math.isclose(level, 0.05 / 6, rel_tol=1e-12)
    tests: dict[str, tuple[Alternative, float, Role]] = dict.fromkeys(
        ("orders", "visits", "basket"), ("two-sided", level, "primary")
    )
    admit_multi_arm_design(
        _k6_assignment(),
        control="A",
        units=10,
        cycles=28,
        metric_tests=tests,
        table=(row,),
    )


def test_four_primaries_refuse_on_the_count():
    table = (
        _row(
            control_count=2,
            treatment_counts=(2, 2),
            grain="unit_cycle",
            alternative="two-sided",
            alpha=0.025,
            min_units=4,
            min_cycles=14,
            unbounded=True,
        ),
    )
    level = _conservative_divide(0.20, 8)
    tests: dict[str, tuple[Alternative, float, Role]] = dict.fromkeys(
        ("orders", "visits", "basket", "sessions"), ("two-sided", level, "primary")
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            _k6_assignment(),
            control="A",
            units=10,
            cycles=28,
            metric_tests=tests,
            table=table,
        )
    assert (caught.value.code, caught.value.context["reason"]) == (_IDENTIFICATION, _REASON)


def test_ratio_metric_on_multi_arm_design_refuses():
    metric = MetricSpec(name="y", type="ratio", numerator="num", denominator="den")
    with pytest.raises(CodedError) as caught:
        validate_switchback_metric_admission(
            [metric],
            None,
            assignment=_k6_assignment(),
            treatment_arms=2,
        )
    assert caught.value.code == _IDENTIFICATION
    assert caught.value.context["metric"] == "y"


def test_references_on_multi_arm_design_refuse():
    with pytest.raises(CodedError) as caught:
        _validated_unit_cycle_references(
            {"y": UnitCycleTApproximation()},
            [MetricSpec(name="y")],
            _k6_assignment(),
            "A",
            "B",
            2,
        )
    assert caught.value.code == _IDENTIFICATION


def test_nearest_admitted_matches_alternative_and_level():
    other_alternative = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="greater",
        alpha=0.025,
        min_units=2,
        min_cycles=14,
        unbounded=True,
    )
    other_level = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=0.05,
        min_units=2,
        min_cycles=14,
        unbounded=True,
    )
    matching = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="unit_cycle",
        alternative="two-sided",
        alpha=0.025,
        min_units=4,
        min_cycles=14,
        unbounded=True,
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            _k6_assignment(),
            control="A",
            units=2,
            cycles=14,
            metric_tests={"orders": ("two-sided", 0.025, "primary")},
            table=(other_alternative, other_level, matching),
        )
    assert caught.value.context["nearest_admitted"] == matching


def test_nearest_admitted_is_none_when_no_cell_admits_a_design():
    from increment._switchback_metric_admission import MAX_UNITS

    unadmittable = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="shared_block",
        alternative="two-sided",
        alpha=0.025,
        min_units=MAX_UNITS + 1,
        min_cycles=14,
        unbounded=False,
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            _assignment({"B": 2, "C": 2}, periods=6, grain="shared_block"),
            control="A",
            units=2,
            cycles=14,
            metric_tests={"orders": ("two-sided", 0.025, "primary")},
            table=(unadmittable,),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (_IDENTIFICATION, _REASON)
    assert caught.value.context["nearest_admitted"] is None


@pytest.mark.parametrize("warehouse_forecasts", [True, False])
def test_warehouse_cuped_plan_entry_refuses_on_multi_arm_design(warehouse_forecasts):
    from types import SimpleNamespace

    from pydantic import BaseModel

    class _Covariate(BaseModel):
        name: str = "pre_orders"
        kind: str = "continuous"
        missing: str = "refuse"

    method = SimpleNamespace(
        name="cuped",
        variance_reduction="cuped",
        conversion_inference="auto",
        procedure=None,
        covariates=(_Covariate(),),
    )
    plan = SimpleNamespace(
        primaries=(SimpleNamespace(metric="orders", decision_method=method),),
        secondaries=None,
        guardrails=(),
    )
    with pytest.raises(CodedError) as caught:
        validate_switchback_metric_admission(
            [MetricSpec(name="orders", type="mean")],
            plan,
            assignment=_k6_assignment(),
            warehouse_forecasts=warehouse_forecasts,
            treatment_arms=2,
        )
    assert (caught.value.code, caught.value.context["reason"]) == (_IDENTIFICATION, _REASON)
    assert caught.value.context["metric"] == "orders"


def test_shared_block_design_stops_at_forty_units_even_when_its_anchor_passed():
    row = _row(
        control_count=2,
        treatment_counts=(2, 2),
        grain="shared_block",
        alternative="two-sided",
        alpha=0.025,
        min_units=10,
        min_cycles=28,
        unbounded=True,
    )
    assignment = _assignment({"B": 2, "C": 2}, periods=6, grain="shared_block")
    admit_multi_arm_design(
        assignment,
        control="A",
        units=40,
        cycles=28,
        metric_tests={"orders": ("two-sided", 0.025, "primary")},
        table=(row,),
    )
    with pytest.raises(CodedError) as caught:
        admit_multi_arm_design(
            assignment,
            control="A",
            units=41,
            cycles=28,
            metric_tests={"orders": ("two-sided", 0.025, "primary")},
            table=(row,),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (_IDENTIFICATION, _REASON)


_PROTOCOL = Path(__file__).resolve().parents[1] / (
    "calibration/protocols/switchback_multiple_arms.admission.md"
)
_SCHEDULE = re.compile(r"K(\d+)_A(\d+)((?:_[A-Z]\d+)*)")


def _protocol_frontier() -> Counter[MultiArmDesign]:
    """Every minimal admitted cell of the protocol's frontier table, one design per cell."""
    section = _PROTOCOL.read_text().split("## Passing but not upward-closed")[0]
    cells: Counter[MultiArmDesign] = Counter()
    for line in section.splitlines():
        if not line.startswith("| K"):
            continue
        schedule, grain, alternative, level, frontier, unbounded = (
            part.strip() for part in line.strip().strip("|").split("|")
        )
        match = _SCHEDULE.fullmatch(schedule)
        assert match is not None
        periods, control, arms = match.groups()
        base, _, divisor = level.partition("/")
        alpha = _conservative_divide(float(base), int(divisor or 1))
        for units, cycles in re.findall(r"\((\d+), (\d+)\)", frontier):
            cells[
                MultiArmDesign(
                    control_count=int(control),
                    treatment_counts=tuple(int(n) for n in re.findall(r"_[A-Z](\d+)", arms)),
                    periods_per_cycle=int(periods),
                    grain=grain,
                    alternative=alternative,
                    alpha=alpha,
                    min_units=int(units),
                    min_cycles=int(cycles),
                    unbounded=unbounded.startswith("yes"),
                )
            ] += 1
    return cells


def test_admission_table_is_the_protocol_frontier():
    assert Counter(MULTI_ARM_ADMISSION) == _protocol_frontier()
