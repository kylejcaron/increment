"""Fixed exposure and its independent replicate reference on complete panels."""

from __future__ import annotations

import json
import math
import random
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
from typing import Literal

import narwhals as nw
import polars as pl
import pytest

from increment import SwitchbackObservationSchedule, from_switchback_frame
from increment._frame_validation import _validate_switchback_schedule
from increment._study import SwitchbackObservationDesign, SwitchbackStudyEnvelope
from increment._switchback_metric_admission import (
    MULTI_ARM_ADMISSION,
    _admit_multi_arm_registration,
    _nearest_admitted,
    admit_multi_arm_design,
)
from increment.compatibility import _conservative_divide
from increment.decision import compile_contrast_procedures
from increment.decision_wire import compiled_plan_from_dict, compiled_plan_to_dict
from increment.errors import CodedError, InvalidRequestError
from increment.estimation.contrast import ContrastStats, UnavailableContrastStats
from increment.estimation.contrast_results import ContrastResult
from increment.estimation.decision_types import ContrastDecisionProcedure, PValueEvidence
from increment.estimation.results import contrast_p_value, contrast_rejection_side
from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
from increment.frame import MetricSpec
from increment.kernel.experiment import Experiment
from increment.plan import compile_decision_plan
from increment.semantics.assignment import SwitchbackCalendar
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan, ExperimentMetric, MeanMetric, MethodSpec
from increment.semantics.unit_cycle import UnitCycleTApproximation
from increment.switchback import _single_treatment, _switchback_groups
from increment.workflows import assignment_diagnostic
from tests.analysis_factory import bound_source, contrast_rows, view_readout


def _assignment(k, m, grain):
    return SwitchbackAssignment(
        periods_per_cycle=k,
        sequence=FixedCountOrder(treated_periods=m, independence_unit=grain),
        window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
    )


def _build(rows, assignment, *, metrics=None):
    k, m = assignment.periods_per_cycle, assignment.sequence.treated_periods
    return from_switchback_frame(
        pl.DataFrame(rows).reverse(),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"response": "mean"} if metrics is None else metrics,
        identification=Randomized(control_group="A", allocation={"A": (k - m) / k, "B": m / k}),
        assignment=assignment,
    )


def _weighted_panel(k, m, grain):
    # Enumerate the law independently; do not estimate probabilities from realized draws.
    support = tuple(combinations(range(k), m))
    pi = [mean(p in seq for seq in support) for p in range(k)]
    cycles = k + 1  # repeat one order; equality of realized frequencies is not required
    units = ("zone2", "Zone3", "zone10")
    rows, by_draw = [], {}
    for i, unit in enumerate(units):
        for c in range(cycles):
            draw = support[(c + (i if grain == "unit_cycle" else 0)) % k]
            weighted = []
            for p in range(k):
                treated = p in draw
                for s in range(4):
                    y = 1000 * (s < 2) + (1 + p) ** 2 + (2 + i * p + c) * treated + s
                    rows.append(
                        {
                            "u": unit,
                            "c": c,
                            "p": p,
                            "s": s,
                            "arm": "B" if treated else "A",
                            "response": y,
                        }
                    )
                    if s >= 2:
                        weighted.append(y / pi[p] if treated else -y / (1 - pi[p]))
            by_draw[unit, c] = math.fsum(weighted) / k
    replicates = (
        [mean(by_draw[u, c] for c in range(cycles)) for u in units]
        if grain == "unit_cycle"
        else [mean(by_draw[u, c] for u in units) for c in range(cycles)]
    )
    return rows, replicates


@pytest.mark.parametrize(("k", "m", "grain"), [(10, 1, "unit_cycle"), (5, 4, "shared_block")])
def test_fixed_count_reference_over_complete_independent_replicates(k, m, grain):
    rows, replicates = _weighted_panel(k, m, grain)
    assignment = _assignment(k, m, grain)
    experiment, reader = _build(rows, assignment)
    results = contrast_rows(view_readout(experiment, reader))
    (result,) = results
    assert result.estimate is not None
    assert result.estimate.value == pytest.approx(mean(replicates))
    assert result.standard_error == pytest.approx(stdev(replicates) / math.sqrt(len(replicates)))
    assert result.dof == len(replicates) - 1
    assert result.reference == ("block_t" if grain == "shared_block" else "unit_t_approximation")
    assert ContrastResult.model_validate_json(result.model_dump_json()) == result
    for value in (result, assignment_diagnostic(experiment, reader)):
        assert (value.randomization_law, value.independence_grain) == ("fixed_count", grain)
        assert (value.periods_per_cycle, value.treated_periods, value.treatment_probability) == (
            k,
            m,
            m / k,
        )
        assert value.probability_ct is value.ct_cycles is value.tc_cycles is None
    frame = results.to_frame(backend="polars")
    assert isinstance(frame, pl.DataFrame)
    assert frame["treated_periods"].to_list() == [m]
    if grain == "shared_block":
        duplicate = [{**row, "u": "copy:" + row["u"]} for row in reversed(rows)]
        clone, reader = _build(duplicate + rows, assignment)
        (repeated,) = contrast_rows(view_readout(clone, reader))
        assert repeated.estimate == result.estimate
        assert repeated.standard_error == result.standard_error
        assert repeated.dof == result.dof


@pytest.mark.parametrize(
    ("orders", "reason"),
    [
        ((("TCC", "CTC"), ("TCC", "CTC")), "missing_position_support"),
        ((("TCC", "CTC"), ("CTC", "CCT")), "shared_block_order_mismatch"),
        ((("TCC", "CTC"), ("TCC", "CTT")), "invalid_period_assignment"),
    ],
)
def test_fixed_count_refuses_unidentified_or_wrong_shared_schedule(orders, reason):
    rows = [
        {"u": str(u), "c": c, "p": p, "s": s, "arm": "B" if letter == "T" else "A", "response": s}
        for u, cycles in enumerate(orders)
        for c, order in enumerate(cycles)
        for p, letter in enumerate(order)
        for s in range(4)
    ]
    with pytest.raises(InvalidRequestError) as caught:
        _build(rows, _assignment(3, 1, "shared_block"))
    assert caught.value.code == "source.frame.switchback.schedule"
    assert caught.value.context["reason"] == reason


def test_fixed_count_requires_interior_count_and_distinct_multi_period_law():
    for k, m in ((3, 3), (3, 4), (2, 1)):
        with pytest.raises(InvalidRequestError) as caught:
            _assignment(k, m, "unit_cycle")
        assert caught.value.code == "definition.assignment.fixed_count"


def test_unequal_allocation_refusal_states_the_expected_weights():
    allocation = {"control": 0.4285714286, "treatment": 0.5714285714}
    with pytest.raises(InvalidRequestError) as caught:
        from_switchback_frame(
            pl.DataFrame(
                {"u": ["a"], "c": [0], "p": [0], "s": [0], "arm": ["control"], "response": [1]}
            ),
            unit="u",
            cycle="c",
            period="p",
            step="s",
            group="arm",
            metrics={"response": "mean"},
            assignment=_assignment(7, 4, "shared_block"),
            identification=Randomized(control_group="control", allocation=allocation),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "unequal_allocation"
    assert caught.value.context["allocation"] == allocation
    assert caught.value.context["control_group"] == "control"
    assert caught.value.context["treatment_group"] == "treatment"
    assert isinstance(caught.value.context["expected_control_weight"], float)
    assert isinstance(caught.value.context["expected_treatment_weight"], float)
    assert caught.value.context["expected_control_weight"] == pytest.approx(3 / 7, rel=1e-15)
    assert caught.value.context["expected_treatment_weight"] == pytest.approx(4 / 7, rel=1e-15)


def test_nonuniform_position_probabilities_do_not_identify_the_fixed_count_contrast():
    null_outcomes = (1, 0, 0)
    deltas = [y - Fraction(sum(null_outcomes) - y, 2) for y in null_outcomes]
    nonuniform = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4))
    assert mean(deltas) == 0
    assert sum(p * d for p, d in zip(nonuniform, deltas, strict=True)) == Fraction(1, 4)
    for slots, expectation in (((0, 1, 2), 0), ((0, 0, 1, 2), Fraction(1, 4))):
        # Give each possible order its probability mass as a fraction of roster members.
        # All positions see both arms, so the example tests weighting, not admission.
        rows = [
            {
                "u": str(u),
                "c": 0,
                "p": p,
                "s": s,
                "arm": "B" if slot == p else "A",
                "response": null_outcomes[p] if s == 2 else 0,
            }
            for u, slot in enumerate(slots)
            for p in range(3)
            for s in range(4)
        ]
        experiment, reader = _build(rows, _assignment(3, 1, "unit_cycle"))
        (row,) = contrast_rows(view_readout(experiment, reader))
        assert row.estimate is not None
        assert row.estimate.value == expectation
    with pytest.raises(InvalidRequestError) as caught:
        FixedCountOrder.model_validate(
            {
                "treated_periods": 1,
                "independence_unit": "unit_cycle",
                "position_probabilities": nonuniform,
            }
        )
    assert caught.value.code == "model.field.unknown"
    assert caught.value.context["field"] == "position_probabilities"


def test_fixed_count_preserves_small_contrasts_between_large_integer_totals():
    rows = [
        {
            "u": f"unit-{u}",
            "c": 0,
            "p": p,
            "s": s,
            "arm": "B" if p == u else "A",
            "response": 2**55 + ((u + 1) if s == 2 and p == u else 0),
        }
        for u in range(3)
        for p in range(3)
        for s in range(4)
    ]
    experiment, reader = _build(rows, _assignment(3, 1, "unit_cycle"))
    (result,) = contrast_rows(view_readout(experiment, reader))
    assert result.estimate is not None
    assert result.estimate.value == 2
    assert result.standard_error == pytest.approx(1 / math.sqrt(3))


@pytest.mark.parametrize(
    ("grain", "offsets", "mean_offset", "ratio"),
    [
        ("shared_block", (-1, 0, 1), 0, False),
        ("unit_cycle", (1, 0, -1), 0, False),
        ("shared_block", (4, 3, 2), 3, False),
        ("shared_block", (4, 3, 2), 3, True),
    ],
)
def test_sub_ulp_replicate_differences_retain_the_null_test(grain, offsets, mean_offset, ratio):
    from scipy.stats import t

    from increment.estimation.contrast import estimate_contrast
    from increment.frame import MetricSpec

    d = 2**55
    rows = [
        {
            "u": f"unit-{i}" if grain == "unit_cycle" else "one",
            "c": 0 if grain == "unit_cycle" else i,
            "p": p,
            "s": s,
            "arm": "B" if p == i else "A",
            "response": d + offset if s == 2 and p == i else 0,
            "denominator": int(s == 2),
        }
        for i, offset in enumerate(offsets)
        for p in range(3)
        for s in range(4)
    ]
    metrics = (
        [MetricSpec(name="response", type="ratio", numerator="response", denominator="denominator")]
        if ratio
        else None
    )
    _, reader = _build(rows, _assignment(3, 1, grain), metrics=metrics)
    source = bound_source(reader)
    computed = estimate_contrast(
        source.contrast_stats(source.metrics[0]),
        ContrastDecisionProcedure(
            reference=UnitCycleTApproximation() if grain == "unit_cycle" else None,
            metric="response",
            role="primary",
            alternative="two-sided",
            null_abs=d,
            alpha=0.05,
        ),
    )

    # All three integers round to d, but M2 = (-1)**2 + 0**2 + 1**2.
    (result,) = computed.results
    assert result.standard_error == pytest.approx(1 / math.sqrt(3))
    assert result.estimate is not None and result.estimate.value == d
    assert result.estimate.lb == (d if mean_offset else math.nextafter(d, -math.inf))
    assert result.estimate.ub == math.nextafter(d, math.inf)
    expected_p = 2 * t.sf(mean_offset * math.sqrt(3), 2)
    (evidence,) = computed.evidence.values()
    assert isinstance(evidence, PValueEvidence) and evidence.p_value == pytest.approx(expected_p)
    restored = ContrastResult.model_validate_json(result.model_dump_json())
    assert contrast_p_value(restored) == pytest.approx(expected_p)
    assert contrast_rejection_side(restored) == ("greater" if mean_offset else None)


def test_fixed_count_ledger_keeps_all_assigned_cells_without_a_paired_order_test():
    from increment.estimation.assignment_integrity import assignment_integrity
    from increment.evidence import (
        AssignmentEvidence,
        AssignmentRequest,
        evidence_provider,
        request_evidence,
    )
    from tests.analysis_factory import held_source

    assignment = _assignment(3, 1, "shared_block")
    rows = [
        {"u": u, "c": c, "p": p, "s": s, "arm": "B" if c == p else "A", "response": p}
        for u in ("z", "a")
        for c in range(3)
        for p in range(3)
        for s in range(4)
    ]
    _, reader = _build(rows, assignment)
    ledger = request_evidence(
        evidence_provider(held_source(reader)),
        AssignmentRequest(experiment="frame", all_periods=True),
    )
    assert isinstance(ledger, AssignmentEvidence)
    assert dict(ledger.probabilities) == {"A": 2 / 3, "B": 1 / 3}
    assert set(ledger.arm_counts) == {
        (1, f"{c}:period={p}", "B" if c == p else "A", 2) for c in range(3) for p in range(3)
    }
    assert dict(ledger.order_draws) == {"block:0": "tcc", "block:1": "ctc", "block:2": "cct"}
    integrity = assignment_integrity(assignment, None, order_draws=ledger.order_draws)
    assert integrity.status == "not_applicable"
    assert integrity.randomization_grain == "shared_block"
    assert integrity.context["order_draws"] == 3
    assert integrity.expected is None


def test_fixed_count_unrepresentable_contrast_refuses_after_exact_reduction():
    assignment = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=3, carryover_order=0),
    )
    rows, _ = _weighted_panel(5, 4, "shared_block")
    rows = [
        {**row, "response": 1e308 if row["arm"] == "B" else 0.0} for row in rows if row["s"] < 3
    ]
    with pytest.raises(InvalidRequestError) as caught:
        _build(rows, assignment)
    assert caught.value.code == "source.frame.switchback.numeric"
    assert caught.value.context["reason"] == "centered_contrast_reduction_overflow"


def _arm_assignment(k, treated):
    return SwitchbackAssignment(
        periods_per_cycle=k,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
    )


def test_multi_arm_allocation_weights_must_match_counts():
    with pytest.raises(InvalidRequestError) as caught:
        _switchback_groups(
            Randomized(control_group="A", allocation={"A": 0.5, "B": 0.25, "C": 0.25}),
            _arm_assignment(6, {"B": 2, "C": 2}),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "unequal_allocation"
    assert caught.value.context["expected_weights"] == {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}


def test_multi_arm_allocation_within_one_ulp_is_accepted():
    nudged = math.nextafter(1 / 3, 1.0)
    control, treatments = _switchback_groups(
        Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": nudged}),
        _arm_assignment(6, {"B": 2, "C": 2}),
    )
    assert (control, treatments) == ("A", ("B", "C"))


def test_multi_arm_allocation_two_ulps_off_is_refused():
    drift = math.nextafter(math.nextafter(1 / 3, 1.0), 1.0) - 1 / 3
    with pytest.raises(InvalidRequestError) as caught:
        _switchback_groups(
            Randomized(
                control_group="A",
                allocation={"A": 1 / 3 + drift, "B": 1 / 3, "C": 1 / 3 - drift},
            ),
            _arm_assignment(6, {"B": 2, "C": 2}),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "unequal_allocation"


def test_control_in_per_arm_counts_refuses_before_allocation_checks():
    with pytest.raises(InvalidRequestError) as caught:
        _switchback_groups(
            Randomized(control_group="A", allocation={"A": 0.5, "B": 0.4}),
            _arm_assignment(6, {"A": 1, "B": 2}),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


def test_mapping_keys_must_equal_non_control_arms():
    with pytest.raises(InvalidRequestError) as caught:
        _switchback_groups(
            Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "D": 1 / 3}),
            _arm_assignment(6, {"B": 2, "C": 2}),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


def test_per_arm_schedule_draw_refuses_without_a_schedule_draw():
    from increment._frame_switchback_schedule import draw_switchback_schedule

    with pytest.raises(InvalidRequestError) as caught:
        draw_switchback_schedule(
            _arm_assignment(6, {"B": 2, "C": 2}),
            Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}),
            units=("u1", "u2"),
            cycles=1,
            seed=1,
        )
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "no_schedule_draw"


def test_per_arm_mapping_refuses_for_a_single_named_arm():
    with pytest.raises(InvalidRequestError) as caught:
        _single_treatment(
            Randomized(control_group="A", allocation={"A": 2 / 3, "B": 1 / 3}),
            _arm_assignment(3, {"B": 1}),
            "A",
            ("B",),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


def test_per_arm_mapping_refuses_for_several_arms():
    with pytest.raises(InvalidRequestError) as caught:
        _single_treatment(
            Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}),
            _arm_assignment(3, {"B": 1, "C": 1}),
            "A",
            ("B", "C"),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


def test_scalar_fixed_count_still_routes_its_lone_treatment():
    assert (
        _single_treatment(
            Randomized(control_group="A", allocation={"A": 0.5, "B": 0.5}),
            _assignment(6, 2, "unit_cycle"),
            "A",
            ("B",),
        )
        == "B"
    )


def test_scalar_schedule_with_several_arms_refuses_on_the_frame_route():
    with pytest.raises(InvalidRequestError) as frame:
        _single_treatment(
            Randomized(control_group="A", allocation={"A": 2 / 3, "B": 1 / 6, "C": 1 / 6}),
            _assignment(6, 2, "unit_cycle"),
            "A",
            ("B", "C"),
        )
    assert frame.value.code == "source.frame.switchback.identification"
    assert frame.value.context["reason"] == "invalid_allocation"


def test_omitted_allocation_refuses_on_the_frame_route():
    with pytest.raises(InvalidRequestError) as frame:
        _switchback_groups(Randomized(control_group="A"), _assignment(6, 2, "unit_cycle"))
    assert frame.value.code == "source.frame.switchback.identification"
    assert frame.value.context["reason"] == "invalid_allocation"


def test_single_arm_per_arm_mapping_refuses_on_the_frame_route():
    frame = pl.DataFrame({"u": ["a"], "c": [0], "p": [0], "s": [0], "arm": ["A"], "response": [1]})
    with pytest.raises(InvalidRequestError) as caught:
        from_switchback_frame(
            frame,
            unit="u",
            cycle="c",
            period="p",
            step="s",
            group="arm",
            metrics={"response": "mean"},
            identification=Randomized(control_group="A", allocation={"A": 5 / 6, "B": 1 / 6}),
            assignment=_arm_assignment(6, {"B": 1}),
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


def _two_arm_experiment():
    rows = []
    for i, unit in enumerate(("a", "b", "c")):
        for c in range(3):
            treated = {(c + i) % 6, (c + i + 3) % 6}
            for p in range(6):
                for s in range(4):
                    t = p in treated
                    rows.append(
                        {
                            "u": unit,
                            "c": c,
                            "p": p,
                            "s": s,
                            "arm": "B" if t else "A",
                            "response": 1000 * (s < 2) + (1 + p) ** 2 + (2 + c) * int(t) + s,
                        }
                    )
    return _build(rows, _assignment(6, 2, "unit_cycle"))[0]


def test_two_arm_experiment_json_unchanged():
    expected = (
        Path(__file__).parent / "fixtures" / "switchback_two_arm_experiment_prechange.json"
    ).read_text(encoding="utf-8")
    # The fixture ends with the newline the end-of-file hook requires; to_json() does not.
    assert _two_arm_experiment().to_json() == expected.removesuffix("\n")


def _three_arm_design():
    return Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})


def _metric(name):
    return MeanMetric(name=name, entity="user", fact="revenue", aggregation="sum")


def _nearest_from_committed_table(grain):
    return _nearest_admitted(
        MULTI_ARM_ADMISSION,
        control_count=2,
        treatment_counts=(2, 2),
        periods_per_cycle=6,
        grain=grain,
        alternative="two-sided",
        level=0.05,
        units=2,
        cycles=28,
    )


def test_registration_refuses_unadmitted_multi_arm_design():
    study = SwitchbackStudyEnvelope(
        identification=_three_arm_design(),
        assignment=_arm_assignment(6, {"B": 2, "C": 2}),
        observation_design=SwitchbackObservationDesign(
            units=("s1", "s2"), cycles=28, complete_event_metrics=()
        ),
    )
    procedures = compile_contrast_procedures(
        None, (_metric("orders"),), path="frame/contrast", treatment_arms=("B", "C")
    )
    with pytest.raises(CodedError) as caught:
        _admit_multi_arm_registration(
            study, procedures, control="A", treatments=("B", "C"), plan=None
        )
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.identification",
        "multi_arm_design_not_evaluated",
    )
    assert caught.value.context["nearest_admitted"] == _nearest_from_committed_table("unit_cycle")


def _saved_three_arm_registration() -> str:
    payload = json.loads(
        (
            Path(__file__).parent / "fixtures" / "switchback_two_arm_experiment_prechange.json"
        ).read_text(encoding="utf-8")
    )
    design = payload["design"]
    design["identification"]["allocation"] = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    design["assignment"]["sequence"]["treated_periods"] = {"B": 2, "C": 2}
    return json.dumps(payload)


def test_saved_multi_arm_registration_loads_without_readmission(monkeypatch):
    def refuse_readmission(*args, **kwargs):
        raise AssertionError("loading a saved registration must not admit the design again")

    monkeypatch.setattr(
        "increment._switchback_metric_admission.admit_multi_arm_design", refuse_readmission
    )
    saved = Experiment.from_json(_saved_three_arm_registration())
    assert Experiment.from_json(saved.to_json()) == saved


def test_saved_multi_arm_registration_loads_after_table_narrows(monkeypatch):
    monkeypatch.setattr("increment._switchback_metric_admission.MULTI_ARM_ADMISSION", ())
    with pytest.raises(InvalidRequestError) as caught:
        admit_multi_arm_design(
            _arm_assignment(6, {"B": 2, "C": 2}),
            control="A",
            units=40,
            cycles=28,
            metric_tests={"orders": ("two-sided", 0.05, "primary")},
        )
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.identification",
        "multi_arm_design_not_evaluated",
    )
    saved = Experiment.from_json(_saved_three_arm_registration())
    assert Experiment.from_json(saved.to_json()) == saved


def _warehouse_study() -> SwitchbackStudyEnvelope:
    return SwitchbackStudyEnvelope(
        identification=_three_arm_design(),
        assignment=_arm_assignment(6, {"B": 2, "C": 2}),
        observation_design=SwitchbackObservationDesign(
            units=None, cycles=28, complete_event_metrics=()
        ),
    )


def test_registration_refuses_plan_alpha_outside_base_levels():
    plan = AnalysisPlan(alpha=0.02, alternative="greater", primary=("orders",))
    procedures = compile_contrast_procedures(
        plan, (_metric("orders"),), path="frame/contrast", treatment_arms=("B", "C")
    )
    with pytest.raises(CodedError) as caught:
        _admit_multi_arm_registration(
            _warehouse_study(), procedures, control="A", treatments=("B", "C"), plan=plan
        )
    assert caught.value.context["reason"] == "multi_arm_design_not_evaluated"
    assert caught.value.code == "source.frame.switchback.identification"


def test_registration_refuses_more_than_three_primary_metrics():
    names = ("m1", "m2", "m3", "m4")
    plan = AnalysisPlan(alpha=0.05, alternative="greater", primary=names)
    procedures = compile_contrast_procedures(
        plan,
        tuple(_metric(name) for name in names),
        path="frame/contrast",
        treatment_arms=("B", "C"),
    )
    with pytest.raises(CodedError) as caught:
        _admit_multi_arm_registration(
            _warehouse_study(), procedures, control="A", treatments=("B", "C"), plan=plan
        )
    assert caught.value.context["reason"] == "multi_arm_design_not_evaluated"
    assert caught.value.code == "source.frame.switchback.identification"


@pytest.mark.parametrize(
    "primaries", [("orders",), ("orders", "visits"), ("orders", "visits", "clicks")]
)
def test_registration_admits_one_to_three_primaries_with_a_guardrail(primaries):
    plan = AnalysisPlan(
        alpha=0.05,
        alternative="greater",
        primary=primaries,
        guardrails=(ExperimentMetric(metric="latency", margin_abs=0.02),),
    )
    procedures = compile_contrast_procedures(
        plan,
        (
            *(_metric(name) for name in primaries),
            MeanMetric(
                name="latency",
                entity="user",
                fact="revenue",
                aggregation="sum",
                preferred_direction="decrease",
            ),
        ),
        path="frame/contrast",
        treatment_arms=("B", "C"),
    )
    study = SwitchbackStudyEnvelope(
        identification=_three_arm_design(),
        assignment=_arm_assignment(6, {"B": 2, "C": 2}),
        observation_design=SwitchbackObservationDesign(
            units=tuple(f"s{i}" for i in range(40)), cycles=28, complete_event_metrics=()
        ),
    )
    _admit_multi_arm_registration(study, procedures, control="A", treatments=("B", "C"), plan=plan)


def test_primary_level_is_split_over_primaries_and_arms():
    plan = AnalysisPlan(
        alpha=0.05,
        alternative="greater",
        primary=("orders", "visits"),
        guardrails=(ExperimentMetric(metric="latency", margin_abs=0.02),),
    )
    procedures = compile_contrast_procedures(
        plan,
        (
            _metric("orders"),
            _metric("visits"),
            MeanMetric(
                name="latency",
                entity="user",
                fact="revenue",
                aggregation="sum",
                preferred_direction="decrease",
            ),
        ),
        path="frame/contrast",
        treatment_arms=("B", "C"),
    )
    assert procedures["orders"].role == procedures["visits"].role == "primary"
    assert procedures["orders"].alpha == procedures["visits"].alpha == _conservative_divide(0.05, 4)
    assert procedures["latency"].alpha == 0.05


def test_single_arm_primary_level_is_unchanged():
    plan = AnalysisPlan(alpha=0.05, alternative="greater", primary=("orders", "visits"))
    procedures = compile_contrast_procedures(
        plan, (_metric("orders"), _metric("visits")), path="frame/contrast"
    )
    assert procedures["orders"].alpha == _conservative_divide(0.05, 2)


def test_compiled_plan_carries_the_split_level_through_the_wire():
    plan = AnalysisPlan(alpha=0.05, alternative="greater", primary=("orders", "visits"))
    compiled = compile_decision_plan(
        plan,
        (_metric("orders"), _metric("visits")),
        path="frame/contrast",
        treatment_arms=("B", "C"),
    )
    restored = compiled_plan_from_dict(compiled_plan_to_dict(compiled))
    assert restored.arm_count == 2
    assert {procedure.alpha for procedure in restored.procedures.values()} == {0.0125}


class _Rejected(Exception):
    """A schedule rejection raised by the test callbacks, carrying its coded reason."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _reject(*, message, reason, **context):
    raise _Rejected(reason)


def _schedule_frame(labels_by_unit):
    rows = [
        {"unit": unit, "cycle": cycle, "period": period, "step": 0, "arm": label}
        for unit, cycles in labels_by_unit.items()
        for cycle, labels in cycles.items()
        for period, label in enumerate(labels)
    ]
    return nw.from_native(pl.DataFrame(rows))


_SCHEDULE_KEYS = ("unit", "cycle", "period", "step")


def test_multi_arm_schedule_meets_each_arm_quota():
    frame = _schedule_frame(
        {
            "u1": {0: ("A", "B", "C"), 1: ("C", "A", "B")},
            "u2": {0: ("B", "C", "A"), 1: ("A", "C", "B")},
        }
    )
    schedule = _validate_switchback_schedule(
        frame,
        keys=_SCHEDULE_KEYS,
        group="arm",
        control="A",
        treatments=("B", "C"),
        cycles=[0, 1],
        step_domain=range(1),
        periods_per_cycle=3,
        treated_periods={"B": 1, "C": 1},
        reject_missingness=_reject,
        reject_schedule=_reject,
    )
    for arm in ("B", "C"):
        assert (schedule.treated_by_arm[arm].sum(axis=2) == 1).all()
    assert schedule.treated_by_arm["B"][0, 0].tolist() == [False, True, False]
    assert schedule.treated_by_arm["C"][0, 0].tolist() == [False, False, True]


def test_multi_arm_schedule_has_no_single_treated_array():
    frame = _schedule_frame(
        {
            "u1": {0: ("A", "B", "C"), 1: ("C", "A", "B")},
            "u2": {0: ("B", "C", "A"), 1: ("A", "C", "B")},
        }
    )
    schedule = _validate_switchback_schedule(
        frame,
        keys=_SCHEDULE_KEYS,
        group="arm",
        control="A",
        treatments=("B", "C"),
        cycles=[0, 1],
        step_domain=range(1),
        periods_per_cycle=3,
        treated_periods={"B": 1, "C": 1},
        reject_missingness=_reject,
        reject_schedule=_reject,
    )
    with pytest.raises(CodedError) as caught:
        _ = schedule.treated
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "multi_arm_schedule"


def test_multi_arm_schedule_refuses_a_broken_per_arm_quota():
    frame = _schedule_frame(
        {
            "u1": {0: ("A", "B", "C"), 1: ("B", "B", "C")},
            "u2": {0: ("B", "C", "A"), 1: ("A", "C", "B")},
        }
    )
    with pytest.raises(_Rejected) as caught:
        _validate_switchback_schedule(
            frame,
            keys=_SCHEDULE_KEYS,
            group="arm",
            control="A",
            treatments=("B", "C"),
            cycles=[0, 1],
            step_domain=range(1),
            periods_per_cycle=3,
            treated_periods={"B": 1, "C": 1},
            reject_missingness=_reject,
            reject_schedule=_reject,
        )
    assert caught.value.reason == "invalid_period_assignment"


def test_multi_arm_schedule_refuses_a_third_label():
    frame = _schedule_frame(
        {
            "u1": {0: ("A", "B", "D"), 1: ("A", "B", "C")},
            "u2": {0: ("B", "C", "A"), 1: ("A", "C", "B")},
        }
    )
    with pytest.raises(_Rejected) as caught:
        _validate_switchback_schedule(
            frame,
            keys=_SCHEDULE_KEYS,
            group="arm",
            control="A",
            treatments=("B", "C"),
            cycles=[0, 1],
            step_domain=range(1),
            periods_per_cycle=3,
            treated_periods={"B": 1, "C": 1},
            reject_missingness=_reject,
            reject_schedule=_reject,
        )
    assert caught.value.reason == "third_arm"


def test_multi_arm_quota_mapping_must_name_every_treatment_arm():
    frame = _schedule_frame({"u1": {0: ("A", "B", "C")}, "u2": {0: ("B", "C", "A")}})
    with pytest.raises(CodedError) as caught:
        _validate_switchback_schedule(
            frame,
            keys=_SCHEDULE_KEYS,
            group="arm",
            control="A",
            treatments=("B", "C"),
            cycles=[0],
            step_domain=range(1),
            periods_per_cycle=3,
            treated_periods={"B": 1},
            reject_missingness=_reject,
            reject_schedule=_reject,
        )
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "per_arm_quota_arms"


def test_multi_arm_schedule_refuses_a_single_integer_quota():
    frame = _schedule_frame({"u1": {0: ("A", "B", "C")}, "u2": {0: ("B", "C", "A")}})
    with pytest.raises(CodedError) as caught:
        _validate_switchback_schedule(
            frame,
            keys=_SCHEDULE_KEYS,
            group="arm",
            control="A",
            treatments=("B", "C"),
            cycles=[0],
            step_domain=range(1),
            periods_per_cycle=3,
            treated_periods=1,
            reject_missingness=_reject,
            reject_schedule=_reject,
        )
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "per_arm_quota_required"


def test_bad_quota_is_refused_before_a_defective_frame_is_read():
    frame = _schedule_frame({"u1": {0: ("A", None, "C")}, "u2": {0: ("B", "C", "A")}})
    with pytest.raises(CodedError) as caught:
        _validate_switchback_schedule(
            frame,
            keys=_SCHEDULE_KEYS,
            group="arm",
            control="A",
            treatments=("B", "C"),
            cycles=[0],
            step_domain=range(1),
            periods_per_cycle=3,
            treated_periods={"B": 1},
            reject_missingness=_reject,
            reject_schedule=_reject,
        )
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "per_arm_quota_arms"


def test_multi_arm_pair_stats_match_hand_computation_and_two_arm_oracle():
    from increment.estimation.contrast import ContrastStats, SwitchbackArmComparisons
    from increment.frame import MetricSpec
    from increment.switchback import RetainedPeriodSummaries, _fixed_count_stats

    arms_by_cycle = (
        ("A", "A", "B", "B", "C", "C"),
        ("B", "B", "C", "C", "A", "A"),
        ("C", "C", "A", "A", "B", "B"),
    )
    units, cycles = ("u1", "u2"), (0, 1, 2)
    labels, values = [], []
    for unit_index, _unit in enumerate(units):
        for cycle, arms in zip(cycles, arms_by_cycle, strict=True):
            delta = unit_index + cycle
            labels.extend(arms)
            values.extend(
                (10 + delta) if arm == "A" else (13 + 2 * delta) if arm == "B" else (17 + 3 * delta)
                for arm in arms
            )
    summary = RetainedPeriodSummaries(
        units=units,
        cycles=cycles,
        periods_per_cycle=6,
        keys=tuple(
            (unit, cycle, period) for unit in units for cycle in cycles for period in range(6)
        ),
        arms=tuple(labels),
        control_group="A",
        treatment_group="B",
        values={"orders": values},
        window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
    )
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=summary.window,
    )
    spec = MetricSpec(name="orders", type="mean")
    result = _fixed_count_stats(assignment, (spec,), summary)["orders"]
    assert isinstance(result, SwitchbackArmComparisons)
    comparisons = result
    b, c = comparisons.comparisons
    assert isinstance(b, ContrastStats)
    assert isinstance(c, ContrastStats)
    assert (comparisons.periods_per_cycle, comparisons.treated_periods) == (
        6,
        {"B": 2, "C": 2},
    )
    assert (b.treatment_group, b.periods_per_cycle, b.treated_periods) == ("B", 4, 2)
    assert b.reference_delta == pytest.approx(4.5)
    assert (c.treatment_group, c.periods_per_cycle, c.treated_periods) == ("C", 4, 2)
    assert c.reference_delta == pytest.approx(10.0)

    def two_arm_oracle(
        treatment: str, independence_unit: Literal["unit_cycle", "shared_block"]
    ) -> ContrastStats:
        """Estimate ``treatment`` against A two-arm, from the periods that pair reads."""
        pair = [
            (label, value)
            for label, value in zip(labels, values, strict=True)
            if label in ("A", treatment)
        ]
        oracle_summary = RetainedPeriodSummaries(
            units=units,
            cycles=cycles,
            periods_per_cycle=4,
            keys=tuple(
                (unit, cycle, period) for unit in units for cycle in cycles for period in range(4)
            ),
            arms=tuple(label for label, _ in pair),
            control_group="A",
            treatment_group=treatment,
            values={"orders": [value for _, value in pair]},
            window=summary.window,
        )
        oracle_assignment = SwitchbackAssignment(
            periods_per_cycle=4,
            sequence=FixedCountOrder(treated_periods=2, independence_unit=independence_unit),
            window=summary.window,
        )
        oracle_result = _fixed_count_stats(oracle_assignment, (spec,), oracle_summary)["orders"]
        assert isinstance(oracle_result, ContrastStats)
        return oracle_result

    for stat, treatment in ((b, "B"), (c, "C")):
        oracle = two_arm_oracle(treatment, "unit_cycle")
        assert (stat.reference_delta, stat.m2_delta, stat.n_units, stat.n_cycles) == (
            oracle.reference_delta,
            oracle.m2_delta,
            oracle.n_units,
            oracle.n_cycles,
        )

    shared_assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(
            treated_periods={"B": 2, "C": 2}, independence_unit="shared_block"
        ),
        window=summary.window,
    )
    shared_result = _fixed_count_stats(shared_assignment, (spec,), summary)["orders"]
    assert isinstance(shared_result, SwitchbackArmComparisons)
    assert shared_result.draws == len(cycles)
    for treatment, shared in zip(("B", "C"), shared_result.comparisons, strict=True):
        assert isinstance(shared, ContrastStats)
        assert shared.n_blocks == len(cycles)
        shared_oracle = two_arm_oracle(treatment, "shared_block")
        assert (shared.reference_delta, shared.m2_delta, shared.n_blocks) == (
            shared_oracle.reference_delta,
            shared_oracle.m2_delta,
            shared_oracle.n_blocks,
        )


def test_multi_arm_unsupported_position_marks_only_that_comparison_unavailable():
    from increment.estimation.contrast import (
        ContrastStats,
        SwitchbackArmComparisons,
        UnavailableContrastStats,
    )
    from increment.frame import MetricSpec
    from increment.switchback import RetainedPeriodSummaries, _fixed_count_stats

    schedule = (
        ("A", "A", "B", "B", "C", "C"),
        ("C", "A", "B", "C", "B", "A"),
        ("A", "C", "C", "B", "A", "B"),
        ("C", "B", "A", "A", "B", "C"),
    )
    units, cycles = ("u1", "u2"), (0, 1, 2, 3)
    labels = tuple(arm for _unit in units for cycle in cycles for arm in schedule[cycle])
    values = [1 for _ in labels]
    window = SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1)
    summary = RetainedPeriodSummaries(
        units=units,
        cycles=cycles,
        periods_per_cycle=6,
        keys=tuple(
            (unit, cycle, period) for unit in units for cycle in cycles for period in range(6)
        ),
        arms=labels,
        control_group="A",
        treatment_group="B",
        values={"orders": values},
        window=window,
    )
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=window,
    )
    comparisons_result = _fixed_count_stats(
        assignment, (MetricSpec(name="orders", type="mean"),), summary
    )["orders"]
    assert isinstance(comparisons_result, SwitchbackArmComparisons)
    b, c = comparisons_result.comparisons
    assert isinstance(b, UnavailableContrastStats)
    assert b.failure_code == "source.frame.switchback.schedule"
    assert b.failure_context["reason"] == "missing_position_support"
    assert b.failure_context["treatment_group"] == "B"
    assert b.failure_context["positions"] == (0,)
    assert isinstance(c, ContrastStats)


def test_multi_arm_pair_is_unavailable_when_control_lacks_position_support():
    from increment.estimation.contrast import SwitchbackArmComparisons, UnavailableContrastStats
    from increment.frame import MetricSpec
    from increment.switchback import RetainedPeriodSummaries, _fixed_count_stats

    schedule = (
        ("B", "B", "A", "A", "C", "C"),
        ("C", "C", "A", "A", "B", "B"),
        ("B", "C", "A", "B", "C", "A"),
        ("C", "B", "B", "A", "C", "A"),
    )
    units, cycles = ("u1", "u2"), (0, 1, 2, 3)
    labels = tuple(arm for _unit in units for cycle in cycles for arm in schedule[cycle])
    window = SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1)
    summary = RetainedPeriodSummaries(
        units=units,
        cycles=cycles,
        periods_per_cycle=6,
        keys=tuple(
            (unit, cycle, period) for unit in units for cycle in cycles for period in range(6)
        ),
        arms=labels,
        control_group="A",
        treatment_group="B",
        values={"orders": [1 for _ in labels]},
        window=window,
    )
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=window,
    )
    result = _fixed_count_stats(assignment, (MetricSpec(name="orders", type="mean"),), summary)[
        "orders"
    ]
    assert isinstance(result, SwitchbackArmComparisons)
    b = result.comparisons[0]
    assert isinstance(b, UnavailableContrastStats)
    assert b.treatment_group == "B"
    assert b.failure_context["reason"] == "missing_position_support"
    assert b.failure_context["positions"] == (0, 1, 4)


def _three_arm_frame(
    seed, *, units=4, cycles=14, arms_per_cycle=("A", "A", "B", "B", "C", "C"), pinned_first=None
):
    rng = random.Random(seed)
    shifts = {"A": 0.0, "B": 2.0, "C": -1.0}
    rows = []
    for unit in range(units):
        for cycle in range(cycles):
            arms = list(arms_per_cycle)
            rng.shuffle(arms)
            if pinned_first is not None:
                arms = [pinned_first, *(arm for arm in arms if arm != pinned_first)]
            for period, arm in enumerate(arms):
                for step in range(4):
                    value = (
                        1000.0 * (step < 2)
                        + (1 + period) ** 2
                        + 2.0 * cycle
                        + shifts[arm]
                        + rng.gauss(0.0, 0.5)
                    )
                    rows.append(
                        {
                            "unit": f"u{unit}",
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": arm,
                            "value": value,
                        }
                    )
    return pl.DataFrame(rows)


def _run_frame(frame, assignment, allocation):
    return from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=Randomized(control_group="A", allocation=allocation),
        assignment=assignment,
    )


def _pair_only_frame(frame, treatment):
    """The control and treatment periods of each unit-cycle, renumbered 0..3: a two-arm frame."""
    return frame.filter(pl.col("group").is_in(["A", treatment])).with_columns(
        (pl.col("period").rank("dense").over(["unit", "cycle"]) - 1).alias("period")
    )


def test_three_arm_calendar_frame_with_burnout_matches_integer_columns():
    start = datetime(2026, 3, 2, 8, tzinfo=UTC)
    periods, steps = 6, 3
    window = SwitchbackWindow(washout_steps=0, observation_steps=2, burnout_steps=1)
    sequence = FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle")
    allocation = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    identification = Randomized(control_group="A", allocation=allocation)
    frame = _three_arm_frame(3, units=4, cycles=14).filter(pl.col("step") < steps)
    integer_experiment, integer_resolver = from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=identification,
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods, sequence=sequence, window=window
        ),
    )
    timestamped = frame.with_columns(
        (
            start
            + pl.duration(
                hours=pl.col("cycle") * periods * steps + pl.col("period") * steps + pl.col("step")
            )
        ).alias("at")
    ).drop("step")
    log = frame.select("unit", "cycle", "period", "group").unique()
    calendar_experiment, calendar_resolver = from_switchback_frame(
        timestamped,
        unit="unit",
        cycle="cycle",
        period="period",
        step=None,
        timestamp="at",
        group="group",
        metrics=[MetricSpec(name="value", missing="zero")],
        identification=identification,
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence=sequence,
            window=window,
            calendar=SwitchbackCalendar(start=start, step=timedelta(hours=1)),
        ),
        schedule=SwitchbackObservationSchedule(
            assignments=log,
            units=tuple(f"u{unit}" for unit in range(4)),
            cycles=14,
            complete_event_metrics=("value",),
        ),
    )
    integer = sorted(
        (r.treatment_group, r.model_dump())
        for r in view_readout(integer_experiment, integer_resolver)
    )
    calendar = sorted(
        (r.treatment_group, r.model_dump())
        for r in view_readout(calendar_experiment, calendar_resolver)
    )
    assert [pair for pair, _ in calendar] == ["B", "C"]
    assert calendar == integer


def test_three_arm_frame_reports_each_treatment_against_control():
    experiment, resolver = _run_frame(
        _three_arm_frame(3),
        _arm_assignment(6, {"B": 2, "C": 2}),
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
    )
    results = list(view_readout(experiment, resolver))
    assert sorted((r.control_group, r.treatment_group) for r in results) == [
        ("A", "B"),
        ("A", "C"),
    ]
    assert all(r.multi_arm_comparison for r in results)


def test_three_arm_pair_matches_the_two_arm_route_on_its_own_positions():
    frame = _three_arm_frame(3)
    experiment, resolver = _run_frame(
        frame, _arm_assignment(6, {"B": 2, "C": 2}), {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    )
    pairs = {r.treatment_group: r for r in view_readout(experiment, resolver)}
    for arm in ("B", "C"):
        pair = pairs[arm]
        oracle_assignment = SwitchbackAssignment(
            periods_per_cycle=4,
            sequence=FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        )
        oracle_experiment, oracle_resolver = _run_frame(
            _pair_only_frame(frame, arm), oracle_assignment, {"A": 0.5, arm: 0.5}
        )
        (oracle,) = view_readout(oracle_experiment, oracle_resolver)
        assert (pair.periods_per_cycle, pair.treated_periods) == (4, 2)
        assert pair.estimate.value == oracle.estimate.value
        assert pair.standard_error == oracle.standard_error
        assert pair.dof == oracle.dof


def test_three_arm_frame_runs_without_a_written_allocation():
    experiment, resolver = _run_frame(
        _three_arm_frame(3), _arm_assignment(6, {"B": 2, "C": 2}), None
    )
    results = list(view_readout(experiment, resolver))
    assert {r.treatment_group: r.treatment_probability for r in results} == {"B": 0.5, "C": 0.5}


_REPEATED_SCHEDULE = (
    ("A", "A", "B", "B", "C", "C"),
    ("C", "A", "B", "C", "B", "A"),
    ("A", "C", "C", "B", "A", "B"),
    ("C", "B", "A", "A", "B", "C"),
)


_SUPPORTED_SCHEDULE = (
    ("A", "A", "B", "B", "C", "C"),
    ("B", "A", "C", "C", "B", "A"),
    ("A", "C", "C", "B", "A", "B"),
    ("C", "B", "A", "A", "B", "C"),
)


def _repeated_three_arm_frame(
    schedule: tuple[tuple[str, ...], ...] = _REPEATED_SCHEDULE,
) -> pl.DataFrame:
    """Four units repeating a four-row arm schedule, so the design clears admission."""
    rng = random.Random(7)
    shifts = {"A": 0.0, "B": 2.0, "C": -1.0}
    rows = []
    for unit in range(4):
        for cycle in range(14):
            arms_per_cycle = schedule[cycle % len(schedule)]
            for period, arm in enumerate(arms_per_cycle):
                for step in range(4):
                    value = (
                        1000.0 * (step < 2)
                        + (1 + period) ** 2
                        + 2.0 * cycle
                        + shifts[arm]
                        + rng.gauss(0.0, 0.5)
                    )
                    rows.append(
                        {
                            "unit": f"u{unit}",
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": arm,
                            "value": value,
                        }
                    )
    return pl.DataFrame(rows)


def test_frame_route_keeps_a_supported_arm_pair_when_its_sibling_is_unsupported():
    experiment, resolver = _run_frame(
        _repeated_three_arm_frame(),
        _arm_assignment(6, {"B": 2, "C": 2}),
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
    )
    rows = {r.treatment_group: r for r in view_readout(experiment, resolver)}
    assert {group: row.sampling_available for group, row in rows.items()} == {"B": False, "C": True}
    assert rows["B"].sampling_reason_context["reason"] == "missing_position_support"
    assert rows["B"].sampling_reason_context["positions"] == (0,)
    assert rows["B"].sampling_reason_code == "source.frame.switchback.schedule"


# "ABBABABA" is read from both (A,B,B,AB,AB,A) and (AB,B,A,B,AB,A) under the relabelling below.
_ORDER_COLLISION_SCHEDULE = (
    ("A", "C", "C", "B", "B", "A"),
    ("B", "C", "A", "C", "B", "A"),
    ("A", "A", "B", "B", "C", "C"),
    ("C", "B", "A", "A", "B", "C"),
)


def test_multi_arm_order_draws_keep_distinct_arrangements_distinct():
    from increment.evidence import (
        AssignmentEvidence,
        AssignmentRequest,
        evidence_provider,
        request_evidence,
    )
    from tests.analysis_factory import held_source

    frame = _repeated_three_arm_frame(_ORDER_COLLISION_SCHEDULE).with_columns(
        pl.col("group").replace({"B": "AB", "C": "B"})
    )
    _, resolver = _run_frame(
        frame, _arm_assignment(6, {"AB": 2, "B": 2}), {"A": 1 / 3, "AB": 1 / 3, "B": 1 / 3}
    )
    ledger = request_evidence(
        evidence_provider(held_source(resolver)),
        AssignmentRequest(experiment="frame", all_periods=True),
    )
    assert isinstance(ledger, AssignmentEvidence)
    arrangements = (
        frame.filter(pl.col("step") == 0)
        .sort("unit", "cycle", "period")
        .group_by("unit", "cycle")
        .agg(pl.col("group"))["group"]
        .to_list()
    )
    # Two arrangements that read alike when cells are concatenated must keep separate draws.
    assert len({tuple(arrangement) for arrangement in arrangements}) == 4
    assert len({order for _, order in ledger.order_draws}) == 4


def _with_unobserved_other(frame: pl.DataFrame, period: int) -> tuple[pl.DataFrame, str]:
    """Null metric ``other`` at unit u0's cycle 3 in one period; return the frame and that arm."""
    missing = (pl.col("unit") == "u0") & (pl.col("cycle") == 3) & (pl.col("period") == period)
    arm = frame.filter(missing)["group"].unique().item()
    nulled = frame.with_columns(
        pl.when(missing).then(None).otherwise(pl.col("other")).alias("other")
    )
    return nulled, arm


def _three_arm_experiment(frame: pl.DataFrame):
    schedule = SwitchbackObservationSchedule(
        assignments=frame.select("unit", "cycle", "period", "group").unique(),
        units=tuple(f"u{unit}" for unit in range(4)),
        cycles=14,
    )
    return from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean", "other": "mean"},
        identification=Randomized(
            control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        ),
        assignment=_arm_assignment(6, {"B": 2, "C": 2}),
        schedule=schedule,
    )


def _source_metric(source, name: str):
    return next(metric for metric in source.metrics if metric.name == name)


def test_missing_response_in_one_arm_leaves_the_pair_without_it_estimable():
    complete = _repeated_three_arm_frame(_SUPPORTED_SCHEDULE).with_columns(
        pl.col("value").alias("other")
    )
    frame, arm = _with_unobserved_other(complete, period=0)
    assert arm == "C"
    _, oracle_resolver = _three_arm_experiment(complete)
    oracle = bound_source(oracle_resolver)
    oracle_ab = oracle.contrast_stats(_source_metric(oracle, "other")).comparisons[0]

    experiment, resolver = _three_arm_experiment(frame)
    source = bound_source(resolver)
    value = source.contrast_stats(_source_metric(source, "value"))
    other = source.contrast_stats(_source_metric(source, "other"))
    assert [row.treatment_group for row in other.comparisons] == ["B", "C"]
    assert all(isinstance(row, ContrastStats) for row in value.comparisons)
    # A-versus-B reads no C position, so it equals the complete-data estimate.
    ab, ac = other.comparisons
    assert isinstance(ab, ContrastStats)
    assert ab == oracle_ab
    assert isinstance(ac, UnavailableContrastStats)
    assert (ac.failure_code, ac.failure_context["reason"], ac.failure_context["arm"]) == (
        "source.frame.switchback.response_unobserved",
        "unobserved_response",
        arm,
    )
    readout = {
        row.treatment_group: row
        for row in contrast_rows(view_readout(experiment, resolver))
        if row.metric == "other"
    }
    assert readout["B"].sampling_available
    assert not readout["C"].sampling_available
    assert readout["C"].sampling_reason_code == "source.frame.switchback.response_unobserved"
    context = readout["C"].sampling_reason_context
    assert context is not None
    assert context["arm"] == arm


def test_missing_response_in_the_control_arm_makes_every_pair_unavailable():
    complete = _repeated_three_arm_frame(_SUPPORTED_SCHEDULE).with_columns(
        pl.col("value").alias("other")
    )
    frame, arm = _with_unobserved_other(complete, period=2)
    assert arm == "A"
    _, resolver = _three_arm_experiment(frame)
    source = bound_source(resolver)
    other = source.contrast_stats(_source_metric(source, "other"))
    assert [row.treatment_group for row in other.comparisons] == ["B", "C"]
    for row in other.comparisons:
        assert isinstance(row, UnavailableContrastStats)
        assert (row.failure_code, row.failure_context["reason"], row.failure_context["arm"]) == (
            "source.frame.switchback.response_unobserved",
            "unobserved_response",
            "A",
        )


def _without_other_step(frame: pl.DataFrame, period: int) -> tuple[pl.DataFrame, str]:
    """Drop unit u0's cycle-3 step-2 row, a retained step, in one period; return the frame and arm."""
    row = (
        (pl.col("unit") == "u0")
        & (pl.col("cycle") == 3)
        & (pl.col("period") == period)
        & (pl.col("step") == 2)
    )
    arm = frame.filter(row)["group"].unique().item()
    return frame.filter(~row), arm


def test_absent_response_in_one_arm_leaves_the_pair_without_it_estimable():
    complete = _repeated_three_arm_frame(_SUPPORTED_SCHEDULE).with_columns(
        pl.col("value").alias("other")
    )
    frame, arm = _without_other_step(complete, period=0)
    assert arm == "C"
    _, oracle_resolver = _three_arm_experiment(complete)
    oracle = bound_source(oracle_resolver)
    oracle_ab = oracle.contrast_stats(_source_metric(oracle, "other")).comparisons[0]

    _, resolver = _three_arm_experiment(frame)
    source = bound_source(resolver)
    other = source.contrast_stats(_source_metric(source, "other"))
    assert [row.treatment_group for row in other.comparisons] == ["B", "C"]
    ab, ac = other.comparisons
    assert ab == oracle_ab
    assert isinstance(ac, UnavailableContrastStats)
    assert ac.failure_code == "source.frame.switchback.response_unobserved"
    assert ac.failure_context["reason"] == "unobserved_response"
    assert ac.failure_context["arm"] == "C"
    assert ac.failure_context["missing_count"] == 1


def test_unobserved_responses_in_two_treatment_arms_locate_each_pair_at_its_own_arm():
    complete = _repeated_three_arm_frame(_SUPPORTED_SCHEDULE).with_columns(
        pl.col("value").alias("other")
    )
    frame, arm_c = _with_unobserved_other(complete, period=0)
    frame, arm_b = _with_unobserved_other(frame, period=1)
    assert (arm_c, arm_b) == ("C", "B")
    _, resolver = _three_arm_experiment(frame)
    source = bound_source(resolver)
    other = source.contrast_stats(_source_metric(source, "other"))
    assert [row.treatment_group for row in other.comparisons] == ["B", "C"]
    # Each pair names the unobserved arm it includes, with that arm's own count and first step.
    for row, arm, period in ((other.comparisons[0], "B", 1), (other.comparisons[1], "C", 0)):
        assert isinstance(row, UnavailableContrastStats)
        assert row.failure_context["arm"] == arm
        # The window keeps steps 2 and 3 of each four-step period, so each arm has two unobserved.
        assert row.failure_context["missing_count"] == 2
        assert row.failure_context["first_missing_key"][2] == period


def test_absent_responses_in_two_treatment_arms_locate_each_pair_at_its_own_arm():
    complete = _repeated_three_arm_frame(_SUPPORTED_SCHEDULE).with_columns(
        pl.col("value").alias("other")
    )
    frame, arm_c = _without_other_step(complete, period=0)
    frame, arm_b = _without_other_step(frame, period=1)
    assert (arm_c, arm_b) == ("C", "B")
    _, resolver = _three_arm_experiment(frame)
    source = bound_source(resolver)
    other = source.contrast_stats(_source_metric(source, "other"))
    assert [row.treatment_group for row in other.comparisons] == ["B", "C"]
    # Each pair names the arm it includes, with that arm's own missing row and period.
    for row, arm, period in ((other.comparisons[0], "B", 1), (other.comparisons[1], "C", 0)):
        assert isinstance(row, UnavailableContrastStats)
        assert row.failure_context["arm"] == arm
        assert row.failure_context["missing_count"] == 1
        assert row.failure_context["first_missing_key"][2] == period


def test_planning_baseline_refuses_a_multi_arm_frame_with_its_coded_error():
    _, resolver = _run_frame(
        _repeated_three_arm_frame(),
        _arm_assignment(6, {"B": 2, "C": 2}),
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
    )
    source = bound_source(resolver)
    with pytest.raises(InvalidRequestError) as caught:
        source.planning_baseline(source.metrics[0])
    assert caught.value.code == "power.switchback.baseline"
    assert caught.value.context["reason"] == "per_arm_counts"


_IDENTIFICATION = "source.frame.switchback.identification"
_REASON = "multi_arm_design_not_evaluated"


def _multi_arm_frame_refusal(frame=None, *, metrics=None, plan=None, references=None):
    """Bind the repeated three-arm frame with one declaration and return the coded refusal."""
    with pytest.raises(CodedError) as caught:
        from_switchback_frame(
            _repeated_three_arm_frame() if frame is None else frame,
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=metrics or {"value": "mean"},
            identification=Randomized(
                control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
            ),
            assignment=_arm_assignment(6, {"B": 2, "C": 2}),
            plan=plan,
            contrast_references=references,
        )
    return caught.value


def test_multi_arm_frame_refuses_a_ratio_metric_with_its_coded_error():
    frame = _repeated_three_arm_frame().with_columns(num=pl.col("value"), den=pl.lit(1.0))
    refusal = _multi_arm_frame_refusal(
        frame,
        metrics=[MetricSpec(name="y", type="ratio", numerator="num", denominator="den")],
    )
    assert (refusal.code, refusal.context["reason"]) == (_IDENTIFICATION, _REASON)


def test_multi_arm_frame_refuses_contrast_references_with_its_coded_error():
    refusal = _multi_arm_frame_refusal(references={"value": UnitCycleTApproximation()})
    assert (refusal.code, refusal.context["reason"]) == (_IDENTIFICATION, _REASON)


def test_multi_arm_frame_refuses_secondary_family_inference_with_its_coded_error():
    refusal = _multi_arm_frame_refusal(plan=AnalysisPlan(secondaries=["value"]))
    assert (refusal.code, refusal.context["reason"]) == (
        "source.frame.switchback.plan",
        "family_inference",
    )


def test_multi_arm_frame_refuses_plan_cuped_with_its_coded_error():
    plan = AnalysisPlan(
        primary=ExperimentMetric(
            metric="value",
            decision_method=MethodSpec(name="cuped", variance_reduction="cuped"),
        )
    )
    refusal = _multi_arm_frame_refusal(plan=plan)
    assert (refusal.code, refusal.context["reason"]) == (
        "source.frame.switchback.plan",
        "unsupported_plan_override",
    )


def test_three_arm_omitted_and_written_allocation_give_identical_experiment_json():
    frame = _three_arm_frame(3)
    assignment = _arm_assignment(6, {"B": 2, "C": 2})
    omitted, _ = _run_frame(frame, assignment, None)
    written, _ = _run_frame(frame, assignment, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    assert omitted.to_json() == written.to_json()


def test_one_position_per_arm_frame_reports_each_pair_with_one_treated_period():
    frame = _three_arm_frame(3, arms_per_cycle=("A", "B", "C"))
    experiment, resolver = _run_frame(
        frame, _arm_assignment(3, {"B": 1, "C": 1}), {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    )
    results = {r.treatment_group: r for r in view_readout(experiment, resolver)}
    assert {
        (r.treatment_group, r.periods_per_cycle, r.treated_periods, r.treatment_probability)
        for r in results.values()
    } == {("B", 2, 1, 0.5), ("C", 2, 1, 0.5)}


def test_one_position_per_arm_reference_deltas_match_hand_computation():
    from increment.estimation.contrast import ContrastStats

    # Each arm holds one position per cycle; its value is intercept + slope * (unit + cycle).
    rotations = (("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B"))
    intercept_slope = {"A": (10.0, 1.0), "B": (13.0, 2.0), "C": (17.0, 3.0)}
    units, cycles = 4, 14
    rows = []
    for unit in range(units):
        for cycle in range(cycles):
            for period, arm in enumerate(rotations[cycle % 3]):
                intercept, slope = intercept_slope[arm]
                for step in range(4):
                    rows.append(
                        {
                            "unit": f"u{unit}",
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": arm,
                            "value": intercept + slope * (unit + cycle),
                        }
                    )
    frame = pl.DataFrame(rows)
    _, resolver = _run_frame(
        frame, _arm_assignment(3, {"B": 1, "C": 1}), {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    )
    source = bound_source(resolver)
    b, c = source.contrast_stats(_source_metric(source, "value")).comparisons
    assert isinstance(b, ContrastStats)
    assert isinstance(c, ContrastStats)
    # The window keeps steps 2 and 3 of each period, and a period's value is their sum: 2 * base.
    # Each pair's unit-cycle difference is linear in d = unit + cycle: B - A = 3 + d, C - A = 7 + 2d.
    # Over units 0..3 and cycles 0..13 the mean of d is 1.5 + 6.5 = 8.
    assert b.reference_delta == pytest.approx(2 * (3 + 8))
    assert c.reference_delta == pytest.approx(2 * (7 + 2 * 8))


def test_pair_is_reported_when_a_third_arm_alone_holds_a_position():
    experiment, resolver = _run_frame(
        _three_arm_frame(3, arms_per_cycle=("A", "B", "C"), pinned_first="C"),
        _arm_assignment(3, {"B": 1, "C": 1}),
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
    )
    results = list(view_readout(experiment, resolver))
    (pair,) = (r for r in results if r.treatment_group == "B")
    assert pair.estimate is not None
    assert (pair.periods_per_cycle, pair.treated_periods, pair.treatment_probability) == (
        2,
        1,
        0.5,
    )


def test_unadmitted_three_arm_design_refuses_before_metric_values_are_read():
    frame = _three_arm_frame(3, units=2).with_columns(pl.col("value").cast(pl.Utf8))
    with pytest.raises(InvalidRequestError) as caught:
        _run_frame(
            frame, _arm_assignment(6, {"B": 2, "C": 2}), {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "multi_arm_design_not_evaluated"


def test_unadmitted_declared_three_arm_design_refuses_before_an_unreadable_frame_is_read():
    frame = _three_arm_frame(3, units=2)
    schedule = SwitchbackObservationSchedule(
        assignments=frame.select("unit", "cycle", "period", "group").unique(),
        units=("u0", "u1"),
        cycles=14,
    )
    unreadable = frame.with_columns(
        pl.when(pl.col("period") == 0)
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.col("group"))
        .alias("group")
    )
    with pytest.raises(CodedError) as caught:
        from_switchback_frame(
            unreadable,
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"value": "mean"},
            identification=Randomized(
                control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
            ),
            assignment=_arm_assignment(6, {"B": 2, "C": 2}),
            schedule=schedule,
        )
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "multi_arm_design_not_evaluated"


def test_decision_verdict_retains_the_available_arm_and_withholds_only_the_unavailable_arm():
    from increment import run

    experiment, resolver = from_switchback_frame(
        _repeated_three_arm_frame(),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=Randomized(
            control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        ),
        assignment=_arm_assignment(6, {"B": 2, "C": 2}),
        plan=AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("value",)),
    )
    try:
        result = run(experiment, resolver)
    finally:
        resolver.close()

    verdicts = {}
    for cell in result.run.cells:
        verdict = next(v for v in result.decisions.cells if v.identity_hash == cell.identity.hash())
        verdicts[cell.identity.key.treatment_group] = verdict
    assert verdicts["C"].status in {"reject", "retain"}
    assert verdicts["B"].status == "not_evaluated"
    assert verdicts["B"].reason_codes == ("source.frame.switchback.schedule",)
