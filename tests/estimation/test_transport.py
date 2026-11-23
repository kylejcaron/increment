"""Transport uncertainty includes the independent target sample's observed mix."""

from dataclasses import replace
from math import sqrt

import pytest

from increment.errors import CodedError
from increment.estimators import (
    SourceUnit,
    TargetUnit,
    TransportDesign,
    transport_effect,
)

_DESIGN = TransportDesign("future users", "target-snapshot-v1", (("a", 0.25), ("b", 0.75)))
_TARGET = [TargetUnit(f"target-{i}", "a" if i < 25 else "b") for i in range(100)]


def _source():
    return [
        SourceUnit(f"trial-{i}", stratum, treated, value)
        for i, (stratum, treated, value) in enumerate(
            (
                ("a", False, -1.0),
                ("a", False, 1.0),
                ("a", True, 3.0),
                ("a", True, 5.0),
                ("b", False, 2.0),
                ("b", False, 2.0),
                ("b", True, 2.0),
                ("b", True, 2.0),
            )
        )
    ]


def test_both_populations_contribute_to_the_interval():
    result = transport_effect(_source()[::-1], _TARGET[::-1], design=_DESIGN)
    assert result.effect == pytest.approx(1)
    assert result.source_variance == pytest.approx(1 / 8)
    assert result.target_variance == pytest.approx(1 / 33)
    assert result.standard_error == pytest.approx(sqrt(41 / 264))
    assert result.lower == pytest.approx(0.2276074860)
    assert result.upper == pytest.approx(1.7723925140)


@pytest.mark.parametrize(
    "scenario", ["no_source_overlap", "no_assignment_support", "too_few_units"]
)
def test_distinguishes_why_a_target_stratum_cannot_be_estimated(scenario):
    design = _DESIGN
    source = _source()
    if scenario == "no_source_overlap":
        source = source[4:]
    elif scenario == "no_assignment_support":
        design = replace(_DESIGN, strata=(("a", 0.0), ("b", 0.75)))
        source = source[:2] + source[4:]
    else:
        source = source[1:]
    with pytest.raises(CodedError) as exc:
        transport_effect(source, _TARGET, design=design)
    assert exc.value.code == f"estimation.transport.{scenario}"
    assert exc.value.context["stratum"] == "a"


def test_source_and_target_cannot_share_an_observed_unit():
    source = _source()
    target = [replace(_TARGET[0], unit_id=source[0].unit_id), *_TARGET[1:]]
    with pytest.raises(CodedError) as exc:
        transport_effect(source, target, design=_DESIGN)
    assert exc.value.code == "estimation.transport.shared_unit"


def test_target_frequency_variance_uses_the_trial_effect_not_the_outcome_level():
    source = [
        replace(row, outcome=(4.0 if row.treated else 0.0) if row.stratum == "a" else 30.0)
        for row in _source()
    ]
    result = transport_effect(source, _TARGET, design=_DESIGN)
    assert result.source_variance == 0.0
    assert result.target_variance == pytest.approx(1 / 33)


def test_mixed_assignment_probabilities_in_one_stratum_are_not_silently_pooled():
    source = _source()
    source[0] = replace(source[0], treatment_probability=0.75)
    with pytest.raises(CodedError) as exc:
        transport_effect(source, _TARGET, design=_DESIGN)
    assert exc.value.code == "estimation.transport.propensity_mismatch"
    assert exc.value.context["stratum"] == "a"


def test_a_distant_control_level_does_not_erase_treatment_variation():
    source = [
        SourceUnit("c1", "a", False, 1e16),
        SourceUnit("c2", "a", False, 1e16),
        SourceUnit("t1", "a", True, 0.0),
        SourceUnit("t2", "a", True, 1.0),
    ]
    result = transport_effect(source, [TargetUnit("x", "a"), TargetUnit("y", "a")], design=_DESIGN)
    assert result.source_variance == pytest.approx(0.25)
    assert result.standard_error == pytest.approx(0.5)


def test_target_variance_does_not_underflow_before_combining_strata():
    source = [
        replace(row, outcome=1e-160 if row.stratum == "a" and row.treated else 0.0)
        for row in _source()
    ]
    target = [replace(row, stratum="a" if i < 50 else "b") for i, row in enumerate(_TARGET)]
    result = transport_effect(source, target, design=_DESIGN)
    assert result.target_variance > 0.0
    assert result.standard_error == pytest.approx(5.0251890763e-162, abs=0, rel=1e-10)


def test_neighboring_large_contrasts_keep_target_frequency_uncertainty():
    source = [
        replace(row, outcome=1e16 if row.treated else float(row.stratum == "a"))
        for row in _source()
    ]
    target = [TargetUnit("x", "a"), TargetUnit("y", "b")]
    result = transport_effect(source, target, design=_DESIGN)
    assert result.target_variance == pytest.approx(0.25)
    assert result.standard_error == pytest.approx(0.5)
    assert result.interval_unavailable_reason == "interval_endpoints_unrepresentable"


def test_identical_arm_values_do_not_change_effect_when_reordered():
    source = [
        SourceUnit("c1", "a", False, 1.0),
        SourceUnit("c2", "a", False, 1e16),
        SourceUnit("t1", "a", True, 1e16),
        SourceUnit("t2", "a", True, 1.0),
    ]
    target = [TargetUnit("x", "a"), TargetUnit("y", "a")]
    result = transport_effect(source, target, design=_DESIGN)
    assert result.effect == pytest.approx(0.0, abs=1e-12)
