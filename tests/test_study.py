from __future__ import annotations

import json
from pathlib import Path

import pytest

from increment._study import DeclaredArms, SwitchbackStudyEnvelope, declared_arms
from increment.errors import CodedError
from increment.kernel.experiment import Experiment
from increment.semantics.assignment import (
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.design import (
    AdjustmentSet,
    Encouragement,
    Observational,
    Randomized,
    UptakeSpec,
)

_ALLOCATION = {"c": 0.5, "t": 0.5}


def _randomized() -> dict[str, object]:
    return Randomized(control_group="c", allocation=_ALLOCATION).model_dump(mode="json")


def _switchback() -> dict[str, object]:
    envelope = SwitchbackStudyEnvelope(
        identification=Randomized(control_group="c", allocation=_ALLOCATION),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(),
            window=SwitchbackWindow(washout_steps=1, observation_steps=2),
        ),
    )
    return envelope.model_dump(mode="json")


@pytest.mark.parametrize(
    ("design", "expected"),
    [
        ({}, DeclaredArms(None, None)),
        (_randomized(), DeclaredArms("c", ("c", "t"))),
        (
            Encouragement(control_group="c", uptake=UptakeSpec(fact="clicked")).model_dump(
                mode="json"
            ),
            DeclaredArms("c", None),
        ),
        (
            Observational(
                control_group="c", adjustment=AdjustmentSet(covariates=("x",))
            ).model_dump(mode="json"),
            DeclaredArms("c", None),
        ),
        (_switchback(), DeclaredArms("c", ("c", "t"))),
    ],
    ids=["none", "randomized", "encouragement", "observational", "switchback"],
)
def test_declared_arms_reads_each_design_family(design, expected):
    assert declared_arms(design) == expected


def test_declared_arms_ignores_fields_it_does_not_read():
    assert declared_arms({**_randomized(), "retired_field": 1}) == DeclaredArms("c", ("c", "t"))
    assert declared_arms({"control_group": "c"}) == DeclaredArms("c", None)


@pytest.mark.parametrize(
    "design",
    [
        {"control_group": 7},
        {"control_group": ""},
        {"control_group": "c", "allocation": ["c", "t"]},
        {"control_group": "c", "allocation": {1: 0.5}},
        {"kind": "switchback", "identification": "c"},
        ("c", "t"),
        None,
    ],
    ids=[
        "int-control",
        "empty-control",
        "list-allocation",
        "int-key",
        "non-mapping-identification",
        "non-mapping-design",
        "no-design",
    ],
)
def test_declared_arms_returns_none_for_unreadable_arms(design):
    assert declared_arms(design) is None


def test_unknown_mechanism_refuses_as_experiment_from_json_does():
    with pytest.raises(CodedError) as read:
        declared_arms({"mechanism": "bandit", "control_group": "c"})

    fixture = Path(__file__).parent / "fixtures" / "definitions_experiment_reference.json"
    payload = json.loads(fixture.read_text())["experiment"]
    payload["design"]["mechanism"] = "bandit"
    with pytest.raises(CodedError) as loaded:
        Experiment.from_json(json.dumps(payload))

    assert read.value.code == loaded.value.code == "design.mechanism_unsupported"
