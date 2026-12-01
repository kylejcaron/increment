"""Shared-history declarations preserve the source mapping before acquisition."""

from datetime import UTC, datetime
from hashlib import sha256
from itertools import combinations as subsets
from pathlib import Path
from tempfile import TemporaryDirectory
from traceback import format_exception

import duckdb
import ibis
import pytest

from increment import from_definitions
from increment.artifacts import SourceSnapshotEvidence
from increment.digest import canonical_json_bytes
from increment.errors import CodedError
from increment.overlap import prepare_interactions
from increment.semantics.interaction_history import (
    InteractionArchiveRecord,
    InteractionHistory,
    InteractionTable,
    history_feed_key,
    interaction_definition_sha256,
    interaction_metric_sha256,
)
from increment.semantics.models import (
    AnalysisPlan,
    ConversionMetric,
    Definitions,
    Experiment,
    Exposure,
    Fact,
    FactSource,
    MeanMetric,
    RatioMetric,
)
from tests.query.test_interaction_history import _records, _write_shared_history

_COVERED = datetime(2025, 10, 1, tzinfo=UTC)


def _history(roles=None):
    return InteractionHistory(
        source_id="shared-assignments",
        unit_namespace="account",
        eligibility=InteractionTable(("facts", "analytics", "eligibility"), _COVERED, roles or {}),
        decisions=InteractionTable(("facts", "analytics", "decisions"), _COVERED),
        deliveries=InteractionTable(("facts", "analytics", "deliveries"), _COVERED),
        archives=InteractionTable(("facts", "analytics", "archives"), _COVERED),
    )


def test_history_mapping_does_not_change_when_the_callers_role_map_changes():
    roles = {"unit_id": "account_id"}
    history = _history(roles)
    original = history.mapping_sha256
    roles["unit_id"] = "wrong_account"
    assert history.mapping_sha256 == original
    assert history.eligibility.roles["unit_id"] == "account_id"
    with pytest.raises(TypeError):
        history.eligibility.roles["unit_id"] = "another_account"


def test_explicit_default_columns_and_implicit_columns_identify_the_same_mapping():
    assert _history().mapping_sha256 == _history({"unit_id": "unit_id"}).mapping_sha256


@pytest.mark.parametrize(
    "roles",
    [{"unknown_role": "x"}, {"unit_id": "experiment_id"}, {"unit_id": "\ud800"}],
)
def test_invalid_roles_refuse_before_a_source_is_needed(roles):
    with pytest.raises(CodedError) as error:
        _history(roles)
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.__context__ is None


def test_a_column_role_from_another_feed_is_not_an_eligibility_mapping():
    with pytest.raises(CodedError) as error:
        _history({"delivered_arm": "variant"})
    assert error.value.code == "overlap.scan.invalid"


def test_history_coverage_requires_an_aware_timestamp():
    with pytest.raises(CodedError) as error:
        InteractionTable(("facts", "analytics", "eligibility"), datetime(2025, 10, 1))
    assert error.value.code == "overlap.scan.invalid"


_START = datetime(2026, 1, 15, tzinfo=UTC)
_END = datetime(2026, 1, 22, tzinfo=UTC)
_CUTOFF = datetime(2026, 1, 23, tzinfo=UTC)


def _definitions(names=("A", "B", "C", "D"), *, one_metric=(), unsupported=()):
    metrics = (
        MeanMetric(name="spend", entity="account", fact="spend", aggregation="sum"),
        ConversionMetric(
            name="purchase", entity="account", fact="purchase", preferred_direction="decrease"
        ),
        RatioMetric(
            name="ratio",
            entity="account",
            numerator={"fact": "spend", "aggregation": "sum"},
            denominator={"fact": "purchase", "aggregation": "count"},
        ),
    )
    experiments = tuple(
        Experiment(
            name=name,
            exposure="assignment",
            unit="account",
            start=_START,
            end=datetime(2026, 1, 21, 17, tzinfo=UTC),
            control_group="off",
            allocation={"off": 0.25, "on": 0.75},
            plan=AnalysisPlan(
                alpha=0.025 if name == "B" else 0.05,
                q=0.2,
                primary="ratio" if name in unsupported else "spend",
                guardrails=(
                    ()
                    if name in (*one_metric, *unsupported)
                    else ({"metric": "purchase", "margin_abs": 0.01},)
                ),
            ),
        )
        for name in names
    )
    return Definitions(
        metrics=metrics,
        experiments=experiments,
        fact_sources=(
            FactSource(
                name="events",
                sql="SELECT * FROM main.events",
                timestamp_column="ts",
                entities=("account",),
                facts=(Fact(name="spend", column="amount"), Fact(name="purchase")),
            ),
        ),
        exposures=(Exposure(name="assignment", sql="SELECT * FROM main.assignments"),),
    )


def _external_row(name, *, day=1, **changes):
    payload = {
        "format": 1,
        "scheme": "independent_unit_bernoulli",
        "target": f"target-{name}",
        "experiment_id": name,
        "revision": "r1",
        "unit_namespace": "account",
        "off": "off",
        "on": "on",
        "off_weight": 100,
        "on_weight": 300,
        "arm_draw_id": f"draw-{name}",
        "layer": None,
        "gate_basis": "preassigned_roster",
        "admission": "both_guaranteed",
        "rule_source_id": "original-policy",
        "rule_version": "v2",
        "independence_ref": "original-independent-draw-declaration",
        **changes,
    }
    raw = canonical_json_bytes(payload)
    return {
        "target": f"target-{name}",
        "experiment_id": name,
        "revision": "r1",
        "active_from": datetime(2026, 1, day, tzinfo=UTC),
        "active_until": datetime(2026, 2, 1, tzinfo=UTC),
        "origin": "external",
        "archive_sha256": sha256(raw).hexdigest(),
        "archive_payload": raw,
    }


def _family(definitions=None, *, rows=None, combinations=(), watermarks=None, history=None):
    definitions = definitions or _definitions()
    history = history or _history()
    if rows is None:
        rows = tuple(_external_row(item.name) for item in definitions.experiments)
    records = {role: [] for role in _records()}
    records["archives"] = list(rows)
    with TemporaryDirectory() as directory:
        path, definitions_path, _ = _write_shared_history(
            Path(directory) / "history",
            rows=records,
            definitions=definitions.model_dump(mode="json"),
        )
        sealed = path.with_name("facts.duckdb")
        path.rename(sealed)
        with duckdb.connect(str(sealed)) as writer:
            writer.execute("CREATE SCHEMA analytics")
            for role in ("eligibility", "decisions", "deliveries", "archives"):
                declaration = getattr(history, role)
                columns = [item[0] for item in writer.execute(f"DESCRIBE main.{role}").fetchall()]
                aliases = dict(declaration.roles)
                projection = ", ".join(
                    '"'
                    + column.replace('"', '""')
                    + '" AS "'
                    + aliases.get(column, column).replace('"', '""')
                    + '"'
                    for column in columns
                )
                writer.execute(
                    f"CREATE TABLE analytics.{role} AS SELECT {projection} FROM main.{role}"
                )
        backend = ibis.duckdb.connect(sealed, read_only=True)
        marks = (
            {
                history_feed_key(history, role): _CUTOFF
                for role in ("eligibility", "decisions", "deliveries", "archives")
            }
            if watermarks is None
            else dict(watermarks)
        )
        marks["events"] = _CUTOFF
        experiment, reader = from_definitions(
            definitions_path,
            backend,
            experiment_name="A",
            store="none",
            source_snapshot_evidence=SourceSnapshotEvidence(_CUTOFF, marks),
        )
        try:
            attachment = prepare_interactions(
                experiment, reader, history=history, cutoff=_CUTOFF, combinations=combinations
            )
            family = attachment.value.scan.plan.configured_family
            assert family is not None
            return family
        finally:
            reader.close()
            backend.disconnect()


@pytest.mark.integration
def test_saved_hidden_recipes_and_minimum_alpha_define_the_global_pair_budget():
    family = _family()
    assert family.adjustment_family_size == 72
    assert family.alpha == 0.025
    assert [family.plan_for(name).family_size for name in "ABCD"] == [18, 18, 18, 18]
    assert all(family.plan_for(name).adjustment_size == 72 for name in "ABCD")
    assert all(family.scope_for(name).alpha == 0.025 for name in "ABCD")
    focal = next(item for item in family.experiments if item.name == "A")
    assert focal.metric_roles == (("purchase", "guardrail"), ("spend", "primary"))
    assert {metric.name for metric in focal.metrics} == {"spend", "purchase"}
    assert all(metric.role == "secondary" and metric.margin_abs == 0 for metric in focal.metrics)
    assert focal.definition_sha256 == interaction_definition_sha256(_definitions().experiments[0])
    assert {metric.definition_sha256 for metric in focal.metrics} == {
        interaction_metric_sha256(metric) for metric in _definitions().metrics[:2]
    }
    study = family.study_for(
        focal.assignment.entry.identity, family.experiments[1].assignment.entry.identity
    )
    assert study is not None
    assert (study.a.off_weight, study.a.on_weight) == (100, 300)
    assert not {"claims", "registered_at", "alpha", "frozen_at"} & type(study).model_fields.keys()


@pytest.mark.integration
def test_asymmetric_saved_metric_sets_do_not_multiply_one_focals_local_size():
    family = _family(_definitions(one_metric=("A",)))
    assert family.adjustment_family_size == 63
    assert [family.plan_for(name).family_size for name in "ABCD"] == [9, 18, 18, 18]
    assert all(family.plan_for(name).adjustment_size == 63 for name in "ABCD")


@pytest.mark.integration
def test_unsupported_only_candidate_keeps_other_focals_slots_and_named_metadata():
    family = _family(_definitions(unsupported=("D",)))
    assert family.adjustment_family_size == 54
    assert family.plan_for("A").family_size == 18
    unsupported = next(item for item in family.experiments if item.name == "D")
    assert unsupported.metrics == ()
    assert unsupported.unsupported_metrics == (("ratio", "unsupported_metric_kind"),)
    assert unsupported.metric_roles == (("ratio", "primary"),)
    assert len(family.pair_studies) == 12
    assert any(
        reason.code == "unsupported_metric_kind"
        for item in family.pair_studies
        if item.declaration.focal == unsupported.ref
        for reason in item.reasons
    )
    focal = next(item for item in family.experiments if item.name == "A")
    assert (
        family.study_for(focal.assignment.entry.identity, unsupported.assignment.entry.identity)
        is not None
    )
    with pytest.raises(CodedError) as caught:
        family.scope_for("D")
    assert caught.value.code == "overlap.scan.invalid"


@pytest.mark.integration
def test_input_order_and_display_labels_do_not_change_scientific_identity():
    definitions = _definitions()
    family = _family(definitions)
    reordered = _family(
        definitions.model_copy(
            update={
                "experiments": tuple(reversed(definitions.experiments)),
                "metrics": tuple(reversed(definitions.metrics)),
            }
        ),
        rows=tuple(_external_row(name) for name in "DCBA"),
    )
    assert family.adjustment_family_id == reordered.adjustment_family_id
    assert family.definitions_sha256 == reordered.definitions_sha256
    renamed = family.model_copy(
        update={
            "experiments": tuple(
                item.model_copy(
                    update={
                        "assignment": item.assignment.model_copy(
                            update={
                                "entry": item.assignment.entry.model_copy(
                                    update={"display_name": f"Label {index}"}
                                )
                            }
                        ),
                        "archive_entry": item.archive_entry.model_copy(
                            update={"display_name": f"Label {index}"}
                        ),
                    }
                )
                for index, item in enumerate(family.experiments)
            ),
        }
    )
    assert family.adjustment_family_id == renamed.adjustment_family_id
    assert family.plan_for("A").plan_id == renamed.plan_for("A").plan_id


@pytest.mark.integration
def test_pair_and_set_admission_bounds_are_original_and_reverse_cohorts_are_identical():
    family = _family(
        rows=tuple(
            _external_row(name, day=day) for name, day in zip("ABCD", (1, 3, 5, 7), strict=True)
        ),
        combinations=(("A", "B", "C", "D"),),
    )
    by_name = {item.name: item.assignment.entry.identity for item in family.experiments}
    studies = [family.study_for(by_name["A"], by_name[name]) for name in "BCD"]
    assert all(study is not None for study in studies)
    assert [study.entry_open.day for study in studies] == [3, 5, 7]
    assert len({study.population_id for study in studies}) == 3
    assert family.scope_for("A").entry_open.day == 3
    reverse = family.study_for(by_name["B"], by_name["A"])
    forward = studies[0]
    assert (forward.a, forward.b, forward.population_id) == (
        reverse.a,
        reverse.b,
        reverse.population_id,
    )
    joint = family.set_studies[0].study
    assert joint is not None and joint.entry_open.day == 7
    assert joint.population_id != studies[-1].population_id
    assert (joint.start, joint.end) == (_START, _END)
    changed_mapping = _family(
        rows=tuple(
            _external_row(name, day=day) for name, day in zip("ABCD", (1, 3, 5, 7), strict=True)
        ),
        history=_history({"unit_id": "account_id"}),
    )
    remapped = changed_mapping.study_for(by_name["A"], by_name["B"])
    assert remapped.eligibility_rule_sha256 != forward.eligibility_rule_sha256
    assert remapped.law.serving_barrier_id != forward.law.serving_barrier_id


@pytest.mark.integration
def test_explicit_combinations_have_a_separate_budget_not_a_pair_denominator():
    names = ("A", "B", "C", "D", "E")
    declarations = tuple(
        ("A", *others) for width in (2, 3, 4) for others in subsets(names[1:], width)
    )
    family = _family(_definitions(names), combinations=declarations)
    assert family.adjustment_family_size == 120
    assert family.plan_for("A").combination_family_size == 210
    assert len(family.set_studies) == 11
    plain = _family(_definitions(names))
    assert family.adjustment_family_id == plain.adjustment_family_id
    assert family.plan_for("A").plan_id != plain.plan_for("A").plan_id


@pytest.mark.integration
def test_unknown_history_watermark_is_not_self_certified_from_other_feeds():
    history = _history()
    marks: dict[str, datetime | None] = {
        history_feed_key(history, role): _CUTOFF
        for role in ("eligibility", "decisions", "deliveries", "archives")
    }
    marks[history_feed_key(history, "decisions")] = None
    family = _family(watermarks=marks)
    assert family.complete_through is None
    assert family.plan_for("A").roster_coverage != "complete"
    assert family.adjustment_family_size == 72


@pytest.mark.integration
def test_sdk_original_weights_protocol_and_admission_are_not_invented():
    payload = canonical_json_bytes(
        {
            "protocol": 1,
            "revision": "sdk-r1",
            "experiments": [
                {
                    "key": name,
                    "enrollment_bps": 8000 if name == "B" else 10000,
                    "arms": [{"key": "off", "weight_bps": 2500}, {"key": "on", "weight_bps": 7500}],
                }
                for name in "ABCD"
            ],
            "layers": [],
            "holdouts": [{"key": "safety", "held_out_bps": 1000, "targets": ["A", "B"]}],
        }
    )
    rows = tuple(
        {
            **_external_row(name),
            "target": name,
            "revision": "sdk-r1",
            "origin": "sdk_v1",
            "archive_payload": payload,
            "archive_sha256": sha256(payload).hexdigest(),
        }
        for name in "ABCD"
    )
    family = _family(rows=rows)
    by_name = {item.name: item for item in family.experiments}
    law = by_name["B"].assignment.law
    assert law is not None and law.admission == "joint_gate_required"
    assert (law.rule_source_id, law.rule_version) == ("increment.assignment.protocol-v1", "1")
    assert (law.factor.off_weight, law.factor.on_weight) == (2500, 7500)
    assert law.archive_sha256 == sha256(payload).hexdigest()
    assert by_name["D"].assignment.law.admission == "both_guaranteed"
    assert law.held_out_bps == 1000
    assert law.holdout_domain == by_name["A"].assignment.law.holdout_domain
    study = family.study_for(
        by_name["A"].assignment.entry.identity, by_name["B"].assignment.entry.identity
    )
    assert study.target == "jointly_eligible_and_enrolled"
    assert study.law.gate_basis == "common_entry_archived_draws"
    impossible_payload = payload.replace(b'"enrollment_bps":8000', b'"enrollment_bps":0')
    impossible_rows = tuple(
        {
            **row,
            "archive_payload": impossible_payload,
            "archive_sha256": sha256(impossible_payload).hexdigest(),
        }
        if row["experiment_id"] == "B"
        else row
        for row in rows
    )
    impossible = _family(rows=impossible_rows)
    b = impossible.experiment_for("B")
    assert b.assignment.law.admission == "joint_gate_impossible"
    assert impossible.adjustment_family_size == 72
    pair = next(
        item
        for item in impossible.pair_studies
        if item.declaration.focal.name == "A" and item.declaration.candidate.name == "B"
    )
    assert pair.study is None
    assert "joint_gate_impossible" in {reason.code for reason in pair.reasons}


@pytest.mark.parametrize(
    "defect",
    ("duplicate", "nonfinite", "noncanonical", "extra", "boolean", "policy", "utf8", "scheme"),
)
def test_external_archive_parser_rejects_noncanonical_or_illtyped_original_bytes(defect):
    row = _external_row("A", independence_ref="private-value")
    raw = row["archive_payload"]
    if defect == "duplicate":
        raw = raw[:-1] + b',"revision":"r1"}'
    elif defect == "nonfinite":
        raw = raw.replace(b'"off_weight":100', b'"off_weight":NaN')
    elif defect == "noncanonical":
        raw = b" " + raw
    elif defect == "extra":
        raw = _external_row("A", unknown="private-value")["archive_payload"]
    elif defect == "policy":
        raw = raw.replace(b'"rule_version":"v2",', b"")
    elif defect == "utf8":
        raw = b"\xffprivate-value"
    elif defect == "scheme":
        raw = _external_row("A", scheme="dependent_assignments", independence_ref="private-value")[
            "archive_payload"
        ]
    else:
        raw = raw.replace(b'"off_weight":100', b'"off_weight":true')
    with pytest.raises(CodedError) as caught:
        InteractionArchiveRecord.model_validate(
            {**row, "archive_payload": raw, "archive_sha256": sha256(raw).hexdigest()}
        )
    assert caught.value.code == "overlap.scan.invalid"
    assert "private-value" not in "".join(format_exception(caught.value))


def test_archive_identity_hash_and_original_admission_conflicts_refuse():
    for changes in (
        {"revision": "other-revision"},
        {"archive_sha256": "0" * 64},
        {"active_from": datetime(2026, 2, 2, tzinfo=UTC)},
        {"archive_payload": "private-original-bytes"},
        {"unknown_column": "private-original-value"},
    ):
        with pytest.raises(CodedError) as caught:
            InteractionArchiveRecord.model_validate({**_external_row("A"), **changes})
        assert caught.value.code == "overlap.scan.invalid"
    with pytest.raises(CodedError) as caught:
        InteractionArchiveRecord.model_validate(
            _external_row("A", admission_open="2025-12-31T00:00:00.000000Z")
        )
    assert caught.value.code == "overlap.scan.invalid"


@pytest.mark.integration
def test_incompatible_original_policies_are_unavailable_without_dropping_slots():
    for changes, expected in (
        ({"arm_draw_id": "draw-A"}, "shared_arm_draw"),
        ({"independence_ref": "another-declaration"}, "independence_declaration_mismatch"),
        ({"admission": "joint_gate_impossible"}, "joint_gate_impossible"),
        ({"off_weight": 200, "on_weight": 200}, "definition_allocation_mismatch"),
        ({"unit_namespace": "device"}, "unit_namespace_mismatch"),
    ):
        family = _family(
            rows=(
                _external_row("A"),
                _external_row("B", **changes),
                _external_row("C"),
                _external_row("D"),
            )
        )
        by_name = {item.name: item.archive_entry.identity for item in family.experiments}
        assert family.adjustment_family_size == 72
        pair = next(
            item
            for item in family.pair_studies
            if item.key.focal == by_name["A"] and item.key.candidate == by_name["B"]
        )
        assert pair.study is None
        assert expected in {reason.code for reason in pair.reasons}


@pytest.mark.integration
def test_missing_original_archive_retains_declarations_slots_and_healthy_pairs():
    family = _family(
        rows=tuple(_external_row(name) for name in "ABC"),
        combinations=(("A", "B", "C", "D"),),
    )
    by_name = {item.name: item for item in family.experiments}
    missing = by_name["D"]
    assert missing.assignment is None and missing.archive_entry is None
    assert missing.definition_sha256 == interaction_definition_sha256(_definitions().experiments[3])
    assert {reason.code for reason in missing.reasons} == {"archive_missing"}
    assert family.adjustment_family_size == 72
    assert family.plan_for("A").family_size == 18
    assert family.plan_for("A").roster_coverage != "complete"
    unresolved = next(
        item
        for item in family.pair_studies
        if item.declaration.focal == by_name["A"].ref and item.declaration.candidate == missing.ref
    )
    assert unresolved.key is None and unresolved.entry_open is None and unresolved.study is None
    healthy = family.study_for(
        by_name["A"].assignment.entry.identity, by_name["B"].assignment.entry.identity
    )
    assert healthy is not None
    joint = family.set_studies[0]
    assert joint.study is None and joint.entry_open is None
    assert joint.declaration == joint.request
    assert joint.request.candidates[-1] == missing.ref
    assert family.plan_for("A").combination_family_size == 22
    with pytest.raises(CodedError):
        family.scope_for("D")


@pytest.mark.integration
def test_unbounded_other_experiment_is_valid_for_a_bounded_focals_window():
    definitions = _definitions()
    definitions = definitions.model_copy(
        update={
            "experiments": tuple(
                item.model_copy(update={"end": None}) if item.name == "D" else item
                for item in definitions.experiments
            ),
        }
    )
    rows = [_external_row(name) for name in "ABCD"]
    rows[-1]["active_until"] = _END
    later = _external_row("D", day=22, revision="r2")
    later["revision"] = "r2"
    rows.append(later)
    family = _family(definitions, rows=tuple(rows), combinations=(("A", "B", "D"),))
    by_name = {item.name: item for item in family.experiments}
    assert by_name["D"].end is None
    assert family.adjustment_family_size == 72
    study = family.study_for(
        by_name["A"].assignment.entry.identity, by_name["D"].assignment.entry.identity
    )
    assert study is not None and study.end == _END
    assert {factor.experiment: factor.revision for factor in (study.a, study.b)}["D"] == "r1"
    joint = family.set_studies[0].study
    assert joint is not None and joint.end == _END
    assert {factor.experiment: factor.revision for factor in joint.factors}["D"] == "r1"
    unbounded = next(
        item for item in family.pair_studies if item.declaration.focal == by_name["D"].ref
    )
    assert unbounded.study is None
    assert "fixed_window_unavailable" in {reason.code for reason in unbounded.reasons}
    with pytest.raises(CodedError):
        family.scope_for("D")


@pytest.mark.parametrize(
    "requested",
    (
        (("A", "B"),),
        (("A", "B", "C", "unknown-complete-name"),),
        (("A", "B", "B"),),
        (("A", "B", "C", "D", "E", "F"),),
    ),
)
@pytest.mark.integration
def test_explicit_sets_require_complete_unique_names_and_three_to_five_factors(requested):
    with pytest.raises(CodedError) as caught:
        _family(_definitions(("A", "B", "C", "D", "E", "F")), combinations=requested)
    assert caught.value.code == "overlap.scan.invalid"


@pytest.mark.integration
def test_saved_rounded_probabilities_match_exact_original_integer_arm_weights():
    definitions = _definitions()
    definitions = definitions.model_copy(
        update={
            "experiments": tuple(
                item.model_copy(
                    update={
                        "allocation": {"off": 1 / 3, "on": 2 / 3},
                    }
                )
                for item in definitions.experiments
            ),
        }
    )
    family = _family(
        definitions,
        rows=tuple(_external_row(name, off_weight=1, on_weight=2) for name in "ABCD"),
    )
    a = family.experiment_for("A").assignment
    b = family.experiment_for("B").assignment
    study = family.study_for(a.entry.identity, b.entry.identity)
    assert study is not None
    assert (study.a.off_weight, study.a.on_weight) == (1, 2)
    assert not family.experiment_for("A").reasons
