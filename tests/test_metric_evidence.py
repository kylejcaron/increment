from __future__ import annotations

import json
import math
import warnings
from contextlib import contextmanager
from datetime import date
from numbers import Real
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow.parquet as pq
import pytest

from increment import MetricSpec, from_definitions, from_frame, from_moments
from increment.errors import IncrementWarning
from increment.evidence import EvidenceProvider
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan
from increment.workflows import export_moments
from scripts.capture_evidence_identity import (
    _frame_rows,
    _views,
    build_pairs,
    replay_export,
)
from tests.analysis_factory import view_readout
from tests.parity_harness import dataset as ds
from tests.parity_harness.comparison import nested_close
from tests.parity_harness.expected_differences import (
    EXPORT_DIFFERENCES,
    READOUT_IDENTITY_DIFFERENCES,
    REPLAY_DIFFERENCES,
    VALUE_SCALE_SNAPSHOT_REASON,
    ExpectedDifference,
    declared_directions,
    with_declared_favorable_sides,
    without_absent_relative_posterior_state,
    without_gained_arm_facts,
    without_gained_fit_fields,
    without_guardrail_segments,
    without_value_row_scale,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "evidence_identity"
_BINOMIAL_ROW_SNAPSHOTS = tuple(
    ExpectedDifference(
        scenario="parity_baseline",
        ingress="from_definitions",
        field=f"{view} source_snapshot_id",
        frozen=frozen,
        current=current,
        reason=(
            "Lift and breakout snapshots digest arm counts and each row's additive reference. "
            "The captured exact binomial rows left arm counts off (both lift views), and those "
            "rows now name the score interval as their additive reference (all three views); "
            "every other identity field is unchanged."
        ),
    )
    for view, frozen, current in (
        (
            "run_daily_lift",
            "sha256:2179318f45d86080ad8df6f0dad6d51a876f9ac439510ddc69327036626ba9f3",
            "sha256:4b525e34af8cb6add5b940b4bfc929ce407d792f4297e7bbb5b1f47b8f1324cb",
        ),
        (
            "run_asof_lift",
            "sha256:144f6c7d41a83d1e59a465cbf877a6b0a09f621017fc658c55ecd54e73b61213",
            "sha256:3b70b680af781304f036556f88b3c9892f544754b78d0a28a4102ce5acf84dc0",
        ),
        (
            "run_breakout",
            "sha256:b32d44bd49090d4117809297638467edae035acf61e657243b67e724d6291f7d",
            "sha256:5ce099c78ba4a5bfe4fe51eff2a4c00131f72d3618fd8a5f3253d59107f81e11",
        ),
    )
)
_VALUE_SCALE_SNAPSHOTS = tuple(
    ExpectedDifference(
        scenario="parity_baseline",
        ingress="from_definitions",
        field=f"{view} source_snapshot_id",
        frozen=frozen,
        current=current,
        reason=VALUE_SCALE_SNAPSHOT_REASON,
    )
    for view, frozen, current in (
        (
            "run_daily",
            "sha256:d737e1d938dd0245134cc197e12db74ad54c4b71e37dfc410eb42963d10893d1",
            "sha256:abf157fa97fac9b3cd7002d0e8e4a31b908d852fba1cbf44da1ebb84de4d5713",
        ),
        (
            "run_asof",
            "sha256:4e6e2192a9de3be3bed8ba57db4411bb59e88ef51345eab44a8473f2d8eb327f",
            "sha256:72847bbe44ced27b7e5e19d5b043a5e95eb7f4c7c53ed629acd4a59faab7fe8b",
        ),
    )
)
_CONTINUATION_SNAPSHOT = ExpectedDifference(
    scenario="checkpoint_continuation",
    ingress="from_unit_panel",
    field="rows[].source_snapshot_id",
    frozen="sha256:624ad752fba021bd01f78aa4a2af88fa851819b0f202b50230447b2e7e32f9b4",
    current="sha256:0e0e17306f9439256e64b4a17b2daaf8d0ed6bc6dfbdfeb93974137bfa85159d",
    reason=VALUE_SCALE_SNAPSHOT_REASON,
)


def _strict_nested_close(expected, actual) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, Real) and isinstance(actual, Real):
        if isinstance(expected, int) and isinstance(actual, int):
            return expected == actual
        return math.isclose(float(expected), float(actual), rel_tol=1e-12, abs_tol=1e-15)
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _strict_nested_close(expected[key], actual[key]) for key in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _strict_nested_close(left, right) for left, right in zip(expected, actual, strict=True)
        )
    return expected == actual


def _assert_replay_rows_close(expected, actual):
    # Reuse the parity harness structure/null check, then pin floats more tightly.
    assert nested_close(expected, actual), [
        {
            key: (expected_row.get(key), actual_row.get(key))
            for key in expected_row.keys() | actual_row.keys()
            if not nested_close(expected_row.get(key), actual_row.get(key))
        }
        for expected_row, actual_row in zip(expected, actual, strict=True)
    ]
    assert _strict_nested_close(expected, actual), (
        "replay numeric differences exceed rtol=1e-12, atol=1e-15"
    )


def _without_unavailable_reason_column(expected_rows, actual_rows):
    """``actual_rows`` without ``interval_unavailable_reason`` where it is ``None`` and the
    expected row does not carry the key.

    The as-of frame has an ``interval_unavailable_reason`` column on every row, so a row with
    an available interval reports ``None`` there, while the frozen rows predate the column.
    A reason set on any row is kept, so it still compares.
    """
    return [
        {
            key: value
            for key, value in actual_row.items()
            if not (
                key == "interval_unavailable_reason" and value is None and key not in expected_row
            )
        }
        for expected_row, actual_row in zip(expected_rows, actual_rows, strict=True)
    ]


def _without_platform_sensitive_identity_hashes(value, *, allow_raw_moments=False):
    if isinstance(value, list):
        return [
            _without_platform_sensitive_identity_hashes(item, allow_raw_moments=allow_raw_moments)
            for item in value
        ]
    if not isinstance(value, dict):
        return value
    normalized = {
        key: _without_platform_sensitive_identity_hashes(item, allow_raw_moments=allow_raw_moments)
        for key, item in value.items()
    }
    components = value.get("evidence_components", []) + value.get(
        "decision_evidence_components", []
    )
    qr_sensitive = any(
        component.get("kind", "").startswith("warehouse_qr:") for component in components
    )
    raw_moment_sensitive = allow_raw_moments and any(
        component.get("kind") == "moments_rows" for component in components
    )
    if qr_sensitive or raw_moment_sensitive:
        normalized["source_snapshot_id"] = None
    if raw_moment_sensitive and "source_content_digest" in normalized:
        normalized["source_content_digest"] = None
    for key in ("evidence_components", "decision_evidence_components"):
        normalized[key] = [
            {
                field: item
                for field, item in component.items()
                if not (component.get("kind", "").startswith("warehouse_qr:") and field == "sha256")
                and not (
                    raw_moment_sensitive
                    and component.get("kind") == "moments_rows"
                    and field == "sha256"
                )
            }
            for component in value.get(key, [])
        ]
    return normalized


def _assert_identity_equal(expected, actual, *, allow_raw_moments=False):
    assert _without_platform_sensitive_identity_hashes(
        expected, allow_raw_moments=allow_raw_moments
    ) == _without_platform_sensitive_identity_hashes(actual, allow_raw_moments=allow_raw_moments)


# QR floats differ at machine epsilon across BLAS platforms, making hashes platform-dependent;
# numerical fit payloads are tracked separately.
def _canonicalize_denominator_support(value):
    if isinstance(value, list):
        return [_canonicalize_denominator_support(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                sorted(
                    (_canonicalize_denominator_support(item) for item in item_value),
                    key=str,
                )
                if key == "denominator_support"
                else _canonicalize_denominator_support(item_value)
            )
            for key, item_value in value.items()
        }
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            return json.dumps(
                _canonicalize_denominator_support(json.loads(value)),
                sort_keys=True,
                separators=(",", ":"),
            )
        except json.JSONDecodeError:
            return value
    return value


def _normalize_warehouse_replay_rows(rows):
    normalized = []
    for source_row in rows:
        row = {key: _canonicalize_denominator_support(value) for key, value in source_row.items()}
        row.pop("source_snapshot_id", None)
        row.pop("family_id", None)
        retained = json.loads(row["retained_family"])
        for entry in retained:
            entry.pop("family_id", None)
            entry.pop("source_snapshot_id", None)
        retained.sort(
            key=lambda entry: json.dumps(
                {
                    "name": entry.get("name"),
                    "axes": (entry.get("family") or {}).get("axes"),
                    "members": entry.get("members"),
                },
                sort_keys=True,
            )
        )
        row["retained_family"] = json.dumps(retained, sort_keys=True, separators=(",", ":"))
        normalized.append(row)
    return normalized


def _normalize_step8_replay_rows(expected, actual):
    """Ignore only post-capture family fields on rows proven selected/reissued."""
    normalized = []
    step8_fields = {"allocation_alpha", "family_nominal_alpha"}
    for expected_row, actual_row in zip(expected, actual, strict=True):
        actual_row = without_absent_relative_posterior_state(expected_row, actual_row)
        additions = {
            field
            for field in step8_fields
            if expected_row.get(field) is None and actual_row.get(field) is not None
        }
        assert set(actual_row) - set(expected_row) <= step8_fields
        if additions:
            assert actual_row.get("discovery") is True
            if "allocation_alpha" in additions:
                allocation_alpha = actual_row["allocation_alpha"]
                assert isinstance(allocation_alpha, (int, float))
                assert 0.0 < allocation_alpha < 1.0
            if "family_nominal_alpha" in additions:
                family_alpha = actual_row["family_nominal_alpha"]
                assert isinstance(family_alpha, (int, float))
                assert 0.0 < family_alpha < 1.0
        normalized_row = dict(actual_row)
        for field in step8_fields:
            if field not in expected_row:
                normalized_row.pop(field, None)
            elif field in additions:
                normalized_row[field] = None
        normalized.append(normalized_row)

    def sort_key(row):
        return json.dumps(row, sort_keys=True)

    return sorted(expected, key=sort_key), sorted(normalized, key=sort_key)


def _replayed_binomial_counts(payload, rows):
    """``(x_c, n_c, x_t, n_t)`` of each exact binomial row, read from the replayed moments."""
    arms = {
        (row["metric"], row["group_id"]): (row["successes"], row["n"])
        for row in payload
        if row.get("record_kind") is None and row.get("successes") is not None
    }
    return {
        (row["metric"], row["group_id"]): (
            *arms[(row["metric"], row["control_group"])],
            *arms[(row["metric"], row["group_id"])],
        )
        for row in rows
        if row.get("reference_kind") == "binomial"
    }


def test_warehouse_replay_comparison_ignores_denominator_support_order():
    rows = [
        {
            "evidence": '{"denominator_support":[{"arm":"control"},{"arm":"treatment"}]}',
            "retained_family": "[]",
        }
    ]
    reordered = [
        {
            "evidence": '{"denominator_support":[{"arm":"treatment"},{"arm":"control"}]}',
            "retained_family": "[]",
        }
    ]

    assert _normalize_warehouse_replay_rows(rows) == _normalize_warehouse_replay_rows(reordered)


def _warehouse_fit_payload(cube_path):
    rows = pq.read_table(cube_path).to_pylist()
    return [
        {
            key: json.loads(row["cuped_evidence"])["evidence"][key]
            for key in ("fit_state", "inference_summary")
        }
        for row in rows
        if row.get("record_kind") == "cuped_evidence" and row.get("cuped_evidence")
    ]


def _assert_export_moment_rows_close(expected_rows, actual_rows, declared):
    from tests.test_evidence_identity_parity import _compare_aggregate

    expected_rows = with_declared_favorable_sides(expected_rows, declared)
    assert len(expected_rows) == len(actual_rows)
    for expected_row, actual_row in zip(expected_rows, actual_rows, strict=True):
        assert expected_row.keys() == actual_row.keys()
        for field in (
            "record_kind",
            "metric",
            "group_id",
            "n",
            "assignment_counts",
            "moments_format",
        ):
            assert expected_row[field] == actual_row[field]
        expected_fit = expected_row.get("cuped_evidence")
        actual_fit = actual_row.get("cuped_evidence")
        expected_without_fit = {
            key: value for key, value in expected_row.items() if key != "cuped_evidence"
        }
        actual_without_fit = {
            key: value for key, value in actual_row.items() if key != "cuped_evidence"
        }
        _compare_aggregate(expected_without_fit, actual_without_fit)
        if expected_fit is not None or actual_fit is not None:
            assert expected_fit is not None and actual_fit is not None
            expected_payload = json.loads(expected_fit)
            _compare_aggregate(
                expected_payload,
                without_gained_fit_fields(expected_payload, json.loads(actual_fit)),
            )


def _frozen_export_rows(name):
    """A frozen export's rows, its guardrail given the margin its scenario now declares."""
    rows = pq.read_table(_FIXTURES / "exports" / f"{name}.parquet").to_pylist()
    return EXPORT_DIFFERENCES[name].applied_to(rows)


def _migrated_identity(name, rows):
    """The frozen identity rows of ``name``, with the snapshots a guardrail's margin moves."""
    for difference in READOUT_IDENTITY_DIFFERENCES:
        if difference.scenario == name:
            rows = difference.applied_to(rows)
    return rows


def _migrated_replay_rows(name, rows):
    """The frozen replay rows of ``name``, with what its guardrail's margin moves. The records
    reach the ids inside each row's retained families, which a readout lists by family id."""
    decoded = [{**row, "retained_family": json.loads(row["retained_family"])} for row in rows]
    for difference in REPLAY_DIFFERENCES[name]:
        decoded = difference.applied_to(decoded)
    return [
        {
            **row,
            "retained_family": json.dumps(
                sorted(row["retained_family"], key=lambda family: family["family_id"]),
                sort_keys=True,
                separators=(",", ":"),
            ),
        }
        for row in decoded
    ]


@pytest.mark.slow
@pytest.mark.integration
def test_identity_fixtures_unchanged(tmp_path):  # noqa: PLR0915
    from increment import builders, workflows
    from tests.parity_harness.cases import _close_parity_binding
    from tests.parity_harness.views import read
    from tests.test_evidence_identity_parity import (
        _assert_raw_moment_fingerprints_match,
        _capture_raw_moment_inputs,
    )

    fixture = json.loads((_FIXTURES / "readouts.json").read_text())
    moment_inputs = []
    moment_kwargs = []
    original_from_moments = builders.from_moments

    def capture_moment_inputs(rows, **kwargs):
        payload = [dict(row) for row in rows]
        moment_inputs.append(payload)
        moment_kwargs.append(kwargs)
        return original_from_moments(payload, **kwargs)

    from unittest.mock import patch

    with patch.object(builders, "from_moments", capture_moment_inputs):
        pairs = build_pairs()
    assert len(moment_inputs) == 2
    _assert_export_moment_rows_close(
        _frozen_export_rows("mixed_warehouse"),
        moment_inputs[0],
        declared_directions(pairs["mixed_fitted_replay"][0]),
    )
    _assert_export_moment_rows_close(
        _frozen_export_rows("mixed_categorical_replay"),
        moment_inputs[1],
        declared_directions(pairs["mixed_categorical_replay"][0]),
    )
    from scripts.capture_evidence_identity import _rows

    fixed_payload = pq.read_table(_FIXTURES / "exports" / "mixed_warehouse.parquet").to_pylist()
    fixed_replay = builders.from_moments(fixed_payload, **moment_kwargs[0])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IncrementWarning)
            fixed_identities = {"run": _rows(read(fixed_replay))}
        fixed_components = [
            component
            for component in fixed_identities["run"][0]["evidence_components"]
            if component["kind"] == "moments_rows"
        ]
        pinned_components = [
            component
            for component in fixture["mixed_fitted_replay"]["rows"]["run"][0]["evidence_components"]
            if component["kind"] == "moments_rows"
        ]
        assert fixed_components == pinned_components
    finally:
        from tests.parity_harness.cases import _close_parity_binding

        _close_parity_binding(fixed_replay)

    baseline = pairs.pop("parity_baseline")
    try:
        _, baseline_identity = _views(baseline)
        original_results = {}
        live_raw_inputs = {}
        raw_moment_cases = {
            "mixed_warehouse",
            "mixed_fitted_replay",
            "mixed_categorical_replay",
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IncrementWarning)
            original_results["parity_baseline"] = read(baseline)
            for name, pair in pairs.items():
                if name in raw_moment_cases:
                    original_results[name], live_raw_inputs[name] = _capture_raw_moment_inputs(
                        lambda pair=pair: read(pair)
                    )
                else:
                    original_results[name] = read(pair)
        expected_baseline = fixture["parity_baseline"]["rows"]
        for difference in (*_BINOMIAL_ROW_SNAPSHOTS, *_VALUE_SCALE_SNAPSHOTS):
            expected_baseline = difference.applied_to(expected_baseline)
        expected_baseline = _migrated_identity("parity_baseline", expected_baseline)
        expected_baseline["run_breakout"] = without_guardrail_segments(
            expected_baseline["run_breakout"], "d7_retention", dropped=4
        )
        _assert_identity_equal(baseline_identity, expected_baseline)
        for name in pairs:
            if name in raw_moment_cases:
                rows = _rows(original_results[name])
                components = [
                    component
                    for row in rows
                    for field in ("evidence_components", "decision_evidence_components")
                    for component in row[field]
                ]
                _assert_raw_moment_fingerprints_match(components, live_raw_inputs[name])
            _assert_identity_equal(
                {"run": _rows(original_results[name])},
                _migrated_identity(name, fixture[name]["rows"]),
                allow_raw_moments=name in raw_moment_cases,
            )

        # Moments export stamps format 13 and `_cuped_evidence.py` emits this
        # field with kind="fitted_multicovariate" for the retained fitted case.
        fitted_cube = pq.read_table(_FIXTURES / "exports" / "mixed_warehouse.parquet")
        assert fitted_cube.schema.metadata[b"increment.moments_format"] == b"13"
        assert any(
            json.loads(row["cuped_evidence"])["kind"] == "fitted_multicovariate"
            for row in fitted_cube.to_pylist()
            if row.get("record_kind") == "cuped_evidence"
        )
        live_cube = tmp_path / "mixed_warehouse.parquet"
        workflows.export_moments(*pairs["mixed_warehouse"], live_cube)
        # QR-derived fit floats can vary at machine epsilon across BLAS/LAPACK platforms.
        # Keep the BASE-captured numeric payload pinned within the replay tolerance.
        frozen_fit_payload = _warehouse_fit_payload(
            _FIXTURES / "exports" / "mixed_warehouse.parquet"
        )
        _assert_replay_rows_close(
            frozen_fit_payload,
            without_gained_fit_fields(frozen_fit_payload, _warehouse_fit_payload(live_cube)),
        )
        _assert_export_moment_rows_close(
            _frozen_export_rows("mixed_warehouse"),
            pq.read_table(live_cube).to_pylist(),
            declared_directions(pairs["mixed_warehouse"][0]),
        )
        replay_templates = {
            "parity_baseline": baseline,
            "mixed_warehouse": pairs["mixed_warehouse"],
            "mixed_fitted_replay": pairs["mixed_fitted_replay"],
            "mixed_categorical_replay": pairs["mixed_categorical_replay"],
        }
        cube_names = {
            name: ("mixed_warehouse" if name == "mixed_fitted_replay" else name)
            for name in replay_templates
        }
        for name, original in replay_templates.items():
            # A replay refuses a recorded guardrail without a margin, so each export's plan
            # carries the margin its scenario now declares.
            payload = _frozen_export_rows(cube_names[name])
            replay_rows = replay_export(original, payload)
            expected_rows = _migrated_replay_rows(name, fixture[name]["replay_rows"])
            if name in {"mixed_warehouse", "mixed_fitted_replay"}:
                expected_rows = _normalize_warehouse_replay_rows(expected_rows)
                replay_rows = _normalize_warehouse_replay_rows(replay_rows)
            replay_rows = without_gained_arm_facts(
                expected_rows, replay_rows, _replayed_binomial_counts(payload, replay_rows)
            )
            expected_rows, replay_rows = _normalize_step8_replay_rows(expected_rows, replay_rows)
            _assert_replay_rows_close(expected_rows, replay_rows)

        checkpoint_data = json.loads((_FIXTURES / "checkpoint.json").read_text())
        parent = builders.from_moments(
            checkpoint_data["checkpoint"],
            metrics=[MetricSpec(name="revenue", type="mean", missing="zero", window_days=1)],
            design=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            experiment_id="exp",
        )
        try:
            parent_snapshot = workflows.sequential_snapshot(*parent)
            con = ds.duckdb_connection()
            panel = ds.sequential_unit_panel_frame(con)
            con.disconnect()
            as_of = date.fromisoformat(checkpoint_data["as_of"])
            prefix = panel.loc[panel["date"] <= as_of]
            later = pd.DataFrame(checkpoint_data["later_rows"])
            later["date"] = pd.to_datetime(later["date"]).dt.date
            later["exposure_date"] = pd.to_datetime(later["exposure_date"]).dt.date
            continued_panel = pd.concat([prefix, later], ignore_index=True)
            continued = builders.from_frame(
                continued_panel,
                shape="panel",
                unit="user_id",
                group="variant",
                date="date",
                metrics=[MetricSpec(name="revenue", type="mean", missing="zero", window_days=1)],
                design=Randomized(
                    control_group="control", allocation={"control": 0.5, "treatment": 0.5}
                ),
                experiment_id="exp",
                exposure_date="exposure_date",
                plan=AnalysisPlan(
                    primary="revenue",
                    inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
                ),
            )
            try:
                later_as_of = max(later["date"])
                continuation = workflows.capture_sequential(
                    *continued, finalized=True, previous=parent_snapshot, as_of=later_as_of
                )
                expected_continuation = checkpoint_data["continuation"]
                actual_snapshot = {
                    "registration_id": continuation.registration_id,
                    "prefix_id": continuation.prefix_id,
                    "parent_id": continuation.parent_id,
                    "ancestors": [item.model_dump(mode="json") for item in continuation.ancestors],
                    "records": [item.model_dump(mode="json") for item in continuation.records],
                    "states": [item.model_dump(mode="json") for item in continuation.states],
                    "as_of": later_as_of.isoformat(),
                }
                assert len(continuation.records) > len(parent_snapshot.records)
                assert sum(state.n for state in continuation.states) > sum(
                    state.n for state in parent_snapshot.states
                )
                assert actual_snapshot == {
                    key: expected_continuation[key] for key in actual_snapshot
                }
                expected_rows = _CONTINUATION_SNAPSHOT.applied_to(expected_continuation["rows"])
                actual_rows = _frame_rows(read(continued, "asof"))
                _assert_replay_rows_close(
                    expected_rows,
                    _without_unavailable_reason_column(
                        expected_rows, without_value_row_scale(expected_rows, actual_rows)
                    ),
                )
                continuation.verify_parent(parent_snapshot)
            finally:
                continued[1].close()
        finally:
            parent[1].close()
    finally:
        for pair in pairs.values():
            _close_parity_binding(pair)
        _close_parity_binding(baseline)


class _CountingSource(EvidenceProvider):
    def __init__(self, source: Any):
        from increment.evidence import evidence_provider

        self.source = source
        self.provider = evidence_provider(source)
        self.context = source.context
        self.evidence = source.evidence
        self.unit_frame_reads = 0
        self.loader_reads: list[str] = []
        self.unit_frame_metrics = []

    def __getattr__(self, name):
        return getattr(self.source, name)

    @contextmanager
    def readout_snapshot(self, **kwargs):
        with self.source.readout_snapshot(**kwargs) as snapshot:
            previous = self.source, self.provider, self.context, self.evidence
            self.source = snapshot
            from increment.evidence import evidence_provider

            self.provider = evidence_provider(snapshot)
            self.context = snapshot.context
            self.evidence = snapshot.evidence
            try:
                yield self
            finally:
                self.source, self.provider, self.context, self.evidence = previous

    def unit_frame(self, metric, *args, **kwargs):
        self.unit_frame_reads += 1
        self.unit_frame_metrics.append(metric.name)
        return self.source.unit_frame(metric, *args, **kwargs)

    def moments(self, request):
        from increment.evidence import MomentsRequest

        if isinstance(request, MomentsRequest):
            return self.provider.moments(request)
        return self.source.moments(request)

    def unit_rows(self, request):
        self.unit_frame_reads += 1
        self.unit_frame_metrics.append(request.metric.name)
        return self.provider.unit_rows(request)

    def breakout_method_moments(self, request):
        return self.provider.breakout_method_moments(request)

    def method_fit(self, request):
        return self.provider.method_fit(request)

    def compliance(self, request):
        return self.provider.compliance(request)

    def compliance_series(self, request):
        return self.provider.compliance_series(request)

    def counts(self, request):
        return self.provider.counts(request)

    def capture_sequential(self, request):
        return self.provider.capture_sequential(request)

    def scope(self, request):
        return self.provider.scope(request)


def _counted_analysis(*, quantile=False, winsor=False, cluster=False, design=None):
    from tests.analysis_factory import held_source

    spec = (
        MetricSpec(name="y", type="quantile", quantile=0.5)
        if quantile
        else MetricSpec(name="y", type="mean", winsorization={"upper_percentile": 0.75})
        if winsor
        else MetricSpec(name="y", type="mean")
    )
    frame = pd.DataFrame(
        {
            "unit": [f"c{i}" for i in range(6)] + [f"t{i}" for i in range(6)],
            "arm": ["C"] * 6 + ["T"] * 6,
            "store": [f"s{i}" for i in range(12)],
            "x": [float(i % 3) for i in range(12)],
            "y": [float(i + 1) for i in range(12)],
        }
    )
    analysis = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="C" if design is None else None,
        metrics=[spec],
        cluster="store" if cluster else None,
        design=design,
    )
    source = cast(Any, held_source(analysis[1]))
    return analysis, _CountingSource(source), source.context.metrics[0]


@pytest.mark.integration
def test_analysis_run_shares_one_snapshot_and_execution_for_multiple_metrics(
    seeded_pre_period_con, seeded_defs, monkeypatch
):
    from contextlib import contextmanager

    from increment import Method
    from tests.analysis_factory import held_source

    experiment, resolver = from_definitions(
        seeded_defs, seeded_pre_period_con, experiment_name="new_onboarding_v2"
    )
    source = held_source(resolver)
    source_type = type(source)
    snapshot_method = "readout_snapshot"
    execution_method = "readout_execution"
    original_snapshot = getattr(source_type, snapshot_method)
    original_execution = getattr(source_type, execution_method)
    snapshots = 0
    executions = 0

    @contextmanager
    def counted_snapshot(self, **kwargs):
        nonlocal snapshots
        snapshots += 1
        with original_snapshot(self, **kwargs) as pinned:
            yield pinned

    @contextmanager
    def counted_execution(self):
        nonlocal executions
        executions += 1
        with original_execution(self):
            yield

    monkeypatch.setattr(source_type, "readout_snapshot", counted_snapshot)
    monkeypatch.setattr(source_type, "readout_execution", counted_execution)
    try:
        rows = view_readout(
            experiment,
            resolver,
            metrics=["avg_session_duration", "purchase_rate"],
            decision_method=Method(name="cuped", variance_reduction="cuped"),
        )
        assert {row.metric for row in rows} == {"avg_session_duration", "purchase_rate"}
        assert snapshots == 1
        assert executions == 1
    finally:
        cast(Any, resolver).close()


def test_observational_readout_shares_frames_with_identity_digest(monkeypatch):
    from collections import Counter

    from increment import AdjustmentSet
    from increment.estimation.engine import Method
    from increment.readouts import run
    from increment.semantics.design import Observational
    from tests.analysis_factory import held_source

    frame = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(40)],
            "arm": ["C"] * 20 + ["T"] * 20,
            "x": [float(i % 5) for i in range(40)],
            "y": [float(i + 1) for i in range(40)],
            "z": [float((i * 3) % 11) for i in range(40)],
        }
    )
    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("x",)))
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        metrics={"y": "mean", "z": "mean"},
        design=design,
    )
    source = cast(Any, held_source(resolver))
    read_metrics: list[str] = []
    original_unit_frame = source.unit_frame

    def counting_unit_frame(metric, *args, **kwargs):
        read_metrics.append(metric.name)
        return original_unit_frame(metric, *args, **kwargs)

    monkeypatch.setattr(source, "unit_frame", counting_unit_frame)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = run(source, decision_method=Method(name="iptw"))
        assert {row.metric for row in rows} == {"y", "z"}
        # Each metric's unit rows are read once and shared by every estimate that needs them.
        assert Counter(read_metrics) == Counter({"y": 1, "z": 1})
    finally:
        resolver.close()


def test_call_time_unadjusted_override_reads_no_moments_cube_unit_frames(tmp_path):
    from increment import AdjustmentSet
    from increment.estimation.engine import Method
    from increment.readouts import run
    from increment.semantics.design import Observational
    from tests.analysis_factory import held_source

    frame = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(40)],
            "arm": ["C"] * 20 + ["T"] * 20,
            "x": [float(i % 5) for i in range(40)],
            "y": [float(i + 1) for i in range(40)],
        }
    )
    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("x",)))
    spec = MetricSpec(name="y", type="mean", decision_method=Method(name="iptw"))
    original_experiment, original_resolver = from_frame(
        frame, shape="summary", unit="unit", group="arm", metrics=[spec], design=design
    )
    path = tmp_path / "unadjusted_override.parquet"
    export_moments(original_experiment, original_resolver, path)
    original_resolver.close()
    cube_experiment, cube_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=[spec], design=design
    )
    source = _CountingSource(cast(Any, held_source(cube_resolver)))
    try:
        rows = run(cast(Any, source), decision_method=Method(name="unadjusted"))
        assert [row.method for row in rows] == ["unadjusted"]
        assert source.unit_frame_reads == 0
        assert source.unit_frame_metrics == []
    finally:
        cube_resolver.close()


def test_quantile_lift_from_rows_equals_facade():
    from increment.estimation.quantile import estimate_quantile_lift, quantile_lift_from_rows

    analysis, source, metric = _counted_analysis(quantile=True)
    try:
        facade = estimate_quantile_lift(source, metric, "C")
        rows = source.unit_frame(metric)
        row_results = quantile_lift_from_rows(rows, metric, "C", design=source.context.design)
        assert isinstance(row_results, list)
        assert [row.model_dump() for row in row_results] == [row.model_dump() for row in facade]
    finally:
        analysis[1].close()


def test_adjustment_kernel_runs_on_plain_frames():
    from increment import AdjustmentSet
    from increment.estimation.adjust import ADJUSTMENTS, estimate_ate
    from increment.estimation.engine import Method
    from increment.semantics.design import Observational

    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("x",)))
    analysis, source, metric = _counted_analysis(design=design)
    try:
        import sys

        facade = estimate_ate(source, design, methods=[Method(name="iptw")]).results
        input_type = sys.modules["increment.estimation._adjust.common"].AdjustmentInputs
        kernel = ADJUSTMENTS.get("iptw")(
            input_type(
                source.unit_frame(metric, covariates=["x"]),
                source.moments(metric),
                source.context.cluster,
            ),
            metric,
            design,
        )
        assert [row.model_dump() for row in kernel] == [row.model_dump() for row in facade]
    finally:
        analysis[1].close()


def test_adjusted_observational_methods_share_unit_frame_read():
    from increment import AdjustmentSet
    from increment.estimation.adjust import estimate_ate
    from increment.estimation.engine import Method
    from increment.semantics.design import Observational

    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("x",)))
    analysis, source, _metric = _counted_analysis(design=design)
    try:
        estimate_ate(source, design, methods=[Method(name="iptw"), Method(name="dml")])
        assert source.unit_frame_reads == 1
    finally:
        analysis[1].close()


def test_unadjusted_observational_estimator_reads_no_unclustered_unit_rows():
    from increment import AdjustmentSet
    from increment.estimation.adjust import estimate_ate
    from increment.estimation.engine import Method
    from increment.semantics.design import Observational

    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("x",)))
    analysis, source, _metric = _counted_analysis(design=design)
    try:
        estimate_ate(source, design, methods=[Method(name="unadjusted")])
        assert source.unit_frame_reads == 0
    finally:
        analysis[1].close()


def test_clustered_unadjusted_observational_estimator_reads_each_metric_once():
    from increment import AdjustmentSet
    from increment.estimation.adjust import estimate_ate
    from increment.estimation.engine import Method
    from increment.semantics.design import Observational

    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("x",)))
    analysis, source, _metric = _counted_analysis(cluster=True, design=design)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimate_ate(source, design, methods=[Method(name="unadjusted")])
        assert source.unit_frame_reads == 1
    finally:
        analysis[1].close()


def test_read_free_refusals_precede_unit_frame_reads(monkeypatch):
    from increment.errors import CodedError
    from increment.estimation.engine import Method
    from increment.estimation.quantile import estimate_quantile_lift
    from increment.estimation.winsor import raw_state_from_source

    for inference, methods, code in (
        (object(), None, "sequential.route.unsupported"),
        (None, [Method(name="cuped", variance_reduction="cuped")], "arm.metric.quantile_cuped"),
    ):
        analysis, source, metric = _counted_analysis(quantile=True)
        try:
            with pytest.raises(CodedError) as raised:
                if inference is not None:
                    estimate_quantile_lift(source, metric, "C", inference=inference)
                else:
                    estimate_quantile_lift(source, metric, "C", methods=methods)
            assert raised.value.code == code
            assert source.unit_frame_reads == 0
        finally:
            analysis[1].close()

    from tests.analysis_factory import held_source

    analysis, source, metric = _counted_analysis(winsor=True, cluster=True)
    try:
        with pytest.raises(CodedError) as raised:
            raw_state_from_source(source, metric)
        assert raised.value.code == "estimation.winsor.design_unsupported"
        assert source.unit_frame_reads == 0

        backing = cast(Any, held_source(analysis[1]))
        source_type = type(backing)
        original_unit_frame = source_type.unit_frame
        reads = 0

        def count_unit_frame(instance, *args, **kwargs):
            nonlocal reads
            reads += 1
            return original_unit_frame(instance, *args, **kwargs)

        monkeypatch.setattr(source_type, "unit_frame", count_unit_frame)
        with pytest.raises(CodedError) as raised:
            view_readout(*analysis)
        assert raised.value.code == "readout.metric.percentile_winsorization"
        assert reads == 0
    finally:
        analysis[1].close()


def test_refusal_precedes_any_loader_read():
    from increment import AdjustmentSet
    from increment.errors import CodedError
    from increment.estimation.quantile import estimate_quantile_lift
    from increment.semantics.design import Observational

    analysis, source, metric = _counted_analysis(
        quantile=True,
        design=Observational(control_group="C", adjustment=AdjustmentSet(covariates=("store",))),
    )
    try:
        with pytest.raises(CodedError) as raised:
            estimate_quantile_lift(source, metric, "C")
        assert raised.value.code == "readout.observational.quantile"
        assert source.unit_frame_reads == 0
    finally:
        analysis[1].close()


def test_quantile_rows_refuse_observational_design():
    from increment import AdjustmentSet
    from increment.errors import CodedError
    from increment.estimation.quantile import quantile_lift_from_rows
    from increment.semantics.design import Observational

    analysis, source, metric = _counted_analysis(
        quantile=True,
        design=Observational(control_group="C", adjustment=AdjustmentSet(covariates=("store",))),
    )
    try:
        with pytest.raises(CodedError) as raised:
            quantile_lift_from_rows(
                source.unit_frame(metric),
                metric,
                "C",
                design=source.context.design,
                authenticate=getattr(source, "validated_metric", None),
            )
        assert raised.value.code == "readout.observational.quantile"
    finally:
        analysis[1].close()


def test_adjustment_refusals_precede_unit_frame_reads():
    from increment import AdjustmentSet
    from increment.errors import CodedError
    from increment.estimation.adjust import estimate_ate
    from increment.estimation.engine import Method
    from increment.semantics.design import Observational

    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("x",)))

    cases = (
        ("null_lifts", "model.field.nonfinite"),
        ("alpha", "model.field.range"),
    )
    for parameter, expected_code in cases:
        analysis, source, _metric = _counted_analysis(cluster=True, design=design)
        try:
            with pytest.raises(CodedError) as raised:
                if parameter == "null_lifts":
                    estimate_ate(
                        cast(Any, source),
                        design,
                        methods=[Method(name="unadjusted")],
                        null_lifts={"y": math.inf},
                    )
                else:
                    estimate_ate(
                        cast(Any, source),
                        design,
                        methods=[Method(name="unadjusted")],
                        alpha=1.0,
                    )
            assert raised.value.code == expected_code
            assert source.unit_frame_reads == 0
        finally:
            analysis[1].close()

    allow_design = design.model_copy(
        update={"adjustment": AdjustmentSet(covariates=("x",), missing="allow")}
    )
    analysis, source, _metric = _counted_analysis(design=allow_design)
    try:
        with pytest.raises(CodedError) as raised:
            estimate_ate(cast(Any, source), allow_design, methods=[Method(name="iptw")])
        assert raised.value.code == "adjust.identification.allow_requires_learner"
        assert source.unit_frame_reads == 0
    finally:
        analysis[1].close()


def test_ratio_then_mean_moments_cube_warns_before_one_unit_frame_refusal(tmp_path):
    from increment.errors import CodedError
    from increment.estimation.adjust import estimate_ate
    from increment.estimation.engine import Method
    from increment.semantics.design import AdjustmentSet, Observational

    rows = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(24)],
            "arm": ["C"] * 12 + ["T"] * 12,
            "x": [float(i % 3) for i in range(24)],
            "revenue": [float(i + 1) for i in range(24)],
            "orders": [float(i % 4 + 1) for i in range(24)],
        }
    )
    specs = [
        MetricSpec(name="rpo", type="ratio", numerator="revenue", denominator="orders"),
        MetricSpec(name="revenue", type="mean"),
    ]
    design = Observational(
        control_group="C",
        adjustment=AdjustmentSet.model_construct(covariates=()),
    )
    original_experiment, original_resolver = from_frame(
        rows, shape="summary", unit="unit", group="arm", metrics=specs, design=design
    )
    path = tmp_path / "moments.parquet"
    export_moments(original_experiment, original_resolver, path)
    original_resolver.close()
    cube_experiment, cube_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=specs, design=design
    )
    from tests.analysis_factory import held_source

    cube_source = cast(Any, held_source(cube_resolver))
    source = _CountingSource(cube_source)
    try:
        with pytest.warns(IncrementWarning) as caught:
            with pytest.raises(CodedError) as raised:
                estimate_ate(cast(Any, source), design, methods=[Method(name="iptw")])
        assert "estimation.adjust.skip_unsupported_metric" in {
            getattr(warning.message, "code", None) for warning in caught
        }
        assert raised.value.code == "evidence.unit_rows_unavailable"
        # The request is refused by the declared evidence before the provider is called.
        assert source.unit_frame_reads == 0
    finally:
        cube_resolver.close()
