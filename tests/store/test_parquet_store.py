import copy
import errno
import json
import os
import pickle
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from increment import CupedCovariate, Method, MetricSpec, from_frame
from increment import run as run_views
from increment.errors import CodedError
from increment.estimation.readout_types import ReadoutResults
from increment.kernel.contracts import View
from increment.result_envelope import ResultCell
from increment.store import HistorySelector, ParquetResultsStore, Run
from increment.store.types import history_table, run_record_key
from tests.analysis_factory import view_readout

_FRAME = {
    "unit": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
    "value": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
}
# Readout JSON with persisted cells, written by the removed ``Analysis.run(store=)``.
_PERSISTED_READOUT = (
    Path(__file__).parents[1] / "fixtures" / "readout_persisted_cells_reference.json"
)
# One run of ``_cuped_history_analysis`` saved by the build at cc13659d, before
# scalar CUPED hashes moved to the ``method_config_v2`` format.
_PRECHANGE_CUPED_STORE = Path(__file__).parents[1] / "fixtures" / "cuped_store_cc13659d_prechange"
_PRECHANGE_SPEC_HASH = "d572ae8a015dd0a3939ccefdaee5603555126a2ba1ab7a1b6cda18074bcda8d8"
_PRECHANGE_RUN_ID = "run-1733cc25c917426d8db5f39d46c8df31"


def _analysis(*, control="control", treatment="treatment", metrics=None):
    return from_frame(
        pd.DataFrame({**_FRAME, "arm": [control] * 4 + [treatment] * 4}),
        shape="summary",
        unit="unit",
        group="arm",
        control=control,
        metrics={"value": "mean"} if metrics is None else metrics,
        experiment_id="exp",
    )


def test_latest_run_identity_includes_the_effective_plan(tmp_path):
    from increment.semantics.models import AnalysisPlan

    store = ParquetResultsStore(tmp_path)
    hashes = []
    for alpha in (0.05, 0.1):
        experiment, resolver = from_frame(
            pd.DataFrame(
                {
                    "unit": ["c1", "c2", "t1", "t2"],
                    "arm": ["control", "control", "treatment", "treatment"],
                    "value": [1.0, 2.0, 2.0, 4.0],
                }
            ),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics={"value": "mean"},
            experiment_id="exp",
            plan=AnalysisPlan(primary="value", alpha=alpha),
        )
        try:
            saved = run_views(experiment, resolver, results_store=store).run
            hashes.append(saved.analysis_spec_hash)
            opened = store.open_run("exp", saved.analysis_spec_hash)
            assert opened.run.analysis_spec_hash == saved.analysis_spec_hash
        finally:
            resolver.close()
    assert hashes[0] != hashes[1]


def test_source_capture_changes_keep_spec_and_latest_run_identity_stable(tmp_path):
    store = ParquetResultsStore(tmp_path)
    content_digests = []
    run_ids = []
    spec_hashes = []
    for offset in (0.0, 1.0):
        experiment, resolver = from_frame(
            pd.DataFrame(
                {
                    "unit": ["c1", "c2", "t1", "t2"],
                    "arm": ["control", "control", "treatment", "treatment"],
                    "value": [1.0 + offset, 2.0 + offset, 2.0 + offset, 4.0 + offset],
                }
            ),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics={"value": "mean"},
            experiment_id="exp",
        )
        try:
            saved = run_views(experiment, resolver, results_store=store).run
            content_digests.append(saved.cells[0].identity.source_content_digest)
            run_ids.append(saved.run_id)
            spec_hashes.append(saved.analysis_spec_hash)
        finally:
            resolver.close()

    assert content_digests[0] != content_digests[1]
    latest = store.open_run("exp", spec_hashes[1])
    assert latest.run.run_id == run_ids[1]


def test_latest_run_identity_includes_effective_cuped_covariates(tmp_path):
    from increment.estimation.engine import Method
    from increment.frame import MetricSpec

    data = pd.DataFrame(
        {
            "unit": ["c1", "c2", "t1", "t2"],
            "arm": ["control", "control", "treatment", "treatment"],
            "value": [1.0, 2.0, 2.0, 4.0],
            "pre_a": [2.0, 3.0, 4.0, 6.0],
            "pre_b": [5.0, 2.0, 1.0, 3.0],
        }
    )
    store = ParquetResultsStore(tmp_path)
    hashes = []
    for covariate in ("pre_a", "pre_b"):
        experiment, resolver = from_frame(
            data,
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[
                MetricSpec(
                    name="value", type="mean", decision_method=Method.cuped(covariates=covariate)
                )
            ],
            experiment_id="exp",
        )
        try:
            saved = run_views(experiment, resolver, results_store=store).run
            hashes.append(saved.analysis_spec_hash)
            assert store.open_run("exp", saved.analysis_spec_hash).run.run_id
        finally:
            resolver.close()
    assert hashes[0] != hashes[1]


def _cuped_history_analysis():
    frame = pd.DataFrame(
        {
            "unit": [f"c{i}" for i in range(8)] + [f"t{i}" for i in range(8)],
            "arm": ["control"] * 8 + ["treatment"] * 8,
            "pre_revenue": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] * 2,
            "revenue": [1.5, 2.0, 3.5, 4.0, 5.5, 6.0, 7.5, 8.0]
            + [2.0, 3.5, 4.0, 5.5, 6.0, 7.5, 8.0, 9.5],
        }
    )
    cuped = Method.cuped(covariates=CupedCovariate(name="pre_revenue", kind="continuous"))
    return from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[
            MetricSpec(
                name="revenue",
                type="mean",
                decision_method=cuped,
                sensitivity_methods=[Method.unadjusted()],
            )
        ],
        experiment_id="cuped-history",
    )


def _history_run_ids(store, run, role):
    (cell,) = (cell for cell in run.cells if cell.identity.key.method_role == role)
    identity = cell.identity
    assert identity.metric_hash is not None
    assert identity.estimator_id is not None
    assert identity.method_config_hash is not None
    assert identity.method_instance_id is not None
    assert identity.scope is not None
    selector = HistorySelector(
        metric_hash=identity.metric_hash,
        estimator_id=identity.estimator_id,
        method_config_hash=identity.method_config_hash,
        method_instance_id=identity.method_instance_id,
        scope_hash=identity.scope.hash(),
        role=role,
    )
    return set(store.history("cuped-history", selector)["run_id"].to_pylist())


@pytest.mark.integration
def test_cuped_history_splits_at_the_hash_format(tmp_path):
    shutil.copytree(_PRECHANGE_CUPED_STORE, tmp_path / "store")
    store = ParquetResultsStore(tmp_path / "store")
    old = store.open_run("cuped-history", _PRECHANGE_SPEC_HASH, _PRECHANGE_RUN_ID).run
    experiment, reader = _cuped_history_analysis()
    try:
        new = run_views(experiment, reader, results_store=store).run
    finally:
        reader.close()
    assert _history_run_ids(store, old, "decision") == {old.run_id}
    assert _history_run_ids(store, new, "decision") == {new.run_id}
    assert _history_run_ids(store, new, "sensitivity") == {old.run_id, new.run_id}


def _cells(
    rows,
    *,
    run_id="run-1",
    execution_hash="execution",
    identity_fields=True,
    experiment_id="exp",
    analysis_spec_hash="spec",
):
    scope = View(view="run", grain="total")
    cells = []
    for cell in rows.as_cells(created_at=datetime(2026, 1, 1, tzinfo=UTC)):
        update = {
            "experiment_id": experiment_id,
            "analysis_spec_hash": analysis_spec_hash,
            "scope": scope,
        }
        if identity_fields:
            update.update(
                {
                    "metric_hash": "metric",
                    "estimator_id": "t",
                    "method_config_hash": "config",
                    "method_instance_id": "instance",
                }
            )
        identity = cell.identity.model_copy(update=update)
        provenance = replace(cell.provenance, run_id=run_id, execution_identity_hash=execution_hash)
        cells.append(replace(cell, identity=identity, provenance=provenance))
    return tuple(cells), scope


def _run(
    rows,
    cells,
    scope,
    *,
    run_id="run-1",
    execution_hash="execution",
    committed_day=2,
    experiment_id="exp",
    analysis_spec_hash="spec",
):
    return Run(
        experiment_id,
        run_id,
        analysis_spec_hash,
        execution_hash,
        None,
        tuple(cell.identity for cell in cells),
        cells,
        rows.metadata,
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, committed_day, tzinfo=UTC),
        scope_analysis_hashes=(analysis_spec_hash,),
        cell_scope_hashes=tuple(
            (cell.identity.hash(), cell.identity.analysis_spec_hash) for cell in cells
        ),
    )


def test_history_rows_come_back_in_save_order():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        later = _run(rows, *_cells(rows, run_id="later"), run_id="later", committed_day=3)
        earlier = _run(rows, *_cells(rows, run_id="earlier"), run_id="earlier", committed_day=2)
    finally:
        resolver.close()
    table = history_table([(later, later.cells[0]), (earlier, earlier.cells[0])])
    assert table.column("run_id").to_pylist() == ["earlier", "later"]


def test_saved_run_cells_keep_their_identity_and_provenance(tmp_path):
    experiment, resolver = _analysis()
    store = ParquetResultsStore(tmp_path)
    try:
        result = run_views(experiment, resolver, results_store=store)
        handle = store.open_run("exp", result.run.analysis_spec_hash, result.run.run_id)
        run = handle.run
        cells = run.cells
        assert run.metadata is not None
        changed = replace(run, metadata=run.metadata.model_copy(update={"coherence": "live"}))
        assert changed.manifest_hash != run.manifest_hash
        assert cells
        assert result.cells == cells
        assert all(cell.identity.source_snapshot_id for cell in cells)
        assert all(cell.identity.source_content_digest for cell in cells)
        assert all(
            cell.identity.source_content_digest == cell.provenance.source_content_digest
            for cell in cells
        )
        assert handle.envelope().cells == cells
        assert handle.get(result.cells[0].identity)
    finally:
        resolver.close()


def test_saved_readout_json_keeps_its_persisted_cell_identity():
    saved = json.loads(_PERSISTED_READOUT.read_text())["readout"]
    persisted = ResultCell.from_payload(saved["persisted_cells"][0]).identity
    rows = ReadoutResults.model_validate_json(json.dumps(saved))
    assert rows.as_cells()[0].identity == persisted
    assert rows[:].as_cells()[0].identity == persisted
    assert rows.filter(lambda _row: True).as_cells()[0].identity == persisted
    assert copy.deepcopy(rows).as_cells()[0].identity == persisted
    assert pickle.loads(pickle.dumps(rows)).as_cells()[0].identity == persisted
    restored = ReadoutResults.model_validate_json(rows.model_dump_json())
    assert restored.as_cells()[0].identity == persisted
    tampered = copy.deepcopy(saved)
    tampered["persisted_cells"] = []
    with pytest.raises(CodedError) as invalid_cache:
        ReadoutResults.model_validate_json(json.dumps(tampered))
    assert invalid_cache.value.code == "readout.serialization.identity_mismatch"
    foreign = copy.deepcopy(saved)
    foreign["metadata"]["run_id"] = "another-run"
    with pytest.raises(CodedError) as foreign_cells:
        ReadoutResults.model_validate_json(json.dumps(foreign))
    assert foreign_cells.value.code == "readout.serialization.identity_mismatch"


def test_declared_prior_changes_persisted_spec_identity(tmp_path):
    from increment.estimation.inference import Normal
    from increment.frame import MetricSpec

    store = ParquetResultsStore(tmp_path)
    hashes = []
    for mu in (0.0, 1.0):
        experiment, resolver = _analysis(
            metrics=[MetricSpec(name="value", type="mean", prior=Normal(mu=mu, sigma=0.1))]
        )
        try:
            hashes.append(
                run_views(experiment, resolver, results_store=store).run.analysis_spec_hash
            )
        finally:
            resolver.close()
    assert hashes[0] != hashes[1]


def test_history_keeps_additive_se_and_df_for_clustered_large_offset(tmp_path):
    import math

    origin = float(2**48)
    step = math.ulp(origin)
    values = {
        "unit": ["c0", "c1", "c2", "t0", "t1", "t2"],
        "group": ["control", "control", "control", "treatment", "treatment", "treatment"],
        "store": ["c0", "c1", "c2", "t0", "t1", "t2"],
        "y": [
            origin,
            origin + step,
            origin,
            origin + step,
            origin + 2 * step,
            origin + 2 * step,
        ],
    }
    experiment, resolver = from_frame(
        pd.DataFrame(values),
        shape="summary",
        unit="unit",
        group="group",
        control="control",
        metrics={"y": "mean"},
        cluster="store",
        experiment_id="offset",
    )
    store = ParquetResultsStore(tmp_path)
    try:
        from increment.errors import IncrementRuntimeWarning

        with pytest.warns(IncrementRuntimeWarning):
            saved = run_views(experiment, resolver, results_store=store).run
        run = store.open_run("offset", saved.analysis_spec_hash, saved.run_id).run
        cell = saved.cells[0]
        scope = cell.identity.scope
        assert cell.identity.metric_hash is not None
        assert scope is not None
        assert cell.identity.estimator_id is not None
        assert cell.identity.method_config_hash is not None
        assert cell.identity.method_instance_id is not None
        history = store.history(
            "offset",
            HistorySelector(
                metric_hash=cell.identity.metric_hash,
                estimator_id=cell.identity.estimator_id,
                method_config_hash=cell.identity.method_config_hash,
                method_instance_id=cell.identity.method_instance_id,
                scope_hash=scope.hash(),
                role=cell.identity.key.method_role,
            ),
        )
        retained = cell.retained_row()
        assert retained.abs_se == pytest.approx(0.02946278254943948)
        assert retained.abs_reference_df == pytest.approx(4.0)
        assert history["se"].to_pylist()[0] == pytest.approx(0.02946278254943948)
        assert history["df"].to_pylist()[0] == pytest.approx(4.0)
        assert run.run_id == saved.run_id
    finally:
        resolver.close()


def test_public_analysis_cells_round_trip_through_parquet_store(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        run = _run(rows, cells, scope)
        store = ParquetResultsStore(tmp_path)
        store.put(run)
        handle = store.open_run("exp", "spec", "run-1")
        assert handle.run.source_content_digest == run.source_content_digest
        history = store.history(
            "exp",
            HistorySelector(
                metric_hash="metric",
                estimator_id="t",
                method_config_hash="config",
                method_instance_id="instance",
                scope_hash=scope.hash(),
                role="decision",
            ),
        )
        assert history.schema.field("point").type == pa.float64()
        assert history.num_rows == 1

        assert history["se"].to_pylist()[0] == pytest.approx(
            rows[0].lift.log_se if rows[0].lift is not None else None
        )
        contrast = store.history(
            "exp",
            HistorySelector(
                metric_hash="metric",
                estimator_id="t",
                method_config_hash="config",
                method_instance_id="instance",
                scope_hash=scope.hash(),
                contrast="control:treatment",
                role="decision",
            ),
        )
        assert contrast.num_rows == 1
        arrow = handle.envelope().to_arrow()
        for name in ("point", "lower", "upper", "se", "df"):
            assert arrow.schema.field(name).type == pa.float64()
        expected_se = rows[0].lift.log_se if rows[0].lift is not None else None
        mismatched_method = store.history(
            "exp",
            HistorySelector(
                metric_hash="metric",
                estimator_id="t",
                method_config_hash="different-config",
                method_instance_id="instance",
                scope_hash=scope.hash(),
                role="decision",
            ),
        )
        assert mismatched_method.num_rows == 0
        assert arrow["se"].to_pylist()[0] == pytest.approx(expected_se)
        # An available cell has no reason code in either saved table.
        assert cells[0].components["sampling"][0].state == "available"
        assert arrow["reason_code"].to_pylist()[0] is None
        assert history["reason_code"].to_pylist() == [None]

        conflicting_cells = tuple(
            replace(cell, provenance=replace(cell.provenance, execution_identity_hash="other"))
            for cell in cells
        )
        with pytest.raises(CodedError) as duplicate:
            store.put(replace(run, execution_identity_hash="other", cells=conflicting_cells))
        assert duplicate.value.code == "store.run.duplicate"

        newer_cells = tuple(
            replace(cell, provenance=replace(cell.provenance, run_id="run-2")) for cell in cells
        )
        store.put(_run(rows, newer_cells, scope, run_id="run-2", committed_day=3))
        assert handle.run.run_id == "run-1"
        assert handle.envelope().cells == cells
    finally:
        resolver.close()


def test_run_manifest_keeps_artifact_provenance_separate_from_content_digest(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        manifest_digest = "sha256:" + "a" * 64
        relation_digests = (("exposures", "sha256:" + "b" * 64),)
        cells = tuple(
            replace(
                cell,
                provenance=replace(
                    cell.provenance,
                    artifact_manifest_sha256=manifest_digest,
                    artifact_relation_digests=relation_digests,
                ),
            )
            for cell in cells
        )
        run = _run(rows, cells, scope)
        assert run.artifact_manifest_sha256 == manifest_digest
        assert run.artifact_relation_digests == relation_digests
        assert run.source_content_digest != manifest_digest

        store = ParquetResultsStore(tmp_path)
        store.put(run)
        restored = store.open_run("exp", "spec", "run-1").run
        assert restored.artifact_manifest_sha256 == manifest_digest
        assert restored.artifact_relation_digests == relation_digests
        assert restored.source_content_digest == run.source_content_digest
    finally:
        resolver.close()


def test_run_requires_every_cell_in_scope_mapping():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        run = _run(rows, cells, scope)
        with pytest.raises(CodedError) as error:
            replace(run, cell_scope_hashes=())
        assert error.value.code == "store.run.scope_mapping_invalid"
    finally:
        resolver.close()


def test_run_rejects_cell_provenance_from_another_execution():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        bad_cells = (
            replace(
                cells[0],
                provenance=replace(
                    cells[0].provenance,
                    run_id="other-run",
                    execution_identity_hash="other-implementation-pin",
                ),
            ),
            *cells[1:],
        )
        with pytest.raises(CodedError) as error:
            _run(rows, bad_cells, scope)
        assert error.value.code == "store.run.provenance_mismatch"
    finally:
        resolver.close()


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("experiment_id", "other-experiment", "store.run.identity_mismatch"),
        ("analysis_spec_hash", "other-spec", "store.run.scope_mapping_invalid"),
    ],
)
def test_run_rejects_cell_spec_or_experiment_outside_manifest(field, value, code):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        identity = cells[0].identity.model_copy(update={field: value})
        bad_cell = replace(cells[0], identity=identity)
        with pytest.raises(CodedError) as error:
            _run(rows, (bad_cell, *cells[1:]), scope)
        assert error.value.code == code
    finally:
        resolver.close()


def test_result_cell_rejects_snapshot_that_differs_from_identity():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, _scope = _cells(rows)
        with pytest.raises(CodedError) as error:
            replace(cells[0], source_snapshot_id="other-snapshot")
        assert error.value.code == "results.cell.schema_unsupported"
    finally:
        resolver.close()


def test_run_rejects_population_scope_that_differs_from_cell():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        identity = cells[0].identity.model_copy(
            update={"scope": View(view="run", grain="total", population="triggered")}
        )
        bad_cell = replace(cells[0], identity=identity)
        with pytest.raises(CodedError) as error:
            _run(rows, (bad_cell, *cells[1:]), scope)
        assert error.value.code == "store.run.identity_mismatch"
    finally:
        resolver.close()


def test_run_rejects_mismatched_segment_scope_descriptor():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        key = cells[0].identity.key.model_copy(
            update={"kind": "segment", "dimension": "country", "dimension_value": "US"}
        )
        identity = cells[0].identity.model_copy(
            update={
                "key": key,
                "scope": View(
                    view="breakout",
                    grain="total",
                    segment=({"property": "other_dimension", "source": None},),
                ),
            }
        )
        bad_cell = replace(cells[0], identity=identity)
        with pytest.raises(CodedError) as error:
            _run(rows, (bad_cell, *cells[1:]), scope)
        assert error.value.code == "store.run.identity_mismatch"
    finally:
        resolver.close()


def test_null_numeric_fields_keep_their_declared_arrow_type():
    experiment, resolver = _analysis()
    try:
        cells = view_readout(experiment, resolver).as_cells()
        nullable_cells = (replace(cells[0], summary=None),)
        table = ResultCell.to_arrow(nullable_cells)
        assert table.num_rows
        assert table.schema.field("point").type == pa.float64()
        assert table["point"].to_pylist() == [None]
    finally:
        resolver.close()


def test_manifest_commits_retained_cell_payload_bytes():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        run = _run(rows, cells, scope)
        changed_summary = replace(cells[0].summary, point=cells[0].summary.point + 1)
        changed_cell = replace(cells[0], summary=changed_summary)
        changed_run = replace(run, cells=(changed_cell, *cells[1:]))
        assert changed_run.manifest_hash != run.manifest_hash
    finally:
        resolver.close()


def test_open_run_ignores_corrupt_records_for_other_experiments(tmp_path):
    import json

    import pyarrow.parquet as pq

    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells_a, scope_a = _cells(
            rows,
            run_id="run-a",
            experiment_id="exp-a",
            analysis_spec_hash="spec-a",
        )
        cells_b, scope_b = _cells(
            rows,
            run_id="run-b",
            experiment_id="exp-b",
            analysis_spec_hash="spec-b",
        )
        store = ParquetResultsStore(tmp_path)
        store.put(
            _run(
                rows,
                cells_a,
                scope_a,
                run_id="run-a",
                experiment_id="exp-a",
                analysis_spec_hash="spec-a",
            )
        )
        store.put(
            _run(
                rows,
                cells_b,
                scope_b,
                run_id="run-b",
                experiment_id="exp-b",
                analysis_spec_hash="spec-b",
            )
        )
        corrupt = next(
            path
            for path in tmp_path.glob("*.parquet")
            if json.loads(pq.read_schema(path).metadata[b"increment.run_manifest.v2"])["run_id"]
            == "run-b"
        )
        table = pq.read_table(corrupt)
        identity_index = table.schema.get_field_index("identity")
        table = table.set_column(
            identity_index,
            table.schema.field(identity_index),
            pa.array(["not json"] * table.num_rows),
        )
        pq.write_table(table, corrupt)

        assert store.open_run("exp-a", "spec-a").run.run_id == "run-a"
        history = store.history(
            "exp-a",
            HistorySelector(
                metric_hash="metric",
                estimator_id="t",
                method_config_hash="config",
                method_instance_id="instance",
                scope_hash=scope_a.hash(),
                role="decision",
            ),
        )
        assert history.num_rows == 1
    finally:
        resolver.close()


def test_manifest_rejects_tampered_scope_analysis_hashes(tmp_path):
    import json

    import pyarrow.parquet as pq

    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        run = _run(rows, cells, scope)
        store = ParquetResultsStore(tmp_path)
        store.put(run)
        path = next(tmp_path.glob("*.parquet"))
        table = pq.read_table(path)
        metadata = dict(table.schema.metadata or {})
        manifest = json.loads(metadata[b"increment.run_manifest.v2"])
        manifest["scope_analysis_hashes"].append("sha256:unused")
        metadata[b"increment.run_manifest.v2"] = json.dumps(
            manifest, sort_keys=True, separators=(",", ":")
        ).encode()
        pq.write_table(table.replace_schema_metadata(metadata), path)

        with pytest.raises(CodedError) as error:
            store.open_run("exp", "spec", "run-1")
        assert error.value.code == "store.run.corrupt"
    finally:
        resolver.close()


def test_discovery_rejects_manifest_routing_coordinates_that_do_not_match_file(tmp_path):
    import json

    import pyarrow.parquet as pq

    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        store = ParquetResultsStore(tmp_path)
        store.put(_run(rows, cells, scope))
        path = next(tmp_path.glob("*.parquet"))
        table = pq.read_table(path)
        metadata = dict(table.schema.metadata or {})
        manifest = json.loads(metadata[b"increment.run_manifest.v2"])
        manifest["experiment_id"] = "other-experiment"
        metadata[b"increment.run_manifest.v2"] = json.dumps(
            manifest, sort_keys=True, separators=(",", ":")
        ).encode()
        pq.write_table(table.replace_schema_metadata(metadata), path)

        with pytest.raises(CodedError) as error:
            store.open_run("exp", "spec")
        assert error.value.code == "store.run.corrupt"
    finally:
        resolver.close()


@pytest.mark.parametrize("manifest_payload", [b"{}", b"null"])
def test_malformed_run_manifest_is_reported_during_discovery(tmp_path, manifest_payload):
    import pyarrow.parquet as pq

    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        store = ParquetResultsStore(tmp_path)
        store.put(_run(rows, cells, scope))
        path = next(tmp_path.glob("*.parquet"))
        table = pq.read_table(path)
        metadata = dict(table.schema.metadata or {})
        metadata[b"increment.run_manifest.v2"] = manifest_payload
        pq.write_table(table.replace_schema_metadata(metadata), path)

        with pytest.raises(CodedError) as error:
            store.open_run("exp", "spec")
        assert error.value.code == "store.run.corrupt"

        with pytest.raises(CodedError) as error:
            store.history(
                "exp",
                HistorySelector(
                    "metric",
                    estimator_id="t",
                    method_config_hash="config",
                    method_instance_id="instance",
                    scope_hash="scope",
                ),
            )
        assert error.value.code == "store.run.corrupt"
    finally:
        resolver.close()


def _saved_run_path(tmp_path: Path) -> Path:
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        ParquetResultsStore(tmp_path).put(_run(rows, cells, scope))
    finally:
        resolver.close()
    return next(tmp_path.glob("*.parquet"))


@pytest.mark.integration
def test_joint_manifest_binds_paired_digest_on_reopen(tmp_path):
    experiment, reader = _analysis()
    try:
        result = run_views(experiment, reader)
    finally:
        reader.close()
    assert isinstance(result.run, Run)
    pin = "sha256:" + "1" * 64
    other_pin = "sha256:" + "2" * 64
    joint = replace(result.run, manifest_version=4, joint_evidence_sha256=pin)
    assert replace(joint, joint_evidence_sha256=other_pin).manifest_hash != joint.manifest_hash
    store = ParquetResultsStore(tmp_path)
    key = (joint.experiment_id, joint.analysis_spec_hash, joint.run_id)
    store.put(joint)
    restored = store.open_run(*key).run
    assert restored.joint_evidence_sha256 == pin
    assert restored.manifest_hash == joint.manifest_hash

    path = next(tmp_path.glob("*.parquet"))
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata or {})
    manifest_key = b"increment.run_manifest.v4"
    manifest = json.loads(metadata[manifest_key])
    manifest["joint_evidence_sha256"] = other_pin
    metadata[manifest_key] = json.dumps(manifest).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    with pytest.raises(CodedError) as error:
        store.open_run(*key)
    assert error.value.code == "store.run.corrupt"


def _save_run_under_manifest_v3(tmp_path: Path) -> None:
    path = _saved_run_path(tmp_path)
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata or {})
    metadata[b"increment.run_manifest.v3"] = metadata.pop(b"increment.run_manifest.v2")
    pq.write_table(table.replace_schema_metadata(metadata), path)


_UNSUPPORTED_MANIFEST_CONTEXT = {
    "found": ("increment.run_manifest.v3",),
    "supported": ("increment.run_manifest.v2", "increment.run_manifest.v4"),
}


def test_open_run_by_id_with_an_unknown_manifest_version_refuses_with_code(tmp_path):
    _save_run_under_manifest_v3(tmp_path)

    with pytest.raises(CodedError) as error:
        ParquetResultsStore(tmp_path).open_run("exp", "spec", "run-1")
    assert error.value.code == "store.run.manifest_unsupported"
    assert dict(error.value.context) == _UNSUPPORTED_MANIFEST_CONTEXT


def test_open_run_scan_with_an_unknown_manifest_version_refuses_with_code(tmp_path):
    _save_run_under_manifest_v3(tmp_path)

    with pytest.raises(CodedError) as error:
        ParquetResultsStore(tmp_path).open_run("exp", "spec")
    assert error.value.code == "store.run.manifest_unsupported"
    assert dict(error.value.context) == _UNSUPPORTED_MANIFEST_CONTEXT

    with pytest.raises(CodedError) as listing_error:
        ParquetResultsStore(tmp_path).saved_runs("exp")
    assert listing_error.value.code == "store.run.manifest_unsupported"
    assert dict(listing_error.value.context) == _UNSUPPORTED_MANIFEST_CONTEXT


def test_open_run_with_a_future_result_kind_refuses_with_the_results_code(tmp_path):
    path = _saved_run_path(tmp_path)
    table = pq.read_table(path)
    rows = table.to_pylist()
    for row in rows:
        row.update(
            row_kind="harm_bounds",
            row_payload=json.dumps({"payload_version": 1, "data": {}}),
            retained_row=None,
        )
        for component in ("sampling", "posterior", "sequential"):
            row[component] = {**row[component], "construction": None, "kind": None, "supports": []}
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    store = ParquetResultsStore(tmp_path)

    for operation in (
        lambda: store.open_run("exp", "spec", "run-1"),
        lambda: store.open_run("exp", "spec"),
    ):
        with pytest.raises(CodedError) as error:
            operation()
        assert error.value.code == "results.cell.schema_unsupported"
        assert error.value.context["row_kind"] == "harm_bounds"


def test_open_run_with_a_legacy_envelope_refuses_with_the_contrast_code(tmp_path):
    from tests.estimation.test_unit_cycle_envelope import envelope
    from tests.test_readouts_switchback import _assignment, _switchback_analysis

    reference = envelope(p=0.5, cycles=2).model_copy(update={"assignment": _assignment()})
    experiment, resolver = _switchback_analysis(reference)
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        ParquetResultsStore(tmp_path).put(_run(rows, cells, scope))
    finally:
        resolver.close()
    path = next(tmp_path.glob("*.parquet"))
    table = pq.read_table(path)
    stored = table.to_pylist()
    for row in stored:
        payload = json.loads(row["row_payload"])
        # An envelope saved before the result recorded its rejection side.
        del payload["data"]["residual_side"]
        row["row_payload"] = json.dumps(payload)
    pq.write_table(pa.Table.from_pylist(stored, schema=table.schema), path)
    store = ParquetResultsStore(tmp_path)

    for operation in (
        lambda: store.open_run("exp", "spec", "run-1"),
        lambda: store.open_run("exp", "spec"),
        lambda: store.history(
            "exp",
            HistorySelector(
                metric_hash="metric",
                estimator_id="t",
                method_config_hash="config",
                method_instance_id="instance",
                scope_hash=scope.hash(),
            ),
        ),
    ):
        with pytest.raises(CodedError) as error:
            operation()
        assert error.value.code == "estimation.contrast.legacy_envelope"
        assert dict(error.value.context) == {
            "missing_fields": ("residual_side",),
            "remedy": "recompute_from_source",
        }


def test_run_commit_time_cannot_precede_capture_time():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        run = _run(rows, cells, scope)
        with pytest.raises(CodedError) as error:
            replace(run, captured_at=datetime(2026, 1, 3, tzinfo=UTC))
        assert error.value.code == "store.run.timestamp_invalid"
    finally:
        resolver.close()


def test_run_rejects_missing_requested_metadata():
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        run = _run(rows, cells, scope)
        with pytest.raises(CodedError) as error:
            replace(run, metadata=None)
        assert error.value.code == "store.run.metadata_mismatch"
    finally:
        resolver.close()


def test_concurrent_parquet_put_has_one_immutable_winner(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        run = _run(rows, cells, scope)
        store = ParquetResultsStore(tmp_path)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(store.put, run) for _ in range(2)]
            outcomes = []
            for future in futures:
                try:
                    future.result()
                except CodedError as error:
                    outcomes.append(error.code)
                else:
                    outcomes.append("committed")
        assert outcomes.count("committed") == 1
        assert outcomes.count("store.run.duplicate") == 1
    finally:
        resolver.close()


def test_explicit_run_open_ignores_corrupt_unrelated_parquet(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        healthy = _run(rows, cells, scope)
        other_cells = tuple(
            replace(cell, provenance=replace(cell.provenance, run_id="other")) for cell in cells
        )
        other = _run(rows, other_cells, scope, run_id="other")
        store = ParquetResultsStore(tmp_path)
        store.put(healthy)
        store.put(other)
        import json

        import pyarrow.parquet as pq

        unrelated = next(
            path
            for path in tmp_path.glob("*.parquet")
            if json.loads(pq.read_metadata(path).metadata[b"increment.run_manifest.v2"])["run_id"]
            == "other"
        )
        unrelated.write_bytes(b"corrupt unrelated run")

        assert store.open_run("exp", "spec", "run-1").run.run_id == "run-1"
    finally:
        resolver.close()


def test_explicit_open_rejects_a_different_valid_run_at_requested_path(tmp_path):
    import json

    import pyarrow.parquet as pq

    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        requested_cells, scope = _cells(rows)
        requested = _run(rows, requested_cells, scope)
        foreign_cells, foreign_scope = _cells(
            rows,
            run_id="foreign-run",
            experiment_id="foreign-exp",
            analysis_spec_hash="foreign-spec",
        )
        foreign = _run(
            rows,
            foreign_cells,
            foreign_scope,
            run_id="foreign-run",
            experiment_id="foreign-exp",
            analysis_spec_hash="foreign-spec",
        )
        store = ParquetResultsStore(tmp_path)
        store.put(requested)
        store.put(foreign)
        records = {
            json.loads(pq.read_schema(path).metadata[b"increment.run_manifest.v2"])["run_id"]: path
            for path in tmp_path.glob("*.parquet")
        }
        records["run-1"].write_bytes(records["foreign-run"].read_bytes())

        with pytest.raises(CodedError) as error:
            store.open_run("exp", "spec", "run-1")
        assert error.value.code == "store.run.corrupt"
    finally:
        resolver.close()


def _rewrite_manifest(path: Path, **changes) -> None:
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata or {})
    manifest = json.loads(metadata.pop(b"increment.run_manifest.v2"))
    manifest.update(changes)
    key = (
        b"increment.run_manifest.v4"
        if manifest["manifest_version"] == 4
        else b"increment.run_manifest.v2"
    )
    metadata[key] = json.dumps(manifest).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)


def test_latest_history_and_listing_reject_unreadable_committed_parquet_records(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        older_cells = tuple(
            replace(cell, provenance=replace(cell.provenance, run_id="older")) for cell in cells
        )
        older = _run(rows, older_cells, scope, run_id="older", committed_day=2)
        newer_cells = tuple(
            replace(cell, provenance=replace(cell.provenance, run_id="newer")) for cell in cells
        )
        newer = _run(rows, newer_cells, scope, run_id="newer", committed_day=3)
        store = ParquetResultsStore(tmp_path)
        store.put(older)
        store.put(newer)
        records = {
            json.loads(pq.read_schema(path).metadata[b"increment.run_manifest.v2"])["run_id"]: path
            for path in tmp_path.glob("*.parquet")
        }
        original = records["newer"].read_bytes()
        variants = {
            "whole file": lambda path: path.write_bytes(b"unreadable committed record"),
            "naive time": lambda path: _rewrite_manifest(path, committed_at="2026-01-03T00:00:00"),
            "null digest": lambda path: _rewrite_manifest(
                path, manifest_version=4, joint_evidence_sha256=None
            ),
            "malformed digest": lambda path: _rewrite_manifest(
                path, manifest_version=4, joint_evidence_sha256="sha256:abc"
            ),
            "malformed manifest hash": lambda path: _rewrite_manifest(
                path, manifest_hash="sha256:abc"
            ),
        }
        selector = HistorySelector(
            metric_hash="metric",
            estimator_id="t",
            method_config_hash="config",
            method_instance_id="instance",
            scope_hash=scope.hash(),
        )

        for name, damage in variants.items():
            records["newer"].write_bytes(original)
            damage(records["newer"])
            for operation in (
                lambda: store.open_run("exp", "spec"),
                lambda: store.history("exp", selector),
                lambda: store.saved_runs("exp"),
            ):
                with pytest.raises(CodedError) as error:
                    operation()
                assert error.value.code == "store.run.corrupt", name
                assert Path(str(error.value.context["path"])) == records["newer"], name
            if name == "whole file":
                with pytest.raises(CodedError) as other:
                    store.saved_runs("another")
                assert other.value.code == "store.run.corrupt"
            else:
                assert store.saved_runs("another") == (), name

        records["newer"].write_bytes(original)
        variants["whole file"](records["newer"])
        with pytest.raises(CodedError) as error:
            store.saved_runs("exp")
        set_aside = tmp_path / "set-aside"
        set_aside.mkdir()
        Path(str(error.value.context["path"])).rename(set_aside / "damaged.parquet")
        assert [item.run_id for item in store.saved_runs("exp")] == ["older"]
    finally:
        resolver.close()


def _save(store, rows, *, run_id, experiment_id="exp", analysis_spec_hash="spec", committed_day=2):
    cells, scope = _cells(
        rows, run_id=run_id, experiment_id=experiment_id, analysis_spec_hash=analysis_spec_hash
    )
    run = _run(
        rows,
        cells,
        scope,
        run_id=run_id,
        experiment_id=experiment_id,
        analysis_spec_hash=analysis_spec_hash,
        committed_day=committed_day,
    )
    store.put(run)
    return run


def test_listing_a_bad_manifest_digest_names_the_runs_id_and_path(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        store = ParquetResultsStore(tmp_path)
        _save(store, rows, run_id="run-1")
        (path,) = tmp_path.glob("*.parquet")
        _rewrite_manifest(path, manifest_hash="sha256:abc")

        with pytest.raises(CodedError) as error:
            store.saved_runs("exp")

        assert error.value.code == "store.run.corrupt"
        assert error.value.context["run_id"] == path.stem
        assert Path(str(error.value.context["path"])) == path
    finally:
        resolver.close()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files whatever their mode")
def test_a_run_file_that_cannot_be_read_raises_the_operating_system_error(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        store = ParquetResultsStore(tmp_path)
        _save(store, rows, run_id="run-1")
        (path,) = tmp_path.glob("*.parquet")
        path.chmod(0)
        try:
            for operation in (
                lambda: store.saved_runs("exp"),
                lambda: store.open_run("exp", "spec"),
                lambda: store.open_run("exp", "spec", "run-1"),
            ):
                with pytest.raises(PermissionError):
                    operation()
        finally:
            path.chmod(0o600)
    finally:
        resolver.close()


class _TimingOutFile:
    """A run file whose reads fail the way a stalled network file system does."""

    def __init__(self, handle):
        self._handle = handle

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._handle.close()

    def read(self, *args):
        raise OSError(errno.ETIMEDOUT, "read timed out")

    def __getattr__(self, name):
        return getattr(self._handle, name)


def test_a_run_file_whose_read_times_out_raises_the_operating_system_error(tmp_path, monkeypatch):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        store = ParquetResultsStore(tmp_path)
        _save(store, rows, run_id="run-1")
        original = Path.open

        def timing_out_open(self, *args, **kwargs):
            handle = original(self, *args, **kwargs)
            return _TimingOutFile(handle) if self.suffix == ".parquet" else handle

        monkeypatch.setattr(Path, "open", timing_out_open)
        for operation in (
            lambda: store.saved_runs("exp"),
            lambda: store.open_run("exp", "spec"),
            lambda: store.open_run("exp", "spec", "run-1"),
        ):
            with pytest.raises(TimeoutError):
                operation()
    finally:
        resolver.close()


def test_saved_runs_lists_one_experiments_runs_from_their_manifests(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        store = ParquetResultsStore(tmp_path)
        first = _save(store, rows, run_id="run-1", analysis_spec_hash="aaa", committed_day=2)
        second = _save(store, rows, run_id="run-1", analysis_spec_hash="bbb", committed_day=3)
        damaged_run = _save(
            store, rows, run_id="damaged", analysis_spec_hash="aaa", committed_day=4
        )
        v3_cells, v3_scope = _cells(rows, run_id="v3", analysis_spec_hash="aaa")
        v3 = replace(
            _run(rows, v3_cells, v3_scope, run_id="v3", analysis_spec_hash="aaa", committed_day=5),
            manifest_version=3,
        )
        store.put(v3)
        _save(store, rows, run_id="run-1", experiment_id="exp-b", analysis_spec_hash="aaa")
        damaged = tmp_path / f"{run_record_key('exp', 'aaa', 'damaged')}.parquet"
        table = pq.read_table(damaged)
        footer = table.schema.metadata
        index = table.schema.get_field_index("identity")
        table = table.set_column(
            index, table.schema.field(index), pa.array(["not json"] * table.num_rows)
        )
        pq.write_table(table.replace_schema_metadata(footer), damaged)
        pq.write_table(pa.table({"x": [1]}), tmp_path / "export.parquet")

        listed = store.saved_runs("exp")
    finally:
        resolver.close()
    assert [(i.analysis_spec_hash, i.run_id) for i in listed] == [
        ("aaa", "run-1"),
        ("bbb", "run-1"),
        ("aaa", "damaged"),
        ("aaa", "v3"),
    ]
    assert all(i.experiment_id == "exp" and i.metrics == ("value",) for i in listed)
    assert all(i.paired is False for i in listed)
    assert listed[0].committed_at == first.committed_at
    assert listed[0].manifest_hash == first.manifest_hash
    assert listed[1].committed_at == second.committed_at
    assert listed[1].manifest_hash == second.manifest_hash
    assert listed[2].committed_at == damaged_run.committed_at
    assert listed[2].manifest_hash == damaged_run.manifest_hash
    assert listed[3].committed_at == v3.committed_at
    assert listed[3].manifest_hash == v3.manifest_hash
    for item in listed:
        if item.run_id == "damaged":
            continue
        reopened = store.open_run(item.experiment_id, item.analysis_spec_hash, item.run_id).run
        assert reopened.committed_at == item.committed_at
        assert reopened.manifest_hash == item.manifest_hash
    with pytest.raises(CodedError) as error:
        store.open_run("exp", "aaa", "damaged")
    assert error.value.code == "store.run.corrupt"
    assert store.saved_runs("absent") == ()
    assert ParquetResultsStore(tmp_path / "empty").saved_runs("exp-a") == ()


def test_saved_runs_and_latest_break_save_time_ties_by_run_id_then_analysis(tmp_path):
    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        store = ParquetResultsStore(tmp_path)
        for experiment_id, analysis, run_id in (
            ("exp-a", "aaa", "run-1"),
            ("exp-a", "aaa", "run-2"),
            ("exp-a", "bbb", "run-1"),
            ("exp-b", "aaa", "run-1"),
            ("exp-b", "aaa", "run-2"),
            *(("exp-c", f"hash-{n}", "run-1") for n in range(6)),
        ):
            _save(
                store,
                rows,
                run_id=run_id,
                experiment_id=experiment_id,
                analysis_spec_hash=analysis,
                committed_day=2,
            )
        # Listing order is by save time, run ID, then analysis hash; none follows file
        # names (run-1 sorts first in exp-a, last in exp-b) and directory order is
        # arbitrary, so a store keeping either would fail one of these cases.
        assert run_record_key("exp-a", "aaa", "run-1") < run_record_key("exp-a", "aaa", "run-2")
        assert run_record_key("exp-b", "aaa", "run-1") > run_record_key("exp-b", "aaa", "run-2")
        assert run_record_key("exp-a", "aaa", "run-1") > run_record_key("exp-a", "bbb", "run-1")

        assert [(i.analysis_spec_hash, i.run_id) for i in store.saved_runs("exp-a")] == [
            ("aaa", "run-1"),
            ("bbb", "run-1"),
            ("aaa", "run-2"),
        ]
        assert [(i.analysis_spec_hash, i.run_id) for i in store.saved_runs("exp-b")] == [
            ("aaa", "run-1"),
            ("aaa", "run-2"),
        ]
        assert store.open_run("exp-a", "aaa").run.run_id == "run-2"
        assert store.open_run("exp-b", "aaa").run.run_id == "run-2"
        # One run ID under many analyses leaves only the analysis hash to order them.
        assert [i.analysis_spec_hash for i in store.saved_runs("exp-c")] == [
            f"hash-{n}" for n in range(6)
        ]
    finally:
        resolver.close()


@pytest.mark.integration
def test_saved_runs_name_metrics_methods_and_paired_outcomes(tmp_path):
    import numpy as np

    from increment import CupedCovariate, Method, MetricSpec, Randomized
    from increment.evidence import BreakoutIdentity
    from increment.portfolio import JointProtocol, capture_joint

    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "unit": [f"u{index}" for index in range(80)],
            "arm": ["control"] * 40 + ["treatment"] * 40,
            "country": ["us", "ca"] * 40,
            "revenue": rng.normal(10, 2, 80),
            "orders": rng.normal(3, 1, 80),
            "pre_revenue": rng.normal(10, 2, 80),
        }
    )
    unadjusted = Method.unadjusted(name="unadjusted")
    cuped = Method.cuped(
        covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing="impute"),
        name="cuped",
    )

    def build(metrics, **options):
        return from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            experiment_id="checkout",
            design=Randomized(
                control_group="control",
                allocation={"control": 1, "treatment": 1},
                allocation_scheme="independent",
            ),
            metrics=metrics,
            **options,
        )

    store = ParquetResultsStore(tmp_path)
    for run_id, metrics, options in (
        ("plain", [MetricSpec(name="revenue", decision_method=unadjusted)], {}),
        ("cuped", [MetricSpec(name="revenue", decision_method=cuped)], {}),
        (
            "segments",
            [
                MetricSpec(
                    name="revenue", decision_method=unadjusted, sensitivity_methods=(cuped,)
                ),
                MetricSpec(name="orders"),
            ],
            {"breakouts": ["country"]},
        ),
    ):
        experiment, reader = build(metrics, **options)
        if run_id == "segments":
            experiment = experiment.with_views(
                View.breakout((BreakoutIdentity("country", source=None),))
            )
        try:
            run_views(experiment, reader, results_store=store, run_id=run_id)
        finally:
            reader.close()
    experiment, reader = build([MetricSpec(name="revenue"), MetricSpec(name="orders")])
    with reader:
        joint = capture_joint(
            experiment, reader, protocol=JointProtocol(metrics=("orders", "revenue"))
        )
    joint.save(store)

    listed = {item.run_id: item for item in store.saved_runs("checkout")}
    assert {
        run_id: (item.metrics, item.methods, item.paired)
        for run_id, item in listed.items()
        if run_id != joint.run.run_id
    } == {
        "plain": (("revenue",), ("unadjusted",), False),
        "cuped": (("revenue",), ("cuped",), False),
        "segments": (("orders", "revenue"), ("cuped", "unadjusted"), False),
    }
    assert listed[joint.run.run_id].metrics == ("orders", "revenue")
    assert listed[joint.run.run_id].paired is True


def test_saved_runs_refuses_a_blank_experiment_id(tmp_path):
    store = ParquetResultsStore(tmp_path)
    for call in (
        lambda: store.saved_runs(""),
        lambda: store.saved_runs(None),  # ty: ignore[invalid-argument-type]
    ):
        with pytest.raises(CodedError) as error:
            call()
        assert error.value.code == "store.run.identity_incomplete"
        assert error.value.context["field"] == "experiment_id"


def test_contrast_selector_matches_control_labels_containing_colons(tmp_path):
    experiment, resolver = _analysis(control="control:v1")
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        store = ParquetResultsStore(tmp_path)
        store.put(_run(rows, cells, scope))

        history = store.history(
            "exp",
            HistorySelector(
                metric_hash="metric",
                estimator_id="t",
                method_config_hash="config",
                method_instance_id="instance",
                scope_hash=scope.hash(),
                contrast="control:v1:treatment",
            ),
        )
        assert history.num_rows == 1
    finally:
        resolver.close()


def test_compiled_plan_binding_round_trips_with_run_manifest(tmp_path):
    from increment import AnalysisPlan
    from increment.frame import MetricSpec, synthesise_metric
    from increment.kernel.contracts import CompiledPlanBinding, Registration
    from increment.plan import compile_decision_plan

    experiment, resolver = _analysis()
    try:
        rows = view_readout(experiment, resolver)
        cells, scope = _cells(rows)
        compiled = compile_decision_plan(
            AnalysisPlan(primary="revenue"),
            [synthesise_metric(MetricSpec(name="revenue", type="mean"))],
            path="frame",
        )
        registration = Registration.from_plan(compiled)
        run = replace(
            _run(rows, cells, scope),
            registration_hash=registration.registration_hash,
            decision_plan=CompiledPlanBinding.from_plan(registration, compiled),
        )
        store = ParquetResultsStore(tmp_path)
        store.put(run)

        restored = store.open_run("exp", "spec", "run-1").run

        assert restored.manifest_version == 3
        assert restored.decision_plan == run.decision_plan
        assert restored.manifest_hash == run.manifest_hash
    finally:
        resolver.close()
