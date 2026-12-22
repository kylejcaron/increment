"""Continuous public analysis, wire, capture and reporting contracts."""

from datetime import date, timedelta
from fractions import Fraction as F
from typing import Any

import pytest

from increment import View, from_frame, from_moments
from increment.breakout.estimates import DailyLiftEstimate, LiftEstimates
from increment.errors import CapabilityError
from increment.estimation.sequential_result import AsymptoticSequentialResult
from increment.estimators import AsymptoticMean, JointReveal, SequentialCell
from increment.frame import MetricSpec, synthesise_metric
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan, InferenceSpec, MultiplicitySpec
from increment.semantics.sequential import ScalarMeanModel
from increment.sequential_source import frame_observation_mapping, sequential_definition_id
from increment.sequential_state import (
    SequentialSnapshot,
    declare_sequential_freeze,
    declare_sequential_freeze_cells,
    snapshot_from_json,
)
from increment.workflows import capture_sequential, export_moments, sequential_snapshot
from tests.analysis_factory import view_readout
from tests.asymptotic_cases import mean_capture, mean_model, mean_records, mean_registration


def _plan(
    specs,
    *,
    cells=None,
    panel=False,
    secondary=False,
    start=2,
    uncorrected=False,
    law="scalar_mean",
):
    design = Randomized(control_group="control")
    registration = mean_registration(
        definitions_id=sequential_definition_id(
            [synthesise_metric(s) for s in specs],
            design,
            transformations=specs,
            source_mapping=frame_observation_mapping(
                unit="unit",
                group="arm",
                date="day" if panel else None,
                exposure_date="exposed" if panel else "exposure",
            ),
        ),
        models=tuple(
            mean_model(
                s.name,
                start_count=start[s.name] if isinstance(start, dict) else start,
                law=law,
            )
            for s in specs
        ),
        cells=cells,
    )
    return AnalysisPlan(
        primary=None if secondary else specs[0].name,
        secondaries=[s.name for s in specs] if secondary else (),
        view_multiplicity=MultiplicitySpec(correction="none" if uncorrected else "bonferroni")
        if cells and cells[0].segment
        else None,
        inference=InferenceSpec(kind="asymptotic_mean", registration=registration),
    )


def _frame(control, treatment, *, offset=0):
    import pandas as pd

    return pd.DataFrame(
        [
            {"unit": r["unit_id"], "arm": r["group_id"], "exposure": i, **r["values"]}
            for i, r in enumerate(mean_records(control, treatment, offset=offset))
        ]
    )


def _analysis(frame, specs, plan, *, design=None):
    return from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control" if design is None else None,
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        design=design,
        exposure_date="exposure",
    )


def _row(analysis: tuple[Any, Any], **kwargs):
    rows = view_readout(*analysis, **kwargs)
    assert isinstance(rows, LiftEstimates)
    return rows[0]


@pytest.mark.slow
def test_analysis_wire_export_replay_and_truthful_numeric_columns(tmp_path):
    import pandas as pd
    import pyarrow.parquet as pq

    specs = [MetricSpec(name="outcome", type="mean")]
    plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="asymptotic_mean"))
    frame = _frame([1, 2, 3] * 30, [7, 10, 13] * 30)
    analysis = _analysis(
        frame,
        specs,
        plan,
        design=Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5}),
    )
    rows = view_readout(*analysis)
    assert isinstance(rows, LiftEstimates)
    row = rows[0]
    assert row.stat_sig()
    assert row.inference == "asymptotic_mean"
    snapshot = sequential_snapshot(*analysis)
    frame.loc[:, "outcome"] = 0
    assert _row(analysis) == row
    assert capture_sequential(*analysis, finalized=True, previous=snapshot) == snapshot
    path = tmp_path / "continuous.parquet"
    export_moments(*analysis, path=path)
    replay = from_moments(pq.read_table(path).to_pylist(), metrics=specs, control="control")
    assert sequential_snapshot(*replay) == snapshot
    assert _row(replay) == row
    projected = view_readout(*replay).to_frame(backend="pandas")
    assert isinstance(projected, pd.DataFrame)
    assert projected["sequential_log_e"].isna().iloc[0]
    assert projected["sequential_validity_regime"].iloc[0] == "asymptotic_sequential"
    assert projected["sequential_lower"].iloc[0] > 0
    from increment.tables import estimates_to_readout

    displayed = estimates_to_readout([row])[0]
    assert displayed["sequential_log_e"] is None
    assert displayed["sequential_validity_regime"] == "asymptotic_sequential"
    assert displayed["posterior_prob_favorable"] is None


def _ebh_family_run():
    """Four asymptotic secondaries under e-BH at q=0.10; only ``s1`` moves."""
    import pandas as pd

    from increment import run

    shifts = {"s1": 3.0, "s2": 0.0, "s3": 0.0, "s4": 0.0}
    frame = pd.DataFrame(
        [
            {
                "unit": f"{i:04d}-{arm}",
                "arm": arm,
                "exposure": i,
                **{
                    name: float(i % 5) + (shift if arm == "treatment" else 0.0)
                    for name, shift in shifts.items()
                },
            }
            for i in range(100)
            for arm in ("control", "treatment")
        ]
    )
    return run(
        *from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            design=Randomized(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.5},
                allocation_scheme="independent",
            ),
            metrics=[MetricSpec(name=name, type="mean") for name in shifts],
            plan=AnalysisPlan(
                secondaries=list(shifts), q=0.10, inference=InferenceSpec(kind="asymptotic_mean")
            ),
            exposure_date="exposure",
        )
    )


def test_ebh_rows_report_family_size():
    import polars as pl

    projected = _ebh_family_run().to_frame(backend="polars")
    assert projected["family_procedure"].to_list() == ["e_bh"] * 4
    assert projected["family_size"].to_list() == [4] * 4
    assert projected.schema["sequential_log_e"] == pl.Float64
    assert projected["sequential_log_e"].null_count() == 4


@pytest.mark.slow
def test_public_stopping_freezes_first_crossing_and_rejects_rewritten_prefix():
    import pandas as pd

    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    previous = None
    stopped_row = None
    stop_pairs = None
    for pairs in (2, 4, 8, 16, 32, 80):
        current = _analysis(records.iloc[: 2 * pairs].copy(), specs, plan)
        previous = sequential_snapshot(*current, previous=previous)
        row = _row(current)
        if row.stat_sig():
            stopped_row = row.require_asymptotic_sequential_result()
            stop_pairs = pairs
            break
    assert stopped_row is not None
    assert stop_pairs is not None
    experiment, resolver = _analysis(records.iloc[: 2 * stop_pairs].copy(), specs, plan)
    declared = capture_sequential(
        experiment, resolver, finalized=True, previous=previous, freeze=["outcome"]
    )
    assert declared.frozen[0].cell.metric == "outcome"
    assert declared.prefix_id != previous.prefix_id
    assert any(a.prefix_id == previous.prefix_id for a in declared.ancestors)

    final = _analysis(records, specs, plan)
    sequential_snapshot(*final, previous=declared)
    frozen = _row(final).require_asymptotic_sequential_result()
    assert frozen.checkpoint.status == "frozen"
    assert frozen.bounds == stopped_row.bounds
    assert frozen.checkpoint.prefix_id == stopped_row.checkpoint.prefix_id

    changed = records.copy()
    changed.loc[0, "outcome"] = 99
    with pytest.raises(CapabilityError) as raised:
        sequential_snapshot(*_analysis(changed, specs, plan), previous=declared)
    assert raised.value.code == "sequential.continuation.rewrite"
    assert isinstance(records, pd.DataFrame)


@pytest.mark.parametrize(
    ("mutation", "row", "changed"),
    [
        ("flip", 500, "values_or_definitions"),
        ("delete", 10, "missing"),
        ("reassign", 20, "assignment"),
        ("insert", 5, "order"),
    ],
)
def test_continuation_rewrite_names_first_difference(mutation, row, changed):
    """A continuation that rewrites the parent's finalized records names the first reveal
    position whose record differs, the unit the parent revealed there and what changed.

    Units reveal in exposure order, one per row, so row k is reveal position k; a late unit
    exposed between rows 4 and 5 displaces row 5's unit.
    """
    import pandas as pd

    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs)
    records = _frame([1, 2] * 250, [5, 7] * 250)
    records["exposure"] *= 2
    parent = sequential_snapshot(*_analysis(records, specs, plan))
    unit = records.loc[row, "unit"]
    mutated = records.copy()
    if mutation == "flip":
        mutated.loc[row, "outcome"] = 99
    elif mutation == "delete":
        mutated = mutated.drop(index=row)
    elif mutation == "reassign":
        mutated.loc[row, "arm"] = "treatment" if mutated.loc[row, "arm"] == "control" else "control"
    else:
        late = {"unit": "late", "arm": "control", "outcome": 3, "exposure": 2 * row - 1}
        mutated = pd.concat([mutated, pd.DataFrame([late])], ignore_index=True)
    with pytest.raises(CapabilityError) as raised:
        sequential_snapshot(*_analysis(mutated, specs, plan), previous=parent)
    assert raised.value.code == "sequential.continuation.rewrite"
    context = raised.value.context
    assert (context["position"], context["unit_id"], context["changed"]) == (row, unit, changed)


@pytest.mark.slow
def test_freeze_declared_next_look_and_later_look_all_agree():
    """The required declare -> next look -> later look sequence: a freeze
    declared at one look is visible unmodified two and three looks later,
    without ever re-declaring it."""
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    previous = None
    declared_at = None
    for pairs in (2, 4, 8, 16, 32, 80):
        experiment, resolver = _analysis(records.iloc[: 2 * pairs].copy(), specs, plan)
        freeze = ["outcome"] if pairs == 4 else []
        previous = capture_sequential(
            experiment, resolver, finalized=True, previous=previous, freeze=freeze
        )
        if pairs == 4:
            declared_at = previous
        elif declared_at is not None:
            assert previous.frozen[0].cell.metric == "outcome"
            assert previous.frozen[0].prefix_id == declared_at.frozen[0].prefix_id
    assert previous is not None
    assert declared_at is not None
    assert previous.frozen == declared_at.frozen


def test_empty_freeze_roundtrips_and_can_continue():
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    early_experiment, early_resolver = _analysis(records.iloc[:16].copy(), specs, plan)
    snapshot = sequential_snapshot(early_experiment, early_resolver)

    # Empty requests must preserve replayable state through both public routes.
    empty_named = declare_sequential_freeze(snapshot, [])
    empty_cells = declare_sequential_freeze_cells(snapshot, [])
    assert empty_named == snapshot
    assert empty_cells == snapshot

    later_experiment, later_resolver = _analysis(records.iloc[:32].copy(), specs, plan)
    expected = sequential_snapshot(later_experiment, later_resolver, previous=snapshot)
    for empty in (empty_named, empty_cells):
        reloaded = snapshot_from_json(empty.model_dump_json())
        assert sequential_snapshot(later_experiment, later_resolver, previous=reloaded) == expected


def test_continuation_refuses_dropping_a_previously_frozen_cell():
    """A malformed continuation that drops a recorded freeze is refused, not
    silently accepted as an ordinary append."""
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    experiment, resolver = _analysis(records.iloc[:16].copy(), specs, plan)
    declared = capture_sequential(experiment, resolver, finalized=True, freeze=["outcome"])
    later = sequential_snapshot(
        *_analysis(records.iloc[:32].copy(), specs, plan), previous=declared
    )
    dropped = later.model_copy(update={"frozen": ()})
    with pytest.raises(CapabilityError) as raised:
        dropped.verify_parent(declared)
    assert raised.value.code == "sequential.freeze.dropped"


def test_freezing_cells_out_of_name_order_keeps_every_earlier_freeze():
    """``declare_sequential_freeze_cells`` stores ``frozen`` sorted by
    (metric, group_id, estimand, segment) for a canonical digest, so freezing
    metric ``clicks`` after metric ``revenue`` re-sorts the tuple to
    (clicks, revenue) -- a different POSITION than the (revenue,) it replaces.
    The chain-walk and verify_parent checks must accept this as a legitimate
    same-count declaration step (set-wise superset, unchanged content for every
    carried-forward cell), not refuse it as though a prior freeze changed."""
    reg = mean_registration(
        models=(mean_model("revenue", start_count=4), mean_model("clicks", start_count=4)),
        cells=(
            SequentialCell(metric="revenue", group_id="treatment"),
            SequentialCell(metric="clicks", group_id="treatment"),
        ),
    )
    records = mean_records([1, 2] * 40, [5, 7] * 40, metrics=("revenue", "clicks"))
    early = mean_capture(reg, records[:16])
    declared_revenue = declare_sequential_freeze(early, ["revenue"])
    assert [c.cell.metric for c in declared_revenue.frozen] == ["revenue"]
    mid = mean_capture(reg, records[16:32], previous=declared_revenue, append=True)
    declared_both = declare_sequential_freeze(mid, ["clicks"])
    assert {c.cell.metric for c in declared_both.frozen} == {"revenue", "clicks"}
    final = mean_capture(reg, records[32:], previous=declared_both, append=True)
    assert {c.cell.metric for c in final.frozen} == {"revenue", "clicks"}
    reloaded = SequentialSnapshot.model_validate(final.model_dump())
    assert {c.cell.metric for c in reloaded.frozen} == {"revenue", "clicks"}
    assert reloaded.prefix_id == final.prefix_id


def _freeze_chain_fixture():
    """A genuine 8 -> declare -> 32 chain, plus a plain (never-frozen) 8 -> 32
    chain sharing the SAME early prefix, to splice against."""
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    experiment, resolver = _analysis(records.iloc[:16].copy(), specs, plan)
    at_8 = sequential_snapshot(experiment, resolver)
    declared = declare_sequential_freeze(at_8, ["outcome"])
    settled = sequential_snapshot(*_analysis(records, specs, plan), previous=declared)
    unfrozen_final = sequential_snapshot(*_analysis(records, specs, plan), previous=at_8)
    return at_8, declared, settled, unfrozen_final


def test_a_frozen_checkpoint_introduced_without_any_declaration_step_is_refused():
    """Retroactive freeze: a checkpoint whose content is 100% authentic
    (real states, real prefix_id) appears in self.frozen, but the chain
    never actually grew to introduce it at any declaration step."""
    at_8, declared, settled, unfrozen_final = _freeze_chain_fixture()
    forged = unfrozen_final.model_copy(update={"frozen": (declared.frozen[0],)})
    with pytest.raises(CapabilityError) as raised:
        SequentialSnapshot.model_validate(forged.model_dump())
    assert raised.value.code == "sequential.source.invalid"


def test_a_duplicate_ancestor_entry_that_does_not_extend_the_freeze_is_refused():
    """A repeated ancestor at the same look, with an unchanged (not
    strictly-extended) frozen set, is refused -- only a genuine declaration
    step may repeat a look's n_records."""
    at_8, declared, settled, unfrozen_final = _freeze_chain_fixture()
    forged = settled.model_copy(
        update={"ancestors": (settled.ancestors[0], settled.ancestors[0], settled.ancestors[1])}
    )
    with pytest.raises(CapabilityError) as raised:
        SequentialSnapshot.model_validate(forged.model_dump())
    assert raised.value.code == "sequential.source.invalid"


def test_a_frozen_checkpoint_declared_at_the_wrong_ancestor_prefix_is_refused():
    """A newly-introduced frozen checkpoint whose own prefix_id does not
    match the immediately preceding chain entry is refused, even inside an
    otherwise well-formed same-count tie."""
    at_8, declared, settled, unfrozen_final = _freeze_chain_fixture()
    wrong_checkpoint = declared.frozen[0].model_copy(update={"prefix_id": settled.prefix_id})
    tie_ancestor = settled.ancestors[1].model_copy(update={"frozen": (wrong_checkpoint,)})
    forged = settled.model_copy(update={"ancestors": (settled.ancestors[0], tie_ancestor)})
    with pytest.raises(CapabilityError) as raised:
        SequentialSnapshot.model_validate(forged.model_dump())
    assert raised.value.code == "sequential.source.invalid"


def test_a_frozen_cell_that_disappears_then_reappears_along_the_chain_is_refused():
    """Frozen sets must grow monotonically; a chain entry that drops a
    previously-declared freeze, followed by one that carries it again, is
    refused even though every individual digest is internally consistent."""
    at_8, declared, settled, unfrozen_final = _freeze_chain_fixture()
    dropped = settled.ancestors[1].model_copy(update={"frozen": ()})
    forged = settled.model_copy(update={"ancestors": (settled.ancestors[0], dropped)})
    with pytest.raises(CapabilityError) as raised:
        SequentialSnapshot.model_validate(forged.model_dump())
    assert raised.value.code == "sequential.source.invalid"


def test_a_same_look_reread_after_a_freeze_returns_the_frozen_previous_unchanged():
    """Re-reading the SAME records (no new finalized units) after a freeze
    must not be mistaken for a rewrite."""
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    early_experiment, early_resolver = _analysis(records.iloc[:16].copy(), specs, plan)
    declared = capture_sequential(
        early_experiment, early_resolver, finalized=True, freeze=["outcome"]
    )
    same_look_experiment, same_look_resolver = _analysis(records.iloc[:16].copy(), specs, plan)
    relinked = sequential_snapshot(same_look_experiment, same_look_resolver, previous=declared)
    assert relinked.frozen == declared.frozen
    assert relinked.prefix_id == declared.prefix_id


@pytest.mark.parametrize("parent_pairs", [8, 16])
def test_linking_a_frozen_capture_to_an_earlier_unfrozen_parent_keeps_the_freeze(parent_pairs):
    """Proving continuation from a never-frozen capture -- an earlier look, or
    the same look before the freeze -- must not drop a freeze declared since:
    the source keeps evaluating the frozen evidence."""
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    parent = sequential_snapshot(*_analysis(records.iloc[: 2 * parent_pairs].copy(), specs, plan))
    later = _analysis(records.iloc[:32].copy(), specs, plan)
    declared = capture_sequential(*later, finalized=True, freeze=["outcome"])
    linked = sequential_snapshot(*later, previous=parent)
    assert linked.frozen == declared.frozen
    assert sequential_snapshot(*later).frozen == declared.frozen
    assert _row(later).require_asymptotic_sequential_result().checkpoint.status == "frozen"
    relinked = capture_sequential(*later, finalized=True, previous=parent)
    assert relinked.frozen == declared.frozen
    assert sequential_snapshot(*later).frozen == declared.frozen


def test_stale_pre_freeze_parent_cannot_unfreeze_a_committed_stop_on_the_same_reader():
    """A parent captured before a freeze is stale on the same reader. Using it as
    the capture parent would drop the freeze, so a favorable later wave could
    reopen the stopped cell. The refusal keeps the freeze at the first look, while
    the same reader, a restored live parent, and a fresh reader still capture."""
    import pandas as pd

    specs = [MetricSpec(name="outcome", type="mean", window_days=2)]
    plan = _plan(specs, panel=True)
    start = date(2025, 1, 1)
    first = _frame([1, 2] * 16, [1, 2] * 16)
    first["exposed"] = start
    first["day"] = start
    second = _frame([1, 2] * 16, [5, 7] * 16, offset=32)
    second["exposed"] = start + timedelta(days=14)
    second["day"] = start + timedelta(days=14)
    frame = pd.concat([first, second], ignore_index=True)

    def reader():
        return from_frame(
            frame,
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            design=Randomized(control_group="control"),
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            observation_end=start + timedelta(days=40),
        )

    first_look = start + timedelta(days=14)
    second_look = start + timedelta(days=27)
    live = reader()
    pre_freeze = capture_sequential(*live, finalized=True, as_of=first_look)
    assert len(pre_freeze.records) == 64 and not pre_freeze.frozen
    stale_parent = snapshot_from_json(pre_freeze.model_dump_json())
    declared = capture_sequential(*live, finalized=True, as_of=first_look, freeze=["outcome"])
    assert len(declared.records) == 64 and declared.frozen

    with pytest.raises(CapabilityError) as raised:
        capture_sequential(*live, finalized=True, as_of=second_look, previous=stale_parent)
    assert raised.value.code == "sequential.continuation.rewrite"
    assert sequential_snapshot(*live).frozen == declared.frozen
    assert len(sequential_snapshot(*live).records) == 64

    restored = snapshot_from_json(declared.model_dump_json())
    grown = capture_sequential(*live, finalized=True, as_of=second_look, previous=restored)
    assert grown.frozen == declared.frozen and len(grown.records) == 128

    fresh = capture_sequential(*reader(), finalized=True, as_of=second_look, previous=stale_parent)
    assert len(fresh.records) == 128


def test_raw_records_and_analysis_freeze_every_cell_of_a_segmented_metric_alike():
    """``declare_sequential_freeze`` on raw finalized records and
    ``capture_sequential(freeze=)`` on the same frame produce the same
    snapshot: every observed segment of the named metric is frozen, and the
    segment with no data yet stays monitored."""
    from increment.estimators import capture_sequential_snapshot, declare_sequential_freeze

    specs = [MetricSpec(name="outcome", type="mean")]
    cells = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            family=True,
            segment=(("segment", s),),
            alpha=F(1, 40),
        )
        for s in ("a", "b", "absent")
    )
    plan = _plan(specs, cells=cells)
    frame = _frame([1, 2] * 30, [8, 10] * 30)
    frame["segment"] = ["a" if i % 4 < 2 else "b" for i in range(len(frame))]
    declared = capture_sequential(
        *_analysis(frame, specs, plan), finalized=True, freeze=["outcome"]
    )
    registration = plan.inference.registration
    records = [
        {
            "unit_id": row.unit,
            "group_id": row.arm,
            "source_identity": {
                "unit_column": "unit",
                "group_column": "arm",
                "uptake_column": None,
            },
            "values": {"outcome": row.outcome},
            "segments": {"segment": row.segment},
        }
        for row in frame.itertuples()
    ]
    raw = capture_sequential_snapshot(
        registration,
        records,
        source_id=registration.source_id,
        definitions_id=registration.definitions_id,
        finalized=True,
    )
    frozen_raw = declare_sequential_freeze(raw, ["outcome"])
    # The source capture's counts are part of the prefix identity, so compare
    # the frozen evidence apart from the counts and their derived hash links.
    assert frozen_raw.model_dump(
        exclude={"assignment_counts", "prefix_id", "parent_id", "ancestors", "frozen"}
    ) == declared.model_dump(
        exclude={"assignment_counts", "prefix_id", "parent_id", "ancestors", "frozen"}
    )
    assert [item.model_dump(exclude={"prefix_id"}) for item in frozen_raw.frozen] == [
        item.model_dump(exclude={"prefix_id"}) for item in declared.frozen
    ]
    assert raw.assignment_counts is None
    assert declared.assignment_counts == {"control": 60, "treatment": 60}


@pytest.mark.parametrize("metric", ["unregistered", "outcome"])
def test_a_freeze_with_nothing_left_to_freeze_is_refused(metric):
    from increment.estimators import declare_sequential_freeze

    reg = mean_registration(models=(mean_model("outcome", start_count=4),))
    declared = declare_sequential_freeze(
        mean_capture(reg, mean_records([1, 2] * 8, [5, 7] * 8)), ["outcome"]
    )
    with pytest.raises(CapabilityError) as raised:
        declare_sequential_freeze(declared, [metric])
    assert raised.value.code == "sequential.freeze.invalid"


def test_a_frozen_family_member_is_reselected_at_every_look():
    """Freezing fixes a member's evidence, not its family verdict. Member ``a``
    is frozen with an e-value between m/(2q) and m/q, selected beside ``b``;
    once ``b``'s evidence falls, e-BH over the same frozen evidence no longer
    selects ``a``. Remembering the earlier verdict would break the
    self-consistency e-BH's false discovery rate control rests on."""
    from increment.estimation._certified import log_interval
    from increment.estimation.sequential import AsymptoticMean
    from increment.estimation.sequential_runtime import selected_snapshot_results
    from increment.estimators import declare_sequential_freeze

    q = F(1, 10)
    cells = tuple(
        SequentialCell(metric=m, group_id="treatment", family=True, alpha=q / 2) for m in "ab"
    )
    reg = mean_registration(models=(mean_model("a"), mean_model("b")), cells=cells, q=q)
    policy = AsymptoticMean(registration=reg)

    def records(n, shift_a, shift_b, offset=0):
        rows = []
        for i in range(n):
            value = float(1 + i % 4)
            for arm, shifts in (("control", (0.0, 0.0)), ("treatment", (shift_a, shift_b))):
                values = {"a": value + shifts[0], "b": value + shifts[1]}
                rows.append(
                    {"unit_id": f"{offset + i:06d}-{arm}", "group_id": arm, "values": values}
                )
        return rows

    def family(snapshot):
        rows, _ = selected_snapshot_results(snapshot, policy, nominal_alpha=q / 2)
        return {r.metric: r for r in rows}

    first = mean_capture(reg, records(100, 0.5, 1.0))
    before = family(first)
    log_e = before["a"].require_asymptotic_sequential_result().log_e
    assert (-log_interval(q / 2)).hi > log_e >= (-log_interval(q)).hi  # m/q > e >= m/(2q)
    assert before["a"].discovery and before["b"].discovery
    frozen = declare_sequential_freeze(first, ["a"])
    after = family(
        mean_capture(reg, records(500, 0.0, 0.0, offset=100), previous=frozen, append=True)
    )
    assert after["a"].require_asymptotic_sequential_result().log_e == log_e
    assert after["a"].require_sequential_result().checkpoint.status == "frozen"
    assert not after["b"].discovery
    assert not after["a"].discovery


def test_a_frozen_checkpoint_grafted_onto_an_unfrozen_sibling_branch_is_refused():
    """Branch ``a`` freezes its parent's look: eight control failures and eight
    treatment successes. Branch ``b`` continues that parent unfrozen with eight
    reversed pairs. Attaching ``a``'s frozen evidence to ``b``'s chain selects a
    finite-sample discovery that ``b``'s own evidence does not support, so the
    verifier refuses it for family selection and for saved-readout decoding."""
    from increment.estimation.decision_types import DecisionComputation, sequential_hypothesis_key
    from increment.estimation.family import select_sequential_family
    from increment.estimation.readout_types import ReadoutResults
    from increment.estimation.sequential import AlwaysValid
    from tests.sequential_cases import capture, estimate_sequential, records, registration

    reg = registration(cells=(SequentialCell(metric="outcome", group_id="treatment", family=True),))
    spec = AlwaysValid(registration=reg)
    key = sequential_hypothesis_key(reg.roster[0])
    parent = capture(reg, records([0] * 8, [1] * 8))
    frozen_a = declare_sequential_freeze(parent, ["outcome"])
    branch_a = estimate_sequential(frozen_a, spec)
    branch_b = capture(reg, records([1] * 8, [0] * 8, offset=8), previous=parent, append=True)

    with pytest.raises(CapabilityError) as composed:
        DecisionComputation(
            results=branch_a.results,
            evidence=branch_a.evidence,
            failures=branch_a.failures,
            sequential_snapshot=branch_b,
        )
    assert composed.value.code == "sequential.continuation.rewrite"
    with pytest.raises(CapabilityError) as decoded:
        ReadoutResults.model_validate_json(
            LiftEstimates(list(branch_a.results), sequential_snapshot=branch_b).model_dump_json()
        )
    assert decoded.value.code == "sequential.continuation.rewrite"

    own_b = estimate_sequential(branch_b, spec)
    own_outcome = select_sequential_family(
        [(key, row) for row in own_b.results], reg.q, spec, F(1, 20), computation=own_b
    )
    assert not own_outcome.selected
    restored_b = ReadoutResults.model_validate_json(
        LiftEstimates(list(own_b.results), sequential_snapshot=branch_b).model_dump_json()
    )
    assert len(restored_b) == 1

    later = capture(reg, records([1] * 8, [0] * 8, offset=8), previous=frozen_a, append=True)
    later_b = estimate_sequential(later, spec)
    later_outcome = select_sequential_family(
        [(key, row) for row in later_b.results], reg.q, spec, F(1, 20), computation=later_b
    )
    assert key in later_outcome.selected

    own_freeze = declare_sequential_freeze_cells(branch_b, [reg.roster[0]])
    freeze_b = estimate_sequential(own_freeze, spec)
    freeze_outcome = select_sequential_family(
        [(key, row) for row in freeze_b.results], reg.q, spec, F(1, 20), computation=freeze_b
    )
    assert not freeze_outcome.selected


def test_a_registration_stored_under_bonferroni_asymptotic_families_cannot_continue():
    """A stored registration without the recorded e-BH commitment is the
    Bonferroni-era identity: its snapshot and compiled plan refuse as legacy
    instead of resuming under the weaker false-discovery guarantee. Registrations
    whose selection rule never changed keep their identity."""
    import json

    from increment.decision_wire import compiled_plan_from_dict, compiled_plan_to_dict
    from increment.plan import compile_decision_plan
    from increment.sequential_state import snapshot_from_json

    specs = [MetricSpec(name=name, type="mean") for name in ("outcome", "other")]
    cells = tuple(
        SequentialCell(metric=s.name, group_id="treatment", family=True, alpha=F(1, 40))
        for s in specs
    )
    frame = _frame([1, 2] * 8, [5, 7] * 8)
    frame["other"] = frame["outcome"] * 2
    declared = _plan(specs, cells=cells, secondary=True)
    experiment, resolver = _analysis(frame, specs, declared)
    snapshot = sequential_snapshot(experiment, resolver)
    assert snapshot.registration.asymptotic_family == "e_bh"
    stored = json.loads(snapshot.model_dump_json())
    del stored["registration"]["asymptotic_family"]
    with pytest.raises(CapabilityError) as raised:
        snapshot_from_json(json.dumps(stored))
    assert raised.value.code == "sequential.continuation.legacy"
    compiled = compile_decision_plan(
        declared,
        [synthesise_metric(s) for s in specs],
        path="frame",
        design=Randomized(control_group="control"),
    )
    plan = json.loads(json.dumps(compiled_plan_to_dict(compiled)))
    del plan["inference"]["registration"]["asymptotic_family"]
    with pytest.raises(CapabilityError) as raised:
        compiled_plan_from_dict(plan)
    assert raised.value.code == "sequential.continuation.legacy"
    assert _plan(specs[:1]).inference.registration.asymptotic_family is None


@pytest.mark.slow
def test_frozen_snapshot_survives_export_and_from_moments_replay(tmp_path):
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, start=4)
    records = _frame([1, 2] * 40, [5, 7] * 40)
    early_experiment, early_resolver = _analysis(records.iloc[:16].copy(), specs, plan)
    declared = capture_sequential(
        early_experiment, early_resolver, finalized=True, freeze=["outcome"]
    )
    final_experiment, final_resolver = _analysis(records, specs, plan)
    sequential_snapshot(final_experiment, final_resolver, previous=declared)
    path = tmp_path / "checkpoint.parquet"
    export_moments(final_experiment, final_resolver, path)
    import pyarrow.parquet as pq

    replay = from_moments(pq.read_table(path).to_pylist(), metrics=specs, control="control")
    replayed_snapshot = sequential_snapshot(*replay)
    assert replayed_snapshot.frozen[0].cell.metric == "outcome"
    assert replayed_snapshot.frozen[0].prefix_id == declared.frozen[0].prefix_id
    frozen_row = _row(replay).require_asymptotic_sequential_result()
    assert frozen_row.checkpoint.status == "frozen"


def test_public_encouragement_itt_uses_the_asymptotic_mean_law():
    """Intent-to-treat under a randomized encouragement design is the
    same functional and observation stream as a randomized mean contrast, so the
    asymptotic scalar-mean law admits it -- the refusal keyed on design.mechanism,
    not on any property of the observations. An Encouragement design always
    derives its uptake column from design.uptake.fact (the summary frame loader's
    default), so the frame and the registered definitions_id both carry it even
    though this registration monitors ITT alone, with no compliance cell."""
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    specs = [MetricSpec(name="outcome", type="mean")]
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="encouragement affects revenue only through clicks"
        ),
    )
    registration = mean_registration(
        definitions_id=sequential_definition_id(
            [synthesise_metric(s) for s in specs],
            design,
            transformations=specs,
            source_mapping=frame_observation_mapping(
                unit="unit", group="arm", exposure_date="exposure", uptake="clicked"
            ),
        ),
        models=(mean_model("outcome", start_count=4),),
        cells=(SequentialCell(metric="outcome", group_id="treatment"),),
    )
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="asymptotic_mean", registration=registration),
    )
    import pandas as pd

    frame = pd.DataFrame(
        [
            {"unit": r["unit_id"], "arm": r["group_id"], "clicked": 0, "exposure": i, **r["values"]}
            for i, r in enumerate(mean_records([1, 2, 3, 4] * 20, [6, 7, 8, 9] * 20))
        ]
    )
    analysis = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        design=design,
        exposure_date="exposure",
    )
    row = _row(analysis, estimands=("itt",))
    assert row.stat_sig()
    result = row.require_asymptotic_sequential_result()
    assert result.checkpoint.model.law == "scalar_mean"


def test_scalar_mean_under_observational_design_still_refuses():
    """The mechanism relaxation must not widen past encouragement: observational
    designs are not randomized on any axis, and the refusal must still name it."""
    from increment.semantics.design import AdjustmentSet, IdentificationGate, Observational

    specs = [MetricSpec(name="outcome", type="mean")]
    design = Observational(
        control_group="control",
        adjustment=AdjustmentSet(covariates=("age",)),
        gate=IdentificationGate(),
    )
    registration = mean_registration(
        definitions_id=sequential_definition_id(
            [synthesise_metric(s) for s in specs],
            design,
            transformations=specs,
            source_mapping=frame_observation_mapping(unit="unit", group="arm"),
        ),
        models=(mean_model("outcome", start_count=4),),
        cells=(SequentialCell(metric="outcome", group_id="treatment"),),
    )
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="asymptotic_mean", registration=registration),
    )
    import pandas as pd

    frame = pd.DataFrame(
        [
            {"unit": r["unit_id"], "arm": r["group_id"], **r["values"]}
            for r in mean_records([1, 2, 3, 4] * 20, [6, 7, 8, 9] * 20)
        ]
    )
    with pytest.raises(CapabilityError) as raised:
        view_readout(
            *from_frame(
                frame,
                shape="summary",
                unit="unit",
                group="arm",
                metrics=specs,
                experiment_id="experiment",
                plan=plan,
                design=design,
            )
        )
    assert raised.value.code == "sequential.route.unsupported"


@pytest.mark.slow
def test_continuous_secondary_family_is_asymptotic_e_bh():
    specs = [MetricSpec(name=name, type="mean") for name in ("outcome", "other")]
    cells = tuple(
        SequentialCell(metric=s.name, group_id="treatment", family=True, alpha=F(1, 40))
        for s in specs
    )
    plan = _plan(specs, cells=cells, secondary=True)
    frame = _frame([1, 2] * 30, [8, 10] * 30)
    frame["other"] = 0
    experiment, resolver = _analysis(frame, specs, plan)
    rows = {row.metric: row for row in view_readout(experiment, resolver)}
    assert rows["outcome"].discovery is True
    assert rows["other"].discovery is False
    assert rows["other"].require_asymptotic_sequential_result().bounds.reason == "zero_arm_variance"
    # e-BH, not per-cell Bonferroni: a discovery reinverts at the family's
    # realized threshold (q*1/2 == nominal alpha, so fcr_alpha == family_threshold),
    # an unselected cell keeps its registered allocation, and all rows share the
    # family guarantee, threshold and nominal alpha.
    assert rows["outcome"].require_asymptotic_sequential_result().decision_alpha == F(1, 20)
    assert rows["other"].require_asymptotic_sequential_result().decision_alpha == F(1, 40)
    for row in rows.values():
        assert row.family_threshold == pytest.approx(0.05)
        assert row.family_guarantee == "asymptotic_sequential"
        assert row.family_nominal_alpha == pytest.approx(0.05)


@pytest.mark.slow
def test_public_breakout_retains_absent_segments():
    specs = [MetricSpec(name="outcome", type="mean")]
    cells = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            family=True,
            segment=(("segment", s),),
            alpha=F(1, 40),
        )
        for s in ("present", "absent")
    )
    plan = _plan(specs, cells=cells)
    frame = _frame([1, 2] * 30, [8, 10] * 30)
    frame["segment"] = "present"
    experiment, resolver = _analysis(frame, specs, plan)
    rows = {
        row.dimension_value: row
        for row in view_readout(experiment, resolver, View(view="breakout", grain="total"))
    }
    assert rows["present"].discovery is True
    assert rows["absent"].discovery is False
    assert isinstance(rows["absent"].sequential_result, AsymptoticSequentialResult)
    assert rows["absent"].sequential_result.bounds.reason == "missing_arm"
    assert isinstance(rows["present"].sequential_result, AsymptoticSequentialResult)
    assert rows["present"].sequential_result.decision_alpha == F(1, 40)


@pytest.mark.slow
def test_public_ratio_breakout_uses_predeclared_bonferroni():
    """A ratio metric's segmented family is a continuous breakout end to end:
    the registered Bonferroni view passes both the registration and the
    request validators, each segment is judged at its own allocation, and no
    e-BH threshold or reinversion is reported."""
    import pandas as pd

    specs = [MetricSpec(name="outcome", type="ratio", numerator="num", denominator="den")]
    cells = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            family=True,
            segment=(("segment", s),),
            alpha=F(1, 40),
        )
        for s in ("present", "absent")
    )
    plan = _plan(specs, cells=cells, law="ratio_mean")
    frame = pd.DataFrame(
        [
            {
                "unit": f"{i:04d}-{arm}",
                "arm": arm,
                "exposure": 2 * i + (arm == "treatment"),
                "num": (1 + i % 4) * (4 if arm == "treatment" else 1),
                "den": 2 + i % 2,
                "segment": "present",
            }
            for i in range(60)
            for arm in ("control", "treatment")
        ]
    )
    rows = {
        row.dimension_value: row
        for row in view_readout(
            *_analysis(frame, specs, plan), scope=View(view="breakout", grain="total")
        )
    }
    assert rows["present"].discovery is True
    assert rows["absent"].discovery is False
    for row in rows.values():
        assert row.family_threshold is None
    present = rows["present"].sequential_result
    assert isinstance(present, AsymptoticSequentialResult)
    assert present.checkpoint.model.law == "ratio_mean"
    assert present.decision_alpha == F(1, 40)


@pytest.mark.slow
def test_segmented_registration_as_of_refuses_like_run():
    """A segmented roster's rows carry segment identity only through
    breakout(): the finalized as-of checkpoint refuses exactly as the
    whole-window run does instead of reporting unlabeled primary rows."""
    specs = [MetricSpec(name="outcome", type="mean", window_days=2)]
    cells = tuple(
        SequentialCell(
            metric="outcome", group_id="treatment", segment=(("segment", s),), alpha=F(1, 20)
        )
        for s in ("a", "b")
    )
    plan = _plan(specs, cells=cells, panel=True, uncorrected=True)
    frame = _frame([1, 2] * 20, [8, 10] * 20)
    start = date(2025, 1, 1)
    frame["day"] = start
    frame["exposed"] = start
    frame["segment"] = ["a" if i % 4 < 2 else "b" for i in range(len(frame))]
    analysis = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        observation_end=start + timedelta(days=20),
    )
    capture_sequential(*analysis, finalized=True, as_of=start + timedelta(days=14))
    contexts = []
    for scope in (None, View(view="asof", grain="asof")):
        with pytest.raises(CapabilityError) as raised:
            view_readout(*analysis, scope=scope)
        assert raised.value.code == "sequential.route.unsupported"
        contexts.append(raised.value.context)
    assert contexts[0] == contexts[1]


@pytest.mark.slow
def test_panel_finalization_daily_projection_and_replay(tmp_path):
    import pyarrow.parquet as pq

    specs = [MetricSpec(name="outcome", type="mean", window_days=2)]
    plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="asymptotic_mean"))
    frame = _frame([1, 2] * 20, [8, 10] * 20)
    start = date(2025, 1, 1)
    frame["day"] = start
    frame["exposed"] = start
    analysis = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        design=Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5}),
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        observation_end=start + timedelta(days=20),
    )
    early = capture_sequential(*analysis, finalized=True, as_of=start)
    assert not early.records
    assert not _row(analysis).stat_sig()
    full = capture_sequential(*analysis, finalized=True, as_of=start + timedelta(days=14))
    assert len(full.records) == 80
    assert full.parent_id == early.prefix_id
    daily = view_readout(*analysis, View(view="asof", grain="asof", completion_policy=True))
    assert len(daily) == 1 and daily[0].n_control == 40
    assert daily[0].sequential_result == _row(analysis).sequential_result
    assert DailyLiftEstimate.model_validate_json(daily[0].model_dump_json()) == daily[0]
    path = tmp_path / "panel.parquet"
    export_moments(*analysis, path)
    experiment, resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=specs, control="control"
    )
    assert list(
        view_readout(experiment, resolver, View(view="asof", grain="asof", completion_policy=True))
    ) == list(daily)


def test_asymptotic_daily_repr_keeps_disconnected_bounds_and_reasons():
    specs = [MetricSpec(name="outcome", type="mean", window_days=2)]
    plan = _plan(specs, panel=True)
    start = date(2025, 1, 1)

    def asof_row(control, treatment):
        frame = _frame(control, treatment)
        frame["exposed"] = start
        frame["day"] = start
        experiment, resolver = from_frame(
            frame,
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            design=Randomized(control_group="control"),
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            observation_end=start + timedelta(days=20),
        )
        capture_sequential(experiment, resolver, finalized=True, as_of=start + timedelta(days=14))
        rows = view_readout(
            experiment, resolver, View(view="asof", grain="asof", completion_policy=True)
        )
        assert len(rows) == 1
        return rows[0]

    disconnected = asof_row([-1, 1] * 40, [10, 12] * 40)
    assert disconnected.lift is None
    assert disconnected.sequential_result.bounds.status == "disconnected"
    rendered = repr(disconnected)
    assert " ∪ " in rendered
    assert disconnected.sequential_result.point_reason in rendered

    unavailable = asof_row([], [10, 12] * 40)
    assert unavailable.lift is None
    assert unavailable.sequential_result.bounds.reason is not None
    rendered = repr(unavailable)
    assert unavailable.sequential_result.point_reason in rendered
    assert unavailable.sequential_result.bounds.reason in rendered

    point_only = asof_row([1, 1] * 40, [2, 3] * 40)
    assert point_only.lift is not None
    assert point_only.sequential_result.bounds.reason is not None
    assert point_only.sequential_result.bounds.reason in repr(point_only)


@pytest.mark.slow
def test_secondary_family_daily_decisions_preserve_allocations_and_replay(tmp_path):
    import pyarrow.parquet as pq

    specs = [MetricSpec(name=name, type="mean", window_days=2) for name in ("outcome", "other")]
    cells = tuple(
        SequentialCell(metric=spec.name, group_id="treatment", family=True, alpha=F(1, 40))
        for spec in specs
    )
    plan = _plan(specs, cells=cells, panel=True, secondary=True)
    frame = _frame([1, 2] * 20, [8, 10] * 20)
    start = date(2025, 1, 1)
    frame["other"] = 0
    frame["day"] = start
    frame["exposed"] = start
    analysis_experiment, analysis_resolver = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        observation_end=start + timedelta(days=20),
    )
    capture_sequential(
        analysis_experiment, analysis_resolver, finalized=True, as_of=start + timedelta(days=14)
    )
    total_rows = view_readout(analysis_experiment, analysis_resolver)
    assert isinstance(total_rows, LiftEstimates)
    totals = {row.metric: row for row in total_rows}
    daily = view_readout(
        analysis_experiment,
        analysis_resolver,
        View(view="asof", grain="asof", completion_policy=True),
    )
    assert {row.metric: row.discovery for row in daily} == {"outcome": True, "other": False}
    expected_decision_alpha = {"outcome": F(1, 20), "other": F(1, 40)}
    for row in daily:
        assert row.sequential_result == totals[row.metric].sequential_result
        assert isinstance(row.sequential_result, AsymptoticSequentialResult)
        assert row.sequential_result.decision_alpha == expected_decision_alpha[row.metric]
        assert row.family_guarantee == "asymptotic_sequential"
        assert row.family_nominal_alpha == pytest.approx(0.05)
    widened = next(row for row in daily if row.metric == "outcome")
    with pytest.raises(CapabilityError) as raised:
        DailyLiftEstimate.model_validate({**widened.model_dump(), "discovery": False})
    assert raised.value.code == "sequential.source.invalid"
    path = tmp_path / "secondary-panel.parquet"
    export_moments(analysis_experiment, analysis_resolver, path)
    replay_experiment, replay_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=specs, control="control"
    )
    assert list(
        view_readout(
            replay_experiment,
            replay_resolver,
            View(view="asof", grain="asof", completion_policy=True),
        )
    ) == list(daily)


@pytest.mark.slow
def test_explicitly_uncorrected_continuous_breakout_has_no_family_discovery():
    specs = [MetricSpec(name="outcome", type="mean")]
    cells = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            family=False,
            segment=(("segment", segment),),
            alpha=F(1, 20),
        )
        for segment in ("present", "absent")
    )
    plan = _plan(specs, cells=cells, uncorrected=True)
    frame = _frame([1, 2] * 30, [8, 10] * 30)
    frame["segment"] = "present"
    experiment, resolver = _analysis(frame, specs, plan)
    rows = {
        row.dimension_value: row
        for row in view_readout(experiment, resolver, View(view="breakout", grain="total"))
    }
    assert rows["present"].require_lift().value == pytest.approx(5.0)
    assert rows["present"].discovery is None
    assert rows["absent"].discovery is None
    assert isinstance(rows["present"].sequential_result, AsymptoticSequentialResult)
    assert rows["present"].sequential_result.decision_alpha == F(1, 20)


@pytest.mark.parametrize("mutation", ["rho", "start_count", "alpha", "null_lift", "q"])
def test_identity_changes_cannot_continue_a_public_prefix(mutation):
    reg = mean_registration()
    records = mean_records([1, 2], [4, 5])
    first = mean_capture(reg, records)
    payload = reg.model_dump()
    if mutation in ("rho", "start_count"):
        payload["models"] = ({**payload["models"][0], mutation: 3},)
    elif mutation in ("alpha", "null_lift"):
        payload["roster"] = ({**payload["roster"][0], mutation: F(1, 40)},)
    else:
        payload["q"] = F(1, 5)
    changed = type(reg).model_validate(payload)
    with pytest.raises(CapabilityError) as raised:
        mean_capture(changed, records, previous=first)
    assert raised.value.code == "sequential.continuation.rewrite"


def test_unsupported_ratio_is_refused_before_frame_access():
    specs = [MetricSpec(name="outcome", type="ratio", numerator="num", denominator="den")]
    plan = _plan(specs)

    class UnreadFrame:
        def __getattribute__(self, name):
            raise AssertionError(f"unsupported request read data: {name}")

    with pytest.raises(CapabilityError) as raised:
        _analysis(UnreadFrame(), specs, plan)
    assert raised.value.code == "sequential.route.unsupported"


def test_power_does_not_relabel_the_old_log_se_boundary():
    from typing import Any, cast

    from increment.power.sequential import sequential_power

    with pytest.raises(CapabilityError) as raised:
        sequential_power(
            cast(Any, AsymptoticMean(registration=mean_registration())),
            delta=0.1,
            se_full=0.1,
            alpha=0.05,
            planned_looks=2,
        )
    assert raised.value.code == "sequential.route.unsupported"


@pytest.mark.slow
@pytest.mark.parametrize("correction", ["bonferroni", "none"])
def test_automatic_asymptotic_segments_keep_bonferroni_and_match_the_manual_form(correction):
    """Predeclared segment metadata on an asymptotic plan fixes the same
    registration a caller writes by hand: one pre-assignment segment cell per
    metric and level, judged at a fixed per-cell allocation (an equal share of
    q across metrics, never above a metric's compiled level, split across the
    levels) under the route's Bonferroni family, or uncorrected when declared
    so. e-BH never enters, and an absent level stays a monitored empty cell."""
    import math

    from increment.estimation.asymptotic_mean import mixture_r_star
    from increment.sequential_state import canonical_id

    specs = [MetricSpec(name="outcome", type="mean"), MetricSpec(name="other", type="mean")]
    levels = ("present", "absent")
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    expected_n = 100
    automatic = AnalysisPlan(
        primary="outcome",
        secondaries=["other"],
        view_multiplicity=MultiplicitySpec(correction=correction),
        inference=InferenceSpec(
            kind="asymptotic_mean",
            expected_decision_sample_size=expected_n,
            segments={"segment": levels},
        ),
    )
    family = correction == "bonferroni"
    alpha = min(F(0.05), F(0.1) / 2) / 2 if family else F(0.05)
    binding = sequential_definition_id(
        [synthesise_metric(s) for s in specs],
        design,
        transformations=specs,
        source_mapping=frame_observation_mapping(
            unit="unit", group="arm", exposure_date="exposure"
        ),
    )
    rho = F(math.sqrt(float(mixture_r_star(alpha) / expected_n)))
    manual_registration = mean_registration(
        definitions_id=binding,
        q=F(0.1),
        reveal=JointReveal(
            filtration_id=canonical_id({"binding": binding, "reveal": "joint_units_v1"}),
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=0,
        ),
        models=tuple(mean_model(s.name, rho=rho) for s in specs),
        cells=tuple(
            SequentialCell(
                metric=s.name,
                group_id="treatment",
                segment=(("segment", level),),
                family=family,
                alpha=alpha,
            )
            for s in specs
            for level in levels
        ),
    )
    manual = automatic.model_copy(
        update={
            "inference": InferenceSpec(kind="asymptotic_mean", registration=manual_registration)
        }
    )
    frame = _frame([1, 2] * 30, [8, 10] * 30)
    frame["other"] = frame["outcome"]
    frame["segment"] = "present"
    sources = [_analysis(frame, specs, plan, design=design) for plan in (automatic, manual)]
    assert sequential_snapshot(*sources[0]) == sequential_snapshot(*sources[1])
    registration = sequential_snapshot(*sources[0]).registration
    assert all(
        isinstance(m, ScalarMeanModel) and m.segment_membership == "pre_assignment"
        for m in registration.models
    )
    readouts = [
        {
            (row.metric, row.dimension_value): row
            for row in view_readout(*source, scope=View(view="breakout", grain="total"))
        }
        for source in sources
    ]
    assert {k: v.model_dump() for k, v in readouts[0].items()} == {
        k: v.model_dump() for k, v in readouts[1].items()
    }
    rows = readouts[0]
    assert set(rows) == {(s.name, level) for s in specs for level in levels}
    for (_, level), row in rows.items():
        result = row.sequential_result
        assert isinstance(result, AsymptoticSequentialResult)
        assert result.decision_alpha == alpha
        assert row.family_threshold is None
        assert row.family_size == (len(specs) * len(levels) if family else None)
        if level == "absent":
            assert result.bounds.reason == "missing_arm"
            assert row.discovery is (False if family else None)
        else:
            assert row.discovery is (True if family else None)
    with pytest.raises(CapabilityError) as raised:
        view_readout(*sources[0])
    # The whole-window view keeps its segmented refusal: the secondary's compiled
    # family membership differs from its segment cells (a primary alone refuses the
    # segmented roster outright); either way the manual form refuses identically.
    assert raised.value.code in {"sequential.source.invalid", "sequential.route.unsupported"}
    with pytest.raises(CapabilityError) as same:
        view_readout(*sources[1])
    assert same.value.code == raised.value.code


def test_asymptotic_segments_refuse_bh_before_any_frame_is_read():
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = AnalysisPlan(
        primary="outcome",
        view_multiplicity=MultiplicitySpec(correction="bh"),
        inference=InferenceSpec(kind="asymptotic_mean", segments={"segment": ("a", "b")}),
    )

    class UnreadFrame:
        def __getattribute__(self, name):
            raise AssertionError(f"unsupported request read data: {name}")

    with pytest.raises(CapabilityError) as raised:
        _analysis(
            UnreadFrame(),
            specs,
            plan,
            design=Randomized(control_group="control", allocation={"control": 1, "treatment": 1}),
        )
    assert raised.value.code == "sequential.route.unsupported"


@pytest.mark.parametrize("segments", [{}, {"segment": ("a", "b")}])
def test_automatic_encouragement_keeps_its_corrected_breakout_refusal(segments):
    from increment.errors import CodedError
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    design = Encouragement(
        control_group="control",
        allocation={"control": 1, "treatment": 1},
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="The encouragement only affects uptake."
        ),
    )
    plan = AnalysisPlan(
        primary="outcome",
        view_multiplicity=MultiplicitySpec(correction="bh"),
        inference=InferenceSpec(kind="asymptotic_mean", segments=segments),
    )
    with pytest.raises(CodedError) as raised:
        _analysis(None, [MetricSpec(name="outcome", type="mean")], plan, design=design)
    assert raised.value.code == "plan.corrected_encouragement_breakout"


_TYPED_KINDS = ("pandas", "polars", "arrow")


def _canonical_segment_frame(levels):
    frame = _frame([1, 2, 4] * 30, [8, 10, 9] * 30)
    frame["segment"] = [levels[(i // 3) % len(levels)] for i in range(len(frame))]
    return frame


@pytest.mark.parametrize("kind", _TYPED_KINDS)
@pytest.mark.parametrize("registered", ["automatic", "explicit"])
def test_boolean_and_null_segments_match_the_canonical_string_oracle(kind, registered):
    from tests.test_sequential_registration_contract import typed_segment_frame

    specs = [MetricSpec(name="outcome", type="mean")]
    levels = ("true", "false", "__null__", "absent")
    design = None
    if registered == "automatic":
        design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
        plan = AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(
                kind="asymptotic_mean",
                expected_decision_sample_size=100,
                segments={"segment": levels},
            ),
        )
    else:
        cells = tuple(
            SequentialCell(
                metric="outcome",
                group_id="treatment",
                family=True,
                segment=(("segment", level),),
                alpha=F(1, 80),
            )
            for level in levels
        )
        plan = _plan(specs, cells=cells)
    canonical = _canonical_segment_frame(levels[:3])
    oracle_experiment, oracle_resolver = _analysis(canonical, specs, plan, design=design)
    typed_experiment, typed_resolver = _analysis(
        typed_segment_frame(canonical, kind), specs, plan, design=design
    )

    snapshot = sequential_snapshot(typed_experiment, typed_resolver)
    assert snapshot == sequential_snapshot(oracle_experiment, oracle_resolver)
    assert {(s.segment[0][1], s.n > 0) for s in snapshot.states} == {
        (level, level != "absent") for level in levels
    }
    rows = {
        row.dimension_value: row
        for row in view_readout(
            typed_experiment, typed_resolver, View(view="breakout", grain="total")
        )
    }
    expected = {
        row.dimension_value: row
        for row in view_readout(
            oracle_experiment, oracle_resolver, View(view="breakout", grain="total")
        )
    }
    assert {k: v.model_dump() for k, v in rows.items()} == {
        k: v.model_dump() for k, v in expected.items()
    }
    assert set(rows) == set(levels)
    for level, row in rows.items():
        assert isinstance(row.sequential_result, AsymptoticSequentialResult)
        assert row.sequential_result.bounds.available is (level != "absent")
        assert (row.sequential_result.bounds.reason == "missing_arm") is (level == "absent")


@pytest.mark.parametrize("kind", _TYPED_KINDS)
def test_boolean_covariate_also_declared_as_a_segment_keeps_the_adjusted_state(kind):
    """A pre-assignment Boolean covariate serving as its own segment feeds the adjustment
    as its numeric 0/1 value and labels cells as ``true``/``false``, exactly like a numeric
    covariate beside an independently prepared string segment."""
    import numpy as np
    import pandas as pd

    from increment import CupedCovariate, Method

    rng = np.random.default_rng(3)
    n = 240
    arms = ["control", "treatment"] * (n // 2)
    covariate = (rng.random(n) < 0.4).astype(int)
    outcome = 2.0 + 1.5 * covariate + rng.normal(0.0, 1.0, n) + [a == "treatment" for a in arms]
    frame = pd.DataFrame(
        {
            "unit": [f"u{i:04d}" for i in range(n)],
            "arm": arms,
            "exposure": range(n),
            "outcome": outcome,
            "covariate": covariate,
            "seg": ["true" if c else "false" for c in covariate],
        }
    )
    levels = ("true", "false", "absent")
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    spec = MetricSpec(
        name="outcome",
        type="mean",
        decision_method=Method.cuped(
            covariates=CupedCovariate(name="covariate", kind="continuous")
        ),
    )

    def plan(dimension):
        return AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(
                kind="asymptotic_mean",
                expected_decision_sample_size=100,
                segments={dimension: levels},
            ),
        )

    oracle = _analysis(frame, [spec], plan("seg"), design=design)
    bools = frame["covariate"].astype(bool)
    base = frame.drop(columns="covariate")
    if kind == "pandas":
        typed_frame = base.assign(covariate=bools.astype("boolean"))
    elif kind == "polars":
        import polars as pl

        typed_frame = pl.from_pandas(base).with_columns(
            pl.Series("covariate", bools, dtype=pl.Boolean)
        )
    else:
        import pyarrow as pa

        typed_frame = pa.Table.from_pandas(base, preserve_index=False).append_column(
            "covariate", pa.array(bools, pa.bool_())
        )
    typed = _analysis(typed_frame, [spec], plan("covariate"), design=design)

    def retained(analysis: tuple[Any, Any]):
        return sorted(
            (s.group_id, s.segment[0][1], s.n, s.mean, s.scatter)
            for s in sequential_snapshot(*analysis).states
        )

    assert retained(typed) == retained(oracle)
    assert {row[1] for row in retained(typed) if row[2] > 0} == {"true", "false"}
    rows = {
        row.dimension_value: row
        for row in view_readout(*typed, scope=View(view="breakout", grain="total"))
    }
    expected = {
        row.dimension_value: row
        for row in view_readout(*oracle, scope=View(view="breakout", grain="total"))
    }
    for level in levels:
        got, want = rows[level].sequential_result, expected[level].sequential_result
        assert (got.bounds, got.decision_alpha, got.point_reason) == (
            want.bounds,
            want.decision_alpha,
            want.point_reason,
        )
        assert rows[level].lift == expected[level].lift


def test_balance_advisory_abstains_on_unready_checkpoint():
    """An adjusted cell with a group below its declared start_count keeps its
    unavailable reason and gets no covariate-balance advisory, however far apart
    its covariate means are; its ready sibling reads as it does alone."""
    import pandas as pd

    from increment import CupedCovariate, Method

    specs = [
        MetricSpec(
            name=name,
            type="mean",
            decision_method=Method.cuped(
                covariates=CupedCovariate(name=f"{name}_pre", kind="continuous")
            ),
        )
        for name in ("early", "steady")
    ]
    cells = tuple(
        SequentialCell(metric=s.name, group_id="treatment", family=True, alpha=F(1, 40))
        for s in specs
    )
    arms = ["control"] * 6 + ["treatment"] * 12
    frame = pd.DataFrame(
        {
            "unit": [f"u{i:02d}" for i in range(18)],
            "arm": arms,
            "exposure": range(18),
            # Six control units are below early's start_count of 10. Its covariate
            # means differ by 100 against a standard error of 0.25.
            "early": [float(i % 3) for i in range(18)],
            "early_pre": [100.0 * (arm == "treatment") + i % 2 for i, arm in enumerate(arms)],
            "steady": [1.0 + i % 3 + 0.5 * (i % 2) for i in range(18)],
            "steady_pre": [float(i % 2) for i in range(18)],
        }
    )
    both = _plan(
        specs, cells=cells, secondary=True, start={"early": 10, "steady": 2}, law="adjusted_mean"
    )
    rows = view_readout(*_analysis(frame, specs, both))
    assert isinstance(rows, LiftEstimates) and rows.metadata is not None
    by_metric = {row.metric: row for row in rows}
    alone = _row(
        _analysis(
            frame, specs[1:], _plan(specs[1:], cells=cells[1:], secondary=True, law="adjusted_mean")
        )
    )
    early = by_metric["early"].require_asymptotic_sequential_result().bounds
    assert early.reason == "before_declared_start"
    steady = by_metric["steady"].require_asymptotic_sequential_result().bounds
    assert steady.available
    assert steady == alone.require_asymptotic_sequential_result().bounds
    assert not [
        advisory
        for record in rows.metadata.cells
        for advisory in record.advisories
        if advisory.code == "estimation.cuped.covariate_imbalance"
    ]


def _unusable_arm_decisions(control, treatment):
    from increment import run

    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, cells=None)
    return run(*_analysis(_frame(control, treatment), specs, plan)).decisions


@pytest.mark.parametrize(
    ("control", "cause"),
    [([1.0] * 32, "zero_arm_variance"), ([1.0], "insufficient_arm_observations")],
)
def test_sequential_row_with_an_unusable_arm_is_not_evaluated(control, cause):
    decisions = _unusable_arm_decisions(control, [10.0, 12.0] * 16)
    (cell,) = decisions.cells
    assert cell.status == "not_evaluated"
    assert cell.reason_codes == (cause, "decision.evidence.unavailable")
    assert decisions.program.status == "not_evaluated"
    assert {"decision.primary.not_evaluated", cause} <= set(decisions.program.reason_codes)


def test_sequential_row_with_both_arms_observed_keeps_a_decision():
    decisions = _unusable_arm_decisions([7.0, 9.0] * 16, [8.0, 10.0] * 16)
    (cell,) = decisions.cells
    assert cell.status in {"reject", "retain"}
    assert "decision.evidence.unavailable" not in cell.reason_codes
