"""Replay only the original, registered terminal e-value for each slot."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from typing import cast

import pandas as pd
import pytest

from increment.errors import InvalidRequestError
from increment.portfolio import (
    FixedCutEValueReceipt,
    OnlineTestingFamily,
    OnlineTestingSlot,
    RegisteredLaunch,
    TerminalEValue,
    replay_online_discoveries,
)

_START = datetime(2026, 1, 1, tzinfo=UTC)


def _day(day: int) -> datetime:
    return _START + timedelta(days=day)


def _family() -> OnlineTestingFamily:
    return OnlineTestingFamily(
        family_id="checkout",
        direction="greater",
        null_id="no-improvement",
        q=Fraction(1, 10),
        weights=(Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
        slots=tuple(
            OnlineTestingSlot(
                hypothesis_id=f"lift-{name}",
                experiment_id=name,
                contrast_id="treatment-control",
                metric_id="orders",
                procedure_id="fixed-cut-ev1",
                cut_at=_day(cut),
                deadline=_day(cut + 2),
            )
            for name, cut in (("A", 8), ("B", 3), ("C", 6))
        ),
    )


def _launch(family: OnlineTestingFamily, slot: int, sequence: int, day: int) -> RegisteredLaunch:
    return RegisteredLaunch(
        family_digest=family.registration_digest,
        slot=slot,
        sequence=sequence,
        occurred_at=_day(day),
        available_at=_day(day),
        committed_at=_day(day),
    )


def _terminal(
    family: OnlineTestingFamily, slot: int, sequence: int, value: int | Fraction, commit_day: int
) -> TerminalEValue:
    cut = family.slots[slot - 1].cut_at
    return TerminalEValue(
        sequence=sequence,
        receipt=FixedCutEValueReceipt(
            family_digest=family.registration_digest,
            slot=slot,
            cut_at=cut,
            run_id=f"run-{slot}",
            manifest_digest=f"sha256:{slot:064x}",
            validity_id="fixed-cut-ev1-review",
            e_value=value,
        ),
        available_at=cut,
        committed_at=_day(commit_day),
    )


@pytest.fixture
def archive() -> tuple[OnlineTestingFamily, tuple[RegisteredLaunch | TerminalEValue, ...]]:
    family = _family()
    b = _terminal(family, 2, 3, 30, 4)
    c = _terminal(family, 3, 5, 29, 7)
    a = _terminal(family, 1, 6, 20, 10)
    return replace(family, receipts=(a.receipt, b.receipt, c.receipt)), (
        _launch(family, 1, 1, 1),
        _launch(family, 2, 2, 2),
        b,
        _launch(family, 3, 4, 4),
        c,
        a,
    )


def test_replays_exact_thresholds_and_decisions_in_append_order(
    archive: tuple[OnlineTestingFamily, tuple[RegisteredLaunch | TerminalEValue, ...]],
) -> None:
    family, events = archive
    offset = timezone(timedelta(hours=-5))
    b = events[2]
    assert isinstance(b, TerminalEValue)
    duplicate_b = replace(b, committed_at=b.committed_at.astimezone(offset))
    # File order, timezone spelling, and repeated originals do not change the replay.
    stored = (events[5], duplicate_b, *reversed(events), events[4], events[0])
    replay = replay_online_discoveries(stored, family=family, as_of=_day(10).astimezone(offset))

    assert replay.as_of.tzinfo is UTC
    assert replay.n_discovered == 2
    assert [
        (row.slot, row.prior_discoveries, row.threshold, row.status) for row in replay.rows
    ] == [
        (1, 0, Fraction(1, 20), "discovered"),
        (2, 0, Fraction(1, 30), "discovered"),
        (3, 1, Fraction(1, 30), "not_discovered"),
    ]


@pytest.mark.parametrize("same_position_as_visible", [False, True], ids=["future", "straddled"])
def test_append_conflicts_only_apply_when_both_records_are_visible(
    archive: tuple[OnlineTestingFamily, tuple[RegisteredLaunch | TerminalEValue, ...]],
    same_position_as_visible: bool,
) -> None:
    family, events = archive
    b = events[2]
    assert isinstance(b, TerminalEValue)
    sequence = b.sequence if same_position_as_visible else 7
    future = replace(b, sequence=sequence, committed_at=_day(11))
    conflict = replace(future, receipt=replace(future.receipt, e_value=31))
    extended = (conflict, *events) if same_position_as_visible else (conflict, *events, future)

    before = replay_online_discoveries(events, family=family, as_of=_day(10))
    after = replay_online_discoveries(extended, family=family, as_of=_day(10))

    assert after == before
    with pytest.raises(InvalidRequestError) as error:
        replay_online_discoveries(extended, family=family, as_of=_day(11))
    assert error.value.code == "portfolio.online_testing.conflicting_append"
    assert error.value.context == {"sequence": sequence}


def test_uncommitted_evidence_is_unset_and_late_commit_cannot_discover() -> None:
    family = _family()
    a = _terminal(family, 1, 2, 100, 11)
    a = replace(a, available_at=_day(10))  # available by the deadline, committed after it
    events = (_launch(family, 1, 1, 1), a)
    family = replace(family, receipts=(a.receipt,))

    before = replay_online_discoveries(events, family=family, as_of=_day(10))
    after = replay_online_discoveries(events, family=family, as_of=_day(11))

    assert (before.rows[0].status, before.rows[0].terminal) == ("unset", None)
    assert (after.rows[0].status, after.rows[0].terminal) == ("late", a)
    assert after.n_discovered == 0


def test_equal_commit_times_do_not_see_a_decision_appended_after_launch() -> None:
    family = _family()
    slots = (replace(family.slots[0], cut_at=_day(5)), *family.slots[1:])
    family = replace(family, slots=slots)
    a = _terminal(family, 1, 3, 20, 5)
    family = replace(family, receipts=(a.receipt,))
    # Skip B without reusing its weight. In storage A's decision is seen first.
    events = (a, _launch(family, 1, 1, 1), _launch(family, 3, 2, 5))

    replay = replay_online_discoveries(events, family=family, as_of=_day(8))

    assert [(row.slot, row.threshold) for row in replay.rows] == [
        (1, Fraction(1, 20)),
        (3, Fraction(1, 60)),
    ]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("second_look", "conflicting_terminal"),
        ("wrong_cut", "wrong_cut"),
        ("run_id", "receipt_mismatch"),
        ("manifest_digest", "receipt_mismatch"),
        ("e_value", "receipt_mismatch"),
        ("missing_pin", "receipt_mismatch"),
        ("unregistered", "unregistered_slot"),
        ("refiled_launch", "conflicting_launch"),
        ("changed_family", "family_mismatch"),
        ("changed_slot", "family_mismatch"),
        ("shared_sequence", "conflicting_append"),
        ("regressed_commit", "invalid_chronology"),
    ],
)
def test_refuses_invalid_archived_history(change: str, code: str) -> None:
    family = _family()
    launch = _launch(family, 1, 1, 1)
    a = _terminal(family, 1, 2, 20, 8)
    pinned = (a.receipt,)
    events: tuple[RegisteredLaunch | TerminalEValue, ...] = (launch, a)
    if change == "second_look":
        events += (replace(a, sequence=3, receipt=replace(a.receipt, e_value=31)),)
    elif change == "wrong_cut":
        events = (launch, replace(a, receipt=replace(a.receipt, cut_at=_day(7))))
    elif change == "run_id":
        events = (launch, replace(a, receipt=replace(a.receipt, run_id="a-different-run")))
    elif change == "manifest_digest":
        events = (
            launch,
            replace(a, receipt=replace(a.receipt, manifest_digest="sha256:" + "a" * 64)),
        )
    elif change == "e_value":
        events = (launch, replace(a, receipt=replace(a.receipt, e_value=31)))
    elif change == "missing_pin":
        pinned = ()
    elif change == "unregistered":
        events = (a,)
    elif change == "refiled_launch":
        events = (launch, replace(launch, sequence=2))
    elif change == "changed_family":
        family, pinned = replace(family, q=Fraction(1, 5)), ()
    elif change == "changed_slot":
        different = replace(family.slots[0], metric_id="revenue")
        family, pinned = replace(family, slots=(different, *family.slots[1:])), ()
    elif change == "shared_sequence":
        events = (launch, replace(a, sequence=1))
    elif change == "regressed_commit":
        events = (_launch(family, 1, 1, 2), _launch(family, 2, 2, 1))
    family = replace(family, receipts=pinned)

    with pytest.raises(InvalidRequestError) as forward:
        replay_online_discoveries(events, family=family, as_of=_day(11))
    with pytest.raises(InvalidRequestError) as reversed_storage:
        replay_online_discoveries(events[::-1], family=family, as_of=_day(11))

    assert forward.value.code == f"portfolio.online_testing.{code}"
    assert reversed_storage.value.code == forward.value.code
    assert reversed_storage.value.context == forward.value.context


def test_zero_weight_cannot_discover_and_unspent_weight_is_not_redistributed() -> None:
    family = replace(_family(), weights=(0, Fraction(1, 3), 0))
    a = _terminal(family, 1, 4, 10**100, 8)
    # This value rounds up to the rejection boundary as a float.
    b = _terminal(family, 2, 3, 30 - Fraction(1, 10**100), 3)
    events = (_launch(family, 1, 1, 1), _launch(family, 2, 2, 2), a, b)
    family = replace(family, receipts=(a.receipt, b.receipt))

    replay = replay_online_discoveries(events, family=family, as_of=_day(10))

    assert [(row.threshold, row.status) for row in replay.rows] == [
        (0, "not_discovered"),
        (Fraction(1, 30), "not_discovered"),
    ]


@pytest.mark.parametrize(
    "weights",
    [(True, 0, 0), (0.5, 0, 0), (-1, 0, 0), (1, Fraction(1, 10**100), 0), (1,)],
)
def test_rejects_invalid_weight_schedules(weights: tuple[int | Fraction, ...]) -> None:
    with pytest.raises(InvalidRequestError) as error:
        replace(_family(), weights=weights)
    assert error.value.code == "portfolio.online_testing.invalid_weights"


def test_rejects_naive_report_time() -> None:
    with pytest.raises(InvalidRequestError) as error:
        replay_online_discoveries((), family=_family(), as_of=_day(1).replace(tzinfo=None))
    assert error.value.code == "portfolio.online_testing.invalid_chronology"
    assert error.value.context["field"] == "as_of"


def test_missing_pandas_report_time_has_a_coded_refusal() -> None:
    with pytest.raises(InvalidRequestError) as error:
        replay_online_discoveries((), family=_family(), as_of=cast("datetime", pd.NaT))
    assert error.value.code == "portfolio.online_testing.invalid_chronology"
    assert error.value.context["field"] == "as_of"
