"""Replay decisions from a registered family of original fixed-cut e-values."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from fractions import Fraction
from itertools import groupby
from operator import attrgetter
from typing import Literal

from increment._canonical import canonical_digest_bytes
from increment.errors import InvalidRequestError, raiser, refusals

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "portfolio.online_testing.invalid_declaration": (
            "Supply a valid {field} from the original registration or archive."
        ),
        "portfolio.online_testing.invalid_rate": "Supply an exact target rate strictly between 0 and 1.",
        "portfolio.online_testing.invalid_weights": (
            "Supply one exact, nonnegative weight per registered slot, totaling at most 1."
        ),
        "portfolio.online_testing.invalid_e_value": (
            "Supply the original nonnegative e-value for slot {slot} as an integer or Fraction."
        ),
        "portfolio.online_testing.invalid_chronology": (
            "Check {field}: timestamps must include a time zone and respect the archive order."
        ),
        "portfolio.online_testing.family_mismatch": (
            "The record for slot {slot} does not match the original family registration."
        ),
        "portfolio.online_testing.unregistered_slot": (
            "Slot {slot} has no matching registered launch before append position {sequence}."
        ),
        "portfolio.online_testing.conflicting_append": (
            "Append position {sequence} contains different records. Use the original archive."
        ),
        "portfolio.online_testing.conflicting_launch": (
            "Slot {slot} repeats or precedes an earlier launch. Keep the original slot order."
        ),
        "portfolio.online_testing.conflicting_terminal": (
            "Slot {slot} has more than one terminal record. Use the original fixed-cut record."
        ),
        "portfolio.online_testing.wrong_cut": (
            "Slot {slot} was scheduled for {expected_cut}, not {actual_cut}. Use its planned cut."
        ),
        "portfolio.online_testing.receipt_mismatch": (
            "The terminal record for slot {slot} does not match one independently retained receipt."
        ),
    },
)
_raise = raiser(_REFUSALS)
_Digest = re.compile(r"sha256:[0-9a-f]{64}")
_Status = Literal["unset", "late", "discovered", "not_discovered"]


def _identifier(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip() or not _utf8(value):
        _raise("portfolio.online_testing.invalid_declaration", field=field_name)


def _utf8(value: str) -> bool:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _digest(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _Digest.fullmatch(value) is None:
        _raise("portfolio.online_testing.invalid_declaration", field=field_name)


def _positive_integer(value: int, field_name: str) -> None:
    if type(value) is not int or value < 1:
        _raise("portfolio.online_testing.invalid_declaration", field=field_name)


def _exact(value: object) -> bool:
    return type(value) is int or type(value) is Fraction


def _utc(value: datetime, field_name: str, **context: object) -> datetime:
    if isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None:
        try:
            return value.astimezone(UTC)
        except OverflowError:
            pass
    _raise("portfolio.online_testing.invalid_chronology", field=field_name, **context)


@dataclass(frozen=True, slots=True, kw_only=True)
class OnlineTestingSlot:
    """One directional comparison, its evidence procedure, cut and submission deadline."""

    hypothesis_id: str
    experiment_id: str
    contrast_id: str
    metric_id: str
    procedure_id: str
    cut_at: datetime
    deadline: datetime

    def __post_init__(self) -> None:
        _identifier(self.hypothesis_id, "hypothesis_id")
        _identifier(self.experiment_id, "experiment_id")
        _identifier(self.contrast_id, "contrast_id")
        _identifier(self.metric_id, "metric_id")
        _identifier(self.procedure_id, "procedure_id")
        cut = _utc(self.cut_at, "cut_at", hypothesis_id=self.hypothesis_id)
        deadline = _utc(self.deadline, "deadline", hypothesis_id=self.hypothesis_id)
        if deadline < cut:
            _raise(
                "portfolio.online_testing.invalid_chronology",
                field="deadline",
                hypothesis_id=self.hypothesis_id,
            )
        object.__setattr__(self, "cut_at", cut)
        object.__setattr__(self, "deadline", deadline)

    def _registration(self) -> tuple[object, ...]:
        return (
            self.hypothesis_id,
            self.experiment_id,
            self.contrast_id,
            self.metric_id,
            self.procedure_id,
            self.cut_at,
            self.deadline,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedCutEValueReceipt:
    """Identity, original value and external validity record for one fixed-cut run."""

    family_digest: str
    slot: int
    cut_at: datetime
    run_id: str
    manifest_digest: str
    validity_id: str
    e_value: int | Fraction

    def __post_init__(self) -> None:
        _digest(self.family_digest, "family_digest")
        _positive_integer(self.slot, "slot")
        _identifier(self.run_id, "run_id")
        _digest(self.manifest_digest, "manifest_digest")
        _identifier(self.validity_id, "validity_id")
        if not _exact(self.e_value) or self.e_value < 0:
            _raise("portfolio.online_testing.invalid_e_value", slot=self.slot)
        object.__setattr__(self, "e_value", Fraction(self.e_value))
        object.__setattr__(self, "cut_at", _utc(self.cut_at, "cut_at", slot=self.slot))


@dataclass(frozen=True, slots=True, kw_only=True)
class OnlineTestingFamily:
    """Fixed design in slot order, with receipts supplied from the independent archive."""

    family_id: str
    direction: Literal["greater", "less"]
    null_id: str
    q: int | Fraction
    weights: tuple[int | Fraction, ...]
    slots: tuple[OnlineTestingSlot, ...]
    receipts: tuple[FixedCutEValueReceipt, ...] = ()
    registration_digest: str = field(init=False)

    def __post_init__(self) -> None:
        _identifier(self.family_id, "family_id")
        _identifier(self.null_id, "null_id")
        if self.direction not in ("greater", "less"):
            _raise("portfolio.online_testing.invalid_declaration", field="direction")
        if not _exact(self.q) or not 0 < self.q < 1:
            _raise("portfolio.online_testing.invalid_rate")
        _validate_slots(self.slots)
        if (
            not isinstance(self.weights, tuple)
            or len(self.weights) != len(self.slots)
            or any(not _exact(weight) or weight < 0 for weight in self.weights)
            or sum(self.weights) > 1
        ):
            _raise("portfolio.online_testing.invalid_weights")
        q = Fraction(self.q)
        weights = tuple(Fraction(weight) for weight in self.weights)
        registration = (
            "increment.portfolio.online_testing.v1",
            self.family_id,
            self.direction,
            self.null_id,
            (hex(q.numerator), hex(q.denominator)),
            tuple((hex(weight.numerator), hex(weight.denominator)) for weight in weights),
            tuple(slot._registration() for slot in self.slots),
        )
        digest = hashlib.sha256(canonical_digest_bytes(registration)).hexdigest()
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "registration_digest", f"sha256:{digest}")
        object.__setattr__(self, "receipts", _validate_pins(self))


def _validate_slots(slots: tuple[OnlineTestingSlot, ...]) -> None:
    if (
        not isinstance(slots, tuple)
        or not slots
        or not all(isinstance(slot, OnlineTestingSlot) for slot in slots)
    ):
        _raise("portfolio.online_testing.invalid_declaration", field="slots")
    if len({slot.hypothesis_id for slot in slots}) != len(slots) or len(
        {(slot.experiment_id, slot.contrast_id, slot.metric_id) for slot in slots}
    ) != len(slots):
        _raise("portfolio.online_testing.invalid_declaration", field="distinct comparisons")


def _matching_records[T](records: Iterator[T]) -> tuple[T, bool]:
    first = next(records)
    return first, all(record == first for record in records)


def _validate_pins(family: OnlineTestingFamily) -> tuple[FixedCutEValueReceipt, ...]:
    if not isinstance(family.receipts, tuple) or not all(
        isinstance(receipt, FixedCutEValueReceipt) for receipt in family.receipts
    ):
        _raise("portfolio.online_testing.invalid_declaration", field="receipts")
    pins = []
    for slot, records in groupby(
        sorted(family.receipts, key=attrgetter("slot")), attrgetter("slot")
    ):
        first, matches = _matching_records(records)
        if (
            slot > len(family.slots)
            or first.family_digest != family.registration_digest
            or first.cut_at != family.slots[slot - 1].cut_at
            or not matches
        ):
            _raise("portfolio.online_testing.receipt_mismatch", slot=slot)
        pins.append(first)
    return tuple(pins)


def _append_times(
    sequence: int, occurred_at: datetime, available_at: datetime, committed_at: datetime
) -> tuple[datetime, datetime, datetime]:
    _positive_integer(sequence, "sequence")
    occurred = _utc(occurred_at, "occurred_at", sequence=sequence)
    available = _utc(available_at, "available_at", sequence=sequence)
    committed = _utc(committed_at, "committed_at", sequence=sequence)
    if not occurred <= available <= committed:
        _raise(
            "portfolio.online_testing.invalid_chronology", field="event times", sequence=sequence
        )
    return occurred, available, committed


@dataclass(frozen=True, slots=True, kw_only=True)
class RegisteredLaunch:
    """The archived launch of a registered slot before its data can affect the declaration."""

    family_digest: str
    slot: int
    sequence: int
    occurred_at: datetime
    available_at: datetime
    committed_at: datetime

    def __post_init__(self) -> None:
        _digest(self.family_digest, "family_digest")
        _positive_integer(self.slot, "slot")
        occurred, available, committed = _append_times(
            self.sequence, self.occurred_at, self.available_at, self.committed_at
        )
        object.__setattr__(self, "occurred_at", occurred)
        object.__setattr__(self, "available_at", available)
        object.__setattr__(self, "committed_at", committed)


@dataclass(frozen=True, slots=True, kw_only=True)
class TerminalEValue:
    """The appended reading and when it became available and durably recorded."""

    sequence: int
    receipt: FixedCutEValueReceipt
    available_at: datetime
    committed_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.receipt, FixedCutEValueReceipt):
            _raise("portfolio.online_testing.invalid_declaration", field="receipt")
        _, available, committed = _append_times(
            self.sequence, self.receipt.cut_at, self.available_at, self.committed_at
        )
        object.__setattr__(self, "available_at", available)
        object.__setattr__(self, "committed_at", committed)


@dataclass(frozen=True, slots=True, kw_only=True)
class OnlineTestingRow:
    """Committed launch threshold and decision status, with any recorded reading."""

    slot: int
    declaration: OnlineTestingSlot
    launch_sequence: int
    prior_discoveries: int
    threshold: Fraction
    status: _Status
    terminal: TerminalEValue | None


@dataclass(frozen=True, slots=True, kw_only=True)
class OnlineTestingReplay:
    """Launch-ordered decisions visible at a specified reporting time."""

    family_id: str
    registration_digest: str
    as_of: datetime
    rows: tuple[OnlineTestingRow, ...]
    n_discovered: int


def _append_order(
    events: Sequence[RegisteredLaunch | TerminalEValue],
    *,
    as_of: datetime,
) -> Iterator[RegisteredLaunch | TerminalEValue]:
    visible = []
    for event in events:
        if not isinstance(event, (RegisteredLaunch, TerminalEValue)):
            _raise("portfolio.online_testing.invalid_declaration", field="events")
        if event.committed_at <= as_of:
            visible.append(event)
    by_sequence = attrgetter("sequence")
    visible.sort(key=by_sequence)
    previous = None
    for sequence, records in groupby(visible, by_sequence):
        event, matches = _matching_records(records)
        if not matches:
            _raise("portfolio.online_testing.conflicting_append", sequence=sequence)
        if previous is not None and event.committed_at < previous.committed_at:
            _raise(
                "portfolio.online_testing.invalid_chronology",
                field="committed_at",
                sequence=sequence,
                previous_sequence=previous.sequence,
            )
        previous = event
        yield event


def _launch_row(
    event: RegisteredLaunch, family: OnlineTestingFamily, last_slot: int, discoveries: int
) -> OnlineTestingRow:
    slot = event.slot
    if event.family_digest != family.registration_digest:
        _raise("portfolio.online_testing.family_mismatch", slot=slot, sequence=event.sequence)
    if slot > len(family.slots):
        _raise("portfolio.online_testing.unregistered_slot", slot=slot, sequence=event.sequence)
    if slot <= last_slot:
        _raise("portfolio.online_testing.conflicting_launch", slot=slot, sequence=event.sequence)
    declaration = family.slots[slot - 1]
    if event.committed_at >= declaration.cut_at:
        _raise(
            "portfolio.online_testing.invalid_chronology",
            field="launch commit before cut",
            sequence=event.sequence,
        )
    return OnlineTestingRow(
        slot=slot,
        declaration=declaration,
        launch_sequence=event.sequence,
        prior_discoveries=discoveries,
        threshold=Fraction(family.q) * family.weights[slot - 1] * (1 + discoveries),
        status="unset",
        terminal=None,
    )


def _terminal_row(
    event: TerminalEValue, row: OnlineTestingRow | None, pin: FixedCutEValueReceipt | None
) -> OnlineTestingRow:
    receipt = event.receipt
    slot = receipt.slot
    if row is None:
        _raise("portfolio.online_testing.unregistered_slot", slot=slot, sequence=event.sequence)
    if row.terminal is not None:
        _raise("portfolio.online_testing.conflicting_terminal", slot=slot, sequence=event.sequence)
    if receipt.cut_at != row.declaration.cut_at:
        _raise(
            "portfolio.online_testing.wrong_cut",
            slot=slot,
            expected_cut=row.declaration.cut_at,
            actual_cut=receipt.cut_at,
        )
    if receipt != pin:
        _raise("portfolio.online_testing.receipt_mismatch", slot=slot, sequence=event.sequence)
    status: _Status
    if event.committed_at > row.declaration.deadline:
        status = "late"
    elif row.threshold * receipt.e_value >= 1:
        status = "discovered"
    else:
        status = "not_discovered"
    return replace(row, status=status, terminal=event)


def replay_online_discoveries(
    events: Sequence[RegisteredLaunch | TerminalEValue],
    *,
    family: OnlineTestingFamily,
    as_of: datetime,
) -> OnlineTestingReplay:
    """Reproduce a fixed family's exact decisions without admitting new evidence.

    Parameters
    ----------
    events : Sequence[RegisteredLaunch | TerminalEValue]
        Archived launches and readings with their original append positions.
    family : OnlineTestingFamily
        The original registration and independently retained fixed-cut receipts.
    as_of : datetime
        The latest commit time to include, with a time zone.

    Returns
    -------
    OnlineTestingReplay
        Thresholds and decisions for launches committed by the reporting time.
    """
    as_of = _utc(as_of, "as_of")
    pins = {receipt.slot: receipt for receipt in family.receipts}
    rows: dict[int, OnlineTestingRow] = {}
    discoveries = last_slot = 0
    for event in _append_order(events, as_of=as_of):
        if isinstance(event, RegisteredLaunch):
            row = _launch_row(event, family, last_slot, discoveries)
            last_slot = row.slot
        else:
            slot = event.receipt.slot
            row = _terminal_row(event, rows.get(slot), pins.get(slot))
            discoveries += row.status == "discovered"
        rows[row.slot] = row
    return OnlineTestingReplay(
        family_id=family.family_id,
        registration_digest=family.registration_digest,
        as_of=as_of,
        rows=tuple(rows.values()),
        n_discovered=discoveries,
    )
