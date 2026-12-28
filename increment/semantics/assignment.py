"""Orthogonal assignment declarations for parallel and switchback studies."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any, Literal, NoReturn

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from increment.errors import CodedModel, InvalidRequestError, raiser, refusals, refuse


def refuse_assignment_invalid(reason: str, *, details: object = None) -> NoReturn:
    from increment._assignment_refusals import refuse_assignment_invalid as refuse

    refuse(reason, details=details)


def refuse_assignment_replay_mismatch(*, details: object = None) -> NoReturn:
    from increment._assignment_refusals import (
        refuse_assignment_replay_mismatch as refuse,
    )

    refuse(details=details)


_REFUSALS = refusals(
    InvalidRequestError,
    {
        "definition.assignment.reject_bool": "expected an int, got a bool",
        "definition.assignment.carryover_order_type": "carryover_order must be a non-boolean int",
        "definition.assignment.fixed_count": "Cannot choose {treated_periods} treated positions in a fixed-count cycle of {periods_per_cycle} periods: use at least three periods and leave the control arm at least one position. For two periods with one treatment, use IndependentBernoulliOrder(probability_ct=0.5) when each unit has its own schedule, or SharedScheduleOrder(probability_ct=0.5) when all units share one.",
        "definition.assignment.carryover_order_range": "carryover_order={carryover_order} must satisfy 0 <= carryover_order < observation_steps={observation_steps}; an order at or past observation_steps would discard the entire retained window",
        "definition.assignment.bernoulli_window_periods": "a bernoulli_window cycle is one window: use periods_per_cycle=1 (got {periods_per_cycle})",
        "definition.assignment.calendar": ("Invalid switchback calendar: {route}.", ("reason",)),
    },
)
_raise = raiser(_REFUSALS)
ASSIGNMENT_REJECT_BOOL = _REFUSALS["definition.assignment.reject_bool"]


def _reject_bool(v: object) -> object:
    """``bool`` is an ``int`` subclass in Python; a declared step count
    must never silently accept ``True``/``False`` as ``1``/``0``."""
    if isinstance(v, bool):
        _raise("definition.assignment.reject_bool")
    return v


def _is_bare_number(v: object) -> bool:
    """Whether *v* is a number, or text spelling one, that Pydantic would read as seconds."""
    if isinstance(v, str | bytes):
        try:
            float(v)
        except ValueError:
            return False
        return True
    return isinstance(v, int | float | Decimal)


class _AssignmentModel(CodedModel, BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ParallelAssignment(_AssignmentModel):
    kind: Literal["parallel"] = "parallel"


class IndependentBernoulliOrder(_AssignmentModel):
    """One independent Bernoulli CT/TC order draw per unit-cycle.

    Every unit draws its own order independently of every other unit, which
    is what makes the unit the independent replicate: cross-unit replication
    exists for a unit-level reference distribution.
    """

    scheme: Literal["independent_bernoulli_order"] = "independent_bernoulli_order"
    probability_ct: float = Field(default=0.5, gt=0.0, lt=1.0)
    independence_unit: Literal["unit_cycle"] = "unit_cycle"


class SharedScheduleOrder(_AssignmentModel):
    """One independent Bernoulli CT/TC order draw per two-period block,
    shared by every unit in a fixed, complete unit roster.

    Unlike :class:`IndependentBernoulliOrder`, no unit draws its own order:
    the whole roster follows one realized order per block, so the
    independent replicate is the block, not the unit. A common roster
    duplicated uniformly adds no independent blocks and therefore cannot
    change the mean-unit retained-window effect scale or inferential sample
    size. The switchback panel path reduces the roster within each block
    and uses ``switchback_block_t`` with a ``block_t`` reference. At least
    two independent blocks are required; a one-unit roster is supported.
    """

    scheme: Literal["shared_schedule"] = "shared_schedule"
    probability_ct: float = Field(gt=0.0, lt=1.0)
    independence_unit: Literal["shared_block"] = "shared_block"


_TreatedCount = Annotated[int, Field(gt=0, strict=True)]


class FixedCountOrder(_AssignmentModel):
    """Uniformly choose a fixed number of treated positions in each cycle.

    ``treated_periods`` is one treatment arm's count, or a mapping from each non-control
    arm to its count. The control arm takes the positions the treatments leave.
    """

    scheme: Literal["fixed_count"] = "fixed_count"
    treated_periods: _TreatedCount | Annotated[dict[str, _TreatedCount], Field(min_length=1)]
    independence_unit: Literal["unit_cycle", "shared_block"]

    @property
    def treated_total(self) -> int:
        """Treated positions per cycle, summed over the treatment arms."""
        if isinstance(self.treated_periods, dict):
            return sum(self.treated_periods.values())
        return self.treated_periods

    @property
    def single_count(self) -> int:
        """The treated count of a two-arm schedule; per-arm mappings refuse."""
        from increment._switchback_refusals import SWITCHBACK_ASSIGNMENT

        if isinstance(self.treated_periods, dict):
            refuse(
                SWITCHBACK_ASSIGNMENT,
                message="Per-arm treated counts name one count per arm, so a single treated count is undefined.",
                reason="per_arm_counts",
                treated_periods=self.treated_periods,
            )
        return self.treated_periods


_TreatedProbability = Annotated[float, Field(gt=0.0, lt=1.0)]


class BernoulliWindowOrder(_AssignmentModel):
    """Flip an independent coin for each switchback window.

    A window is one cycle, so the law is used with ``periods_per_cycle=1``.
    ``unit_cycle`` flips one coin per unit and window; ``shared_block`` flips
    one coin per window for the whole roster.

    ``probability_treated`` is one treatment arm's probability, or a mapping from each
    non-control arm to its probability. The control arm takes the remaining probability,
    so the probabilities of the treatment arms must sum to less than one.
    """

    scheme: Literal["bernoulli_window"] = "bernoulli_window"
    probability_treated: (
        _TreatedProbability | Annotated[dict[str, _TreatedProbability], Field(min_length=1)]
    )
    independence_unit: Literal["unit_cycle", "shared_block"]

    @model_validator(mode="after")
    def _treated_total_leaves_control(self) -> BernoulliWindowOrder:
        if isinstance(self.probability_treated, dict):
            total = sum(self.probability_treated[arm] for arm in sorted(self.probability_treated))
            if total >= 1.0:
                from increment._switchback_refusals import SWITCHBACK_ASSIGNMENT

                refuse(
                    SWITCHBACK_ASSIGNMENT,
                    message=(
                        f"per-arm treated probabilities sum to {total!r}; they must sum to less "
                        "than one so the control arm keeps a positive probability"
                    ),
                    reason="treated_probability_total",
                    treated_probability_total=total,
                )
        return self

    def two_arm_probability(self) -> float:
        """The treatment probability of a two-arm window law; per-arm mappings refuse."""
        from increment._switchback_refusals import SWITCHBACK_ASSIGNMENT

        if isinstance(self.probability_treated, dict):
            refuse(
                SWITCHBACK_ASSIGNMENT,
                message=(
                    "Per-arm treated probabilities name one probability per arm, so a single "
                    "treated probability is undefined."
                ),
                reason="per_arm_probabilities",
                probability_treated=self.probability_treated,
            )
        return self.probability_treated

    @property
    def multi_arm(self) -> bool:
        """True for a law naming a treated probability per arm of two or more treatment arms."""
        return isinstance(self.probability_treated, dict) and len(self.probability_treated) >= 2


def _require_warehouse_window_law(sequence: BernoulliWindowOrder) -> None:
    """Refuse a law the warehouse route cannot analyse, before any relation is read.

    A law with several treatment arms names the dataframe route; a one-arm mapping
    refuses as `two_arm_probability` does.
    """
    from increment._switchback_refusals import SWITCHBACK_ASSIGNMENT

    if sequence.multi_arm:
        refuse(
            SWITCHBACK_ASSIGNMENT,
            message=(
                "Warehouse definitions analyse a per-window coin flip with one treated "
                "probability; a coin flip with a probability per treatment arm is analysed "
                "with from_switchback_frame."
            ),
            reason="per_arm_probabilities",
            probability_treated=sequence.probability_treated,
            route="Analyse this design with from_switchback_frame.",
        )
    sequence.two_arm_probability()


def window_allocation(probabilities: Mapping[str, float], control: str) -> dict[str, float]:
    """Declared exposure of every arm of a per-arm window law; the control takes the remainder."""
    arms = sorted(probabilities)
    return {control: 1 - sum(probabilities[arm] for arm in arms), **probabilities}


AssignmentSequence = Annotated[
    IndependentBernoulliOrder | SharedScheduleOrder | FixedCountOrder | BernoulliWindowOrder,
    Field(discriminator="scheme"),
]


class SwitchbackWindow(_AssignmentModel):
    """A washout/observation window with a declared residual-carryover order.

    ``carryover_order`` names additional observation steps, immediately
    after the declared washout, still assumed contaminated by the prior
    period and therefore discarded before the retained window used for
    inference. Retained steps satisfy ``step >= washout_steps +
    carryover_order``; the retained window's length is ``observation_steps -
    carryover_order``. ``carryover_order=0`` is the plain
    no-residual-carryover-after-washout case. Declaring an order is an
    assumption, not something a balance diagnostic can prove true.

    ``burnout_steps`` names steps at the end of every period, after the
    retained window, that are logged but never retained for inference.
    A period spans ``steps_per_period`` steps, burn-out included.
    """

    washout_steps: int = Field(ge=0)
    observation_steps: int = Field(ge=1)
    carryover_order: int = 0
    burnout_steps: int = Field(default=0, ge=0, exclude_if=lambda v: v == 0)

    @field_validator("washout_steps", "observation_steps", "burnout_steps", mode="before")
    @classmethod
    def _validate_steps(cls, v: object) -> object:
        return _reject_bool(v)

    @field_validator("carryover_order", mode="before")
    @classmethod
    def _validate_carryover_order_type(cls, v: object) -> object:
        if isinstance(v, bool):
            _raise("definition.assignment.reject_bool")
        if not isinstance(v, int):
            _raise("definition.assignment.carryover_order_type")
        return v

    @model_validator(mode="after")
    def _validate_carryover_order_range(self) -> SwitchbackWindow:
        # This bound is load-bearing, not cosmetic: it is what makes the
        # retained window (``observation_steps - carryover_order``)
        # nonempty for every constructible window.
        if not (0 <= self.carryover_order < self.observation_steps):
            _raise(
                "definition.assignment.carryover_order_range",
                carryover_order=self.carryover_order,
                observation_steps=self.observation_steps,
            )
        return self

    @property
    def steps_per_period(self) -> int:
        return self.washout_steps + self.observation_steps + self.burnout_steps


class SwitchbackCalendar(_AssignmentModel):
    """When a switchback starts and how long each step lasts, in clock time.

    ``start`` is stored in UTC, so every spelling of one instant declares the
    same calendar. ``step`` is a positive duration.
    """

    start: datetime
    step: timedelta

    @field_validator("start", mode="before")
    @classmethod
    def _reject_numeric_start(cls, v: object) -> object:
        if _is_bare_number(v):
            _raise(
                "definition.assignment.calendar",
                reason="numeric_start",
                route="write start as a date and time with a time zone, "
                "e.g. 2026-03-02T08:00:00Z, not a number",
            )
        return v

    @field_validator("step", mode="before")
    @classmethod
    def _reject_numeric_step(cls, v: object) -> object:
        if _is_bare_number(v):
            _raise(
                "definition.assignment.calendar",
                reason="numeric_step",
                route="write step as a duration with a unit, e.g. PT1H or timedelta(hours=1), "
                "not a number",
            )
        return v

    @field_validator("start")
    @classmethod
    def _utc_start(cls, v: datetime) -> datetime:
        if v.utcoffset() is None:
            _raise(
                "definition.assignment.calendar",
                reason="naive_start",
                route="give start a time zone, e.g. datetime(2026, 3, 2, 8, tzinfo=UTC)",
            )
        return v.astimezone(UTC)

    @field_validator("step")
    @classmethod
    def _positive_step(cls, v: timedelta) -> timedelta:
        if v <= timedelta(0):
            _raise(
                "definition.assignment.calendar",
                reason="nonpositive_step",
                route="use a positive step, e.g. timedelta(hours=1)",
            )
        return v

    @field_serializer("start", when_used="json")
    def _serialize_start(self, v: datetime) -> str:
        from increment._switchback_refusals import calendar_instant_json

        return calendar_instant_json(v)

    @field_serializer("step", when_used="json")
    def _serialize_step(self, v: timedelta) -> str:
        # Exact ISO 8601 seconds: whole seconds, plus a fraction only when nonzero.
        seconds, micros = divmod(v // timedelta(microseconds=1), 1_000_000)
        if micros == 0:
            return f"PT{seconds}S"
        return f"PT{seconds}.{micros:06d}".rstrip("0") + "S"


class SwitchbackAssignment(_AssignmentModel):
    kind: Literal["switchback"] = "switchback"
    periods_per_cycle: int = Field(default=2, strict=True)
    sequence: AssignmentSequence
    window: SwitchbackWindow
    calendar: SwitchbackCalendar | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="before")
    @classmethod
    def _paired_periods(cls, value: Any) -> Any:
        """Keep the original two-period literal validation for paired orders."""
        if not isinstance(value, Mapping):
            return value
        sequence = value.get("sequence")
        scheme = (
            sequence.get("scheme")
            if isinstance(sequence, Mapping)
            else getattr(sequence, "scheme", None)
        )
        if scheme == "bernoulli_window":
            # A window is one cycle: an omitted value means 1, and
            # _interior_count refuses any other explicit value.
            return value if "periods_per_cycle" in value else {**value, "periods_per_cycle": 1}
        if "periods_per_cycle" in value and scheme != "fixed_count":
            periods = value["periods_per_cycle"]
            if periods != 2:
                from pydantic import ValidationError

                raise ValidationError.from_exception_data(
                    cls.__name__,
                    [
                        {
                            "type": "literal_error",
                            "loc": ("periods_per_cycle",),
                            "input": periods,
                            "ctx": {"expected": "2"},
                        }
                    ],
                )
            return {**value, "periods_per_cycle": 2}
        return value

    @model_validator(mode="after")
    def _interior_count(self) -> SwitchbackAssignment:
        if isinstance(self.sequence, FixedCountOrder) and (
            self.periods_per_cycle < 3 or self.sequence.treated_total >= self.periods_per_cycle
        ):
            _raise(
                "definition.assignment.fixed_count",
                periods_per_cycle=self.periods_per_cycle,
                treated_periods=self.sequence.treated_total,
            )
        if isinstance(self.sequence, BernoulliWindowOrder) and self.periods_per_cycle != 1:
            _raise(
                "definition.assignment.bernoulli_window_periods",
                periods_per_cycle=self.periods_per_cycle,
            )
        return self

    @property
    def per_arm_fixed_count(self) -> bool:
        """True when the schedule's treated counts name each treatment arm."""
        return isinstance(self.sequence, FixedCountOrder) and isinstance(
            self.sequence.treated_periods, dict
        )

    @property
    def window_probabilities(self) -> dict[str, float] | None:
        """Each treatment arm's window probability under a per-window law; None otherwise."""
        if not isinstance(self.sequence, BernoulliWindowOrder):
            return None
        probability = self.sequence.probability_treated
        return probability if isinstance(probability, dict) else None

    @property
    def per_arm_allocation(self) -> bool:
        """True when the schedule names every treatment arm's exposure in a mapping."""
        if isinstance(self.sequence, BernoulliWindowOrder):
            return isinstance(self.sequence.probability_treated, dict)
        return self.per_arm_fixed_count

    @property
    def exposure(self) -> tuple[float, float]:
        """Declared control and treatment probabilities averaged over positions."""
        from increment._switchback_refusals import SWITCHBACK_ASSIGNMENT

        if isinstance(self.sequence, BernoulliWindowOrder):
            p = self.sequence.two_arm_probability()
            return 1 - p, p
        if isinstance(self.sequence, FixedCountOrder):
            if isinstance(self.sequence.treated_periods, dict):
                refuse(
                    SWITCHBACK_ASSIGNMENT,
                    message=(
                        "per-arm treated counts give one exposure per arm, so a single "
                        "two-arm exposure is undefined"
                    ),
                    treated_periods=self.sequence.treated_periods,
                    reason="per_arm_counts",
                )
            m, k = self.sequence.treated_periods, self.periods_per_cycle
            return (k - m) / k, m / k
        return 0.5, 0.5

    def exposure_by_arm(self, control: str) -> dict[str, float]:
        """Declared exposure of every arm; the control takes the positions the treatments leave."""
        from increment._switchback_refusals import SWITCHBACK_ASSIGNMENT, SWITCHBACK_IDENTIFICATION

        sequence = self.sequence
        if isinstance(sequence, BernoulliWindowOrder) and isinstance(
            sequence.probability_treated, dict
        ):
            probabilities = sequence.probability_treated
            if control in probabilities:
                refuse(
                    SWITCHBACK_IDENTIFICATION,
                    message="the control arm cannot also carry a per-arm treated probability",
                    control_group=control,
                    probability_treated=probabilities,
                    reason="invalid_allocation",
                )
            return window_allocation(probabilities, control)
        if not (
            isinstance(sequence, FixedCountOrder) and isinstance(sequence.treated_periods, dict)
        ):
            refuse(
                SWITCHBACK_ASSIGNMENT,
                message="exposure_by_arm needs per-arm treated probabilities or counts; a two-arm design has exposure()",
                reason="no_per_arm_counts",
                scheme=sequence.scheme,
            )
        if control in sequence.treated_periods:
            refuse(
                SWITCHBACK_IDENTIFICATION,
                message="the control arm cannot also carry a per-arm treated count",
                control_group=control,
                treated_periods=sequence.treated_periods,
                reason="invalid_allocation",
            )
        k = self.periods_per_cycle
        treatments = {arm: count / k for arm, count in sequence.treated_periods.items()}
        return {control: (k - sequence.treated_total) / k, **treatments}

    def derived_allocation(
        self, control: str, allocation: Mapping[str, float] | None
    ) -> dict[str, float] | None:
        """Allocation an omitted declaration takes from per-arm counts; None when none applies."""
        if allocation is not None or not self.per_arm_allocation:
            return None
        return self.exposure_by_arm(control)


def switchback_calendar_bounds(
    assignment: SwitchbackAssignment, cycles: int
) -> tuple[datetime, datetime]:
    """Clock-time span from the calendar start across ``cycles`` cycles of the assignment."""
    calendar = assignment.calendar
    if calendar is None:
        raise AssertionError("switchback_calendar_bounds needs a declared calendar")
    horizon_steps = cycles * assignment.periods_per_cycle * assignment.window.steps_per_period
    try:
        end = calendar.start + calendar.step * horizon_steps
    except OverflowError:
        from increment._switchback_refusals import SWITCHBACK_OBSERVATION_DESIGN

        refuse(
            SWITCHBACK_OBSERVATION_DESIGN,
            reason="the horizon ends past the last representable instant; use fewer cycles or a shorter step",
            field="cycles",
        )
    return calendar.start, end


Assignment = Annotated[ParallelAssignment | SwitchbackAssignment, Field(discriminator="kind")]


@dataclass(frozen=True, slots=True)
class AssignmentSpec:
    """Portable replay inputs for an assignment ledger."""

    salt: str
    bucket_count: int
    allocation: tuple[tuple[str, tuple[int, ...]], ...]
    hash_function: str = "sha256"
    encoding: str = "utf-8"
    eligible_units: tuple[str, ...] | None = None
    schema_version: int = 1
    experiment: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            refuse_assignment_invalid("unsupported_schema_version", details=self.schema_version)
        if self.bucket_count < 1 or isinstance(self.bucket_count, bool):
            refuse_assignment_invalid("invalid_bucket_count", details=self.bucket_count)
        if self.hash_function != "sha256" or self.encoding != "utf-8":
            refuse_assignment_invalid("unsupported_hash_encoding")
        if not self.salt:
            refuse_assignment_invalid("missing_replay_salt")
        buckets = [bucket for _, selected in self.allocation for bucket in selected]
        if not self.allocation or len({arm for arm, _ in self.allocation}) != len(self.allocation):
            refuse_assignment_invalid("invalid_allocation_arms")
        if sorted(buckets) != list(range(self.bucket_count)):
            refuse_assignment_invalid("invalid_allocation_bucket_partition")
        if self.eligible_units is not None and len(set(self.eligible_units)) != len(
            self.eligible_units
        ):
            refuse_assignment_invalid("duplicate_eligible_unit")

    def to_json(self) -> str:
        """Encode a stable, versioned representation."""
        return json.dumps(
            {
                "schema_version": self.schema_version,
                "experiment": self.experiment,
                "salt": self.salt,
                "bucket_count": self.bucket_count,
                "allocation": [[arm, list(buckets)] for arm, buckets in self.allocation],
                "hash_function": self.hash_function,
                "encoding": self.encoding,
                "eligible_units": self.eligible_units,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, payload: str) -> AssignmentSpec:
        """Decode only the current schema and reject unknown fields."""
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, TypeError):
            refuse_assignment_invalid("invalid_schema_json")
        if not isinstance(data, dict):
            refuse_assignment_invalid("invalid_schema_document")
        if data.get("schema_version") != 1:
            refuse_assignment_invalid(
                "unsupported_schema_version", details=data.get("schema_version")
            )
        allowed = {
            "schema_version",
            "experiment",
            "salt",
            "bucket_count",
            "allocation",
            "hash_function",
            "encoding",
            "eligible_units",
        }
        unknown = set(data) - allowed
        design_fields = unknown & {
            "randomization_law",
            "probabilities",
            "independence_grain",
            "carryover_order",
            "schedule",
        }
        if design_fields:
            refuse_assignment_invalid(
                "design_declaration_conflict",
                details=sorted(str(field) for field in design_fields),
            )
        if unknown:
            refuse_assignment_invalid(
                "unknown_schema_fields", details=sorted(str(field) for field in unknown)
            )
        try:
            data["allocation"] = tuple((arm, tuple(buckets)) for arm, buckets in data["allocation"])
            if data.get("eligible_units") is not None:
                data["eligible_units"] = tuple(data["eligible_units"])
            return cls(**data)
        except (KeyError, TypeError, ValueError) as error:
            refuse_assignment_invalid("invalid_schema_document", details=str(error))
        raise AssertionError("unreachable")

    def _bucket(self, unit: str) -> int:
        if not isinstance(unit, str) or not unit:
            refuse_assignment_invalid("invalid_unit_identity", details=unit)
        raw = json.dumps([self.salt, unit], ensure_ascii=False, separators=(",", ":")).encode(
            self.encoding
        )
        digest = hashlib.new(self.hash_function, raw).digest()
        return int.from_bytes(digest[:8], "big") % self.bucket_count

    def replay(
        self, units: Iterable[str], *, allow_eligible_subset: bool = False
    ) -> tuple[dict[str, Any], ...]:
        """Recreate assignments for the full eligible roster or an explicit subset."""
        selected = tuple(units)
        if len(set(selected)) != len(selected):
            refuse_assignment_invalid("duplicate_replay_unit")
        if self.eligible_units is not None:
            eligible = set(self.eligible_units)
            selected_set = set(selected)
            valid = (
                selected_set.issubset(eligible)
                if allow_eligible_subset
                else selected_set == eligible
            )
            if not valid:
                refuse_assignment_invalid("replay_eligibility_mismatch")
        bucket_to_arm = {bucket: arm for arm, buckets in self.allocation for bucket in buckets}
        return tuple(
            {
                "unit": unit,
                "experiment": self.experiment,
                "arm": bucket_to_arm[self._bucket(unit)],
                "period": None,
                "version": 1,
                "layer": None,
                "allocated_at": None,
                "exposed_at": None,
                "triggered_at": None,
            }
            for unit in selected
        )

    def verify(
        self, ledger: Iterable[Mapping[str, Any]], sample: Iterable[str] | None = None
    ) -> str:
        """Check replayed assignments, distinguishing a sample from full verification."""
        rows = tuple(ledger)
        try:
            identities = []
            for row in rows:
                unit = row["unit"]
                experiment = row["experiment"]
                version = row["version"]
                period = row["period"]
                arm = row["arm"]
                if (
                    not isinstance(unit, str)
                    or not isinstance(experiment, str)
                    or isinstance(version, bool)
                    or not isinstance(version, int)
                    or (period is not None and not isinstance(period, str))
                    or not isinstance(arm, str)
                ):
                    refuse_assignment_replay_mismatch(details="invalid ledger identity types")
                identities.append(((unit, experiment, version, period), arm))
            by_unit = {identity[0][0]: identity for identity in identities}
        except (KeyError, TypeError, ValueError) as error:
            refuse_assignment_replay_mismatch(details=f"invalid ledger identity: {error}")
        if len(by_unit) != len(rows):
            refuse_assignment_replay_mismatch(details="duplicate ledger unit identities")
        if (
            sample is None
            and self.eligible_units is not None
            and set(by_unit) != set(self.eligible_units)
        ):
            refuse_assignment_replay_mismatch(details="ledger does not match declared eligibility")
        units = tuple(sample) if sample is not None else tuple(sorted(by_unit))
        if any(unit not in by_unit for unit in units):
            refuse_assignment_replay_mismatch(details="sample contains an unmatched identity")
        for row in self.replay(units, allow_eligible_subset=sample is not None):
            actual_identity, actual_arm = by_unit[row["unit"]]
            expected_identity = (
                row["unit"],
                row["experiment"],
                row["version"],
                row["period"],
            )
            if actual_identity != expected_identity or actual_arm != row["arm"]:
                refuse_assignment_replay_mismatch(
                    details={
                        "unit": row["unit"],
                        "expected": expected_identity,
                        "actual": actual_identity,
                    }
                )
        return "sampled_check" if sample is not None else "verified_full"


__all__ = [
    "AssignmentSpec",
    "Assignment",
    "BernoulliWindowOrder",
    "FixedCountOrder",
    "IndependentBernoulliOrder",
    "ParallelAssignment",
    "SharedScheduleOrder",
    "SwitchbackAssignment",
    "SwitchbackCalendar",
    "SwitchbackWindow",
    "switchback_calendar_bounds",
]
