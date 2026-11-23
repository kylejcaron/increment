"""Internal access to identities and probabilities in a compiled archive."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, TypeGuard

from ._config import _is_scalar, _Layer
from ._evaluate import AllocationEvaluator
from ._hash import _FULL


@dataclass(frozen=True, slots=True)
class ArchivedFactor:
    """Compiled rules for one experiment on a specific decision target."""

    experiment: str
    revision: str
    layer: str | None
    arms: tuple[tuple[str, int], ...]
    arm_draw_id: str
    can_assign: bool
    always_assign: bool
    holdout_domain: bytes | None
    held_out_bps: int


def has_archived_target(target: object, evaluator: AllocationEvaluator) -> TypeGuard[str]:
    """Check whether a persisted target identifies a known decision rule."""
    return _is_scalar(target) and target in evaluator._allocation.targets


def describe_archived_factor(
    evaluator: AllocationEvaluator, target: str, experiment: str
) -> ArchivedFactor | Literal["unknown_target", "not_in_target"]:
    """Describe a focal experiment without exposing the allocator's internal rules."""
    allocation = evaluator._allocation
    configured = allocation.targets.get(target) if _is_scalar(target) else None
    if configured is None:
        return "unknown_target"
    if not _is_scalar(experiment):
        return "not_in_target"
    width = _FULL
    layer = None
    if isinstance(configured, _Layer):
        interval = next(
            (row for row in configured.ranges if row.experiment.key == experiment), None
        )
        if interval is None:
            return "not_in_target"
        layer = target
        width = interval.end - interval.start
        configured = interval.experiment
    elif configured.key != experiment:
        return "not_in_target"
    holdout = allocation.covered.get(target)
    held_out_bps = 0 if holdout is None else holdout.held_out_bps
    return ArchivedFactor(
        experiment=configured.key,
        revision=allocation.revision,
        layer=layer,
        arms=tuple((arm.key, arm.weight_bps) for arm in configured.arms),
        arm_draw_id=sha256(configured.arm_prefix).hexdigest(),
        can_assign=width > 0 and configured.enrollment_bps > 0 and held_out_bps < _FULL,
        always_assign=width == _FULL and configured.enrollment_bps == _FULL and held_out_bps == 0,
        holdout_domain=None if holdout is None else holdout.prefix,
        held_out_bps=held_out_bps,
    )


@dataclass(frozen=True, slots=True)
class ArchivedDrawRange:
    """A half-open condition on one protocol draw."""

    draw: int
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class ArchivedDisposition:
    """Persisted SDK decision fields at a terminal branch."""

    status: Literal["held_out", "unallocated", "not_enrolled", "assigned"]
    experiment: str | None = None
    arm: str | None = None
    arm_bps: int | None = None


@dataclass(frozen=True, slots=True)
class ArchivedReplayCase:
    """One ordered alternative in the compiled replay."""

    ranges: tuple[ArchivedDrawRange, ...]
    disposition: ArchivedDisposition


@dataclass(frozen=True, slots=True)
class ArchivedReplayProgram:
    """Ordered protocol-v1 draw conditions and their persisted decision fields."""

    prefixes: tuple[bytes, ...]
    cases: tuple[ArchivedReplayCase, ...]
    default: ArchivedDisposition


def describe_archived_program(
    evaluator: AllocationEvaluator, target: str
) -> ArchivedReplayProgram | Literal["unknown_target"]:
    """Compile replay decisions without exposing allocator implementation records."""
    allocation = evaluator._allocation
    selected = allocation.targets.get(target) if _is_scalar(target) else None
    if selected is None:
        return "unknown_target"
    prefixes: dict[bytes, int] = {}
    cases = []

    def condition(prefix: bytes, start: int, stop: int) -> ArchivedDrawRange:
        return ArchivedDrawRange(prefixes.setdefault(prefix, len(prefixes)), start, stop)

    holdout = allocation.covered.get(target)
    if holdout is not None:
        cases.append(
            ArchivedReplayCase(
                (condition(holdout.prefix, 0, holdout.held_out_bps),),
                ArchivedDisposition("held_out"),
            )
        )
    selections = (
        tuple(
            (
                interval.experiment,
                (condition(selected.prefix, interval.start, interval.end),),
            )
            for interval in selected.ranges
        )
        if isinstance(selected, _Layer)
        else ((selected, ()),)
    )
    for experiment, selection in selections:
        cases.append(
            ArchivedReplayCase(
                (*selection, condition(experiment.enroll_prefix, experiment.enrollment_bps, _FULL)),
                ArchivedDisposition("not_enrolled", experiment.key),
            )
        )
        for arm in experiment.arms:
            cases.append(
                ArchivedReplayCase(
                    (
                        *selection,
                        condition(experiment.enroll_prefix, 0, experiment.enrollment_bps),
                        condition(experiment.arm_prefix, arm.start, arm.start + arm.weight_bps),
                    ),
                    ArchivedDisposition("assigned", experiment.key, arm.key, arm.weight_bps),
                )
            )
    return ArchivedReplayProgram(tuple(prefixes), tuple(cases), ArchivedDisposition("unallocated"))
