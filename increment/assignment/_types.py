"""JSON records returned by an allocation evaluator and by bandit_weights."""

from typing import Literal, TypedDict


class Membership(TypedDict):
    """A unit's holdout group and that group's probability in basis points."""

    protocol: Literal[1]
    revision: str
    holdout: str
    group: Literal["held_out", "eligible"]
    group_bps: int


class Decision(TypedDict):
    """An assignment result with the probabilities of the gates it reached."""

    protocol: Literal[1]
    revision: str
    target: str
    membership: Membership | None
    experiment: str | None
    arm: str | None
    status: Literal["held_out", "unallocated", "not_enrolled", "assigned"]
    layer_bps: int | None
    enrollment_bps: int | None
    arm_bps: int | None


class _ArmWeight(TypedDict):
    """One arm's key and weight, as ``compile_allocation`` reads an arm."""

    key: str
    weight_bps: int


class BanditWeights(TypedDict):
    """Arm weights computed from results so far, with the chances behind them."""

    revision: str
    arms: list[_ArmWeight]
    chance_clears_bar: dict[str, float | None] | None
    chance_right_pick: dict[str, float]
