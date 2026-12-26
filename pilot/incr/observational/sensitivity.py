"""How strong a cause that nobody measured must be to explain a result (§4.7)."""

import math
from dataclasses import dataclass

from incr.errors import check_number, refuse
from incr.metrics import written
from incr.result import Result, ResultRow


@dataclass(frozen=True, slots=True, kw_only=True)
class Sensitivity:
    """What an unmeasured cause must do to bring one row's lift to `to`."""

    metric: str
    arm: str
    lift: float | None  # the row's own, with the end of its interval nearest `to`
    nearest: float | None
    to: float
    bias: float | None = None  # how many times too high or low each arm's rate would have to be
    strength: float | None = None
    # the least risk ratio such a cause needs both with the choice of arm and with the outcome
    bias_nearest: float | None = None  # the same for the end of the interval; 1 when it is reached
    strength_nearest: float | None = None
    reason: str | None = None  # why a number is missing


def sensitivity(result: Result, *, lift: float = 0.0) -> list[Sensitivity]:
    """How strong an unmeasured cause must be, for each conversion of an adjusted comparison.

    `strength` is an E-value: a cause that raises both the chance of choosing the arm and the
    chance of converting by this factor could move the lift to the `lift` given, and a weaker one
    could not. It says how strong, not how likely.
    """
    to = check_number("lift", lift, above=-1.0)
    design = result.spec.design
    if design.kind != "observational" or design.method not in ("iptw", "aipw"):
        route = "a result of design=incr.Observational(..., method='iptw') or method='aipw'"
        reason = "the bound is on the average effect of an adjusted comparison"
        value = getattr(design, "method", design.kind)
        refuse("unsupported", field="result", value=value, route=route, reason=reason)
    counted = {metric.name for metric in result.spec.metrics if metric.kind == "conversion"}
    if not counted:
        first = result.spec.metrics[0]
        route = f"metrics=[..., incr.conversion({first.outcome!r})], on a column of 0 and 1"
        reason = "the bound is on a ratio of two rates"
        refuse("unsupported", field="metrics", value=written(first), route=route, reason=reason)
    return [_of(row, to) for row in result.rows if row.metric in counted]


def _of(row: ResultRow, to: float) -> Sensitivity:
    known = {"metric": row.metric, "arm": row.arm, "to": to, "lift": row.lift}
    if row.lift is None or row.lift <= -1.0:
        return Sensitivity(**known, nearest=None, reason=row.reason or "nonpositive_mean")
    near = row.lift_lower if row.lift > to else row.lift_upper
    reached = near is not None and (near <= to if row.lift > to else near >= to)
    bias = _bias(row.lift, to)
    end = None if near is None else 1.0 if reached else _bias(near, to)
    return Sensitivity(
        **known,
        nearest=near,
        bias=bias,
        strength=_strength(bias),
        bias_nearest=end,
        strength_nearest=_strength(end),
        reason=row.reason if near is None else None,
    )


def _bias(lift: float, to: float) -> float:
    """Both rates off by this factor, in opposite directions, turn one lift into the other."""
    high, low = 1.0 + max(lift, to), 1.0 + min(lift, to)
    return math.sqrt(high / low)


def _strength(bias: float | None) -> float | None:
    return None if bias is None else bias + math.sqrt(bias * (bias - 1.0))
