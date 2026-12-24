"""Refusal table and argument guards shared by the switchback planners."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, NoReturn

from pydantic import BaseModel

from increment.errors import InvalidRequestError, RefusalSpec, _safe_error_value, refuse
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.power._search import require_reason_when_null

_REFUSALS = {
    f"power.switchback.{name}": RefusalSpec(
        f"power.switchback.{name}",
        InvalidRequestError,
        template="{message}",
        keys=frozenset({"field", "value", "constraint", "route"}),
    )
    for name in (
        "baseline",
        "roster",
        "procedure",
        "n",
        "target_power",
        "delta",
        "result",
        "bounded_model_required",
    )
}


_ROUTES = {
    "baseline": "Correct the switchback baseline declaration.",
    "roster": "Correct the shared roster declaration.",
    "procedure": "Use a procedure compatible with the switchback baseline.",
    "n": "Provide a valid independent unit or block count.",
    "target_power": "Provide a finite target power strictly between zero and one.",
    "delta": "Provide a finite effect value within the declared effect domain.",
    "result": "Construct or serialize a result satisfying its declared invariants.",
    "bounded_model_required": "Use aggregation='sum' with the additive contribution model.",
}


def _invalid(
    name: str,
    message: str,
    *,
    field: str | None = None,
    value: object = None,
    constraint: str | None = None,
    route: str | None = None,
    reason: str | None = None,
) -> NoReturn:
    context = {} if reason is None else {"reason": reason}
    refuse(
        _REFUSALS[f"power.switchback.{name}"],
        message=message,
        field=field or name,
        value=(
            tuple(_safe_error_value(item) for item in value)
            if isinstance(value, (tuple, list))
            else _safe_error_value(value)
        ),
        constraint=constraint or message,
        route=route or _ROUTES[name],
        **context,
    )


def planned_treated_count(treated_periods: int | dict[str, int]) -> int:
    """Treated positions per cycle for planning; per-arm mappings have no planner yet."""
    if isinstance(treated_periods, dict):
        _invalid(
            "baseline",
            "Planning covers one treatment arm; per-arm treated counts have no planner yet.",
            field="assignment",
            reason="per_arm_counts",
        )
    return treated_periods


def planned_treated_probability(probability_treated: float | dict[str, float]) -> float:
    """Treated window probability for planning; per-arm mappings have no planner yet."""
    if isinstance(probability_treated, dict):
        _invalid(
            "baseline",
            "Planning covers one treatment arm; per-arm treated probabilities have no planner yet.",
            field="assignment",
            reason="per_arm_probabilities",
        )
    return probability_treated


def _require_null_reasons(model: BaseModel, fields: Mapping[str, str]) -> None:
    """Each field is null exactly when its paired reason is set."""
    for field, reason in fields.items():
        require_reason_when_null(
            getattr(model, field),
            getattr(model, reason),
            name=field,
            invalid=lambda message, field=field, reason=reason: _invalid(
                "result",
                message,
                field=field,
                value=(getattr(model, field), getattr(model, reason)),
                constraint=message,
                route="Set an unavailable reason exactly when the corresponding value is null.",
            ),
        )


def _check_target(target: float) -> None:
    if not math.isfinite(target) or not 0 < target < 1:
        _invalid(
            "target_power",
            "target_power must be finite and strictly between zero and one",
            field="target_power",
            value=target,
            constraint="finite value strictly between 0 and 1",
        )


def _check_delta(delta: float) -> float:
    """Normalize an effect to binary64, refusing values that are not finite."""
    try:
        value = float(delta)
    except (TypeError, ValueError, OverflowError):
        _invalid(
            "delta",
            "delta must be a finite binary64 value",
            field="delta",
            value=delta,
            constraint="finite binary64 value",
        )
    if not math.isfinite(value):
        _invalid(
            "delta",
            "delta must be finite",
            field="delta",
            value=delta,
            constraint="finite real value",
        )
    return value


def _search_sign(procedure: ContrastDecisionProcedure) -> int:
    """Return the signed effect direction used by inverse planning."""
    if procedure.alternative == "less" or (
        procedure.alternative == "two-sided" and procedure.preferred_direction == "decrease"
    ):
        return -1
    return 1


RelativeReason = Literal["not_requested", "unrepresentable"]


def relative_mde[Reason: str](
    mean_control: float | None, delta: float | None, reason: Reason | None
) -> tuple[float | None, Reason | RelativeReason | None]:
    """The effect in percent of the control level; null with `reason` when delta is null.

    Shared by the replicate and window planners. `mean_control` is the pilot control level.
    """
    if mean_control is None:
        return None, "not_requested"
    if delta is None:
        return None, reason
    value = delta / mean_control
    if not math.isfinite(value):
        return None, "unrepresentable"
    return value, None
