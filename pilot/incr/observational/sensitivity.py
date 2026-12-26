"""How strong a cause that nobody measured must be to explain a result (§4.7)."""

import math
from dataclasses import dataclass
from typing import Any

from incr.errors import check_choice, check_number, refuse
from incr.metrics import written
from incr.result import Result, ResultRow
from incr.tables import aligned, as_frame, as_text

WITHOUT_BOUND = (
    "analyze again without the strongest column of adjust=, and see how far its lift moves"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SensitivityRow:
    """What an unmeasured cause must do to bring one row's lift to `to`."""

    metric: str
    arm: str
    lift: float | None  # the row's own
    strength: float | None = None
    # the least risk ratio such a cause needs both with the choice of arm and with the outcome
    nearest: float | None = None  # the end of the lift's interval nearest `to`
    strength_nearest: float | None = None  # what moves that end; 1 when the interval reaches `to`
    reason: str | None = None  # why a number is missing
    to: float
    bias: float | None = None  # how many times too high or low each arm's rate would have to be
    bias_nearest: float | None = None  # the same for the end of the interval

    def __str__(self) -> str:
        """The row as a sentence."""
        about = f"{self.metric}, {self.arm}:"
        if self.strength is None:
            return f"{about} there is no lift to explain ({self.reason})"
        chose = "choosing" if self.lift > self.to else "not choosing"
        level = f"a lift of {self.to:.1%}" if self.to else "no effect"
        says = (
            f"{about} behind the lift of {self.lift:.1%} there could be {level}, if a cause nobody"
        )
        says += (
            f" measured made both {chose} {self.arm!r} and the outcome {self.strength:.2f} times"
        )
        says += " as likely; a weaker cause is not enough"
        if self.strength_nearest is None:
            return f"{says}. The interval has no end on that side ({self.reason})"
        if self.strength_nearest == 1.0:
            return f"{says}. The interval already holds {level}"
        return f"{says}. From {self.strength_nearest:.2f} times on, the interval could hold {level}"


DEFAULT = ("metric", "arm", "lift", "strength", "nearest", "strength_nearest", "reason")


@dataclass(frozen=True, slots=True, repr=False)
class Sensitivity:
    """How strong an unmeasured cause must be: a row for each conversion and arm."""

    rows: tuple[SensitivityRow, ...]
    without: tuple[str, ...] = ()  # metrics that are no conversion, for which there is no bound
    backend: str | None = None  # the library the data came in

    def to_frame(self, detail: str = "default", backend: str | None = None) -> Any:
        """The rows as a dataframe, in the data's own library unless `backend` names another."""
        check_choice("detail", detail, ("default", "full"))
        further = ("to", "bias", "bias_nearest") if detail == "full" else ()
        return as_frame(self.rows, (*DEFAULT, *further), backend or self.backend)

    def __repr__(self) -> str:
        """The table, then every row in words."""
        lines = [*aligned(as_text(self.rows, DEFAULT)), *map(str, self.rows)]
        if self.without:
            lines.append(f"{', '.join(self.without)}: no conversion, so no bound; {WITHOUT_BOUND}")
        return "\n".join(lines)


def sensitivity(result: Result, *, lift: float = 0.0) -> Sensitivity:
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
        route = f"incr.conversion(<a column of 0 and 1>) in metrics=, or {WITHOUT_BOUND}"
        reason = "the bound is on a ratio of two rates"
        refuse("unsupported", field="metrics", value=written(first), route=route, reason=reason)
    rows = tuple(_of(row, to) for row in result.rows if row.metric in counted)
    without = tuple(m.name for m in result.spec.metrics if m.name not in counted)
    return Sensitivity(rows, without, result.backend)


def _of(row: ResultRow, to: float) -> SensitivityRow:
    known = {"metric": row.metric, "arm": row.arm, "to": to, "lift": row.lift}
    if row.lift is None or row.lift <= -1.0:
        return SensitivityRow(**known, reason=row.reason or "nonpositive_mean")
    near = row.lift_lower if row.lift > to else row.lift_upper
    reached = near is not None and (near <= to if row.lift > to else near >= to)
    bias = _bias(row.lift, to)
    end = None if near is None else 1.0 if reached else _bias(near, to)
    return SensitivityRow(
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
