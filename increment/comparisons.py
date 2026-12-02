"""Public types for user-written unit comparisons on prepared unit slices."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NoReturn

from increment.errors import InvalidRequestError, RefusalSpec, UnsupportedRequestError, refuse


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Value holder for a comparison result with optional finite values.

    Construction checks types only: numeric fields accept float/int or None,
    all values remain unchecked (business logic validation is in check_output).
    """

    estimate: float | None = None
    p_value: float | None = None
    lower: float | None = None
    upper: float | None = None
    level: float | None = None

    def __post_init__(self) -> None:
        for field_name in ("estimate", "p_value", "lower", "upper", "level"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, (int, float)):
                raise TypeError(
                    f"ComparisonResult.{field_name} must be float, int, or None, "
                    f"got {type(value).__name__!r}"
                )
            if isinstance(value, bool):
                raise TypeError(
                    f"ComparisonResult.{field_name} must be float, int, or None, not bool"
                )


@dataclass(frozen=True, slots=True)
class ComparisonUnavailable:
    """Value holder for an unavailable comparison with an author-supplied reason.

    Construction checks types only: reason must be a string.
    """

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str):
            raise TypeError(
                f"ComparisonUnavailable.reason must be str, got {type(self.reason).__name__!r}"
            )


@dataclass(frozen=True, slots=True)
class _UnavailableRow:
    """Private type for a cell that became unavailable after check_output validation."""

    reason: Literal[
        "non_finite_result",
        "author_unavailable",
    ]
    detail: str | None


class UnitComparison(ABC):
    """Abstract base for user-written unit comparisons.

    Subclasses must implement the ``evaluate`` method. The ``name`` defaults to
    the class name and can be overridden to run multiple configurations. The
    ``grains`` attribute (default: all three) narrows the views on which the
    comparison runs.
    """

    name: str
    grains: frozenset[Literal["total", "daily", "asof"]]

    def __init__(self) -> None:
        self.name = type(self).__name__
        self.grains = frozenset({"total", "daily", "asof"})

    @abstractmethod
    def evaluate(
        self, units, *, control: str, treatments: tuple[str, ...]
    ) -> Mapping[str, ComparisonResult | ComparisonUnavailable]:
        """Evaluate the comparison on a unit slice.

        Args:
            units: An eager narwhals.stable.v2.DataFrame over a pyarrow.Table,
                with columns unit_id (string), group_id (string), value (float64).
            control: The control arm label.
            treatments: Tuple of treatment arm labels with units in this slice,
                in declaration order.

        Returns:
            A mapping from each treatment arm to a ComparisonResult or
            ComparisonUnavailable.
        """


_REFUSALS = {
    "comparison.request_invalid": RefusalSpec(
        "comparison.request_invalid",
        InvalidRequestError,
        template="Comparison request is invalid: {reason}",
        keys=frozenset(("item",)),
    ),
    "comparison.design_unsupported": RefusalSpec(
        "comparison.design_unsupported",
        UnsupportedRequestError,
        template="Comparison is not supported for this design: {reason}",
    ),
    "comparison.metric_unsupported": RefusalSpec(
        "comparison.metric_unsupported",
        UnsupportedRequestError,
        template="Comparison is not supported for this metric type: {reason}",
    ),
    "comparison.sequential_unsupported": RefusalSpec(
        "comparison.sequential_unsupported",
        UnsupportedRequestError,
        template="Comparison is not supported for sequential runs: {reason}",
    ),
    "comparison.no_runnable_view": RefusalSpec(
        "comparison.no_runnable_view",
        UnsupportedRequestError,
        template="No selected view can run this comparison: {reason}",
    ),
    "comparison.result_invalid": RefusalSpec(
        "comparison.result_invalid",
        InvalidRequestError,
        template="Comparison result is invalid: {reason}",
        keys=frozenset(("metric", "view_hash", "ds", "comparison", "treatment")),
    ),
    "comparison.evaluate_failed": RefusalSpec(
        "comparison.evaluate_failed",
        InvalidRequestError,
        template="Comparison evaluate raised an exception: {reason}",
        keys=frozenset(("metric", "view_hash", "ds", "comparison", "treatment")),
    ),
}


def refuse_comparison(code: str, /, **context: object) -> NoReturn:
    """Raise a comparison refusal with the given code and context."""
    refuse(_REFUSALS[code], **context)


def validate_comparison(item: object) -> None:
    """Validate a comparison instance.

    Raises InvalidRequestError with code comparison.request_invalid if:
    - The item is not a UnitComparison subclass instance
    - The name is empty
    - The grains contains invalid values
    - The grains is empty
    """
    if not isinstance(item, UnitComparison):
        refuse_comparison(
            "comparison.request_invalid", reason="not a UnitComparison subclass", item=item
        )

    if not item.name:
        refuse_comparison("comparison.request_invalid", reason="empty name", item=item)

    invalid_grains = item.grains - {"total", "daily", "asof"}
    if invalid_grains:
        refuse_comparison(
            "comparison.request_invalid",
            reason=f"invalid grains: {invalid_grains!r}",
            item=item,
        )

    if not item.grains:
        refuse_comparison("comparison.request_invalid", reason="empty grains", item=item)


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    """A single comparison result row with all context and values."""

    metric: str
    comparison: str
    view_hash: str
    view: Literal["total", "daily", "asof", "breakout"]
    segment: str | None
    population: str
    ds: str | None
    control: str
    treatment: str
    n_control: int | None
    n_treatment: int | None
    estimate: float | None
    lower: float | None
    upper: float | None
    level: float | None
    p_value: float | None
    multiplicity_status: Literal["exploratory_unadjusted"]
    notes: str | None
    unavailable_reason: str | None
    detail: str | None


class ComparisonResults:
    """Container for comparison result rows with iteration and frame export."""

    def __init__(self, rows: Sequence[ComparisonRow]) -> None:
        self._rows = tuple(rows)

    def __iter__(self):
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def to_frame(self, *, backend: str | None = None):
        """Convert rows to a dataframe.

        Args:
            backend: Optional warehouse SQL dialect or execution backend.

        Returns:
            A dataframe-like object with one row per comparison result.
        """
        import narwhals.stable.v2 as nw
        import pyarrow as pa

        # Collect field values from rows in spec order
        fields = {
            "metric": [],
            "comparison": [],
            "view_hash": [],
            "view": [],
            "segment": [],
            "population": [],
            "ds": [],
            "control": [],
            "treatment": [],
            "n_control": [],
            "n_treatment": [],
            "estimate": [],
            "lower": [],
            "upper": [],
            "level": [],
            "p_value": [],
            "multiplicity_status": [],
            "notes": [],
            "unavailable_reason": [],
            "detail": [],
        }

        for row in self._rows:
            fields["metric"].append(row.metric)
            fields["comparison"].append(row.comparison)
            fields["view_hash"].append(row.view_hash)
            fields["view"].append(row.view)
            fields["segment"].append(row.segment)
            fields["population"].append(row.population)
            fields["ds"].append(row.ds)
            fields["control"].append(row.control)
            fields["treatment"].append(row.treatment)
            fields["n_control"].append(row.n_control)
            fields["n_treatment"].append(row.n_treatment)
            fields["estimate"].append(row.estimate)
            fields["lower"].append(row.lower)
            fields["upper"].append(row.upper)
            fields["level"].append(row.level)
            fields["p_value"].append(row.p_value)
            fields["multiplicity_status"].append(row.multiplicity_status)
            fields["notes"].append(row.notes)
            fields["unavailable_reason"].append(row.unavailable_reason)
            fields["detail"].append(row.detail)

        # Convert to PyArrow table
        table = pa.table(fields)

        # Convert to narwhals frame
        frame = nw.from_native(table, eager_only=True)
        return frame

    def __repr__(self) -> str:
        return (
            f"ComparisonResults({len(self._rows)} rows; nominal rows, "
            "daily/as-of rows not valid under repeated looks)"
        )


def check_output(
    output: Mapping[str, ComparisonResult | ComparisonUnavailable],
    *,
    treatments: tuple[str, ...],
    context: Mapping[str, object],
) -> dict[str, ComparisonResult | _UnavailableRow]:
    """Apply Behavior 4 output checks in order: (a) keys, (b) unavailable, (c) finite, (d) values.

    Args:
        output: The mapping returned by evaluate.
        treatments: The tuple of treatment arms passed to evaluate.
        context: Call context with metric, view_hash, ds, comparison, treatment.

    Returns:
        A dict mapping each treatment to ComparisonResult or _UnavailableRow.

    Raises:
        InvalidRequestError with code comparison.result_invalid or comparison.evaluate_failed.
    """
    result: dict[str, ComparisonResult | _UnavailableRow] = {}

    # (a) Keys must equal treatments and each value must be one of the two result types
    if set(output.keys()) != set(treatments):
        refuse_comparison(
            "comparison.result_invalid",
            reason=f"output keys {set(output.keys())!r} != treatments {set(treatments)!r}",
            **context,
        )

    for arm, value in output.items():
        arm_context = {**context, "treatment": arm}
        if not isinstance(value, (ComparisonResult, ComparisonUnavailable)):
            refuse_comparison(
                "comparison.result_invalid",
                reason=f"output value for arm {arm!r} is not ComparisonResult or ComparisonUnavailable: {type(value).__name__!r}",
                **arm_context,
            )

        # (b) ComparisonUnavailable with empty reason is invalid
        if isinstance(value, ComparisonUnavailable):
            if not value.reason:
                refuse_comparison(
                    "comparison.result_invalid",
                    reason="ComparisonUnavailable with empty reason",
                    **arm_context,
                )
            result[arm] = _UnavailableRow(reason="author_unavailable", detail=value.reason)
            continue

        # (c) Check for non-finite values (NaN, inf)
        value_as_result = value
        for field_name in ("estimate", "p_value", "lower", "upper", "level"):
            field_val = getattr(value_as_result, field_name)
            if field_val is not None:
                if math.isnan(field_val) or math.isinf(field_val):
                    result[arm] = _UnavailableRow(reason="non_finite_result", detail=None)
                    continue

        if arm in result:
            continue  # Already marked unavailable by NaN/inf

        # (d) Finite value validation
        value_as_result = value
        # At least one of estimate/p_value
        if value_as_result.estimate is None and value_as_result.p_value is None:
            refuse_comparison(
                "comparison.result_invalid",
                reason="at least one of estimate/p_value must be set",
                **arm_context,
            )

        # 0 <= p_value <= 1
        if value_as_result.p_value is not None and not (0 <= value_as_result.p_value <= 1):
            refuse_comparison(
                "comparison.result_invalid",
                reason=f"p_value={value_as_result.p_value!r} not in [0, 1]",
                **arm_context,
            )

        # lower/upper/level all set or all None
        has_lower = value_as_result.lower is not None
        has_upper = value_as_result.upper is not None
        has_level = value_as_result.level is not None
        if (has_lower or has_upper or has_level) and not (has_lower and has_upper and has_level):
            refuse_comparison(
                "comparison.result_invalid",
                reason="lower/upper/level must all be set or all None",
                **arm_context,
            )

        # lower <= upper
        if has_lower and has_upper and value_as_result.lower > value_as_result.upper:
            refuse_comparison(
                "comparison.result_invalid",
                reason=f"lower={value_as_result.lower!r} > upper={value_as_result.upper!r}",
                **arm_context,
            )

        # 0 < level < 1
        if has_level and not (0 < value_as_result.level < 1):
            refuse_comparison(
                "comparison.result_invalid",
                reason=f"level={value_as_result.level!r} not in (0, 1)",
                **arm_context,
            )

        # When both estimate and interval, lower <= estimate <= upper
        if (
            value_as_result.estimate is not None
            and has_lower
            and has_upper
            and not (value_as_result.lower <= value_as_result.estimate <= value_as_result.upper)
        ):
            refuse_comparison(
                "comparison.result_invalid",
                reason=f"estimate={value_as_result.estimate!r} not in [{value_as_result.lower!r}, {value_as_result.upper!r}]",
                **arm_context,
            )

        result[arm] = value_as_result

    return result
