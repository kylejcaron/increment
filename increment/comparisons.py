"""Public types for user-written unit comparisons on prepared unit slices."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NoReturn

from increment.errors import InvalidRequestError, RefusalSpec, refuse


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Value holder for a comparison result with optional finite values."""

    estimate: float | None = None
    p_value: float | None = None
    lower: float | None = None
    upper: float | None = None
    level: float | None = None


@dataclass(frozen=True, slots=True)
class ComparisonUnavailable:
    """Value holder for an unavailable comparison with an author-supplied reason."""

    reason: str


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


_COMPARISON_REFUSALS = {
    "comparison.request_invalid": (
        "Comparison request is invalid: {reason}",
        ("item",),
    ),
    "comparison.result_invalid": (
        "Comparison result is invalid: {reason}",
        ("metric", "view_hash", "ds", "comparison", "treatment"),
    ),
    "non_finite_result": (
        "Comparison result contains non-finite values",
        ("metric", "view_hash", "ds", "comparison", "treatment"),
    ),
}

_REFUSALS = {
    spec_code: RefusalSpec(
        spec_code, InvalidRequestError, template=template, keys=frozenset(extra_keys)
    )
    for spec_code, (template, extra_keys) in _COMPARISON_REFUSALS.items()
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

    def __init__(
        self, rows: Sequence[ComparisonRow | ComparisonResult | ComparisonUnavailable]
    ) -> None:
        # Coerce to ComparisonRow if needed; store as-is for now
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

        # Collect field values from rows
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
            if isinstance(row, ComparisonRow):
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
        return f"ComparisonResults({len(self._rows)} rows)"


def check_output(
    output: Mapping[str, ComparisonResult | ComparisonUnavailable],
    *,
    treatments: tuple[str, ...],
    context: Mapping[str, object],
) -> dict[str, ComparisonResult | ComparisonUnavailable]:
    """Apply Behavior 4 output checks in order: (a) keys, (b) unavailable, (c) finite, (d) values.

    Args:
        output: The mapping returned by evaluate.
        treatments: The tuple of treatment arms passed to evaluate.
        context: Call context with metric, view_hash, ds, comparison, treatment.

    Returns:
        A validated dict with the same entries.

    Raises:
        InvalidRequestError with code comparison.result_invalid or non_finite_result.
    """
    # (a) Keys must equal treatments and each value must be one of the two result types
    if set(output.keys()) != set(treatments):
        refuse_comparison(
            "comparison.result_invalid",
            reason=f"output keys {set(output.keys())!r} != treatments {set(treatments)!r}",
            **context,
        )

    for arm, value in output.items():
        if not isinstance(value, (ComparisonResult, ComparisonUnavailable)):
            refuse_comparison(
                "comparison.result_invalid",
                reason=f"output value for arm {arm!r} is not ComparisonResult or ComparisonUnavailable: {type(value).__name__!r}",
                **context,
            )

    # (b) ComparisonUnavailable with empty reason is invalid
    for _arm, value in output.items():
        if isinstance(value, ComparisonUnavailable) and not value.reason:
            refuse_comparison(
                "comparison.result_invalid",
                reason="ComparisonUnavailable with empty reason",
                **context,
            )

    # (c) Check for non-finite values (NaN, inf)
    for _arm, value in output.items():
        if isinstance(value, ComparisonResult):
            for field_name in ("estimate", "p_value", "lower", "upper", "level"):
                field_val = getattr(value, field_name)
                if field_val is not None:
                    import math

                    if math.isnan(field_val) or math.isinf(field_val):
                        refuse_comparison(
                            "non_finite_result",
                            reason=f"{field_name}={field_val!r}",
                            **context,
                        )

    # (d) Finite value validation
    for _arm, value in output.items():
        if isinstance(value, ComparisonResult):
            # At least one of estimate/p_value
            if value.estimate is None and value.p_value is None:
                refuse_comparison(
                    "comparison.result_invalid",
                    reason="at least one of estimate/p_value must be set",
                    **context,
                )

            # 0 <= p_value <= 1
            if value.p_value is not None and not (0 <= value.p_value <= 1):
                refuse_comparison(
                    "comparison.result_invalid",
                    reason=f"p_value={value.p_value!r} not in [0, 1]",
                    **context,
                )

            # lower/upper/level all set or all None
            has_lower = value.lower is not None
            has_upper = value.upper is not None
            has_level = value.level is not None
            if (has_lower or has_upper or has_level) and not (
                has_lower and has_upper and has_level
            ):
                refuse_comparison(
                    "comparison.result_invalid",
                    reason="lower/upper/level must all be set or all None",
                    **context,
                )

            # lower <= upper
            if has_lower and has_upper and value.lower > value.upper:
                refuse_comparison(
                    "comparison.result_invalid",
                    reason=f"lower={value.lower!r} > upper={value.upper!r}",
                    **context,
                )

            # 0 < level < 1
            if has_level and not (0 < value.level < 1):
                refuse_comparison(
                    "comparison.result_invalid",
                    reason=f"level={value.level!r} not in (0, 1)",
                    **context,
                )

            # When both estimate and interval, lower <= estimate <= upper
            if value.estimate is not None and has_lower and has_upper:
                if not (value.lower <= value.estimate <= value.upper):
                    refuse_comparison(
                        "comparison.result_invalid",
                        reason=f"estimate={value.estimate!r} not in [{value.lower!r}, {value.upper!r}]",
                        **context,
                    )

    return dict(output)
