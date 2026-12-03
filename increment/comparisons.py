"""Public types for user-written unit comparisons on prepared unit slices."""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, NoReturn

import narwhals.stable.v2 as nw
import numpy

from increment._literals import Backend, default_frame_backend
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
            if value is not None and not isinstance(value, numbers.Real):
                refuse_comparison(
                    "comparison.request_invalid",
                    item="ComparisonResult",
                    reason=f"{field_name} must be float, int, or None",
                )
            if isinstance(value, bool):
                refuse_comparison(
                    "comparison.request_invalid",
                    item="ComparisonResult",
                    reason=f"{field_name} must be float, int, or None, not bool",
                )
            if value is not None:
                object.__setattr__(self, field_name, float(value))


@dataclass(frozen=True, slots=True)
class ComparisonUnavailable:
    """Value holder for an unavailable comparison with an author-supplied reason.

    Construction checks types only: reason must be a string.
    """

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str):
            refuse_comparison(
                "comparison.request_invalid",
                item="ComparisonUnavailable",
                reason="reason must be str",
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

    name: str | None = None
    grains: frozenset[Literal["total", "daily", "asof"]] = frozenset({"total", "daily", "asof"})

    def __getattribute__(self, name: str):
        if name == "name":
            attributes = object.__getattribute__(self, "__dict__")
            if "name" in attributes:
                return attributes["name"]
            declared = object.__getattribute__(self, "name")
            return declared if declared is not None else type(self).__name__
        return object.__getattribute__(self, name)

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
                in allocation order, or sorted arm-label order when no allocation is declared.

        Returns:
            A mapping from each treatment arm to a ComparisonResult or
            ComparisonUnavailable.
        """


class PairwiseComparison(UnitComparison):
    """Write a two-sample comparison as one ``compare(treatment, control)`` method.

    During a run, ``compare`` receives non-empty, one-dimensional float64 NumPy
    arrays in slice row order. Statistics that need all arms at once should use
    :class:`UnitComparison` directly.
    """

    @abstractmethod
    def compare(
        self, treatment: numpy.ndarray, control: numpy.ndarray
    ) -> ComparisonResult | ComparisonUnavailable:
        """Compare one treatment array with the control array."""

    def evaluate(
        self, units, *, control: str, treatments: tuple[str, ...]
    ) -> dict[str, ComparisonResult | ComparisonUnavailable]:
        """Split a unit slice into arrays and compare each treatment in order."""
        control_values = units.filter(nw.col("group_id") == control)["value"].to_numpy()
        results: dict[str, ComparisonResult | ComparisonUnavailable] = {}
        for treatment in treatments:
            treatment_values = units.filter(nw.col("group_id") == treatment)["value"].to_numpy()
            try:
                results[treatment] = self.compare(
                    numpy.array(treatment_values, copy=True),
                    numpy.array(control_values, copy=True),
                )
            except Exception as error:
                error.add_note(f"while comparing treatment {treatment!r} with control {control!r}")
                raise
        return results


_REFUSALS = {
    "comparison.request_invalid": RefusalSpec(
        "comparison.request_invalid",
        InvalidRequestError,
        template="Comparison request {item} is invalid: {reason}",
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
        keys=frozenset(("metric",)),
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
        keys=frozenset(("metric", "comparison")),
    ),
    "comparison.result_invalid": RefusalSpec(
        "comparison.result_invalid",
        InvalidRequestError,
        template="Comparison result for {metric}/{comparison} is invalid: {reason}",
        keys=frozenset(("metric", "view_hash", "ds", "comparison", "treatment")),
    ),
    "comparison.evaluate_failed": RefusalSpec(
        "comparison.evaluate_failed",
        InvalidRequestError,
        template="Comparison evaluate raised an exception for {metric}/{comparison}: {reason}",
        keys=frozenset(("metric", "view_hash", "ds", "comparison", "treatment")),
    ),
}


def refuse_comparison(code: str, /, **context: object) -> NoReturn:
    """Raise a comparison refusal with the given code and context."""
    if "item" in context and not isinstance(context["item"], (str, int, float, bool, type(None))):
        context["item"] = type(context["item"]).__qualname__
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
            "comparison.request_invalid",
            reason="not a UnitComparison subclass",
            item=type(item).__qualname__,
        )

    if not isinstance(item.name, str) or not item.name:
        refuse_comparison(
            "comparison.request_invalid",
            reason="name must be a non-empty string",
            item=type(item).__qualname__,
        )

    if not isinstance(item.grains, (set, frozenset)) or not all(
        isinstance(grain, str) for grain in item.grains
    ):
        refuse_comparison(
            "comparison.request_invalid",
            reason="grains must be a set or frozenset of strings",
            item=type(item).__qualname__,
        )

    invalid_grains = item.grains - {"total", "daily", "asof"}
    if invalid_grains:
        refuse_comparison(
            "comparison.request_invalid",
            reason=f"invalid grains: {invalid_grains!r}",
            item=type(item).__qualname__,
        )

    if not item.grains:
        refuse_comparison(
            "comparison.request_invalid", reason="empty grains", item=type(item).__qualname__
        )


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    """A single comparison result row with all context and values."""

    metric: str
    comparison: str
    view_hash: str
    view: Literal["total", "daily", "asof", "breakout"]
    segment: str | None
    population: str
    ds: object | None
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
        self._backend: Backend | None = None

    @classmethod
    def _for_run(cls, rows: Sequence[ComparisonRow], backend: Backend | None) -> ComparisonResults:
        results = cls(rows)
        results._backend = backend
        return results

    def __iter__(self):
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ComparisonResults):
            return NotImplemented
        return self._rows == other._rows

    def __hash__(self) -> int:
        return hash(self._rows)

    def to_frame(self, *, backend: Backend | None = None):
        """Convert rows to a dataframe.

        Args:
            backend: Optional native dataframe backend (pandas, polars, or pyarrow).

        Returns:
            A dataframe-like object with one row per comparison result.
        """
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

        ds_values = [row.ds for row in self._rows if row.ds is not None]
        if not ds_values:
            ds_type = pa.timestamp("us")
        elif all(isinstance(value, str) for value in ds_values):
            ds_type = pa.string()
        elif all(isinstance(value, (date, datetime)) for value in ds_values):
            ds_type = pa.timestamp("us")
        else:
            ds_type = pa.array(ds_values).type

        # Convert to PyArrow table
        schema = pa.schema(
            [
                ("metric", pa.string()),
                ("comparison", pa.string()),
                ("view_hash", pa.string()),
                ("view", pa.string()),
                ("segment", pa.string()),
                ("population", pa.string()),
                ("ds", ds_type),
                ("control", pa.string()),
                ("treatment", pa.string()),
                ("n_control", pa.int64()),
                ("n_treatment", pa.int64()),
                ("estimate", pa.float64()),
                ("lower", pa.float64()),
                ("upper", pa.float64()),
                ("level", pa.float64()),
                ("p_value", pa.float64()),
                ("multiplicity_status", pa.string()),
                ("notes", pa.string()),
                ("unavailable_reason", pa.string()),
                ("detail", pa.string()),
            ]
        )
        table = pa.Table.from_pylist(
            [
                dict(zip(fields, values, strict=True))
                for values in zip(*fields.values(), strict=True)
            ],
            schema=schema,
        )
        selected_backend = default_frame_backend(backend or self._backend)
        if selected_backend == "pyarrow":
            return table
        if selected_backend == "pandas":
            return table.to_pandas()
        import polars as pl

        return pl.from_arrow(table)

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
        InvalidRequestError with code comparison.result_invalid.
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
                    break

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
