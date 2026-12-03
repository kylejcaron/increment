import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from increment._frame_switchback_calendar import EventHorizon, combine_step_events, place_events
from increment._metric_specs import MetricSpec
from increment.errors import CapabilityError, InvalidRequestError
from increment.estimation.engine import Method
from increment.frame import CupedCovariate
from increment.semantics.assignment import (
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)

START = datetime(2026, 3, 2, 8, tzinfo=UTC)  # 2026-03-02T00:00-08:00
US = timedelta(microseconds=1)


def _assignment(start=START, step=timedelta(hours=1), washout=1, observation=2, burnout=0):
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(),
        window=SwitchbackWindow(
            washout_steps=washout, observation_steps=observation, burnout_steps=burnout
        ),
        calendar=SwitchbackCalendar(start=start, step=step),
    )


def _place_frame(native, assignment=None, cycles=2):
    frame = nw.from_native(native, eager_only=True)
    placed, horizon = place_events(
        frame,
        timestamp="at",
        assignment=assignment or _assignment(),
        cycles=cycles,
        cycle="cycle",
        period="period",
        step="step",
    )
    return sorted(placed.select("cycle", "period", "step").iter_rows()), horizon


def _place(times, assignment=None, cycles=2):
    native = pl.DataFrame({"store": ["a"] * len(times), "at": times, "orders": [1] * len(times)})
    return _place_frame(native, assignment=assignment, cycles=cycles)


def test_boundary_event_belongs_to_the_later_step():
    # L = 3 steps per period, K = 2 periods, 1-hour steps; horizon end = START + 12h.
    rows, horizon = _place(
        [
            START,
            START + timedelta(hours=3) - US,
            START + timedelta(hours=3),
            START + timedelta(hours=7, minutes=30),
            START + timedelta(hours=12) - US,
        ]
    )
    assert rows == [(0, 0, 0), (0, 0, 2), (0, 1, 0), (1, 0, 1), (1, 1, 2)]
    assert horizon == EventHorizon(before_start=0, inside=5, after_end=0)


def test_events_outside_the_horizon_are_counted_and_dropped():
    rows, horizon = _place(
        [START - US, START, START + timedelta(hours=12), START + timedelta(days=3)]
    )
    assert rows == [(0, 0, 0)]
    assert horizon == EventHorizon(before_start=1, inside=1, after_end=2)


def test_naive_event_time_is_read_as_utc():
    rows, _ = _place([datetime(2026, 3, 2, 8, 0)])
    assert rows == [(0, 0, 0)]


def test_steps_are_elapsed_time_across_a_clock_change():
    # 24-hour steps from 2026-03-07T00:00-08:00; US clocks change 2026-03-08 02:00 local.
    # Index 2 starts at 2026-03-09T08:00Z = 01:00 PDT, so 00:30 PDT is still index 1.
    la = ZoneInfo("America/Los_Angeles")
    assignment = _assignment(
        start=datetime(2026, 3, 7, tzinfo=la),
        step=timedelta(days=1),
        washout=0,
        observation=1,
    )
    rows, _ = _place(
        [datetime(2026, 3, 9, 0, 30, tzinfo=la), datetime(2026, 3, 9, 1, 0, tzinfo=la)],
        assignment=assignment,
    )
    assert rows == [(0, 1, 0), (1, 0, 0)]


def _backend_frame(native_name):
    instant = START + timedelta(hours=3)
    la = ZoneInfo("America/Los_Angeles")
    if native_name == "polars_aware":
        return pl.DataFrame({"at": [instant]})
    if native_name == "pandas_aware":
        return pd.DataFrame(
            {
                "at": pd.Series(
                    [pd.Timestamp(instant).tz_convert(la)],
                    dtype="datetime64[ns, America/Los_Angeles]",
                )
            }
        )
    if native_name == "pyarrow_aware":
        return pa.table({"at": pa.array([instant], type=pa.timestamp("us", tz="UTC"))})
    if native_name == "pandas_naive":
        return pd.DataFrame({"at": pd.Series([datetime(2026, 3, 2, 11)], dtype="datetime64[ns]")})
    if native_name == "pandas_arrow_utc":
        return pd.DataFrame(
            {"at": pd.Series([instant], dtype=pd.ArrowDtype(pa.timestamp("us", tz="UTC")))}
        )
    if native_name == "pandas_arrow_la":
        return pd.DataFrame(
            {
                "at": pd.Series(
                    [instant],
                    dtype=pd.ArrowDtype(pa.timestamp("us", tz="America/Los_Angeles")),
                )
            }
        )
    raise AssertionError(native_name)


@pytest.mark.parametrize(
    "native",
    [
        "polars_aware",
        "pandas_aware",
        "pyarrow_aware",
        "pandas_naive",
        "pandas_arrow_utc",
        "pandas_arrow_la",
    ],
)
def test_every_backend_places_the_same_instant_in_the_same_step(native):
    # One instant, START + 3h, spelled per backend; expected (0, 1, 0).
    rows, horizon = _place_frame(_backend_frame(native))
    assert rows == [(0, 1, 0)]
    assert horizon == EventHorizon(before_start=0, inside=1, after_end=0)


@pytest.mark.parametrize(
    ("column", "reason"),
    [
        (pl.Series("at", [date(2026, 3, 2)]), "not_a_timestamp"),
        (pl.Series("at", ["2026-03-02T08:00:00Z"]), "not_a_timestamp"),
        (pl.Series("at", [START, None]), "null_timestamp"),
    ],
)
def test_unplaceable_event_times_refuse_with_one_code(column, reason):
    with pytest.raises(InvalidRequestError) as raised:
        _place_frame(pl.DataFrame({"at": column}))
    assert raised.value.code == "source.frame.switchback.calendar"
    assert raised.value.context["reason"] == reason


def test_pandas_object_times_refuse_as_not_a_timestamp():
    native = pd.DataFrame({"at": pd.Series([START], dtype=object)})
    with pytest.raises(InvalidRequestError) as raised:
        _place_frame(native)
    assert raised.value.code == "source.frame.switchback.calendar"
    assert raised.value.context["reason"] == "not_a_timestamp"


def test_events_all_outside_the_horizon_refuse():
    with pytest.raises(InvalidRequestError) as raised:
        _place([START - timedelta(days=1), START + timedelta(days=1)])
    assert raised.value.code == "source.frame.switchback.calendar"
    assert raised.value.context["reason"] == "no_events_in_horizon"
    assert (
        raised.value.context["events_before_start"],
        raised.value.context["events_after_end"],
    ) == (1, 1)
    assert raised.value.context["horizon_start"] == "2026-03-02T08:00:00Z"
    assert raised.value.context["horizon_end"] == "2026-03-02T20:00:00Z"


def test_missing_timestamp_column_refuses_with_available_columns():
    with pytest.raises(InvalidRequestError) as raised:
        _place_frame(pl.DataFrame({"store": ["a"], "when": [START]}))
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == "missing_column"
    assert raised.value.context["available"] == ("store", "when")


def test_empty_event_table_places_nothing_and_is_accepted():
    native = pl.DataFrame({"at": pl.Series([], dtype=pl.Datetime("us", "UTC"))})
    rows, horizon = _place_frame(native)
    assert rows == []
    assert horizon == EventHorizon(before_start=0, inside=0, after_end=0)


KEYS = ("store", "cycle", "period", "step")


def _combine_native(native, specs, group=None):
    combined = combine_step_events(
        nw.from_native(native, eager_only=True), specs=specs, keys=KEYS, group=group
    )
    columns = sorted(set(combined.frame.columns) - set(KEYS))
    rows = {
        tuple(r[:4]): r[4:] for r in combined.frame.select(*KEYS, *columns).sort(*KEYS).iter_rows()
    }
    return rows, combined.reducer_specs


def _combine(rows, specs):
    return _combine_native(pl.DataFrame(rows), specs)


def _events(column, values, key=("a", 0, 0, 0)):
    return {
        "store": [key[0]] * len(values),
        "cycle": [key[1]] * len(values),
        "period": [key[2]] * len(values),
        "step": [key[3]] * len(values),
        column: values,
    }


def test_events_in_one_step_sum_for_totals():
    rows, _ = _combine(_events("orders", [2, 3]), [MetricSpec(name="orders")])
    assert rows == {("a", 0, 0, 0): (5,)}


def test_float_step_total_is_correctly_rounded_in_any_row_order():
    specs = [MetricSpec(name="revenue")]
    forward, _ = _combine(_events("revenue", [1e16, 1.0, -1e16]), specs)
    backward, _ = _combine(_events("revenue", [-1e16, 1.0, 1e16]), specs)
    assert forward == backward == {("a", 0, 0, 0): (1.0,)}


def test_decimal_step_total_is_exact():
    rows, _ = _combine(_events("refund", [Decimal("0.1")] * 3), [MetricSpec(name="refund")])
    assert rows == {("a", 0, 0, 0): (Decimal("0.3"),)}


def test_a_null_event_makes_its_step_unknown():
    rows, _ = _combine(_events("orders", [2, None]), [MetricSpec(name="orders")])
    assert rows == {("a", 0, 0, 0): (None,)}


def test_conversion_is_whether_any_event_occurred_and_shares_a_count_column():
    specs = [
        MetricSpec(name="orders"),
        MetricSpec(name="ordered", type="conversion", value_column="orders"),
    ]
    rows, reducer_specs = _combine(_events("orders", [1, 1]), specs)
    assert rows == {("a", 0, 0, 0): (True, 2)}
    assert [spec.value_column for spec in reducer_specs] == [None, "__any_orders"]


def test_conversion_event_above_one_counts_as_occurred_without_refusing():
    specs = [MetricSpec(name="ordered", type="conversion", value_column="orders")]
    rows, _ = _combine(_events("orders", [0, 2]), specs)
    assert rows == {("a", 0, 0, 0): (True,)}


def test_integer_step_total_outside_64_bits_refuses():
    with pytest.raises(InvalidRequestError) as raised:
        _combine(_events("orders", [2**62, 2**62]), [MetricSpec(name="orders")])
    context = raised.value.context
    assert (raised.value.code, context["reason"]) == (
        "source.frame.switchback.numeric",
        "aggregated_outcome_overflow",
    )
    assert (context["metric"], context["unit"], context["cycle"], context["period"]) == (
        "orders",
        "a",
        0,
        0,
    )


@pytest.mark.parametrize("native", [pl.DataFrame, pd.DataFrame, pa.table])
def test_integer_total_that_fits_after_exact_summing_is_kept(native):
    events = _events("orders", [2**62, 2**62, -(2**62)])
    rows, _ = _combine_native(native(events), [MetricSpec(name="orders")])
    assert rows == {("a", 0, 0, 0): (2**62,)}


def test_narrow_integer_total_is_not_wrapped_at_its_width():
    native = pl.DataFrame(_events("orders", [10**9] * 3), schema_overrides={"orders": pl.Int32})
    combined = combine_step_events(
        nw.from_native(native, eager_only=True),
        specs=[MetricSpec(name="orders")],
        keys=KEYS,
        group=None,
    )
    assert combined.frame["orders"].to_list() == [3 * 10**9]


def _arm_frame(backend, arms):
    """Two orders, one per arm label, with the label held in each backend's categorical type."""
    data = _events("orders", [1] * len(arms))
    if backend == "polars":
        return pl.DataFrame({**data, "arm": pl.Series(arms, dtype=pl.Categorical)})
    if backend == "pandas":
        return pd.DataFrame({**data, "arm": pd.Categorical(arms)})
    return pa.table({**data, "arm": pa.array(arms).dictionary_encode()})


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_events_in_one_step_with_different_group_labels_refuse(backend):
    with pytest.raises(InvalidRequestError) as raised:
        _combine_native(
            _arm_frame(backend, ["control", "treatment"]),
            [MetricSpec(name="orders")],
            group="arm",
        )
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.schedule",
        "observation_arm_mismatch",
    )


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_events_in_one_step_with_one_group_label_keep_it(backend):
    combined = combine_step_events(
        nw.from_native(_arm_frame(backend, ["control", "control"]), eager_only=True),
        specs=[MetricSpec(name="orders")],
        keys=KEYS,
        group="arm",
    )
    assert combined.frame["arm"].to_list() == ["control"]


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_null_group_label_in_a_step_refuses(backend):
    with pytest.raises(InvalidRequestError) as raised:
        _combine_native(
            _arm_frame(backend, ["control", None]), [MetricSpec(name="orders")], group="arm"
        )
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.missingness",
        "null_group",
    )


def test_nan_group_label_in_a_step_refuses():
    native = pl.DataFrame({**_events("orders", [1, 1]), "arm": [0.0, float("nan")]})
    with pytest.raises(InvalidRequestError) as raised:
        _combine_native(native, [MetricSpec(name="orders")], group="arm")
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.missingness",
        "null_group",
    )


@pytest.mark.parametrize("native", [pl.DataFrame, pd.DataFrame, pa.table])
def test_read_column_named_like_a_temporary_refuses_its_overflow(native):
    events = {**_events("orders", [1, 2]), "__missing_0": [2**62, 2**62]}
    with pytest.raises(InvalidRequestError) as raised:
        _combine_native(native(events), [MetricSpec(name="orders"), MetricSpec(name="__missing_0")])
    assert (raised.value.context["metric"], raised.value.context["reason"]) == (
        "__missing_0",
        "aggregated_outcome_overflow",
    )


def test_non_finite_float_event_refuses():
    with pytest.raises(InvalidRequestError) as raised:
        _combine(_events("revenue", [1.0, math.inf]), [MetricSpec(name="revenue")])
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.numeric",
        "nonfinite_numeric",
    )


@pytest.mark.parametrize(
    "spec",
    [
        MetricSpec(name="median", type="quantile", value_column="revenue", quantile=0.5),
        MetricSpec(name="kept", type="retention", threshold_days=3),
    ],
)
def test_metric_types_outside_mean_ratio_conversion_refuse_as_unsupported(spec):
    with pytest.raises(CapabilityError) as raised:
        _combine(_events("revenue", [1.0, 2.0]), [spec])
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.metric",
        "unsupported_type",
    )


def test_pandas_float_events_sum_to_the_correctly_rounded_total():
    values = [0.1, 0.2, 0.3]
    combined = combine_step_events(
        nw.from_native(pd.DataFrame(_events("revenue", values)), eager_only=True),
        specs=[MetricSpec(name="revenue")],
        keys=KEYS,
        group=None,
    )
    assert combined.frame["revenue"].to_list() == [0.6]


def test_pandas_object_decimal_events_sum_exactly():
    native = pd.DataFrame(_events("refund", pd.Series([Decimal("0.1")] * 3, dtype=object)))
    combined = combine_step_events(
        nw.from_native(native, eager_only=True),
        specs=[MetricSpec(name="refund")],
        keys=KEYS,
        group=None,
    )
    assert combined.frame["refund"].to_list() == [Decimal("0.3")]


def test_string_conversion_column_refuses_as_nonnumeric():
    specs = [MetricSpec(name="ordered", type="conversion", value_column="orders")]
    with pytest.raises(InvalidRequestError) as raised:
        _combine(_events("orders", ["yes", "no"]), specs)
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.numeric",
        "nonnumeric_metric",
    )


@pytest.mark.parametrize("native", [pl.DataFrame, pd.DataFrame, pa.table])
def test_integer_sums_and_boolean_conversions_combine_on_every_backend(native):
    events = {**_events("orders", [2, 3]), "bought": [True, False]}
    specs = [MetricSpec(name="orders"), MetricSpec(name="bought", type="conversion")]
    rows, _ = _combine_native(native(events), specs)
    assert rows == {("a", 0, 0, 0): (True, 5)}


_MEAN = [MetricSpec(name="revenue")]
_CONVERSION = [MetricSpec(name="revenue", type="conversion")]
_MEAN_AND_CONVERSION = [
    MetricSpec(name="revenue"),
    MetricSpec(name="ordered", type="conversion", value_column="revenue"),
]


@pytest.mark.parametrize(
    "specs", [_MEAN, _CONVERSION, _MEAN_AND_CONVERSION], ids=["mean", "conversion", "both"]
)
@pytest.mark.parametrize(
    ("native", "missing"), [(pl.DataFrame, None), (pd.DataFrame, math.nan), (pa.table, None)]
)
def test_missing_float_event_makes_its_step_unknown_on_every_backend(native, missing, specs):
    events = native(_events("revenue", [1.5, missing]))
    rows, _ = _combine_native(events, specs)
    assert all(pd.isna(value) for value in rows[("a", 0, 0, 0)])


@pytest.mark.parametrize(
    ("column", "values", "spec"),
    [
        ("orders", pd.array([2, pd.NA], dtype="Int64"), MetricSpec(name="orders")),
        (
            "orders",
            pd.array([0, pd.NA], dtype="Int64"),
            MetricSpec(name="ordered", type="conversion", value_column="orders"),
        ),
        (
            "bought",
            pd.array([True, pd.NA], dtype="boolean"),
            MetricSpec(name="bought", type="conversion"),
        ),
    ],
    ids=["int_sum", "int_conversion", "boolean_conversion"],
)
def test_pandas_nullable_missing_stays_null(column, values, spec):
    rows, _ = _combine_native(pd.DataFrame(_events(column, values)), [spec])
    assert pd.isna(rows[("a", 0, 0, 0)][0])


def test_pandas_nullable_integer_total_stays_exact_beside_a_null_step():
    # 2**53 + 1 is not representable as a float; a float-built output would total 2**53 instead.
    first = _events("orders", pd.array([2**53, 1], dtype="Int64"))
    second = _events("orders", pd.array([2, pd.NA], dtype="Int64"), key=("a", 0, 0, 1))
    native = pd.concat([pd.DataFrame(first), pd.DataFrame(second)], ignore_index=True)
    rows, _ = _combine_native(native, [MetricSpec(name="orders")])
    assert rows[("a", 0, 0, 0)] == (2**53 + 1,)
    assert pd.isna(rows[("a", 0, 0, 1)][0])


def test_cuped_covariate_outside_the_events_frame_is_not_read():
    method = Method.cuped(covariates=CupedCovariate(name="pre_orders", kind="continuous"))
    spec = MetricSpec(name="orders", decision_method=method)
    rows, _ = _combine(_events("orders", [2, 3]), [spec])
    assert rows == {("a", 0, 0, 0): (5,)}


def test_conversion_counts_with_colliding_names_stay_distinct():
    events = {**_events("a", [1, 1]), "a_": [1, 1], "__any_a": [0, 0]}
    specs = [
        MetricSpec(name="total_a", value_column="a"),
        MetricSpec(name="total_a_", value_column="a_"),
        MetricSpec(name="ordered_a", type="conversion", value_column="a"),
        MetricSpec(name="ordered_a_", type="conversion", value_column="a_"),
    ]
    _, reducer_specs = _combine(events, specs)
    any_columns = [spec.value_column for spec in reducer_specs if spec.type == "conversion"]
    assert len(set(any_columns)) == 2


@pytest.mark.benchmark
def test_combining_two_million_integer_events_benchmark(benchmark):
    # 100 stores x 200 steps x 100 events of value 1: 20,000 steps, each totaling 100.
    i = pl.int_range(2_000_000, eager=True)
    frame = nw.from_native(
        pl.DataFrame(
            {
                "store": (i // 20_000).cast(pl.String),
                "cycle": i * 0,
                "period": i * 0,
                "step": (i // 100) % 200,
                "orders": i * 0 + 1,
            }
        ),
        eager_only=True,
    )
    combined = benchmark(
        combine_step_events, frame, specs=[MetricSpec(name="orders")], keys=KEYS, group=None
    )
    assert len(combined.frame) == 20_000
    assert combined.frame["orders"].unique().to_list() == [100]


def test_burnout_lengthens_calendar_periods():
    # 1 washout + 2 observation + 1 burn-out = 4 steps per period.
    rows, _ = _place(
        [START + timedelta(hours=3), START + timedelta(hours=4)],
        assignment=_assignment(burnout=1),
    )
    assert rows == [(0, 0, 3), (0, 1, 0)]
