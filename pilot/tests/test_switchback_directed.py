"""Directed switchback cases: behaviours the saved calls and the random panels do not reach.

Each case is a few lines of input built with the reference script's builders. It runs on today's
package and on the implementation, and the two outputs are compared by the rules of the saved
reference: rows, reasons, advisories, warnings, the diagnostic, and a refusal wherever today
refuses. No expected value is written here.
"""

from datetime import date, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import polars as pl
import pytest

from . import switchback_support as support


def paired(sb, edit=None, forecasts=None, **binding):
    """The script's independent-order panel, six units by four cycles, edited or bound otherwise."""
    assignment, rows = sb._paired_frame()
    frame, table = sb.split(rows)
    options = {
        **sb.ROLES,
        "metrics": [sb.SALES],
        "identification": sb.HALF,
        "assignment": assignment,
    }
    if forecasts is not None:
        options["pre_assignment_forecasts"] = forecasts(table)
    return sb.analyze(frame if edit is None else edit(frame), **options | binding)


def logged(sb, edit=None, events=(), **binding):
    """The script's logged panel of three units by four cycles, with one retained step."""
    assignment, log, observed = sb._logged()
    options = {**sb.ROLES, "metrics": [sb.MetricSpec(name="orders")], "identification": sb.HALF}
    options |= {"assignment": assignment, "schedule": sb._log_schedule(log, *events)}
    return sb.analyze(observed if edit is None else edit(observed), **options | binding)


def envelope(sb, p_ct, units, cycles, edit=None, declared=None, **plan):
    """A declared variance envelope on the independent-order panel, sales preferring a decrease."""
    assignment, rows = sb._paired_frame(p_ct, units=units, cycles=cycles)
    frame = sb.split(rows)[0]
    return sb.analyze(
        frame if edit is None else edit(frame),
        **sb.ROLES,
        metrics=[sb.SALES.model_copy(update={"preferred_direction": "decrease"})],
        identification=sb.HALF,
        assignment=assignment,
        plan=sb.AnalysisPlan(primary=["sales"], **plan),
        contrast_references={
            "sales": sb._envelope(assignment, cycles=declared or cycles, variance=3.0)
        },
    )


def several_shared(sb):
    """Two units sharing a coin per window with two treatment arms; no unit supports C against A."""
    rows = [
        {"unit": unit, "cycle": cycle, "group": arm, "sales": float(cycle)}
        for unit in ("u1", "u2")
        for cycle, arm in enumerate("ABABAACA")
    ]
    return sb.analyze(
        pl.DataFrame(rows),
        **{role: role for role in ("unit", "cycle", "group")},
        metrics=[sb.MetricSpec(name="sales")],
        identification=sb.Randomized(control_group="A"),
        assignment=sb.coin({"B": 0.25, "C": 0.25}, "shared_block"),
    )


def drawn_elsewhere(sb):
    """A schedule drawn at probability 0.5, then analysed under an assignment declaring 0.4."""
    drawn = sb.draw_switchback_schedule(
        sb.independent(0.5), sb.HALF, units=("a", "b", "c"), cycles=6, seed=1, backend="polars"
    )
    frame = drawn.assignments.select(
        "unit", "cycle", "period", step=pl.lit(0), y=pl.int_range(36).cast(pl.Float64)
    )
    metrics = [sb.MetricSpec(name="y")]
    return sb.analyze(
        frame, step="step", metrics=metrics, schedule=drawn, assignment=sb.independent(0.4)
    )


def calendar_end(sb):
    """Hourly events over a 24-hour horizon, plus one event exactly at the horizon's end."""
    assignment = sb.on_calendar(sb.independent(0.5, washout=1, observation=2))
    arms = sb._shop_orders()
    events = pl.DataFrame(sb.shop_events(assignment, arms, {"treatment": 2.0}))
    last = events.head(1).with_columns(at=pl.lit(sb.START + timedelta(hours=24)))
    binding = sb.calendar_binding(assignment, arms, cycles=4)
    return sb.analyze(pl.concat([events, last]), identification=sb.HALF, **binding)


def windows(sb, arms, scale=1.0):
    """A coin per window per unit over the given arms, sales multiplied by ``scale``."""
    assignment = sb.coin(0.5, "unit_cycle")
    frame = pl.DataFrame(sb.rows_for(assignment, arms)).with_columns(pl.col("sales") * scale)
    binding = {"identification": sb.Randomized(control_group="control"), "assignment": assignment}
    return sb.analyze(frame.drop("forecast"), **sb.ROLES, metrics=[sb.SALES], **binding)


def tiny(sb):
    """Outcomes of the order 1e-199."""
    arms = sb.flips(4, 14, {"treatment": 0.5}, control="control", shared=False)
    return windows(sb, arms, 1e-200)


def weak_denominators(sb):
    """A ratio whose denominators shrink towards zero in steps, across the weak-denominator rule."""
    return {
        str(k): sb.attempt(
            lambda k=k: paired(
                sb,
                lambda f: f.with_columns(visits=pl.col("visits") - (3.0 + k / 40)),
                metrics=[sb.PER_VISIT],
            )
        )
        for k in range(40, 90, 3)
    }


def excluded(sb):
    """One unit of five never sees treatment and is left out of the estimate."""
    arms = sb.flips(5, 14, {"treatment": 0.5}, control="control", shared=False)
    return windows(sb, arms | {key: ("control",) for key in arms if key[0] == "u00"})


def one_unit(sb):
    """One unit under a log whose only metric has an unobserved cycle."""
    mine = pl.col("unit") == "a"
    log = sb._logged()[1].filter(mine)
    schedule = sb.SwitchbackObservationSchedule(assignments=log, units=("a",), cycles=4)
    return logged(sb, lambda f: f.filter(mine & (pl.col("cycle") > 0)), schedule=schedule)


def objects(frame, *columns):
    """A pandas frame whose named columns are object columns of numpy scalars."""
    frame = frame.to_pandas()
    kinds = {name: np.float64 if frame[name].dtype.kind == "f" else np.int64 for name in columns}
    boxed = {
        name: pd.Series(list(map(kind, frame[name])), dtype=object) for name, kind in kinds.items()
    }
    return frame.assign(**boxed)


def converted(sb):
    """Declarations given as whole-number floats, decimals, numeric text and ISO text."""
    window = sb.SwitchbackWindow(washout_steps=0.0, observation_steps=1.0)
    start, step = sb.START.isoformat(), "PT1H"
    assignment = sb.SwitchbackAssignment(
        periods_per_cycle=2.0,
        sequence=sb.IndependentBernoulliOrder(probability_ct="0.5"),
        window=window,
        calendar=sb.SwitchbackCalendar(start=start, step=step),
    )
    plain = sb.on_calendar(sb.independent(0.5, washout=0, observation=1))
    arms = sb._shop_orders()
    amount = sb.MetricSpec(name="amount", missing="zero", preferred_direction="increase")
    metrics = [sb.MetricSpec(name="orders", missing="zero"), amount]
    binding = sb.calendar_binding(plain, arms, cycles=4, metrics=metrics)
    guardrail = support.imported(sb, "ExperimentMetric")(metric="amount", margin_abs=Decimal("0.5"))
    shares = {"control": Decimal("0.5"), "treatment": "0.5"}
    return sb.analyze(
        pl.DataFrame(sb.shop_events(plain, arms, {"treatment": 2.0})),
        identification=sb.Randomized(control_group="control", allocation=shares),
        plan=sb.AnalysisPlan(primary=["orders"], alpha=Decimal("0.1"), guardrails=[guardrail]),
        **binding | {"assignment": assignment},
    )


def collinear(sb):
    """Two units whose treated outcome is exactly twice the control's: a lift of exactly one."""
    orders = ("control", "treatment"), ("treatment", "control")
    rows = [
        {"unit": f"u{index}", "cycle": cycle, "period": period, "step": 0, "group": arm}
        | {"sales": level * (2.0 if arm == "treatment" else 1.0)}
        for index, level in enumerate((100, 104))
        for cycle in range(2)
        for period, arm in enumerate(orders[(cycle + index) % 2])
    ]
    binding = {"identification": sb.HALF, "assignment": sb.independent(0.5)}
    return sb.analyze(
        pl.DataFrame(rows), **sb.ROLES, metrics=[sb.MetricSpec(name="sales")], **binding
    )


def long_draw(sb):
    """A draw on a cycle of 66 periods with 33 treated, the longest whose orders fit one word."""
    assignment = sb.fixed_count(66, 33, "unit_cycle")
    drawn = sb.draw_switchback_schedule(assignment, sb.HALF, units=("a", "b"), cycles=9, seed=1)
    return sb._schedule_facts(drawn)


def several(sb, arms, grain):
    """Two units on a coin per window with treatment arms B and C, following ``arms`` in turn."""
    rows = [
        {"unit": unit, "cycle": cycle, "group": arm, "sales": float(cycle + (unit == "u2"))}
        for unit in ("u1", "u2")
        for cycle, arm in enumerate(arms)
    ]
    return sb.analyze(
        pl.DataFrame(rows),
        **{role: role for role in ("unit", "cycle", "group")},
        metrics=[sb.MetricSpec(name="sales")],
        identification=sb.Randomized(control_group="A"),
        assignment=sb.coin({"B": 0.25, "C": 0.25}, grain),
    )


def clocks(sb, gap):
    """Forecasts made ``gap`` nanoseconds before assignment, on nanosecond clocks."""
    made = pl.lit(datetime(2025, 1, 1)).cast(pl.Datetime("ns"))
    stamp = {"forecast_at": made, "assigned_at": made + pl.duration(nanoseconds=gap)}
    return paired(sb, metrics=[sb.ADJUSTED], forecasts=lambda table: table.with_columns(**stamp))


def calendar_objects(sb, kind):
    """Calendar events whose counts sit in a pandas object column of ``kind``."""
    assignment = sb.on_calendar(sb.independent(0.5, washout=0, observation=1))
    arms = sb._shop_orders()
    events = pl.DataFrame(sb.shop_events(assignment, arms, {"treatment": 2.0})).to_pandas()
    events["orders"] = pd.Series(list(map(kind, events["orders"])), dtype=object)
    metrics = [sb.MetricSpec(name="orders", missing="zero")]
    binding = sb.calendar_binding(assignment, arms, cycles=4, metrics=metrics)
    return sb.analyze(events, identification=sb.HALF, **binding)


def spelled(sb, **changes):
    """An envelope given as a mapping that spells out its fields, some of them changed."""
    assignment, rows = sb._paired_frame(0.75, units=8, cycles=2)
    declared = sb._envelope(assignment, cycles=2, variance=3.0)
    names = "metric control_group treatment_group response_meaning cycles_per_unit".split()
    fields = {name: getattr(declared, name) for name in [*names, "residual_variance_upper", "kind"]}
    fields |= {"assignment": assignment, "provenance": PROVENANCE} | changes
    binding = {"identification": sb.HALF, "assignment": assignment}
    binding["contrast_references"] = {"sales": fields}
    return sb.analyze(sb.split(rows)[0], **sb.ROLES, metrics=[sb.SALES], **binding)


PROVENANCE = {
    "assumption_id": "bounded-residual",
    "assumption_version": "1",
    "justification": "Prospective bound on the residual variance.",
    "declaration_id": "directed-case",
}


def _unbounded(frame):
    return frame.with_columns(sales=pl.lit(float("inf")))


def _huge(frame):
    """Retained sales near the largest float, so that a contrast of them cannot be held."""
    kept = pl.col("sales") < 900  # the script marks steps that must not count with 999
    return frame.with_columns(sales=pl.when(kept).then(pl.col("sales") * 1e304).otherwise("sales"))


def _late(table):
    return table.with_columns(assigned_at=pl.lit(date(2024, 1, 1)))


def _null_and_infinite(frame):
    """One retained step unobserved and another infinite, in the same outcome column."""
    orders = pl.when(_cell("a", 0, 0, 2)).then(None).when(_cell("b", 1, 0, 2)).then(float("inf"))
    return frame.with_columns(orders=orders.otherwise(pl.col("orders").cast(pl.Float64)))


def _cell(*key):
    """The rows of one unit, cycle, period and step of the logged panel."""
    names = ("unit", "cycle", "period", "step")
    return pl.all_horizontal(
        [pl.col(name) == value for name, value in zip(names, key, strict=True)]
    )


def _planned(sb, **plan):
    """The independent-order panel with sales, which prefers an increase, as the one primary."""
    return paired(sb, plan=sb.AnalysisPlan(primary=["sales"], **plan))


def _named(sb, name):
    return paired(sb, metrics=[sb.MetricSpec(name=name, value_column="sales")])


def _ratio(sb, numerator, denominator, **options):
    return sb.MetricSpec(
        name="r", type="ratio", numerator=numerator, denominator=denominator, **options
    )


def _adjusted(sb, column):
    method = sb.Method.cuped(covariates="forecast")
    return sb.MetricSpec(name="adjusted", value_column=column, decision_method=method)


def _decimal(column):
    return pl.col(column).cast(pl.Int64).cast(pl.Decimal(5, 2))


def _guarded(sb, alpha):
    """A conversion primary beside a guardrail on sales, which is tested one-sided at ``alpha``."""
    guardrail = support.imported(sb, "ExperimentMetric")(metric="sales", margin_abs=0.5)
    plan = sb.AnalysisPlan(primary=["converted"], alpha=alpha, guardrails=[guardrail])
    return paired(sb, metrics=[sb.SALES, sb.CONVERTED], plan=plan)


# Case name -> recipe; each name begins with the review finding the case covers.
CASES = {
    "I6.26 zero-fill on a ratio": lambda sb: logged(
        sb,
        lambda f: f.filter(~_cell("a", 0, 0, 2)),
        events=("r",),
        metrics=[_ratio(sb, "orders", "visits", missing="zero")],
    ),
    "I6.39 one-sided plan against the metric's direction": lambda sb: _planned(
        sb, alternative="less"
    ),
    "I6.67 schedule drawn under another assignment": drawn_elsewhere,
    "I6.42 negative control level": lambda sb: paired(
        sb, lambda f: f.with_columns(-pl.col("sales"))
    ),
    "I6.47 envelope with alternative less": lambda sb: envelope(sb, 0.75, 8, 2, alternative="less"),
    "I6.48 envelope split bound": lambda sb: envelope(sb, 0.6, 20, 4, alternative="two-sided"),
    "I6.21-22 weak denominators": weak_denominators,
    "I6.27 event exactly at the calendar's end": calendar_end,
    "I6.58 very small outcomes": tiny,
    "I1 one-sided level 0.6": lambda sb: _planned(sb, alternative="greater", alpha=0.6),
    "I1 one-sided level 0.5": lambda sb: _planned(sb, alternative="greater", alpha=0.5),
    "I1 two-sided level 0.6": lambda sb: _planned(sb, alpha=0.6),
    "I1 guardrail at level 0.5": lambda sb: _guarded(sb, 0.5),
    "I1 guardrail at level 0.4": lambda sb: _guarded(sb, 0.4),
    "I1 envelope at one-sided level 0.6": lambda sb: envelope(
        sb, 0.75, 8, 2, alternative="less", alpha=0.6
    ),
    "I2 unsupported pair under a shared several-arm coin": several_shared,
    "I3 a unit left out of a coin per window": excluded,
    "I4 boolean ratio numerator": lambda sb: paired(
        sb, metrics=[_ratio(sb, "converted", "visits")]
    ),
    "I4 boolean ratio denominator": lambda sb: paired(
        sb, metrics=[_ratio(sb, "sales", "converted")]
    ),
    "I4 boolean forecast-adjusted outcome": lambda sb: paired(
        sb, metrics=[_adjusted(sb, "converted")], forecasts=lambda table: table
    ),
    "I4 boolean mean": lambda sb: paired(sb, metrics=[sb.MetricSpec(name="converted")]),
    "I4 decimal conversion": lambda sb: paired(
        sb, lambda f: f.with_columns(_decimal("converted")), metrics=[sb.CONVERTED]
    ),
    "I4 decimal conversion under a log": lambda sb: logged(
        sb,
        lambda f: f.with_columns(_decimal("ordered")),
        metrics=[sb.MetricSpec(name="ordered", type="conversion")],
    ),
    "I4 empty metric name": lambda sb: _named(sb, ""),
    "I4 blank metric name": lambda sb: _named(sb, " "),
    "I4 text as a contrast reference": lambda sb: paired(
        sb, contrast_references={"sales": "envelope"}
    ),
    "I4 None as a contrast reference": lambda sb: paired(sb, contrast_references={"sales": None}),
    "I4 number as a contrast reference": lambda sb: paired(sb, contrast_references={"sales": 30.0}),
    "M6 list of contrast references": lambda sb: paired(sb, contrast_references=["sales"]),
    "I7 numpy numbers as outcomes": lambda sb: paired(sb, lambda f: objects(f, "sales")),
    "I7 numpy numbers as cycle, period and step keys": lambda sb: paired(
        sb, lambda f: objects(f, "cycle", "period", "step")
    ),
    "I7 numpy numbers as forecasts and their keys": lambda sb: paired(
        sb,
        metrics=[sb.SALES, sb.ADJUSTED],
        forecasts=lambda table: objects(table, "forecast", "cycle", "period"),
    ),
    "M1 one unit whose only metric is unobserved": one_unit,
    "spec: declarations convert what today converts": converted,
    "defect 44 lift of exactly one from collinear units": collinear,
    "defect 50 draw on 66 periods with 33 treated": long_draw,
    "N5 M2 unobserved metric that also holds an infinite value": lambda sb: logged(
        sb, _null_and_infinite
    ),
    "N5 M3 one treatment arm and no control, per unit": lambda sb: several(
        sb, "BBBB", "unit_cycle"
    ),
    "N5 M3 one treatment arm and no control, shared": lambda sb: several(
        sb, "BBBB", "shared_block"
    ),
    "N5 M3 two treatment arms and no control": lambda sb: several(sb, "BBCC", "unit_cycle"),
    "N5 M8 forecast one nanosecond before assignment": lambda sb: clocks(sb, 1),
    "N5 M8 forecast at the nanosecond of assignment": lambda sb: clocks(sb, 0),
    "N5 numpy integers in a calendar event column": lambda sb: calendar_objects(sb, np.int64),
    "N5 plain integers in a calendar event column": lambda sb: calendar_objects(sb, int),
    "N5 advisory naming fewer than 14 repeats": lambda sb: sb.CALLS["law.several_arms_few_repeats"][
        1
    ](),
    "item 1 envelope whose refusal bound uses up the level": lambda sb: envelope(
        sb, 0.75, 8, 2, alpha=1e-7
    ),
    "item 4 t approximation given as a mapping": lambda sb: paired(
        sb, contrast_references={"sales": {"kind": "unit_t_approximation"}}
    ),
    "item 4 envelope given as a mapping": spelled,
    "item 4 envelope mapping with a negative bound": lambda sb: spelled(
        sb, residual_variance_upper=-1.0
    ),
    "item 4 envelope mapping for other cycles": lambda sb: spelled(sb, cycles_per_unit=3),
    "item 4 mapping of an unknown kind": lambda sb: paired(
        sb, contrast_references={"sales": {"kind": "nope"}}
    ),
    "item 5 N1 ISO step too long for a duration": lambda sb: sb.SwitchbackCalendar(
        start=sb.START, step="P9999999999D"
    ),
    "item 6 N3 step count too large for 64 bits": lambda sb: sb.SwitchbackWindow(
        washout_steps=1e20, observation_steps=1
    ),
}

# Two faults in one input, the one today reports first: name -> recipe(sb, first, second), where
# each flag switches one fault on. Classes alone cannot show which fault was reported.
ORDERS = {
    "item 2 envelope cycles before an infinite outcome": lambda sb, first, second: envelope(
        sb, 0.75, 8, 2, _unbounded if second else None, 9 if first else None
    ),
    "item 1 envelope budget before a contrast too large to hold": lambda sb, first, second: (
        envelope(sb, 0.75, 8, 2, _huge if second else None, alpha=1e-7 if first else 0.05)
    ),
    "item 1 an infinite outcome before the envelope budget": lambda sb, first, second: envelope(
        sb, 0.75, 8, 2, _unbounded if first else None, alpha=1e-7 if second else 0.05
    ),
    "N5 admission before the forecast table": lambda sb, first, second: paired(
        sb,
        (lambda frame: frame.filter(pl.col("unit") == "u00")) if first else None,
        metrics=[sb.SALES, sb.ADJUSTED],
        forecasts=_late if second else (lambda table: table),
    ),
}


def _live(name, recipe, *args):
    """Compare one recipe live and fail on any mismatch; today's and the new refusal codes."""
    try:
        want, outcome = support.live(recipe, *args)
    except RuntimeError as error:
        raise pytest.fail.Exception(str(error), pytrace=False) from None
    assert outcome.compared and not outcome.inexpressible, f"{name}: nothing was compared"
    if outcome.mismatches:
        differ = f"{name}: {outcome.mismatched} of {outcome.compared} compared fields differ"
        pytest.fail(f"{differ}\n{outcome.failure()}", pytrace=False)
    return next((v for k, v in want.items() if k.endswith("$raised.code")), None), outcome.refusal


@pytest.mark.parametrize("name", CASES)
def test_directed_case_matches_today(name):
    _live(name, CASES[name])


@pytest.mark.parametrize("name", ORDERS)
def test_first_of_two_faults_is_todays(name):
    alone = [_live(name, ORDERS[name], *flags) for flags in ((True, False), (False, True))]
    both = _live(name, ORDERS[name], True, True)
    for which, single in zip(("first", "second"), alone, strict=True):
        today, new = both[0] == single[0], both[1] == single[1]
        assert today == new, (
            f"{name}: both faults read as the {which} alone: today {today}, new {new}"
        )
