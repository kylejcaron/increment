"""Write cases/warehouse.json from the Rules for B of SPEC-warehouse.md.

Run from pilot/:  ../.venv/bin/python cases/generate/warehouse.py

Plain Python over the literal rows below: instants are datetimes and sums exact Fractions.
End-to-end rows reuse the exact moments and the Kernel arithmetic of runtime.py.
The first three exposure columns are the unit, the arm and the time, in that order.
"""

from datetime import UTC, date, datetime, timedelta
from fractions import Fraction
from math import isfinite

from reference import write
from runtime import RATIO_C, RATIO_T, STRONG_C, STRONG_T, moments, pair

SOURCE = (
    "pilot/cases/generate/warehouse.py: SPEC-warehouse.md Rules for B in plain Python over the "
    "literal rows (datetime, Fraction); end-to-end rows from runtime.py's exact moments"
)
TOLERANCE = {"rel": 1e-9}
C, T = "control", "treatment"
EXPOSURES = ["user_id", "variant", "exposed_at"]
TABLES = {
    "purchases": ["user_id", "purchased_at", "amount"],
    "visits": ["user_id", "visited_at"],
    "deliveries": ["user_id", "ordered_at", "delivered_at", "amount"],
}


def instant(text):
    """The UTC instant of an ISO timestamp; one without an offset is read as UTC."""
    moment = datetime.fromisoformat(text)
    return moment.astimezone(UTC).replace(tzinfo=None) if moment.tzinfo else moment


def records(table):
    """The rows of an input table as dicts."""
    return [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]


def enroll(given, shift):
    """Enrolled units in order of first appearance, and the number of conflicting units."""
    unit, arm, time = given["exposures"]["columns"][:3]
    first, through = (date.fromisoformat(given[key]) for key in ("start", "observed_through"))
    last = min(date.fromisoformat(given["end"]), through) if given["end"] else through
    seen = {}
    for row in records(given["exposures"]):
        if row[unit] is None or row[time] is None:
            continue
        at = instant(row[time])
        if first <= (at + shift).date() <= last:
            seen.setdefault(row[unit], []).append((at, row[arm], row.get(given.get("by"))))
    units = {}
    for key, rows in seen.items():
        arms = {label for _, label, _ in rows}
        if len(arms) == 1 and None not in arms:
            at = min(moment for moment, _, _ in rows)
            segments = [s for moment, _, s in rows if moment == at and s is not None]
            units[key] = {
                "arm": arms.pop(),
                "segment": min(segments, default=None),
                "exposed_at": at,
                "exposure_day": (at + shift).date(),
            }
    return units, len(seen) - len(units)


def measured(measure, events, unit, through, shift):
    """A measure's exact value for a unit (None if censored) and its count of unusable values."""
    days, pre = measure["days"], measure["pre_days"]
    day0, at0 = unit["exposure_day"], unit["exposed_at"]
    end = day0 + timedelta(days - 1) if days else through
    counted = []
    for row in events:
        at = instant(row[measure["time"]])
        day = (at + shift).date()
        if (day >= day0 - timedelta(pre) and at < at0) if pre else (at > at0 and day <= end):
            counted.append(row.get(measure["column"]))
    total = measure["kind"] == "total"
    bad = sum(v is None or not isfinite(float(v)) for v in counted) if total else 0
    if end > through or bad:
        return None, bad
    if total:
        return sum((Fraction(str(v)) for v in counted), Fraction(0)), bad
    return (len(counted) if measure["kind"] == "count" else int(bool(counted))), bad


def rows_of(given, units):
    """The Kernel rows of every requested metric, on the units whose columns are all complete."""
    out = {}
    for metric in given.get("metrics", ()):
        kind, covariate = metric["kind"], metric["covariate"]
        columns = metric["columns"] + [covariate] * bool(covariate)
        letters = ["y"] + ["w"] * (kind == "ratio") + ["x"] * bool(covariate)
        exact = {}
        for label in sorted({unit["arm"] for unit in units.values()}):
            complete = [
                unit
                for unit in units.values()
                if unit["arm"] == label and all(unit[c] is not None for c in columns)
            ]
            arm = {z: [unit[c] for unit in complete] for z, c in zip(letters, columns, strict=True)}
            exact[label] = moments(arm, letters)
        control = exact[given["control"]]
        out["/".join(metric["columns"])] = {
            label: pair(control, arm, kind, bool(covariate), given["alpha"], given["alternative"])
            for label, arm in exact.items()
            if label != given["control"]
        }
    return out


def reference(given):
    """What the Rules for B give for one case."""
    shift = timedelta(hours=given["utc_offset"])
    through = date.fromisoformat(given["observed_through"])
    unit, arm = given["exposures"]["columns"][:2]
    units, conflicting = enroll(given, shift)
    events = {name: records(table) for name, table in given["events"].items()}
    unusable = dict.fromkeys(given["measures"], 0)
    for key, row in units.items():
        for name, measure in given["measures"].items():
            mine = [
                event
                for event in events[measure["table"]]
                if event[unit] == key and event[measure["time"]] is not None
            ]
            row[name], bad = measured(measure, mine, row, through, shift)
            unusable[name] += bad
    summarized = given.get("summarize", list(unusable))
    hazard = next((name for name in summarized if unusable[name]), None)
    shown = {
        str(key): row
        | {"exposed_at": row["exposed_at"].isoformat(), "exposure_day": str(row["exposure_day"])}
        | {n: float(row[n]) if isinstance(row[n], Fraction) else row[n] for n in unusable}
        for key, row in units.items()
    }
    seen = {} if any(unusable.values()) else {"units": shown}
    refusal = None
    if len({row["arm"] for row in units.values()}) < 2:
        refusal = {"class": "InvalidData", "code": "too_few_arms", "field": arm}
    elif given.get("by") and any(row["segment"] is None for row in units.values()):
        refusal = {"class": "InvalidData", "code": "missing_values", "field": given["by"]}
    elif hazard:
        refusal = {"class": "InvalidData", "code": "missing_values", "field": hazard}
    if refusal:
        return seen | {"refusal": refusal}
    cells = {}
    for row in units.values():
        cells.setdefault((row["segment"], row["arm"]), []).append(row)

    def nested(of, *name):
        """of(units, *name) for each cell, keyed by arm and, with a breakdown, by segment above."""
        out = {}
        for segment, label in sorted(cells):
            inner = out.setdefault(segment, {}) if given.get("by") else out
            inner[label] = of(cells[segment, label], *name)
        return out

    def level(rows, name):
        """The units with a value for a measure, and the mean of those values."""
        values = [row[name] for row in rows if row[name] is not None]
        mean = float(Fraction(sum(values), len(values))) if values else None
        return {"n": len(values), "mean": mean}

    expected = seen | {
        "enrolled": nested(len),
        "conflicting": conflicting,
        "arms": {name: nested(level, name) for name in summarized},
    }
    return expected | ({"rows": rows_of(given, units)} if "metrics" in given else {})


def jan(day, clock="12:00:00"):
    """An ISO timestamp in January 2025."""
    return f"2025-01-{day:02d}T{clock}"


def utc(month, day, clock):
    """An ISO timestamp of 2025 with an explicit UTC offset."""
    return f"2025-{month:02d}-{day:02d}T{clock}:00+00:00"


def measure(kind, table="purchases", *, time=None, days=None, pre_days=None):
    """A measure on an events table, by its first time column unless named; a total sums `amount`."""
    column, time = "amount" if kind == "total" else None, time or TABLES[table][1]
    keys = ("kind", "table", "column", "time", "days", "pre_days")
    return dict(zip(keys, (kind, table, column, time, days, pre_days), strict=True))


def case(id, exposures, purchases, measures, *, ghost="ghost", **more):
    """One case; an integer time is noon that January day; `ghost` is the never-exposed unit."""
    given = DEFAULTS | {key: value for key, value in more.items() if key not in TABLES}
    stamp, tables = f"{given['observed_through']}T12:00:00", {}
    for name, rows in {"purchases": purchases, **{n: more[n] for n in TABLES if n in more}}.items():
        loaded = [ghost if c == "user_id" else 1 if c == "amount" else stamp for c in TABLES[name]]
        rows = [[u, jan(t) if isinstance(t, int) else t, *v] for u, t, *v in rows]
        tables[name] = {"columns": TABLES[name], "rows": rows + [loaded] * (ghost is not None)}
    exposed = [[u, a, jan(t) if isinstance(t, int) else t, *v] for u, a, t, *v in exposures]
    columns = EXPOSURES + [more["by"]] if "by" in more else EXPOSURES
    exposures = {"columns": columns, "rows": exposed}
    given |= {"exposures": exposures, "events": tables, "measures": measures}
    return {"id": id, "input": given, "expected": reference(given)}


def edges(id, offset):
    """Exposures at the edges of `start` and `end`; events at the edges of two local days."""
    shifted = [(datetime.fromisoformat(m) - timedelta(hours=offset)).isoformat() for m in EDGES]
    before, first, same_day, next_day, last, after, through, past = shifted
    exposures = [["early", C, before], ["first", C, first], ["last", T, last], ["late", T, after]]
    purchases = [["first", same_day, 1], ["first", next_day, 2], ["first", through, 4]]
    purchases += [["first", past, 8], ["last", through, 16], ["last", past, 32]]
    purchases += [["early", through, 64], ["late", through, 128]]
    measures = {"spend": measure("total"), "day_one": measure("total", days=1)}
    return case(id, exposures, purchases, measures, utc_offset=offset)


def end_to_end(id, arms, measures, metric):
    """A case giving each unit of two runtime.py arms its y as revenue, w as orders, x before."""
    exposures, purchases = [], []
    for label, day, arm in zip((C, T), (11, 12), arms, strict=True):
        for i, y in enumerate(arm["y"]):
            unit = f"{label[0]}{i}"
            exposures.append([unit, label, day])
            purchases += [[unit, day - 1, arm["x"][i]], [unit, day + 1, y]]
            purchases += [[unit, day + 2, 0]] * (arm["w"][i] - 1 if "w" in arm else 0)
    return case(id, exposures, purchases, measures, metrics=[metric], **TWO_SIDED)


DEFAULTS = {"utc_offset": 0, "start": "2025-01-10", "end": "2025-01-20"}
DEFAULTS |= {"observed_through": "2025-01-31"}
JULY = {"start": "2025-07-10", "end": "2025-07-20", "observed_through": "2025-07-31"}
SPRING = {"start": "2025-03-28", "end": "2025-04-02", "observed_through": "2025-04-10"}
SPLIT = [["c1", C, 11, "US"], ["t1", T, 11, None]]
TWO_SIDED = {"control": C, "alpha": 0.05, "alternative": "two-sided"}
LAST, FIRST, FEB = "23:59:59.999999", "00:00:00", "2025-02-0"
PAIR = [["c1", C, 11], ["t1", T, 11]]
BOTH = [["c1", 12, 1], ["t1", 12, 2]]
EDGES = [jan(9, LAST), jan(10, FIRST), jan(10, LAST), jan(11, FIRST), jan(20, LAST)]
EDGES += [jan(21, FIRST), jan(31, LAST), FEB + "1T00:00:00"]
SPEND, WEEK = {"spend": measure("total")}, {"spend": measure("total", days=7)}
ALL_TIME, ORDERS = {"all_time": measure("total")}, {"orders": measure("count", days=7)}
COUNTED = ORDERS | {"bought": measure("occurred", days=7)}
DAY = {"day_one": measure("total", days=1), "before": measure("total", pre_days=1)}
BEFORE, REVENUE = {"before": measure("total", pre_days=7)}, {"revenue": measure("total", days=7)}
RATIO = {"kind": "ratio", "columns": ["revenue", "orders"], "covariate": None}
ADJUSTED = {"kind": "mean", "columns": ["revenue"], "covariate": "before"}


def main():
    """Write the warehouse family."""
    half_past = "09:30:00"
    cases = [
        edges("edges_utc", 0),
        edges("edges_utc_minus_5", -5),
        edges("edges_utc_plus_5_30", 5.5),
        case(
            "no_end_enrolls_through_observed_through",
            [["c1", C, 10], ["last", T, jan(31, LAST)], ["late", T, FEB + "1T00:00:00"]],
            [["c1", jan(10, "13:00:00"), 1], ["c1", 30, 2], ["last", jan(31, LAST), 4]]
            + [["last", FEB + "1T00:00:00", 8], ["late", FEB + "1T01:00:00", 16]],
            SPEND | {"day_one": measure("total", days=1)},
            end=None,
        ),
        case(
            "end_after_observed_through",
            [["c1", C, 11], ["t1", T, 31], ["late", T, FEB + "1T12:00:00"]],
            [["c1", 12, 1], ["t1", jan(31, "13:00:00"), 2], ["late", FEB + "2T12:00:00", 4]],
            SPEND,
            end="2025-02-05",
        ),
        case(
            "exposed_before_start_and_inside",
            [["c1", C, 5], ["c1", C, 12], ["t1", T, 11]],
            [["c1", 8, 1], ["c1", 13, 2], ["t1", 12, 4]],
            SPEND | BEFORE,
        ),
        case(
            "other_arm_outside_window",
            [["c1", T, 9], ["c1", C, 12], ["t1", T, 11], ["t1", C, 21]],
            [["c1", 13, 1], ["t1", 12, 2]],
            SPEND,
        ),
        case("null_exposure_unit", [[None, C, 11], [None, T, 11], *PAIR], BOTH, SPEND),
        case(
            "null_exposure_time",
            [["c1", C, None], ["x1", T, None], *PAIR],
            [*BOTH, ["x1", 12, 4]],
            SPEND,
        ),
        case(
            "null_exposure_arm",
            [*PAIR, ["n1", None, 11], ["n2", None, 11], ["n2", T, 12]],
            [*BOTH, ["n1", 12, 4], ["n2", 13, 8]],
            SPEND,
        ),
        case(
            "unit_in_two_arms", [*PAIR, ["m1", C, 11], ["m1", T, 12]], [*BOTH, ["m1", 13, 4]], SPEND
        ),
        case(
            "repeated_same_arm_exposure",
            [["c1", C, 11], ["c1", C, 13], ["c1", C, 11], ["t1", T, 11]],
            [["c1", 12, 1], ["c1", 14, 2], ["t1", 12, 4]],
            {"spend": measure("total", days=2)},
        ),
        case(
            "event_window_instants",
            [["at_exposure", C, jan(11, half_past)], ["first_after", C, jan(11, half_past)]]
            + [["just_after", T, jan(11, half_past)], ["last_instant", T, jan(11, half_past)]],
            [["at_exposure", jan(11, half_past), 1], ["just_after", jan(11, "09:30:00.000001"), 2]]
            + [["last_instant", jan(13, LAST), 4], ["first_after", jan(14, FIRST), 8]],
            {name: weekly | {"days": 3} for name, weekly in (WEEK | COUNTED).items()},
        ),
        case(
            "one_day_window",
            [["c1", C, jan(11, half_past)], ["t1", T, jan(11, LAST)]],
            [["c1", jan(11, LAST), 1], ["c1", jan(12, FIRST), 2], ["t1", jan(12, FIRST), 4]],
            {"spend": measure("total", days=1)},
        ),
        case(
            "no_window",
            PAIR,
            [["c1", 12, 1], ["c1", 30, 2], ["t1", 31, 4]],
            SPEND | {"orders": measure("count"), "bought": measure("occurred")},
        ),
        case(
            "events_after_observed_through",
            [["c1", C, 11], ["t1", T, 20], ["t2", T, 12]],
            [["c1", 12, 1], ["c1", FEB + "3T12:00:00", 2], ["t1", 21, 4]]
            + [["t1", FEB + "2T12:00:00", 8], ["t2", 13, 16]],
            SPEND | {"fortnight": measure("total", days=14)},
        ),
        case(
            "pre_period_instants",
            [["first_instant", C, 15], ["instant_before", C, 15], ["exposure_day", T, 15]]
            + [["just_before", T, 15], ["at_exposure", T, 15]],
            [["first_instant", jan(12, FIRST), 1], ["instant_before", jan(11, LAST), 2]]
            + [["exposure_day", jan(15, "06:00:00"), 4], ["at_exposure", 15, 16]]
            + [["just_before", jan(15, "11:59:59.999999"), 8]],
            {"before": measure("total", pre_days=3), "orders_before": measure("count", pre_days=3)},
        ),
        case(
            "negative_values",
            PAIR,
            [["c1", 12, 5.5], ["c1", 13, -7.25], ["t1", 12, -3], ["t1", 13, 3]],
            WEEK | COUNTED,
        ),
        case(
            "no_events_is_zero",
            [*PAIR, ["c2", C, 11], ["t2", T, 11]],
            [["c2", 12, 1.5], ["t2", 12, 2.5], ["c2", 9, 4]],
            WEEK | COUNTED | BEFORE,
        ),
        case(
            "events_of_unenrolled_units",
            [*PAIR, ["early", C, 5], ["mixed", C, 11], ["mixed", T, 11]],
            [*BOTH, ["never", 12, 4], ["early", 12, 8], ["mixed", 12, 16]],
            WEEK | COUNTED,
        ),
        case(
            "event_null_unit_or_time", PAIR, [*BOTH, [None, 12, 4], ["c1", None, 8]], WEEK | COUNTED
        ),
        case(
            "two_tables_several_rows",
            PAIR,
            [["c1", 12, 1], ["c1", 13, 2], ["c1", 14, 4], ["t1", 12, 8], ["t1", 13, 16]],
            WEEK | COUNTED | {"visits": measure("count", "visits", days=7)},
            visits=[["c1", 12], ["c1", 13], ["t1", 12], ["t1", 13], ["t1", 14]],
        ),
        case(
            "window_end_on_and_past_observed_through",
            [["on_c", C, 18], ["on_t", T, 18], ["past_c", C, jan(19, FIRST)], ["past_t", T, 19]],
            [["on_c", jan(31, LAST), 1], ["on_t", 20, 2], ["past_c", 20, 4], ["past_t", 21, 8]],
            {name: weekly | {"days": 14} for name, weekly in (WEEK | COUNTED).items()} | ALL_TIME,
        ),
        case("all_units_censored", PAIR, BOTH, {"spend": measure("total", days=30)} | ALL_TIME),
        case("latest_event_before_observed_through", PAIR, BOTH, WEEK | ALL_TIME, ghost=None),
        case(
            "two_time_columns_on_one_table",
            PAIR,
            BOTH,
            WEEK
            | {
                "ordered": measure("total", "deliveries", days=3),
                "delivered": measure("total", "deliveries", time="delivered_at", days=3),
            },
            deliveries=[["c1", 12, jan(14), 1], ["c1", 10, jan(12), 2], ["t1", 13, None, 4]],
        ),
        case(
            "ratio_parts_different_windows",
            [["c1", C, 11], ["c2", C, 11], ["c3", C, 11], ["c4", C, 22]]
            + [["t1", T, 12], ["t2", T, 12], ["t3", T, 12], ["t4", T, 22]],
            [["c1", 12, 10], ["c1", 20, 5], ["c2", 13, 4], ["c3", 12, 3], ["c3", 13, 9]]
            + [["c3", 23, 2], ["c4", 23, 100], ["t1", 13, 12], ["t1", 25, 1], ["t2", 14, 7]]
            + [["t3", 13, 5], ["t3", 15, 11], ["t3", 16, 2], ["t4", 23, 50]],
            REVENUE | {"orders": measure("count", days=14)},
            end="2025-01-25",
            metrics=[RATIO],
            **TWO_SIDED,
        ),
        case(
            "breakdown",
            [["c1", C, 11, "US"], ["c1", C, 13, "DE"], ["c2", C, 11, "DE"], ["c2", C, 11, None]]
            + [["t1", T, 11, "US"], ["t1", T, 11, "DE"], ["t2", T, 12, "US"]],
            [*BOTH, ["c2", 12, 4], ["t2", 13, 8]],
            WEEK,
            by="country",
        ),
        case(
            "integer_unit_ids",
            [[101, C, 11], [102, T, 11]],
            [[101, 12, 1], [102, 12, 2], [103, 12, 4]],
            WEEK | COUNTED,
            ghost=999,
        ),
        case(
            "aware_column_session_time_zone",
            [["c1", C, "2025-01-09T18:00:00-08:00"], ["t1", T, "2025-01-20T15:00:00-08:00"]]
            + [["late", T, "2025-01-20T16:00:00-08:00"]],
            [["c1", jan(10, "01:00:00"), 1], ["c1", jan(10, "23:30:00"), 2]]
            + [["t1", jan(21, "00:30:00"), 4], ["late", jan(21, "01:00:00"), 8], ["ghost", 31, 1]],
            {"spend": measure("total", days=1), "visits": measure("count", "visits", days=1)},
            visits=[["c1", "2025-01-11T04:00:00+05:30"], ["c1", "2025-01-11T06:00:00+05:30"]]
            + [["t1", "2025-01-21T05:00:00+05:30"], ["ghost", "2025-01-31T12:00:00+00:00"]],
            ghost=None,
            session_time_zone="America/Los_Angeles",
        ),
        case(
            "aware_july_los_angeles",
            [["c1", C, utc(7, 10, "23:30")], ["t1", T, utc(7, 10, "00:30")]]
            + [["c2", C, utc(7, 20, "06:30")], ["t2", T, "2025-07-20T16:30:00-07:00"]]
            + [["early", C, utc(7, 9, "23:30")], ["late", T, utc(7, 21, "00:30")]],
            [["c1", utc(7, 10, "23:45"), 1], ["c1", utc(7, 11, "00:15"), 2]]
            + [["t1", utc(7, 10, "06:30"), 4], ["t1", utc(7, 10, "07:30"), 8]]
            + [["t1", utc(7, 11, "00:00"), 16], ["c2", utc(7, 20, "07:30"), 32]]
            + [["c2", utc(7, 21, "00:30"), 64], ["t2", utc(7, 20, "23:45"), 128]]
            + [["t2", utc(7, 21, "06:30"), 256], ["t1", utc(7, 9, "00:30"), 512]]
            + [["t1", utc(7, 8, "23:30"), 1024], ["c2", utc(7, 19, "00:30"), 2048]]
            + [["c2", utc(7, 18, "23:30"), 4096]],
            DAY,
            **JULY,
            session_time_zone="America/Los_Angeles",
        ),
        case(
            "aware_london_winter_and_summer",
            [["c1", C, utc(3, 28, "00:30")], ["t1", T, utc(3, 29, "23:30")]]
            + [["c2", C, utc(3, 30, "01:30")], ["t2", T, "2025-04-03T00:30:00+01:00"]]
            + [["early", C, utc(3, 27, "23:30")], ["late", T, utc(4, 3, "00:30")]],
            [["c1", utc(3, 28, "23:30"), 1], ["c1", utc(3, 29, "00:30"), 2]]
            + [["t1", utc(3, 29, "23:45"), 4], ["t1", utc(3, 30, "00:30"), 8]]
            + [["c2", utc(3, 30, "23:30"), 16], ["c2", utc(3, 31, "00:30"), 32]]
            + [["t2", utc(4, 2, "23:45"), 64], ["t2", utc(4, 3, "00:15"), 128]]
            + [["c2", utc(3, 29, "00:30"), 256], ["c2", utc(3, 28, "23:30"), 512]]
            + [["t2", utc(4, 1, "00:30"), 1024], ["t2", utc(3, 31, "23:30"), 2048]],
            DAY,
            **SPRING,
            session_time_zone="Europe/London",
        ),
        case("too_few_arms", [["c1", C, 11], ["c2", C, 12], ["t1", T, 5]], BOTH, WEEK),
        case("infinite_value_in_window", PAIR, [*BOTH, ["c1", 13, "inf"]], WEEK),
        case(
            "null_value_in_unrequested_measure",
            PAIR,
            [*BOTH, ["c1", 16, None]],
            {"spend": measure("total", days=3), "fortnight": measure("total", days=14)},
            summarize=["spend"],
        ),
        case("null_value_in_window", PAIR, [["c1", 12, None], ["c1", 13, 1], ["t1", 12, 2]], WEEK),
        case("nan_value_in_window", PAIR, [["c1", 12, "nan"], ["c1", 13, 1], ["t1", 12, 2]], WEEK),
        case(
            "null_value_of_censored_unit",
            [*PAIR, ["late", C, 19]],
            [*BOTH, ["late", 20, None]],
            {"spend": measure("total", days=14)},
        ),
        case(
            "null_value_outside_window",
            PAIR,
            [*BOTH, ["c1", jan(11, "11:00:00"), None], ["c1", jan(14, FIRST), None]]
            + [["never", 12, None]],
            {"spend": measure("total", days=3)},
        ),
        case("null_breakdown_value", SPLIT, BOTH, WEEK, by="country"),
        case("null_by_before_null_value", SPLIT, [*BOTH, ["c1", 13, None]], WEEK, by="country"),
        end_to_end("end_to_end_adjusted_mean", (STRONG_C, STRONG_T), REVENUE | BEFORE, ADJUSTED),
        end_to_end("end_to_end_ratio", (RATIO_C, RATIO_T), REVENUE | ORDERS, RATIO),
    ]
    write("warehouse", SOURCE, TOLERANCE, cases)


if __name__ == "__main__":
    main()
