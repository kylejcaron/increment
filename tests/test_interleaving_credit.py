"""What a user notices of crediting: who earned each event, and what was credited to nobody."""

import datetime as dt

import polars as pl
import pytest

import increment as incr


def at(minute):
    return dt.datetime(2026, 1, 1, 0, minute)


# Two users saw the same five items under the same request id, with the coins the other way round.
SHOWN = pl.DataFrame(
    {
        "user": ["u1"] * 5 + ["u2"] * 5,
        "request": ["r1"] * 10,
        "item": ["a", "b", "c", "e", "d"] * 2,
        "position": [0, 1, 2, 3, 4] * 2,
        "ranker": [*["current", "new"] * 2, None, *["new", "current"] * 2, None],
        "pair": [0, 0, 1, 1, None] * 2,
    }
)
CLICKS = pl.DataFrame(
    {
        "user": ["u1", "u1", "u1", "u2", "u2", "u2"],
        "request": ["r1", "r1", "r1", "r1", "r1", "r9"],
        "item": ["a", "b", "d", "a", "e", "a"],
        "time": [at(1), at(2), at(3), at(1), at(2), at(3)],
    }
)
# u1 orders a at 5 and 6, then d at 7; u2 orders e at 9, z at 9 (no click) and a at 0 (too early).
ORDERS = pl.DataFrame(
    {
        "user": ["u1", "u1", "u1", "u2", "u2", "u2"],
        "item": ["a", "a", "d", "e", "z", "a"],
        "time": [at(5), at(6), at(7), at(9), at(9), at(0)],
    }
)
# A second list, in which u1 saw a as new's.
SECOND_LIST = SHOWN.head(1).with_columns(
    request=pl.lit("r2"), ranker=pl.lit("new"), pair=pl.lit(None, dtype=pl.Int64)
)


def credit(shown=SHOWN, clicks=CLICKS, *, within=None, **events):
    events = events if clicks is None else {"clicks": clicks, **events}
    return incr.interleaving.credit(shown, events, unit="user", within=within)


def rows(found):
    return pl.DataFrame(found.to_frame()).rows()


def told(found, name):
    """The events credited, on an item of no ranker, in no list, after no click and too late."""
    keys = ("credited", "nobody", "no_list", "no_click", "too_late")
    return tuple(found.counts[name][key] for key in keys)


def as_categories(table):
    return table.with_columns(pl.col("item", *({"ranker"} & {*table.columns})).cast(pl.Categorical))


every_library = pytest.mark.parametrize(
    "library", [pl.DataFrame, pl.DataFrame.to_pandas, pl.DataFrame.to_arrow, as_categories]
)


@every_library
def test_an_event_goes_to_the_ranker_that_placed_its_item_in_that_list(library):
    found = credit(library(SHOWN), library(CLICKS))
    # u1: a is current's, b is new's, d is nobody's. u2: a is new's, e is current's, r9 is no list.
    users = [(user, ranker, 1) for user in ("u1", "u2") for ranker in ("current", "new")]
    assert rows(found) == users
    assert told(found, "clicks") == (4, 1, 1, 0, 0)
    assert (found.users, found.lists_left_out) == (2, 0)
    assert found.first_picks == {"current": 2, "new": 2}  # u1's two pairs, then u2's


def test_whole_number_ids_of_two_sizes_are_the_same_ids():
    ids = pl.col("user", "request", "item").str.slice(-1).str.to_integer(base=16)
    shown, clicks = (table.with_columns(ids) for table in (SHOWN, CLICKS))
    small = clicks.with_columns(pl.col("user", "request", "item").cast(pl.Int32))
    found = credit(shown.to_arrow(), small.to_arrow())
    assert found.counts == credit().counts
    with pytest.raises(incr.InvalidArgument):  # no library joins these two
        credit(shown.to_arrow(), clicks.with_columns(pl.col("item").cast(pl.UInt64)).to_arrow())


def test_a_list_logged_twice_counts_once_and_one_that_contradicts_itself_is_left_out():
    assert rows(credit(pl.concat([SHOWN, SHOWN]))) == rows(credit())
    other = SHOWN.filter(user="u2", item="a").with_columns(ranker=pl.lit("current"))
    found = credit(pl.concat([SHOWN, other]))
    assert (found.users, found.lists_left_out) == (1, 1)
    assert found.first_picks == {"current": 2, "new": 0}
    assert told(found, "clicks") == (2, 1, 3, 0, 0)


def test_a_list_with_two_items_in_one_place_is_left_out():
    found = credit(SHOWN.with_columns(position=pl.when(user="u2").then(0).otherwise("position")))
    assert (found.users, found.lists_left_out) == (1, 1)
    assert found.first_picks == {"current": 2, "new": 0}


def test_a_click_logged_twice_is_two_clicks():
    found = credit(clicks=pl.concat([CLICKS, CLICKS.head(1)]))  # u1's click on a, once more
    assert rows(found)[0] == ("u1", "current", 2)
    assert found.counts["clicks"]["credited"] == 5


def test_a_pair_cut_by_the_end_of_a_page_counts_for_the_item_that_was_shown():
    page = SHOWN.filter(pl.col("position") < 3)  # c stays, e is below the page
    assert credit(page).first_picks == {"current": 2, "new": 2}


def test_rankers_that_always_agree_leave_nothing_to_compare():
    found = credit(SHOWN.with_columns(pl.when(False).then(pl.col("ranker", "pair"))))
    assert (found.users, found.first_picks, rows(found)) == (0, {}, [])
    assert found.counts["clicks"]["nobody"] == 5


ONE = SHOWN.head(1).with_columns(request=pl.lit("r2"), ranker=pl.lit("third"))
TIME = pl.col("time")


@pytest.mark.parametrize(
    ("logs", "code"),
    [
        ({"clicks": CLICKS.with_columns(user=1)}, "conflicting_option"),
        ({"clicks": CLICKS.to_pandas()}, "conflicting_option"),  # two libraries
        (
            {"shown": SHOWN.with_columns(request=1), "clicks": CLICKS.with_columns(request=1.0)},
            "conflicting_option",
        ),
        ({"clicks": CLICKS.drop("item")}, "unknown_column"),
        ({"clicks": None}, "invalid_option"),
        ({"ranker": CLICKS}, "invalid_option"),
        ({"shown": pl.concat([SHOWN, ONE])}, "unsupported"),  # a third ranker
        ({"orders": ORDERS.with_columns(TIME.dt.replace_time_zone("UTC"))}, "conflicting_option"),
        ({"orders": ORDERS.with_columns(TIME.cast(pl.String))}, "invalid_times"),
        ({"within": dt.timedelta(minutes=4)}, "conflicting_option"),
        ({"orders": ORDERS, "within": dt.timedelta(0)}, "invalid_option"),
        ({"clicks": CLICKS.drop("time"), "orders": ORDERS}, "unknown_column"),
        ({"orders": ORDERS.with_columns(TIME.dt.date())}, "conflicting_option"),
        ({"shown": SHOWN.rename({"item": "items"})}, "unknown_column"),
        ({"shown": SHOWN.with_columns(item=pl.col("item").replace("a", None))}, "missing_values"),
        ({"clicks": None, "orders": ORDERS}, "unsupported"),
    ],
)
def test_logs_that_cannot_be_credited_are_refused_with_what_to_write(logs, code):
    with pytest.raises(incr.IncrementError) as raised:
        credit(**logs)
    assert raised.value.code == code and raised.value.route


@every_library
def test_an_order_goes_to_the_ranker_of_the_last_click_on_its_item_before_it(library):
    found = credit(library(SHOWN), library(CLICKS), orders=library(ORDERS))
    # u1's order on a at 5 follows a's click at 1, which was current's; the one at 6 follows no new click.
    assert [orders for *_, orders in rows(found)] == [1, 0, 1, 0]
    assert told(found, "orders") == (2, 1, 0, 3, 0)
    assert found.delays["orders"] == {"hour": 2, "day": 0, "week": 0, "later": 0}


def test_an_order_repeated_in_the_log_is_credited_once_and_the_repeat_is_no_click():
    found = credit(orders=pl.concat([ORDERS, ORDERS.head(1)]))
    assert told(found, "orders") == (2, 1, 0, 4, 0)


@pytest.mark.parametrize(
    ("minute", "orders", "outcomes"),
    [
        (4, [0, 1, 1, 0], (2, 1, 0, 3, 0)),  # the later click, new's, takes u1's order at 5
        (1, [0, 0, 1, 0], (1, 1, 0, 4, 0)),  # two lists at the same time: no click's
    ],
)
def test_an_order_follows_the_last_click_on_its_item_in_any_list(minute, orders, outcomes):
    click = CLICKS.head(1).with_columns(request=pl.lit("r2"), time=at(minute))
    found = credit(pl.concat([SHOWN, SECOND_LIST]), pl.concat([CLICKS, click]), orders=ORDERS)
    assert [count for *_, count in rows(found)] == orders
    assert told(found, "orders") == outcomes


def test_an_order_after_a_click_in_no_shown_list_is_not_passed_to_an_earlier_click():
    late = ORDERS.filter(user="u2", item="a").with_columns(time=at(5))
    # u2 clicked a at 1, as new's, and at 3 in r9, which is no list
    assert told(credit(orders=late), "orders") == (0, 0, 1, 0, 0)


def test_an_order_later_than_the_limit_is_too_late_and_one_at_the_limit_is_credited():
    found = credit(orders=ORDERS, within=dt.timedelta(minutes=4))
    # u1 at 5 is at the limit, 4 after a's click at 1; at 6 and u2's e at 9 are past it.
    assert told(found, "orders") == (1, 1, 0, 2, 2)
    assert "2 more than 4 minutes after their click" in str(found)


def test_the_columns_can_be_named_as_the_log_names_them():
    names = {"user": "who", "request": "page", "item": "thing", "time": "when"}
    shown, *events = (one.rename(names, strict=False) for one in (SHOWN, CLICKS, ORDERS))
    events = dict(zip(("clicks", "orders"), events, strict=True))
    given = {"unit": "who", "request": "page", "item": "thing", "time": "when"}
    found = incr.interleaving.credit(shown, events, **given)
    assert found.to_frame().columns[0] == "who"
    assert rows(found) == rows(credit(orders=ORDERS))


def test_clicks_need_no_time_unless_an_order_is_given():
    assert rows(credit(clicks=CLICKS.drop("time"))) == rows(credit())


@pytest.mark.parametrize("dated", [False, True])
def test_orders_are_told_by_the_time_since_their_click_up_to_the_limit(dated):
    # A date is midnight, so an order on its click's day is at the click's time.
    lags = [dt.timedelta(hours=hours) for hours in (0.5, 24, 72, 192)]
    clicks = SHOWN.head(4).select("user", "request", "item", time=at(0))  # all but d of u1's page
    orders = clicks.select("user", "item", time=pl.Series([at(0) + lag for lag in lags]))
    if dated:
        clicks, orders = (one.with_columns(TIME.dt.date()) for one in (clicks, orders))
    found = credit(clicks=clicks, orders=orders, within=dt.timedelta(days=7))
    assert told(found, "orders") == (3, 0, 0, 0, 1)
    assert found.delays["orders"] == {"hour": 1, "day": 1, "week": 1, "later": 0}
    assert "7 days" in str(found)  # not 10,080 minutes


def test_the_credit_is_what_the_readout_reads():
    found = credit()
    result = incr.analyze(
        found.to_frame(),
        design=incr.Interleaved(first_picks=found.first_picks),
        metrics=[incr.mean("clicks")],
        unit="user",
        arm="ranker",
        control="current",
    )
    assert (result.sample_ratio.finding, result.row(metric="clicks").diff) == ("consistent", 0)
