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
        "ranker": [
            "current",
            "new",
            "current",
            "new",
            None,
            "new",
            "current",
            "new",
            "current",
            None,
        ],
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
    options = {} if within is None else {"within": within}
    return incr.interleaving.credit(shown, {"clicks": clicks, **events}, unit="user", **options)


def rows(found):
    return pl.DataFrame(found.to_frame()).sort("user", "ranker").rows()


def as_categories(table):
    return table.with_columns(pl.col("item", *({"ranker"} & {*table.columns})).cast(pl.Categorical))


@pytest.mark.parametrize(
    "library",
    [
        lambda table: table,
        lambda table: table.to_pandas(),
        lambda table: table.to_arrow(),
        as_categories,
    ],
)
def test_an_event_goes_to_the_ranker_that_placed_its_item_in_that_list(library):
    found = credit(library(SHOWN), library(CLICKS))
    # u1: a is current's, b is new's, d is nobody's. u2: a is new's, e is current's, r9 is no list.
    assert rows(found) == [
        ("u1", "current", 1),
        ("u1", "new", 1),
        ("u2", "current", 1),
        ("u2", "new", 1),
    ]
    assert found.counts["clicks"] == {
        "credited": 4,
        "nobody": 1,
        "no_list": 1,
        "no_click": 0,
        "too_late": 0,
    }
    assert (found.users, found.lists_left_out) == (2, 0)
    assert found.first_picks == {"current": 2, "new": 2}  # u1's two pairs, then u2's


def test_a_list_logged_twice_counts_once_and_one_that_contradicts_itself_is_left_out():
    assert rows(credit(pl.concat([SHOWN, SHOWN]))) == rows(credit())
    torn = pl.concat(
        [
            SHOWN,
            SHOWN.filter((pl.col("user") == "u2") & (pl.col("item") == "a")).with_columns(
                ranker=pl.lit("current")
            ),
        ]
    )
    found = credit(torn)
    assert (found.users, found.lists_left_out) == (1, 1)
    assert found.first_picks == {"current": 2, "new": 0}
    assert found.counts["clicks"] == {
        "credited": 2,
        "nobody": 1,
        "no_list": 3,
        "no_click": 0,
        "too_late": 0,
    }


def test_a_list_with_two_items_in_one_place_is_left_out():
    found = credit(SHOWN.with_columns(position=pl.when(user="u2").then(0).otherwise("position")))
    assert (found.users, found.lists_left_out, found.first_picks) == (
        1,
        1,
        {"current": 2, "new": 0},
    )


def test_a_click_logged_twice_is_two_clicks():
    found = credit(clicks=pl.concat([CLICKS, CLICKS.head(1)]))  # u1's click on a, once more
    assert rows(found)[0] == ("u1", "current", 2)
    assert found.counts["clicks"]["credited"] == 5


def test_a_pair_cut_by_the_end_of_a_page_counts_for_the_item_that_was_shown():
    page = SHOWN.filter(pl.col("position") < 3)  # c stays, e is below the page
    assert credit(page).first_picks == {"current": 2, "new": 2}


def test_rankers_that_always_agree_leave_nothing_to_compare():
    agree = SHOWN.with_columns(
        ranker=pl.lit(None, dtype=pl.String), pair=pl.lit(None, dtype=pl.Int64)
    )
    found = credit(agree)
    assert (found.users, found.first_picks, rows(found)) == (0, {}, [])
    assert found.counts["clicks"]["nobody"] == 5


@pytest.mark.parametrize(
    ("ask", "code"),
    [
        (
            lambda: credit(
                clicks=CLICKS.with_columns(user=pl.col("user").str.slice(1).cast(pl.Int64))
            ),
            "conflicting_option",
        ),
        (lambda: credit(clicks=CLICKS.to_pandas()), "conflicting_option"),  # two libraries
        (
            lambda: credit(
                SHOWN.with_columns(request=pl.lit(1)), CLICKS.with_columns(request=pl.lit(1.0))
            ),
            "conflicting_option",
        ),
        (lambda: credit(clicks=CLICKS.drop("item")), "unknown_column"),
        (lambda: incr.interleaving.credit(SHOWN, {}, unit="user"), "invalid_option"),
        (lambda: credit(ranker=CLICKS), "invalid_option"),
        (
            lambda: credit(
                pl.concat(
                    [
                        SHOWN,
                        SHOWN.head(1).with_columns(request=pl.lit("r2"), ranker=pl.lit("third")),
                    ]
                )
            ),
            "unsupported",
        ),
        (
            lambda: credit(
                orders=ORDERS.with_columns(time=pl.col("time").dt.replace_time_zone("UTC"))
            ),
            "conflicting_option",
        ),
        (
            lambda: credit(orders=ORDERS.with_columns(time=pl.col("time").cast(pl.String))),
            "invalid_times",
        ),
        (lambda: credit(within=dt.timedelta(minutes=4)), "conflicting_option"),
        (lambda: credit(orders=ORDERS, within=dt.timedelta(0)), "invalid_option"),
        (lambda: credit(clicks=CLICKS.drop("time"), orders=ORDERS), "unknown_column"),
        (
            lambda: credit(orders=ORDERS.with_columns(time=pl.col("time").dt.date())),
            "conflicting_option",
        ),
        (lambda: credit(SHOWN.rename({"item": "items"})), "unknown_column"),
        (
            lambda: credit(
                SHOWN.with_columns(
                    item=pl.when(pl.col("position") == 0).then(None).otherwise(pl.col("item"))
                )
            ),
            "missing_values",
        ),
        (lambda: incr.interleaving.credit(SHOWN, {"orders": ORDERS}, unit="user"), "unsupported"),
    ],
)
def test_logs_that_cannot_be_credited_are_refused_with_what_to_write(ask, code):
    with pytest.raises(incr.IncrementError) as raised:
        ask()
    assert raised.value.code == code and raised.value.route


def test_an_order_goes_to_the_ranker_of_the_last_click_on_its_item_before_it():
    found = credit(orders=ORDERS)
    # u1's order on a at 5 follows a's click at 1, which was current's; the one at 6 follows no new click.
    assert rows(found) == [
        ("u1", "current", 1, 1),
        ("u1", "new", 1, 0),
        ("u2", "current", 1, 1),
        ("u2", "new", 1, 0),
    ]
    assert found.counts["orders"] == {
        "credited": 2,
        "nobody": 1,
        "no_list": 0,
        "no_click": 3,
        "too_late": 0,
    }
    assert found.delays["orders"] == {"hour": 2, "day": 0, "week": 0, "later": 0}


def test_an_order_repeated_in_the_log_is_credited_once_and_the_repeat_is_no_click():
    found = credit(orders=pl.concat([ORDERS, ORDERS.head(1)]))
    assert found.counts["orders"] == {
        "credited": 2,
        "nobody": 1,
        "no_list": 0,
        "no_click": 4,
        "too_late": 0,
    }


def test_a_later_click_on_the_item_in_another_list_takes_the_order_from_the_earlier_one():
    click = pl.DataFrame({"user": ["u1"], "request": ["r2"], "item": ["a"], "time": [at(4)]})
    found = credit(
        shown=pl.concat([SHOWN, SECOND_LIST]),
        clicks=pl.concat([CLICKS, click]),
        orders=ORDERS,
    )
    # u1's order at 5 follows the click at 4, which was new's; the one at 6 is no click's.
    assert rows(found) == [
        ("u1", "current", 1, 0),
        ("u1", "new", 2, 1),
        ("u2", "current", 1, 1),
        ("u2", "new", 1, 0),
    ]


def test_an_order_behind_two_lists_clicked_at_the_same_time_is_no_click():
    tie = pl.DataFrame({"user": ["u1"], "request": ["r2"], "item": ["a"], "time": [at(1)]})
    found = credit(
        shown=pl.concat([SHOWN, SECOND_LIST]),
        clicks=pl.concat([CLICKS, tie]),
        orders=ORDERS,
    )
    assert found.counts["orders"] == {
        "credited": 1,
        "nobody": 1,
        "no_list": 0,
        "no_click": 4,
        "too_late": 0,
    }


def test_an_order_after_a_click_in_no_shown_list_is_not_passed_to_an_earlier_click():
    late = ORDERS.filter(user="u2", item="a").with_columns(time=pl.lit(at(5)))
    found = credit(orders=late)  # u2 clicked a at 1, as new's, and at 3 in r9, which is no list
    assert (found.counts["orders"]["credited"], found.counts["orders"]["no_list"]) == (0, 1)


def test_an_order_later_than_the_limit_is_too_late_and_one_at_the_limit_is_credited():
    found = credit(orders=ORDERS, within=dt.timedelta(minutes=4))
    # u1 at 5 is at the limit, 4 after a's click at 1; at 6 and u2's e at 9 are past it.
    assert found.counts["orders"] == {
        "credited": 1,
        "nobody": 1,
        "no_list": 0,
        "no_click": 2,
        "too_late": 2,
    }
    assert "2 more than 4 minutes after their click" in str(found)


def test_the_columns_can_be_named_as_the_log_names_them():
    names = {"user": "who", "request": "page", "item": "thing", "time": "when"}
    shown, clicks, orders = (
        table.rename({old: new for old, new in names.items() if old in table.columns})
        for table in (SHOWN, CLICKS, ORDERS)
    )
    found = incr.interleaving.credit(
        shown,
        {"clicks": clicks, "orders": orders},
        unit="who",
        request="page",
        item="thing",
        time="when",
    )
    assert pl.DataFrame(found.to_frame()).sort("who", "ranker").rows() == rows(
        credit(orders=ORDERS)
    )


def test_clicks_need_no_time_unless_an_order_is_given():
    assert rows(credit(clicks=CLICKS.drop("time"))) == rows(credit())


@pytest.mark.parametrize("dated", [False, True])
def test_orders_are_told_by_the_time_since_their_click_up_to_the_limit(dated):
    # A date is midnight, so an order on its click's day is at the click's time.
    lags = [
        dt.timedelta(minutes=30),
        dt.timedelta(hours=5),
        dt.timedelta(days=3),
        dt.timedelta(days=8),
    ]
    if dated:
        lags = [dt.timedelta(0), dt.timedelta(days=1), dt.timedelta(days=3), dt.timedelta(days=8)]
    items = ["a", "b", "c", "e"]  # the four items of u1's page in SHOWN
    clicks = pl.DataFrame(
        {"user": ["u1"] * 4, "request": ["r1"] * 4, "item": items, "time": [at(0)] * 4}
    )
    orders = pl.DataFrame(
        {"user": ["u1"] * 4, "item": items, "time": [at(0) + lag for lag in lags]}
    )
    if dated:
        clicks, orders = (t.with_columns(time=pl.col("time").dt.date()) for t in (clicks, orders))
    found = incr.interleaving.credit(
        SHOWN.filter(pl.col("user") == "u1"),
        {"clicks": clicks, "orders": orders},
        unit="user",
        within=dt.timedelta(days=7),
    )
    orders = found.counts["orders"]
    assert (orders["credited"], orders["too_late"]) == (3, 1)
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
