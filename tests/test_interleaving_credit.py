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


def credit(shown=SHOWN, clicks=CLICKS, **events):
    return incr.interleaving.credit(shown, {"clicks": clicks, **events}, unit="user")


def rows(found):
    return pl.DataFrame(found.to_frame()).sort("user", "ranker").rows()


@pytest.mark.parametrize("library", [lambda table: table, lambda table: table.to_pandas()])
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
    ],
)
def test_logs_that_cannot_be_credited_are_refused_with_what_to_write(ask, code):
    with pytest.raises(incr.IncrementError) as raised:
        ask()
    assert raised.value.code == code and raised.value.route
