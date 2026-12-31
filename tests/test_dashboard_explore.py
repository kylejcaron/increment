"""The Explore tab: what it opens on, that every block can be reached, and what it says of segments."""

import polars as pl
import pytest

import increment as incr

from .dashboard_support import Reader, panel, read, spec, table


def test_every_interval_by_segment_lies_whole_on_the_axis():
    # One segment of eight is far noisier than the rest; a cut bar would fade out at its end.
    segment = pl.col("id") // 4 % 8
    noisy = pl.when((segment == 0) & (pl.col("id") % 5 == 0)).then(pl.col("spend") * 9)
    data = table().with_columns(country=segment.cast(pl.String), spend=noisy.otherwise("spend"))
    page = incr.dashboard.html(data, spec(), by="country")
    assert page.count('role="img" aria-label') >= 9
    assert "linearGradient" not in page


def uneven() -> pl.DataFrame:
    """Spend rises by ten in one country and by nothing in the other."""
    rises = (pl.col("arm") == "new") & (pl.col("country") == "us")
    return table(new=1.0).with_columns(spend=pl.col("spend") + pl.when(rises).then(10).otherwise(0))


def test_a_metric_whose_effect_differs_by_segment_says_so_after_the_whole():
    said = read(uneven(), spec(), by="country").held["explore"]
    found = ["Spend", "Differs by country", "Whole experiment", "eu", "us", "Refunded"]
    at = [said.index(one) for one in found]
    assert at == sorted(at)
    assert said.count("Differs by") == 1


def test_every_state_a_block_waits_for_has_a_control():
    frame, plan = panel()
    page = read(frame, plan, by=["country", "refunded"])
    waits = {word for _, given in page.tags for word in given.get("data-when", "").split()}
    controls = {given["data-set"] for _, given in page.tags if "data-set" in given}
    assert {"tab:report", "view:series", "by:1", "slice:1", "cadence:daily"} <= waits
    assert waits <= controls | {"days:all", "days:completed"}  # these two share a box to tick


def test_the_page_opens_on_the_first_column_of_the_first_view():
    frame, plan = panel()
    made = incr.dashboard.html(frame, plan, by=["country", "refunded"], trend="daily")
    waiting = [given for _, given in Reader(made).tags if "data-when" in given]
    opened = {given["data-when"] for given in waiting if "hidden" not in given}
    assert {"tab:readout", "view:overview", "by:0"} <= opened
    assert not {"tab:explore", "view:series", "by:1"} & opened
    assert "slice:all mode:relative cadence:daily" in opened  # the only trend there is


@pytest.mark.parametrize(
    ("rule", "said"),
    [
        (
            {"segment_correction": "bonferroni"},
            "97.5% intervals · corrected for the number of segments",
        ),
        ({"segment_fdr": 0.07}, "false discoveries held to 7%"),
        (
            {"segment_correction": "none"},
            "95% intervals · not corrected for the number of segments",
        ),
    ],
)
def test_the_segment_card_says_how_its_intervals_allow_for_many_segments(rule, said):
    one = spec(metrics=[incr.mean("spend", role="primary", better="higher")], **rule)
    assert said in read(table(), one, by="country").held["explore"]
