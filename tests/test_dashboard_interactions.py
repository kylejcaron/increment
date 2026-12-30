"""The Interactions view: a clash names its direction and both effects; a quiet pair says so."""

import numpy as np
import polars as pl
import pytest

import increment as incr
from increment import overlap
from increment.dashboard import interactions


def scanned(means, *, names=(("old", "new"), (False, True)), compare=overlap.scan):
    """Sixty units in each of four groups; `means` maps the two arm bits to the group's mean."""
    rows = []
    for (checkout, banner), mean in means.items():
        wave = (7 * np.arange(60)) % 13 - 6.0
        rows += [
            (names[0][checkout], names[1][banner], float(mean + wave[i] / 4)) for i in range(60)
        ]
    table = pl.DataFrame(rows, schema=["checkout", "banner", "orders"], orient="row")
    return compare(
        table, arms=["checkout", "banner"], controls=["old", False], metrics=[incr.mean("orders")]
    )


def clash():
    # checkout adds 2 with the banner off and takes 4 away with it on: the effects differ by 6.
    return scanned({(0, 0): 10, (1, 0): 12, (0, 1): 12, (1, 1): 8})


def quiet():
    return scanned({(0, 0): 10, (1, 0): 12, (0, 1): 11, (1, 1): 13})


def test_a_clash_names_its_direction_and_both_effects():
    page = str(interactions.tab(clash()))
    assert "Lower with banner on" in page
    assert "checkout with banner off" in page
    assert "checkout with banner on" in page
    assert "+20.1%" in page and "−33.4%" in page and "−53.5\u00a0pp" in page


def test_a_quiet_pair_says_none_detected():
    page = str(interactions.tab(quiet()))
    assert "None detected" in page
    assert "Lower with" not in page and "Higher with" not in page


def test_the_page_says_which_comparison_it_takes():
    together = scanned({(0, 0): 10, (1, 0): 12, (0, 1): 11, (1, 1): 13}, compare=overlap.analyze)
    table = pl.DataFrame({"arm": ["a", "b"] * 4, "x": [1.0, 2, 3, 4, 5, 6, 7, 9]})
    result = incr.analyze(table, arm="arm", control="a", metrics=[incr.mean("x")])
    with pytest.raises(incr.IncrementError) as refused:
        incr.dashboard.html(result, interactions=together)
    assert "incr.overlap.scan" in refused.value.route


def test_a_hostile_experiment_name_puts_no_tag_in_the_page():
    hostile = ("old", "<script>alert(1)</script>")
    page = str(
        interactions.tab(
            scanned({(0, 0): 10, (1, 0): 12, (0, 1): 12, (1, 1): 8}, names=(hostile, (False, True)))
        )
    )
    assert "<script" not in page.lower()
