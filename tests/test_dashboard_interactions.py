"""The Interactions view: a clash names its direction and both effects; a quiet pair says so."""

import numpy as np
import polars as pl

import increment as incr
from increment import overlap
from increment.dashboard import interactions


def scanned(means, *, names=(("old", "new"), (False, True))):
    """Sixty units in each of four groups; `means` maps the two arm bits to the group's mean."""
    rows = []
    for (checkout, banner), mean in means.items():
        wave = (7 * np.arange(60)) % 13 - 6.0
        rows += [
            (names[0][checkout], names[1][banner], float(mean + wave[i] / 4)) for i in range(60)
        ]
    table = pl.DataFrame(rows, schema=["checkout", "banner", "orders"], orient="row")
    return overlap.scan(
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


def test_a_hostile_experiment_name_puts_no_tag_in_the_page():
    hostile = ("old", "<script>alert(1)</script>")
    page = str(
        interactions.tab(
            scanned({(0, 0): 10, (1, 0): 12, (0, 1): 12, (1, 1): 8}, names=(hostile, (False, True)))
        )
    )
    assert "<script" not in page.lower()
