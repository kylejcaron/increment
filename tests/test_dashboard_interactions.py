"""The Interactions view: a clash names its direction and both effects; a quiet pair says so."""

import numpy as np
import polars as pl
import pytest

import increment as incr
from increment import overlap
from increment.dashboard import interactions

ASKED = {
    "arms": ["checkout", "banner"],
    "controls": ["old", False],
    "metrics": [incr.mean("orders")],
}


def people(means, names=(("old", "new"), (False, True))):
    """Sixty units in each of four groups; `means` maps the two arm bits to the group's mean."""
    rows = []
    for (checkout, banner), mean in means.items():
        wave = (7 * np.arange(60)) % 13 - 6.0
        rows += [
            (names[0][checkout], names[1][banner], float(mean + wave[i] / 4)) for i in range(60)
        ]
    return pl.DataFrame(rows, schema=["checkout", "banner", "orders"], orient="row")


def scanned(*table):
    return overlap.scan(people(*table), **ASKED, experiment="checkout")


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


@pytest.mark.parametrize(
    ("compare", "asked"),
    [
        (overlap.analyze, {}),
        (overlap.scan, {}),  # of all pairs, among them those of other experiments
        (overlap.scan, {"experiment": "banner"}),
    ],
)
def test_a_page_takes_only_a_scan_of_its_own_experiment(compare, asked):
    table = people({(0, 0): 10, (1, 0): 12, (0, 1): 12, (1, 1): 8})
    spec = incr.Spec(arm="checkout", control="old", metrics=[incr.mean("orders")])
    other = compare(table, **ASKED, **asked)
    for given in ((table, spec), (incr.analyze(table, spec),)):
        with pytest.raises(incr.IncrementError) as refused:
            incr.dashboard.html(*given, interactions=other)
        assert refused.value.field == "interactions"
        assert "scan(..., experiment='" in refused.value.route
    page = incr.dashboard.html(table, spec, interactions=clash())
    assert "Possible interaction" in page


def test_a_hostile_experiment_name_puts_no_tag_in_the_page():
    hostile = ("old", "<script>alert(1)</script>")
    page = str(
        interactions.tab(
            scanned({(0, 0): 10, (1, 0): 12, (0, 1): 12, (1, 1): 8}, (hostile, (False, True)))
        )
    )
    assert "<script" not in page.lower()
