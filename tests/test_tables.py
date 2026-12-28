"""How an answer is shown: the same words as text at a prompt and as a table in a notebook."""

import re
from html import unescape

import numpy as np
import polars as pl
import pytest

import increment as incr

RNG = np.random.default_rng(3)
N = 1200
TREATED, SPENT = RNG.random(N) < 0.5, RNG.gamma(2.0, 10.0, N)
UNITS = pl.DataFrame(
    {
        "user": np.arange(N),
        "arm": np.where(TREATED, "new", "old"),
        "banner": np.where(RNG.random(N) < 0.5, "on", "off"),
        "country": RNG.choice(["<eu>", "us", "apac"], N),
        "past": SPENT,
        "y": SPENT + TREATED * SPENT / 5.0 + RNG.normal(0.0, 3.0, N),
        "won": RNG.random(N) < 0.3 + 0.1 * TREATED,
    }
)
HALVES = incr.Randomized(allocation={"old": 0.5, "new": 0.5})
MEAN = incr.mean("y", better="higher")
SPEC = incr.Spec(unit="user", arm="arm", control="old", metrics=[MEAN], design=HALVES)
CHOSEN = incr.Observational(adjust=["past"], method="iptw")


def by_country():
    return incr.analyze(UNITS, SPEC, by="country")


ANSWERS = {
    "analyze": lambda: incr.analyze(UNITS, SPEC),
    "health": lambda: incr.health.check(UNITS, SPEC, by="country"),
    "heterogeneity.test": lambda: incr.heterogeneity.test(by_country()),
    "heterogeneity.rollout": lambda: incr.heterogeneity.rollout(by_country(), cost_diff=0.1),
    "targeting.fit": lambda: incr.targeting.fit(UNITS, SPEC, vary_by=["past"]),
    "targeting.validate": lambda: incr.targeting.validate(UNITS, SPEC, vary_by=["past"]),
    "targeting.rule": lambda: incr.targeting.rule(
        UNITS, SPEC, vary_by=["past"], fraction=[0.3, 0.5]
    ),
    "sitewide": lambda: incr.sitewide.impact(UNITS, SPEC, site_total=1e6),
    "overlap": lambda: incr.overlap.analyze(
        UNITS, arms=["arm", "banner"], controls=["old", "off"], metrics=[MEAN]
    ),
    "sensitivity": lambda: incr.observational.sensitivity(
        incr.analyze(
            UNITS, arm="arm", control="old", metrics=[incr.conversion("won")], design=CHOSEN
        )
    ),
}


@pytest.mark.parametrize("name", ANSWERS)
def test_a_notebook_shows_the_words_of_the_print_in_a_table(name):
    """No word is lost on the way, and none of the data is taken for markup."""
    answer = ANSWERS[name]()
    page = answer._repr_html_()
    assert page.count("<table>") == page.count("</table>") >= 1 and "<eu>" not in page
    assert unescape(re.sub(r"<[^>]*>", " ", page)).split() == repr(answer).split()


def test_a_posterior_is_a_table_in_a_notebook():
    metric = incr.mean("y", better="higher", prior=incr.bayes.Normal(0, 0.05))
    result = incr.analyze(UNITS, arm="arm", control="old", metrics=[metric])
    found = incr.bayes.posterior(result, metric="y")
    page = found._repr_html_()
    assert "<table>" in page and f"{found.quantile(0.5):.4g}" in page
