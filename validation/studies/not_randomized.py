"""The simulated figures of docs/guides/not-randomized.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, held, study

PAGE = "docs/guides/not-randomized.md"
LIMITS = "docs/limitations.md"
LATER = "docs/development/later.md"
EFFECT = 1.0  # a person's effect is 1 + x, and x averages 0


def _coverage(method: str, tables: list[pl.DataFrame]) -> Measured:
    """How often the interval holds the average effect, among the tables that get one."""
    design = incr.Observational(adjust=["x"], method=method)
    metrics = [incr.mean("y")]
    rows = []
    for data in tables:
        try:
            result = incr.analyze(
                data, arm="arm", control="control", unit="id", metrics=metrics, design=design
            )
        except incr.IncrementError as error:
            if error.code != "no_overlap":  # a user with these people gets no interval
                raise
            continue
        row = result.row()
        assert row.diff_lower is not None and row.diff_upper is not None  # both arms hold people
        rows.append(row)
    return held(rows, "diff", EFFECT)


def _tables(people: int, runs: int, rng: np.random.Generator) -> list[pl.DataFrame]:
    """Who opts in depends clearly on `x`, which also raises the outcome and the effect."""
    tables = []
    for _ in range(runs):
        x = rng.standard_normal(people)
        opted_in = rng.random(people) < 1 / (1 + np.exp(-x))
        tables.append(
            pl.DataFrame(
                {
                    "id": np.arange(people),
                    "arm": np.where(opted_in, "opted_in", "control"),
                    "x": x,
                    "y": 10 + 2 * x + opted_in * (EFFECT + x) + rng.standard_normal(people),
                }
            )
        )
    return tables


@study(
    runs=4_000,
    figures={
        "weighted": Figure(
            PAGE,
            "coverage where there is an interval, default, 200 people",
            "92%",
            tried="200 people, default method: how often does the interval hold the true effect?",
            right="95%",
            verdict="a little low",
            near="at 200 people",
            also=((LIMITS, "not randomized"),),
        ),
        "aipw": Figure(
            PAGE,
            "coverage where there is an interval, aipw, 200",
            "95%",
            near="holds 95% at 200",
            tried='200 people, method="aipw": how often does the interval hold the true effect?',
            right="95%",
            verdict="right",
        ),
        "later 200": Figure(
            LATER,
            "coverage where there is an interval, default, 200 people",
            "91.8%",
            near="covers 91.8% at 200 units",
        ),
    },
)
def two_hundred_people(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    tables = _tables(200, runs, rng)
    weighted = _coverage("iptw", tables)
    return {
        "weighted": weighted,
        "later 200": weighted,
        "aipw": _coverage("aipw", tables),
    }


@study(
    runs=4_000,
    figures={
        "weighted": Figure(
            PAGE,
            "coverage where there is an interval, default, 1,000 people",
            "93%",
            near="93% at 1,000",
            tried="1,000 people, default method: how often does the interval hold the true effect?",
            right="95%",
            verdict="a little low",
        ),
        "later 1,000": Figure(
            LATER,
            "coverage where there is an interval, default, 1,000 people",
            "93.2%",
            near="93.2% at 1,000 under",
        ),
    },
)
def thousand_people(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    weighted = _coverage("iptw", _tables(1_000, runs, rng))
    return {"weighted": weighted, "later 1,000": weighted}


SECTIONS = (
    Section(
        "Not randomized: when people chose for themselves, can the interval be trusted?",
        "Who opted in depended clearly on one trait that also raised the outcome and the "
        "effect. We made up {runs} experiments of each size and told the analysis about that "
        "trait. The few it refused, because some users were almost sure to choose one side, "
        "are left out.",
        (two_hundred_people, thousand_people),
        'Way out: method="aipw", which held at 200 people. All of this assumes you named '
        "every reason for the choice.",
    ),
)
