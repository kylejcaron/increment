"""The simulated figures of docs/guides/not-randomized.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, share, study

PAGE = "docs/guides/not-randomized.md"
LIMITS = "docs/limitations.md"
EFFECT = 1.0  # a person's effect is 1 + x, and x averages 0


def _coverage(method: str, tables: list[pl.DataFrame]) -> Measured:
    """How often the interval holds the average effect, among the tables that get one."""
    design = incr.Observational(adjust=["x"], method=method)
    metrics = [incr.mean("y")]
    held = answered = 0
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
        held += row.diff_lower <= EFFECT <= row.diff_upper
        answered += 1
    return share(held, answered)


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
            near="at 200 people",
            also=((LIMITS, "not randomized"),),
        ),
        "aipw": Figure(
            PAGE, "coverage where there is an interval, aipw, 200", "95%", near="holds 95% at 200"
        ),
    },
)
def two_hundred_people(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    tables = _tables(200, runs, rng)
    return {
        "weighted": _coverage("iptw", tables),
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
        )
    },
)
def thousand_people(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"weighted": _coverage("iptw", _tables(1_000, runs, rng))}
