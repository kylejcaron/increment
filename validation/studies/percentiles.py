"""The simulated figures of docs/guides/percentiles.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, share, study

PAGE = "docs/guides/percentiles.md"
LIMITS = "docs/limitations.md"


@study(
    runs=20_000,
    figures={
        "all": Figure(
            PAGE,
            "false alarms at the 0.95 quantile, 500 against 4,500",
            "5.1%",
            tried="No real difference: how often is one reported, higher or lower?",
            right="5%",
            verdict="right",
        ),
        "larger side": Figure(
            PAGE,
            "false alarms reading higher",
            "3.6%",
            also=(LIMITS,),
            tried="No real difference: how often is treatment reported higher?",
            right="2.5%",
            verdict="a little high",
        ),
        "smaller side": Figure(
            PAGE,
            "false alarms reading lower",
            "1.6%",
            also=(LIMITS,),
            tried="No real difference: how often is treatment reported lower?",
            right="2.5%",
            verdict="a little low",
        ),
    },
)
def one_sided_shares(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    # Both arms are one log-normal, so every finding is false. Control is the small arm:
    # with the arms swapped, the two sides swap.
    variant = pl.Series("variant", np.repeat(["control", "treatment"], [500, 4_500]))
    higher = lower = 0
    for _ in range(runs):
        result = incr.analyze(
            pl.DataFrame([variant, pl.Series("latency_ms", rng.lognormal(0.0, 1.0, len(variant)))]),
            arm="variant",
            control="control",
            metrics=[incr.quantile("latency_ms", 0.95)],
        )
        finding = result.to_frame()["finding"].item()
        higher += finding == "higher"
        lower += finding == "lower"
    return {
        "all": share(higher + lower, runs),
        "larger side": share(higher, runs),
        "smaller side": share(lower, runs),
    }


def _at_margin(
    n_control: int,
    n_treatment: int,
    reading: str,
    shown: str,
    verdict: str,
    *,
    limits: bool = False,
) -> Figure:
    users = f"{n_control:,} and {n_treatment:,} users"
    return Figure(
        PAGE,
        f"a guard at its margin, {users}: {reading}",
        shown,
        also=((LIMITS, "As a guardrail"),) if limits else (),
        tried=f"Exactly 5% slower, {users}: how often does the guard {reading}?",
        right="5%",
        verdict=verdict,
    )


@study(
    runs=10_000,
    figures={
        "even": _at_margin(2_500, 2_500, "pass", "4.5%", "a little low"),
        "few treated": _at_margin(49_500, 500, "pass", "6.3%", "a little high", limits=True),
        "few in control": _at_margin(
            500, 4_500, "read worse", "6.1%", "a little high", limits=True
        ),
    },
)
def guard_at_its_margin(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    # Log-normal page loads, and every treated one 5% longer: the truth is the margin.
    guard = incr.quantile("latency_ms", 0.95, role="guardrail", better="lower", margin_lift=0.05)
    cells = {
        "even": (2_500, 2_500, "no_worse"),
        "few treated": (49_500, 500, "no_worse"),
        "few in control": (500, 4_500, "worse"),
    }
    measured = {}
    for cell, (n_control, n_treatment, wrong) in cells.items():
        arm = pl.Series("variant", np.repeat(["control", "treatment"], [n_control, n_treatment]))
        found = 0
        for _ in range(runs):
            values = rng.lognormal(5.5, 0.6, len(arm))
            values[n_control:] *= 1.05
            data = pl.DataFrame([arm, pl.Series("latency_ms", values)])
            result = incr.analyze(data, arm="variant", control="control", metrics=[guard])
            found += result.rows[0].finding == wrong
        measured[cell] = share(found, runs)
    return measured


SECTIONS = (
    Section(
        "Percentiles: when the arms differ in size, how often is an effect reported that "
        "isn't there?",
        "We made up {runs} experiments with no real difference, with long-tailed values such "
        "as page load times. Control had 500 users, treatment 4,500. We compared the 95th "
        "percentiles of the two arms (incr.quantile).",
        (one_sided_shares,),
        "So read the result as one test of any difference. Do not read it as a test of "
        "higher alone, or of lower alone.",
    ),
    Section(
        "Percentiles as guardrails: how often does one give a wrong verdict at its margin?",
        "We made up {runs} experiments of long-tailed page load times for each figure. The "
        "slowest 5% were exactly as much slower as the guard allows, 5%, and the guard was read "
        "at alpha=0.05 (incr.quantile with margin_lift=0.05).",
        (guard_at_its_margin,),
        "With arms of very different size, read a close verdict with care.",
    ),
)
