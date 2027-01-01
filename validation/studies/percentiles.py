"""The simulated figures of docs/guides/percentiles.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, share, study

PAGE = "docs/guides/percentiles.md"
LIMITS = "docs/limitations.md"


@study(
    runs=20_000,
    figures={
        "all": Figure(PAGE, "false alarms at the 0.95 quantile, 500 against 4,500", "5.1%"),
        "larger side": Figure(PAGE, "false alarms reading higher", "3.6%", also=(LIMITS,)),
        "smaller side": Figure(PAGE, "false alarms reading lower", "1.6%", also=(LIMITS,)),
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
