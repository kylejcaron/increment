"""The bandit figures of docs/guides/assignment.md."""

import numpy as np

import increment as incr
from validation._report import Figure, Measured, average, share, study

GUIDE = "docs/guides/assignment.md"
LIMITS = ("docs/limitations.md",)


@study(
    runs=500,
    seed=6,  # the seed of the first measurement
    figures={
        "said": Figure(GUIDE, "chance of the arm picked, 12 results", "0.65", also=LIMITS),
        "right": Figure(
            GUIDE,
            "the arm picked is the best, 12 results",
            "half of the time",
            also=LIMITS,
            value=0.5,
            rounding=0.005,  # half a unit of the last digit, as in the "0.65" beside it
        ),
    },
)
def picks_with_few_results(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Three arms whose true averages differ little. The spread of 1.5 and the noise of 10
    are not on the page."""
    said = []
    right = 0
    for _ in range(runs):
        truth = rng.normal(10, 1.5, 3)
        results = {}
        for arm, mean in zip("abc", truth, strict=True):
            values = rng.normal(mean, 10, 12)
            results[arm] = {"y": {"n": 12, "mean": values.mean(), "sd": values.std(ddof=1)}}
        chances = incr.assignment.bandit_weights(results, maximize="y").chance_right_pick
        best = max(chances, key=chances.__getitem__)
        said.append(chances[best])
        right += best == "abc"[truth.argmax()]
    return {"said": average(said), "right": share(right, runs)}
