"""The simulated figures of docs/validation.md: a number and a category adjusted together."""

import warnings

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, share, study

PAGE = "docs/validation.md"
LIFT = 0.5
ALPHA = 0.05
LEVELS = np.array(["a", "b", "c"])
CHANCES = [0.5, 0.3, 0.2]
EFFECTS = np.array([0.0, 1.5, -1.0])  # what each category does to the outcome
# x and the noise have mean 0, so control's true mean is 10 + 0.3 * 1.5 - 0.2 * 1 = 10.25.
CONTROL_MEAN = 10 + float(np.dot(CHANCES, EFFECTS))
TRUE_LIFT = LIFT / CONTROL_MEAN  # the lift interval is relative to control
SIZES = (50, 500)  # users per arm
NOISES = ("normal", "lognormal")


def _noise(rng: np.random.Generator, n: int, kind: str) -> np.ndarray:
    """Normal with sd 2, or log-normal with sigma 1 less its mean: skewed, and mean 0."""
    if kind == "normal":
        return rng.normal(0.0, 2.0, n)
    return rng.lognormal(0.0, 1.0, n) - np.exp(0.5)


def _experiment(rng: np.random.Generator, size: int, kind: str, lift: float) -> pl.DataFrame:
    n = 2 * size
    treated = np.repeat([False, True], size)
    x = rng.normal(size=n)
    group = rng.choice(len(LEVELS), size=n, p=CHANCES)
    y = 10 + 2 * x + EFFECTS[group] + _noise(rng, n, kind) + lift * treated
    return pl.DataFrame(
        {
            "arm": np.where(treated, "treatment", "control"),
            "x": x,
            "g": LEVELS[group],
            "y": y,
        }
    )


def _shown(
    rng: np.random.Generator, runs: int, size: int, kind: str, lift: float
) -> list[tuple[float, float, float]]:
    """Lift lower, lift upper and p-value of each experiment whose row shows them."""
    shown = []
    for _ in range(runs):
        [row] = incr.analyze(
            _experiment(rng, size, kind, lift),
            arm="arm",
            control="control",
            metrics=[incr.mean("y", covariate=["x", "g"])],
        ).rows
        if row.lift_lower is None or row.lift_upper is None or row.p_value is None:
            continue
        shown.append((row.lift_lower, row.lift_upper, row.p_value))
    return shown


def _withheld(label: str, count: int, runs: int) -> None:
    if count:
        warnings.warn(f"{label}: {count} of {runs} rows withheld, no interval", stacklevel=3)


@study(
    runs=4_000,
    figures={
        "50 normal held": Figure(
            PAGE,
            "lift interval holds the lift, where there is an interval, 50 per arm, normal noise",
            "95.2%",
            tried="50 users per arm, bell-shaped noise: does the interval hold the true effect?",
            right="95%",
            verdict="right",
        ),
        "50 normal alarms": Figure(
            PAGE,
            "false alarms, no lift, 50 per arm, normal noise",
            "4.3%",
            tried="50 users per arm, bell-shaped noise, no effect: how often is one reported?",
            right="5%",
            verdict="about right",
        ),
        "50 lognormal held": Figure(
            PAGE,
            "lift interval holds the lift, where there is an interval, 50 per arm, skewed noise",
            "95.6%",
            tried="50 users per arm, skewed noise: does the interval hold the true effect?",
            right="95%",
            verdict="right",
        ),
        "50 lognormal alarms": Figure(
            PAGE,
            "false alarms, no lift, 50 per arm, skewed noise",
            "4.3% and 5.0% with 50",
            value=0.05,
            rounding=0.0005,
            tried="50 users per arm, skewed noise, no effect: how often is one reported?",
            right="5%",
            verdict="right",
        ),
        "500 normal held": Figure(
            PAGE,
            "lift interval holds the lift, where there is an interval, 500 per arm, normal noise",
            "94.9%",
            tried="500 users per arm, bell-shaped noise: does the interval hold the true effect?",
            right="95%",
            verdict="right",
        ),
        "500 normal alarms": Figure(
            PAGE,
            "false alarms, no lift, 500 per arm, normal noise",
            "5.3%",
            tried="500 users per arm, bell-shaped noise, no effect: how often is one reported?",
            right="5%",
            verdict="about right",
        ),
        "500 lognormal held": Figure(
            PAGE,
            "lift interval holds the lift, where there is an interval, 500 per arm, skewed noise",
            "95.1%",
            tried="500 users per arm, skewed noise: does the interval hold the true effect?",
            right="95%",
            verdict="right",
        ),
        "500 lognormal alarms": Figure(
            PAGE,
            "false alarms, no lift, 500 per arm, skewed noise",
            "5.3% and 5.0% with 500",
            value=0.05,
            rounding=0.0005,
            tried="500 users per arm, skewed noise, no effect: how often is one reported?",
            right="5%",
            verdict="right",
        ),
    },
)
def mixed_adjustment(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    result: dict[str, Measured] = {}
    for size in SIZES:
        for kind in NOISES:
            label = f"{size} {kind}"
            lifted = _shown(rng, runs, size, kind, LIFT)
            held = sum(low <= TRUE_LIFT <= high for low, high, _ in lifted)
            _withheld(f"{label} held", runs - len(lifted), runs)
            result[f"{label} held"] = share(held, len(lifted))
            unlifted = _shown(rng, runs, size, kind, 0.0)
            alarms = sum(p < ALPHA for _, _, p in unlifted)
            _withheld(f"{label} alarms", runs - len(unlifted), runs)
            result[f"{label} alarms"] = share(alarms, len(unlifted))
    return result


SECTIONS = (
    Section(
        "Mixed covariates: is a result right when a number and a category are adjusted for?",
        "We made up {runs} experiments per row, with equal arms, where a number and a "
        "category with three values, both known beforehand, move the outcome. Each was "
        "adjusted for both (covariate=).",
        (mixed_adjustment,),
        '"About right": 4,000 experiments can miss by this much through luck alone.',
    ),
)
