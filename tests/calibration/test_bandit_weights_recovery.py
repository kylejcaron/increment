"""Does the bandit find the right arm? A seeded simulation of the shipped rule.

Design, fixed before the shipped rule was run
----------------------------------------------
Mechanism
    Each unit gets an arm drawn from the current weights. Its cost is the arm's mean
    cost times a lognormal(-0.5, 1) draw, which has mean 1 and the skew of the first
    user's real costs. It is clean with the arm's true rate. Results arrive 3 units
    late. Cost is known for every finished unit; 60% of units return a quality result.
    Weights are recomputed every 5 units from the results that have arrived.
Goal
    Minimize cost, provided the clean rate is at least 90%. The last two cases have no bar:
    one maximizes the clean rate and one minimizes cost.
Counts
    200 units a run; 100 runs a case (50 with four arms). 40 calls a run. Six cases.
Seeds
    numpy.random.default_rng([7, run]).
Statistic
    Share of units, in a window, that went to the right arm. Each threshold was fixed on a
    prototype before the rule it checks was run. The last case checks that an arm with ten
    results is judged on its own results alone; a prototype of that rule gave 0.724, 0.876,
    0.900, 0.748, 0.900 and 0.911, in the order of CASES.
"""

from collections import deque
from typing import Any

import numpy as np
import pytest

from increment.assignment import bandit_weights

GOAL: dict[str, Any] = {"minimize": "cost", "require": {"clean": {"at_least": 0.9}}}


def _summary(costs, clean_n, clean_s):
    return {
        f"arm{k}": {
            "cost": {
                "n": len(c),
                "mean": float(np.mean(c)) if c else 0.0,
                "sd": float(np.std(c, ddof=1)) if len(c) > 1 else None,
            },
            "clean": {"n": clean_n[k], "successes": clean_s[k]},
        }
        for k, c in enumerate(costs)
    }


def simulate(rates, mean_costs, *, runs, units, every, lag=3, returned=0.6, seed=7, goal=GOAL):
    """picks[run, unit] is the index of the arm each unit got."""
    arms = len(rates)
    picks = np.zeros((runs, units), dtype=int)
    for run in range(runs):
        rng = np.random.default_rng([seed, run])
        costs = [[] for _ in range(arms)]
        clean_n, clean_s = [0] * arms, [0] * arms
        pending = deque()
        share = None
        for unit in range(units):
            if len(pending) > lag:
                k, cost, clean, has_quality = pending.popleft()
                costs[k].append(cost)
                if has_quality:
                    clean_n[k] += 1
                    clean_s[k] += int(clean)
            if unit % every == 0:
                update = bandit_weights(_summary(costs, clean_n, clean_s), **goal)
                share = np.array([arm["weight_bps"] for arm in update["arms"]]) / 10_000
            k = int(rng.choice(arms, p=share))
            picks[run, unit] = k
            pending.append(
                (
                    k,
                    mean_costs[k] * rng.lognormal(-0.5, 1.0),
                    rng.random() < rates[k],
                    rng.random() < returned,
                )
            )
    return picks


# name, true clean rates, mean costs, goal, right arm, runs, window, least share on the right arm
CASES = [
    ("cheap arm clears at 94%", (0.94, 0.97), (0.23, 8.93), GOAL, 0, 100, slice(40, 60), 0.60),
    ("cheap arm misses at 80%", (0.80, 0.97), (0.23, 8.93), GOAL, 1, 100, slice(180, 200), 0.75),
    (
        "no arm clears, so the cleaner one is right",
        (0.65, 0.82),
        (0.23, 8.93),
        GOAL,
        1,
        100,
        slice(180, 200),
        0.80,
    ),
    (
        "four arms, second cheapest is right",
        (0.75, 0.95, 0.96, 0.97),
        (0.23, 4.25, 8.93, 18.0),
        GOAL,
        1,
        50,
        slice(180, 200),
        0.60,
    ),
    (
        "no bar, so the cleaner arm is right",
        (0.85, 0.97),
        (0.23, 8.93),
        {"maximize": "clean"},
        1,
        100,
        slice(180, 200),
        0.80,
    ),
    (
        "two cheap arms beside a dear one",
        (0.97, 0.97, 0.97),
        (0.10, 0.23, 8.93),
        {"minimize": "cost"},
        0,
        100,
        slice(180, 200),
        0.87,
    ),
]


@pytest.mark.slow
@pytest.mark.parameter_recovery
@pytest.mark.parametrize(
    ("rates", "costs", "goal", "right", "runs", "window", "least"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_the_right_arm_gets_most_of_the_work(rates, costs, goal, right, runs, window, least):
    picks = simulate(rates, costs, runs=runs, units=200, every=5, goal=goal)
    assert np.mean(picks[:, window] == right) >= least


def test_a_clean_cheap_arm_gets_most_of_the_work_smoke():
    """Fast twin: 2 runs of 40 units. Seen when the threshold was fixed: 0.65."""
    picks = simulate((0.99, 0.97), (0.23, 8.93), runs=2, units=40, every=10, returned=1.0)
    assert np.mean(picks == 0) >= 0.55
