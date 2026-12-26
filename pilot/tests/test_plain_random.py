"""A seeded batch of random plain comparisons: today's package against the implementation.

One recipe writes each analysis in today's vocabulary. It runs on today's package and, through the
stand-ins, on the implementation, and both outputs are compared by the rules of the saved
reference, a refusal wherever today refuses included. ``INCR_RANDOM_CASES`` sets the batch size.
"""

import os
import random
import statistics

import polars as pl
import pytest

from . import compare_support as shared
from .plain_support import UNIT
from .today_support import OVERALL, Ran

CASES = int(os.environ.get("INCR_RANDOM_CASES", "30"))
BACKENDS = {
    "polars": lambda frame: frame,
    "pandas": pl.DataFrame.to_pandas,
    "pyarrow": pl.DataFrame.to_arrow,
}
# One in three inputs gets one fault, which today refuses. Never two: which is told first is free.
FAULTS = (
    *(
        "a primary against the side",
        "a margin without a direction",
        "a one-sided level of 0.6",
    ),
    *(
        "a null value",
        "a null arm",
        "a repeated unit",
        "an undeclared arm",
        "exact over clusters",
    ),
)
FLOATS = dict.fromkeys(("revenue", "orders", "converted"), pl.Float64)


def _units(rng, arms, *, clustered):
    """One row per unit; an arm may be tiny, constant, below zero or without a conversion."""
    dense = not clustered and rng.random() < 0.06
    size = 5_000 if dense else rng.choice((8, 25, 40, 90, 160))
    stores, rows = rng.choice((2, 6, 19, 25)), []
    center, spread = rng.choice(((12.0, 4.0), (12.0, 4.0), (0.3, 5.0), (-3.0, 1.0), (1e6, 3.0)))
    for arm in arms:
        count = size if dense or rng.random() < 0.92 else rng.choice((1, 2, size // 2 + 1))
        shift = rng.choice((0.0, 0.5, 2.0))
        width = 0.0 if rng.random() < 0.06 else spread
        rate = (
            rng.uniform(0.44, 0.6) if dense else rng.choice((0.0, 0.05, 0.1, 0.3, 0.3, 0.5, 0.95))
        )
        for index in range(count):
            rows.append(
                {
                    "unit": f"{arm}-{index}",
                    "arm": arm,
                    "store": f"{arm}-{index % stores}",
                    "revenue": round(rng.gauss(center + shift, width), 3),
                    "orders": float(rng.randint(rng.choice((0, 1)), 6)),
                    "converted": float(rng.random() < rate),
                }
            )
    rng.shuffle(rows)
    return rows


def _metrics(script, rng, side, fault, *, clustered, holes):
    """Some of the kinds, each with its options, and a direction that suits the side."""
    ways = {"greater": ["increase", None], "less": ["decrease", None]}.get(
        side, ["increase", "decrease", None]
    )
    if fault == "a primary against the side":
        ways = ["increase", "decrease"]
    missing = ["zero", "skip", "skip"] if holes else ["error", "zero", "skip"]
    cap = {
        "upper_value": rng.choice((14.0, 20.0)),
        "lower_value": rng.choice((-1e9, 2.0)),
    }
    if rng.random() < 0.5:
        del cap["lower_value"]
    exact = rng.random() < 0.15 and not clustered or fault == "exact over clusters"
    finite = script.Method.unadjusted(conversion_inference="finite_sample")
    kinds = [
        {"name": "revenue"},
        {"name": "capped", "value_column": "revenue", "winsorization": cap},
        {
            "name": "aov",
            "type": "ratio",
            "numerator": "revenue",
            "denominator": "orders",
        },
        {
            "name": "converted",
            "type": "conversion",
            **({"decision_method": finite} if exact else {}),
        },
    ]
    return [
        {
            **kind,
            "preferred_direction": rng.choice(ways),
            "missing": "error" if fault == "a null value" else rng.choice(missing),
        }
        for kind in rng.sample(kinds, rng.randint(1, len(kinds)))
    ]


def _plan(script, rng, metrics, side, fault):
    """A role for every metric. A guardrail has a margin; any other metric may have one."""
    entries = {"primary": [], "secondaries": [], "guardrails": []}
    for metric in metrics:
        role = rng.choice(("primary", "primary", "secondaries", "guardrails"))
        directed = metric["preferred_direction"] or fault == "a margin without a direction"
        role = role if directed or role != "guardrails" else "secondaries"
        entry = metric["name"]
        free = directed and fault != "a primary against the side"  # there a margin's side is ruled
        if role == "guardrails" or (free and rng.random() < 0.15):
            margin = {rng.choice(("margin", "margin_abs")): rng.choice((0.02, 0.1, 0.6))}
            entry = script.ExperimentMetric(metric=entry, **margin)
        entries[role].append(entry)
    level = 0.6 if fault == "a one-sided level of 0.6" else rng.choice((0.05, 0.05, 0.1, 0.01, 0.3))
    given = {role: listed for role, listed in entries.items() if listed}
    return script.AnalysisPlan(**given, alternative=side, alpha=level, q=rng.choice((0.1, 0.3)))


def _design(script, rng, arms, control, scheme, fault):
    """The planned shares, equal or not, and at times with an arm that enrolled no one."""
    shares = [rng.choice((1.0, 1.0, 1.0, 3.0)) for _ in arms]
    allocation = {arm: share / sum(shares) for arm, share in zip(arms, shares, strict=True)}
    if rng.random() < 0.05:
        allocation["later"] = 0.2
    if fault == "an undeclared arm":
        allocation["other"] = allocation.pop(next(arm for arm in arms if arm != control))
    design = {
        "control_group": control,
        "allocation": allocation,
        "allocation_scheme": scheme,
    }
    return {"design": script.Randomized(**design)}


def _summary(script, rows, plan):
    """The same units as per-arm summaries: n, mean and variance, and counts."""
    out = []
    for arm in dict.fromkeys(row["arm"] for row in rows):
        spent = [row["revenue"] for row in rows if row["arm"] == arm]
        bought = [row["converted"] for row in rows if row["arm"] == arm]
        mean = {"mean": statistics.fmean(spent), "var": pl.Series(spent).var()}
        out.append({"metric": "revenue", "group_id": arm, "n": len(spent), **mean})
        counts = {"n": len(bought), "successes": int(sum(bought))}
        out.append({"metric": "converted", "group_id": arm, **counts})
    kinds = {"revenue": "mean", "converted": "conversion"}
    moments = script.moments_from_summaries(out, metrics=kinds, control="control")
    specs = [script.MetricSpec(name=name, type=kind) for name, kind in kinds.items()]
    return script.read(*script.from_moments(moments, metrics=specs, control="control", **plan))


def recipe(script, seed):
    """The seed's analysis in today's vocabulary, on whatever ``script`` imports as today's package."""
    rng = random.Random(seed)
    arms = ["control", "a", "b", "c"][: rng.choice((2, 2, 2, 3, 4))]
    fault = rng.choice(FAULTS) if rng.random() < 0.33 else None
    clustered = rng.random() < 0.2 or fault == "exact over clusters"
    rows = _units(rng, arms, clustered=clustered)
    side = rng.choice(("two-sided", "two-sided", "greater", "less"))
    if rng.random() < 0.1:
        plan = {"plan": script.AnalysisPlan(primary="revenue", alternative=side)}
        return _summary(script, rows, plan if rng.random() < 0.5 else {})
    holes = rng.random() < 0.35 or fault == "a null value"
    metrics = _metrics(script, rng, side, fault, clustered=clustered, holes=holes)
    control = rng.choice(arms) if rng.random() < 0.2 else "control"
    # Shares without a scheme are left out: there today does not check the arm sizes, by a ruling.
    scheme = rng.choice(("independent", "independent", "blocked", "independent", "undeclared"))
    options = {"control": control}
    if scheme != "undeclared":
        options = _design(script, rng, arms, control, scheme, fault)
    if rng.random() < 0.75:
        options["plan"] = _plan(script, rng, metrics, side, fault)
    if clustered:
        options["cluster"] = "store"
    if holes:
        column, share = (
            rng.choice(sorted(FLOATS)),
            rng.choice((0.02, 0.02, 0.02, 0.2, 0.2, 0.2, 1.0)),
        )
        rows = [{**row, column: None if rng.random() < share else row[column]} for row in rows]
    if fault == "a null arm" or rng.random() < 0.06:
        rows = [{**row, "arm": None if rng.random() < 0.1 else row["arm"]} for row in rows]
        options["on_unassigned"] = "error" if fault == "a null arm" else "exclude"
    if fault == "a repeated unit":
        rows.append(rows[0])
    backend = rng.choice(sorted(BACKENDS))
    frame = BACKENDS[backend](pl.DataFrame(rows, schema_overrides=FLOATS, infer_schema_length=None))
    reading = {"backend": backend}
    if scheme == "independent":
        srm = shared.imported(script, "workflows.srm")
        reading["then"] = lambda experiment, reader, _: {"srm": srm(experiment, reader)}
    specs = [script.MetricSpec(**metric) for metric in metrics]
    return script.analyze(frame, metrics=specs, reading=reading, **options)


def _fail(seed, outcome):
    differ = f"seed {seed}: {outcome.mismatched} of {outcome.compared} compared fields differ"
    pytest.fail(f"{differ}\n{outcome.failure()}", pytrace=False)


@pytest.mark.parametrize("seed", range(CASES))
def test_random_analysis_matches_today(seed):
    try:
        _, outcome = UNIT.live(recipe, seed)
    except RuntimeError as error:
        raise pytest.fail.Exception(str(error), pytrace=False) from None
    assert outcome.compared and not outcome.inexpressible, outcome.inexpressible
    if outcome.mismatches:
        _fail(seed, outcome)


@pytest.mark.parametrize("seed", range(max(CASES // 5, 3)))
def test_a_metric_without_a_role_is_tested_on_the_calls_side(seed):
    """Between two arms it is today's row of a sole primary: the whole level, on the call's side."""
    try:
        incr = UNIT.reference().implementation
    except RuntimeError as error:
        raise pytest.fail.Exception(str(error), pytrace=False) from None
    today, rng = UNIT.today_script, random.Random(seed)
    side, level = rng.choice(("greater", "less")), rng.choice((0.05, 0.1))
    drawn = _units(rng, ["control", "a"], clustered=False)
    frame = pl.DataFrame(drawn, schema_overrides=FLOATS)
    kind = rng.choice(("mean", "conversion"))
    name = {"mean": "revenue", "conversion": "converted"}[kind]
    metric = today.MetricSpec(name=name, type=kind)
    plan = today.AnalysisPlan(primary=name, alternative=side, alpha=level)
    want = today.record(lambda: today.analyze(frame, metrics=[metric], plan=plan))
    rows = ("result.readout", "result.rows")
    want = {key: value for key, value in want.items() if key.startswith(rows)}
    want |= {key: None for key in want if key.endswith(".role")}

    def alone():
        result = incr.analyze(
            frame,
            **{"arm": "arm", "unit": "unit", "control": "control"},
            **{
                "alternative": side,
                "alpha": level,
                "metrics": [getattr(incr, kind)(name)],
            },
        )
        return {"readout": Ran({OVERALL: [(None, result)]}).to_frame(backend="polars")}

    outcome = UNIT.compare(want, today.record(alone))
    if outcome.mismatches:
        _fail(seed, outcome)
