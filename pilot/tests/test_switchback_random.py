"""A seeded batch of random switchback panels: today's package against the implementation.

One recipe builds each panel twice, from today's declarations and from the implementation's;
both analyse it and the outputs are compared by the rules of the saved reference: the rows, the
diagnostic, and a refusal wherever today refuses. ``SWITCHBACK_RANDOM_CASES`` sets the batch size.
"""

import os
import random

import polars as pl
import pytest

from . import switchback_support as support

CASES = int(os.environ.get("SWITCHBACK_RANDOM_CASES", "20"))
# Every assignment law of the reference script: order law, independence grain, several arms.
LAWS = [
    ("independent", "unit_cycle", False),
    ("shared", "shared_block", False),
    ("fixed", "unit_cycle", False),
    ("fixed", "shared_block", False),
    ("fixed", "unit_cycle", True),
    ("fixed", "shared_block", True),
    ("coin", "unit_cycle", False),
    ("coin", "shared_block", False),
    ("coin", "unit_cycle", True),
    ("coin", "shared_block", True),
]
BACKENDS = {
    "polars": lambda frame: frame,
    "pandas": pl.DataFrame.to_pandas,
    "pyarrow": pl.DataFrame.to_arrow,
}


def _values(rng, effects, retained):
    """Outcome columns of one step; steps outside the retained ones hold values that must not count."""

    def value(unit, cycle, period, step, arm):
        noise, shift, visits = rng.random(), effects.get(arm, 0.0), rng.randint(2, 6)
        kept = step in retained
        return {
            "sales": round(10.0 + unit + 0.5 * cycle + 3.0 * noise + shift, 3) if kept else 999.0,
            "converted": noise + 0.1 * shift > 0.55 if kept else True,
            "visits": visits if kept else 1000,
            "revenue": round(visits * (2.0 + 0.2 * shift) + noise, 3) if kept else -5000.0,
            "forecast": round(10.0 + unit + 0.5 * cycle + 2.0 * rng.random(), 3),
        }

    return value


def _design(sb, rng, seed):
    """A random declaration of the seed's law: assignment, identification, cycles and one draw."""
    law, grain, several = LAWS[seed % len(LAWS)]
    observation = rng.randint(1, 3)
    win = {
        "washout": rng.randint(0, 1),
        "observation": observation,
        "carryover": rng.randint(0, observation - 1),
        "burnout": rng.randint(0, 1),
    }
    control, treatments = ("A", ("B", "C")) if several else ("control", ("treatment",))
    long = several or grain == "shared_block"
    if law in ("independent", "shared"):
        p_ct = rng.choice((0.5, 0.4, 0.7))
        assignment = (sb.independent if law == "independent" else sb.shared_order)(p_ct, **win)
        design, cycles = sb.HALF, rng.randint(12, 16) if long else rng.randint(3, 5)
        orders = (control, "treatment"), ("treatment", control)
        return assignment, design, cycles, lambda: orders[rng.random() >= p_ct]
    if law == "fixed":
        counts = {arm: rng.randint(1, 2) for arm in treatments}
        pattern = [control] * (rng.randint(1, 2) + (not several))
        pattern += [arm for arm in treatments for _ in range(counts[arm])]
        treated = counts if several else counts["treatment"]
        assignment = sb.fixed_count(len(pattern), treated, grain, **win)
        share = counts[treatments[0]] / len(pattern)
        design = sb.Randomized(control_group="A") if several else sb.allocation(treatment=share)
        cycles = rng.randint(14, 18) if long else rng.randint(5, 8)
        return assignment, design, cycles, lambda: tuple(rng.sample(pattern, len(pattern)))
    shares = rng.choice(((0.25, 0.25), (0.3, 0.2)) if several else ((0.5,), (0.4,), (0.3,)))
    shares = dict(zip(treatments, shares, strict=True))
    assignment = sb.coin(shares if several else shares["treatment"], grain, **win)
    design = sb.Randomized(control_group=control)
    if not several and rng.random() < 0.5:
        design = sb.allocation(treatment=shares["treatment"])
    arms, weights = [*shares, control], [*shares.values(), 1.0 - sum(shares.values())]
    cycles = rng.randint(40, 48) if long else rng.randint(14, 20)
    return assignment, design, cycles, lambda: (rng.choices(arms, weights)[0],)


def _analysis(sb, seed, reading=None):
    """Build the seed's panel from one script's declarations and read its analysis there."""
    rng = random.Random(seed)
    assignment, design, cycles, draw = _design(sb, rng, seed)
    shared = LAWS[seed % len(LAWS)][1] == "shared_block"
    units = [f"u{unit:02d}" for unit in range(rng.randint(3, 4) if shared else rng.randint(5, 8))]
    blocks = [draw() for _ in range(cycles)]
    arms = {(u, c): blocks[c] if shared else draw() for u in units for c in range(cycles)}
    window = assignment.window
    start = window.washout_steps + window.carryover_order
    retained = range(start, window.washout_steps + window.observation_steps)
    effects = {arm: rng.uniform(-1.0, 2.0) for arm in ("treatment", "B", "C")}
    rows = sb.panel_rows(arms, _values(rng, effects, retained), steps=window.steps_per_period)
    binding = {**sb.ROLES, "identification": design, "assignment": assignment}
    if len(blocks[0]) == 1 and rng.random() < 0.5:  # a coin per window needs no period column
        rows = [{name: value for name, value in row.items() if name != "period"} for row in rows]
        binding["period"] = None
    observations, forecasts = sb.split(rows, period="period" in rows[0])
    backend = rng.choice(sorted(BACKENDS))
    lost = rng.random()
    if lost < 0.35:  # a cell is missing: unobserved under a logged schedule, refused without one
        gap = (pl.col("unit") == rng.choice(units)) & (pl.col("cycle") == rng.randrange(cycles))
        if lost < 0.27:
            keys = [name for name in ("unit", "cycle", "period", "group") if name in rows[0]]
            log = BACKENDS[backend](observations.select(keys).unique(maintain_order=True))
            binding["schedule"] = sb.SwitchbackObservationSchedule(
                assignments=log, units=tuple(units), cycles=cycles
            )
        if 0.12 <= lost < 0.27:  # one metric's responses are null, the rest are observed
            sales = pl.when(gap).then(None).otherwise(pl.col("sales"))
            observations = observations.with_columns(sales=sales)
        else:
            observations = observations.filter(~gap)
    side = rng.choice((None, "two-sided", "greater", "less"))
    # A plan names every metric, and sales prefers an increase, so "less" tests the other kinds.
    binding["metrics"] = sb.FULL[2:] if side == "less" else sb.FULL
    if side is not None:
        primary, alpha = [spec.name for spec in binding["metrics"]], rng.choice((0.05, 0.1))
        binding["plan"] = sb.AnalysisPlan(primary=primary, alternative=side, alpha=alpha)
    binding["pre_assignment_forecasts"] = BACKENDS[backend](forecasts)
    reading = {"backend": reading or backend}
    return sb.analyze(BACKENDS[backend](observations), reading=reading, **binding)


def _views_agree(sb, result, diagnostic):
    """The views the reference script never reads: dictionaries, default detail, ``as_dict``."""
    full, brief = result.to_dicts(detail="full"), result.to_dicts(detail="default")
    kept = [*support.KINDS, "reason"]
    views = result.to_frame(detail="full", backend="polars").to_dicts(), full
    views = [[{name: row[name] for name in kept if name in row} for row in view] for view in views]
    same = support.compare(
        *(sb.flatten({"result": {"readout": {"$rows": sb.norm(view)}}}) for view in views)
    )
    assert not same.mismatches, same.failure()
    assert [row.get("reason") for row in views[0]] == [row.get("reason") for row in views[1]]
    assert len(brief) == len(full) and all(len(row) <= 12 for row in brief)
    for name, value in diagnostic.as_dict().items():
        assert getattr(diagnostic, name) == value, name


@pytest.mark.parametrize("seed", range(CASES))
def test_random_panel_matches_today(seed):
    try:
        reference = support.reference()
    except RuntimeError as error:
        raise pytest.fail.Exception(str(error), pytrace=False) from None
    today = support.today_script()
    reference.today.analyses.clear()
    reading = None
    want = today.record(lambda: _analysis(today, seed))
    if "result.readout.$raised.class" in want:  # today cannot write a null count to pandas
        reading = "polars"
        want = today.record(lambda: _analysis(today, seed, reading))
    outcome = reference.judge(want, lambda: _analysis(reference.script, seed, reading))
    assert outcome.compared and not outcome.inexpressible, f"seed {seed}: nothing was compared"
    if outcome.mismatches:
        differ = f"seed {seed}: {outcome.mismatched} of {outcome.compared} compared fields differ"
        pytest.fail(f"{differ}\n{outcome.failure()}", pytrace=False)
    for result, diagnose in reference.today.analyses:
        _views_agree(reference.script, result, diagnose())
