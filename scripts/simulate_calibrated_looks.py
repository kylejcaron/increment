"""S2: does a calibrated long-term row keep its promise at weekly looks? A throwaway study.

`--self-test` holds the script's look against `incr.analyze`; `--settings NAME ... --out DIR`
simulates (blocks on disk, resumable); `--report DIR` prints the tables and the bars.
"""

import argparse
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

os.environ.update(
    dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"),
        "1",
    ),
    POLARS_MAX_THREADS="1",
)

import numpy as np
import polars as pl

import increment as incr
from increment import sequential
from increment.cells import Key, Test
from increment.moments import Moments
from increment.numerics import critical, narrowest_df
from increment.sequential.boundary import Boundary
from increment.surrogate import past
from increment.surrogate.index import Index
from increment.surrogate.record import IndexCheck

# --- The worlds of scripts/simulate_calibration.py ------------------------------------------------


class Law(NamedTuple):
    m1: tuple = (0.0, 0.0)  # mean and spread of an experiment's effect on s1
    m2: tuple = (0.0, 0.0)  # and on s2
    direct: tuple = (0.0, 0.0)  # and straight on y
    confounded: bool = False
    skew: bool = False


ERR = math.sqrt(11.3125 * 4 / 16000)
VALID2 = Law(m1=(0.0, 2 * ERR / (2 * math.sqrt(2))), m2=(0.0, 2 * ERR / (1.5 * math.sqrt(2))))
WORLDS = {
    "valid": VALID2,
    "one_way": Law(m1=(0.10, 0.05), m2=(0.05, 0.0), confounded=True),
    "both_signs": Law(m1=(0.0, 0.15), m2=(0.05, 0.0), confounded=True),
    "direct_zero": Law(m1=(0.10, 0.05), m2=(0.05, 0.0), direct=(0.0, 0.10), confounded=True),
}
SPEND_MEAN = 0.3 * math.exp(3 + 1.6**2 / 2)
SPEND_SD = math.sqrt(0.3 * math.exp(6 + 2 * 1.6**2) - SPEND_MEAN**2)
SPEND_SCALE = math.sqrt(100 + 30 * SPEND_MEAN + 2.25 * 0.3 * math.exp(6 + 2 * 1.6**2))


def _users(rng, law, n, eff):
    """Users of one experiment whose arms take turns; `eff` holds each arm's (m1, m2, direct)."""
    arm = np.arange(n) % len(eff)
    m1, m2, dr = np.asarray(eff, float).T[:, arm]
    x = rng.standard_normal(n)
    u = rng.standard_normal(n) if law.confounded else np.zeros(n)
    if law.skew:
        k = np.where(rng.random(n) < 0.7, 0.0, rng.lognormal(3.0, 1.6, n))
        z1 = (k - SPEND_MEAN) / SPEND_SD
        zy = rng.standard_normal(n) * (10 + 1.5 * k) / SPEND_SCALE
    else:
        z1, zy = rng.standard_normal(n), rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    s1 = 1 + 0.5 * x + 0.7 * u + m1 + z1
    s2 = 2 + 0.3 * x + m2 + z2
    y = 3 + 2 * s1 + 1.5 * s2 + 0.8 * x + 2 * u + dr + 3 * zy
    return np.column_stack([y, s1, s2, x])


def _effects(rng, law, k):
    return np.column_stack([rng.normal(*one, k) for one in (law.m1, law.m2, law.direct)])


# --- Arms as moments: the count, the mean and the scatter of (y, s1, s2, x) -----------------------


def _sigma(law):
    """Loadings of (y, s1, s2, x) on the independent (x, u, z1, z2, zy), as a covariance."""
    u = 1.0 if law.confounded else 0.0
    a = np.array(
        [
            [2.25, 3.4 * u, 2, 1.5, 3],
            [0.5, 0.7 * u, 1, 0, 0],
            [0.3, 0, 0, 1, 0],
            [1, 0, 0, 0, 0],
        ]
    )
    return a @ a.T


def _mean(eff):
    m1, m2, dr = np.moveaxis(np.asarray(eff, float), -1, 0)
    y = 8 + 2 * m1 + 1.5 * m2 + dr
    return np.stack([y, 1 + m1, 2 + m2, np.zeros_like(m1)], axis=-1)


def _drawn(rng, law, n, mean):
    """Means and scatters of `n` users around each row of `mean`: Normal and Wishart (Bartlett)."""
    low = np.linalg.cholesky(_sigma(law))
    shape = mean.shape[:-1]
    centre = mean + rng.standard_normal(mean.shape) @ low.T / math.sqrt(n)
    a = np.tril(rng.standard_normal((*shape, 4, 4)), -1)
    for i in range(4):
        a[..., i, i] = np.sqrt(rng.chisquare(n - 1 - i, shape))
    a = low @ a
    return np.full(shape, n), centre, a @ np.swapaxes(a, -1, -2)


def _summed(values):
    centre = values.mean(0)
    d = values - centre
    return len(values), centre, d.T @ d


def _merged(n, mean, scatter):
    """Each look's arms from the increments, which run along the first axis."""
    n, mean, scatter = n.copy(), mean.copy(), scatter.copy()
    for k in range(1, len(n)):
        total = n[k - 1] + n[k]
        d = mean[k] - mean[k - 1]
        share = (n[k] / total)[..., None]
        outer = d[..., :, None] * d[..., None, :] * (n[k - 1] * n[k] / total)[..., None, None]
        scatter[k] += scatter[k - 1] + outer
        mean[k] = mean[k - 1] + share * d
        n[k] = total
    return n, mean, scatter


COLUMNS = ("y", "s1", "s2", "x")


def _moments(names, n, mean, scatter):
    """The package's `Moments` of the columns `names`."""
    at = [COLUMNS.index(name) for name in names]
    return Moments(
        tuple(names),
        int(n),
        tuple(mean[at].tolist()),
        (0.0,) * len(at),
        tuple(map(tuple, scatter[np.ix_(at, at)].tolist())),
    )


# --- A history and its checks ---------------------------------------------------------------------


def _history(rng, law, users, experiments):
    """The index and the `ArmGap`s of that many past experiments of 16,000 users."""
    df = pl.DataFrame(_users(rng, law, users, [(0, 0, 0)]), schema=list(COLUMNS), orient="row")
    index = incr.surrogate.fit(df, outcome="y", short_term=["s1", "s2"], covariate=["x"])
    effects = _effects(rng, law, experiments)
    eff = np.stack([np.zeros_like(effects), effects], axis=1)  # experiment, arm, effect
    if law.skew:
        stats = [
            [_summed(v[arm::2]) for arm in (0, 1)]
            for v in (_users(rng, law, 16_000, e) for e in eff)
        ]
    else:
        n, mean, scatter = _drawn(rng, law, 8000, _mean(eff))
        stats = [[(n[k, a], mean[k, a], scatter[k, a]) for a in (0, 1)] for k in range(experiments)]
    names = ("y", *index.columns)
    arms = []
    for k, (control, treatment) in enumerate(stats):
        pair = _moments(names, *control), _moments(names, *treatment)
        arms.append(past._arm(f"e{k}", Key("gap", "t"), *pair, index, Test(0.05)))
    return index, tuple(arms)


def _checked(index, arms):
    check = IndexCheck(
        index.outcome, index.columns, index.constant, index.weights, 0.05, None, arms, ()
    )
    return index.with_check(check)


# --- A look ---------------------------------------------------------------------------------------

LEVELS = (0.05, 0.01, 0.005)
PLANS = {16_000: 3200, 100_000: 20_000}  # planned users: users between looks
LOOKS, PLANNED = 15, 5  # looks in all, of which the planned ones
KINDS = ("aa", "like", "far", "loss")
MARGIN = 0.02  # on the lift; 8 * MARGIN on the difference, control's mean being 8
GUARDS = {"lift": -MARGIN, "diff": -8 * MARGIN}


def _spec(planned):
    return incr.Spec(
        design=incr.Randomized(allocation={"c": 1, "t": 1}),
        sequential=incr.Sequential(method="asymptotic", expected_units=planned),
        alpha=0.05,
    )


# The cell's exact sums are the same at every level and for every history length, and take most of
# its time: each is worked out once per pair of arms. `_cell` itself runs as it is.
_MEMO = {}
_contrast, _extras = sequential.contrast, Index.extras
_weighted_pair, _weights_variance = Index.weighted_pair, Index.weights_variance


def _once(key, held, make):
    """`make()`, kept by `key` with the objects `held` whose ids are in it."""
    if key not in _MEMO:
        _MEMO[key] = held, make()
    return _MEMO[key][1]


def _cached_contrast(kind, arms, covariate, boundary, alpha, level):
    key = "contrast", id(arms)
    found = _once(key, arms, lambda: _contrast(kind, arms, covariate, boundary, alpha, level))
    return replace(found, boundary=boundary)  # every arm here has thousands of users


_CACHED = (
    _cached_contrast,
    lambda self, pair, covariate: _once(
        ("pair", id(pair), self.weights), pair, lambda: _weighted_pair(self, pair, covariate)
    ),
    lambda self, pair, covariate: _once(
        ("weights", id(pair), self.weights), pair, lambda: _weights_variance(self, pair, covariate)
    ),
    lambda self, control: _once(
        ("extras", id(control), self.weights), control, lambda: _extras(self, control)
    ),
)


@contextmanager
def _memoized():
    """The package's functions kept by arms, inside the block alone: `incr.analyze` runs unpatched."""
    names = ("weighted_pair", "weights_variance", "extras")
    sequential.contrast = _CACHED[0]
    for name, cached in zip(names, _CACHED[1:], strict=True):
        setattr(Index, name, cached)
    try:
        yield
    finally:
        _MEMO.clear()
        sequential.contrast = _contrast
        Index.weighted_pair, Index.weights_variance = _weighted_pair, _weights_variance
        Index.extras = _extras


def _look(spec, metric, test, pair):
    """The package's own cell of two arms, calibrated as `look` does for a test read by itself."""
    cell = sequential._cell(spec, Key(metric.name, "t"), metric, test, pair)
    if cell.estimate is not None and cell.estimate.variance is not None:
        sequential._calibrate(cell, test.spent())
    return cell


def _applied(fit, today):
    return fit.applied(today.control, today.treatment, tuple(map(float, today.variance)))


def _uncorrected(cell, fit):
    """The calibrated row with the history's part of the variance left out: the self-check."""
    today = cell.today
    done = _applied(fit._replace(se=0.0, spread=0.0), today)
    found = replace(
        today,
        treatment=today.control + Fraction(done.step),
        variance=tuple(map(Fraction, done.variance)),
    )
    return sequential._row(replace(cell, estimate=found, today=None), cell.test)


def _missed(row, truth):
    lift = row.lift
    if lift is None or lift.lower is None or lift.upper is None:
        return False
    return not lift.lower <= truth <= lift.upper


def _width(row):
    lift = row.lift
    if lift is None or lift.lower is None or lift.upper is None:
        return None
    return lift.upper - lift.lower


def _first(flags):
    """The first look, from 1, at which the flag is set; 0 if never."""
    return next((k for k, one in enumerate(flags, 1) if one), 0)


# --- Settings -------------------------------------------------------------------------------------


class Setting(NamedTuple):
    law: Law
    past: int
    ks: tuple = (4, 12, 30, 100)
    plans: tuple = (16_000, 100_000)


SETTINGS = {
    f"{name}-{users}": Setting(law, users)
    for name, law in WORLDS.items()
    for users in (5000, 50_000)
}
SETTINGS["skew-valid-5000"] = Setting(VALID2._replace(skew=True), 5000, (4, 12), (16_000,))


def _new(rng, law, planned):
    """A run's new experiments: each kind's true lift and its arms at every look."""
    step = PLANS[planned]
    m1, m2, dr = _effects(rng, law, 1)[0]
    effects = {
        "aa": (0.0, 0.0, 0.0),
        "like": (m1, m2, dr),
        "far": (2.5 * m1, 2.5 * m2, dr),
        "loss": ((-8 * MARGIN - 1.5 * m2 - dr) / 2, m2, dr),
    }
    usual = math.sqrt(
        sum((b * b) * (m**2 + sd**2) for b, (m, sd) in zip((2, 1.5), law[:2], strict=True))
    )
    found = {}
    for kind, eff in effects.items():
        eff = np.array([(0.0, 0.0, 0.0), eff])
        if law.skew:
            parts = [_users(rng, law, step, eff) for _ in range(LOOKS)]
            parts = [[_summed(v[arm::2]) for arm in (0, 1)] for v in parts]
            n, mean, scatter = (
                np.array([[part[arm][i] for arm in (0, 1)] for part in parts]) for i in range(3)
            )
        else:
            means = np.broadcast_to(_mean(eff), (LOOKS, 2, 4))
            n, mean, scatter = _drawn(rng, law, step // 2, means)
        truth = float((2 * eff[1, 0] + 1.5 * eff[1, 1] + eff[1, 2]) / 8)
        size = None  # only where the world draws the change at random
        if kind in ("like", "far"):
            times = abs(2 * eff[1, 0] + 1.5 * eff[1, 1]) / usual
            size = "under 1" if times < 1 else "1 to 2" if times <= 2 else "above 2"
        found[kind] = truth, size, _merged(n, mean, scatter)
    return found


def _run(s, name, seed, h, out):
    """One run, added into the block's counts `out`."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode()), h]))
    index, arms = _history(rng, s.law, s.past, max(s.ks))
    columns = index.columns
    bare = incr.long_term(index, name="long")
    metrics = {}
    for k in s.ks:
        metric = incr.long_term(_checked(index, arms[:k]), name="long")
        learned = metric.index.learned() is not None
        out.setdefault(f"K|{k}", [0, 0])[0 if learned else 1] += 1
        if learned:
            metrics[k] = metric
    for planned in s.plans:
        spec = _spec(planned)
        for k, metric in metrics.items():
            for level in LEVELS:
                settles = math.sqrt(Boundary.tuned(level, planned, planned).square(level))
                notes = metric.index.notes("long", calibrated=True, tail=level / 2, settles=settles)
                held = out.setdefault(f"S|{k}|{planned}|{level:g}", [0, 0])
                held[0] += any(note.code == "slope_cannot_settle" for note in notes)
                held[1] += 1
        for kind, (truth, size, (n, mean, scatter)) in _new(rng, s.law, planned).items():
            pairs = [
                tuple(_moments(columns, n[i, a], mean[i, a], scatter[i, a]) for a in (0, 1))
                for i in range(LOOKS)
            ]
            for level in LEVELS:
                if kind == "loss":
                    _guard(spec, level, planned, pairs, bare, metrics, out)
                else:
                    new = kind, truth, size
                    _cover(spec, level, planned, new, pairs, bare, metrics, out)


def _tally(out, key, firsts, horizons=(PLANNED, LOOKS)):
    """Counts of runs, then of those whose flag was set by each horizon, for each flag."""
    held = out.setdefault(key, [0] * (1 + len(firsts) * len(horizons)))
    held[0] += 1
    flags = [bool(first) and first <= horizon for first in firsts for horizon in horizons]
    for i, flag in enumerate(flags, 1):
        held[i] += flag


def _cover(spec, level, planned, new, pairs, bare, metrics, out):
    kind, truth, size = new
    test = Test(level)
    cells = [_look(spec, bare, test, pair) for pair in pairs]
    today = [cell.row for cell in cells]
    for k, metric in metrics.items():
        fit = metric.index.learned()
        cals = [_look(spec, metric, test, pair) for pair in pairs]
        rows = [cell.row for cell in cals]
        none = [_uncorrected(c, fit) if c.today else c.row for c in cals]
        key = f"{k}|{kind}|{planned}|{level:g}"
        misses = [_first(_missed(row, truth) for row in one) for one in (rows, today, none)]
        _tally(out, f"C|{key}", misses)
        if size is not None:  # by the change's size, and by what the row said at the last plan
            beyond = bool(rows[PLANNED - 1].extra.get("beyond_checked"))
            _tally(out, f"Z|{k}|{level:g}|{size}|{beyond}|{kind}|{planned}", misses[:1])
        if truth <= 0:
            better = [_first(r.direction == "higher" for r in one) for one in (rows, today)]
            _tally(out, f"B|{key}", better)
        decided = [_first(bool(r.rejected) for r in one[:PLANNED]) for one in (rows, today)]
        _tally(out, f"D|{key}", decided, (PLANNED,))
        widths = _width(rows[PLANNED - 1]), _width(today[PLANNED - 1])
        if None not in widths:
            out.setdefault(f"W|{key}", []).append([round(w, 8) for w in widths])
        rho = out.setdefault(f"R|{k}|{level:g}", [math.inf, 0.0])
        z = critical(level / 2.0, None)
        for cell in cals:
            if (t := cell.today) is not None:
                done = _applied(fit, t)
                df = narrowest_df(done.own, math.inf, done.history, done.history_df, level / 2.0)
                one = critical(level / 2.0, df) / z
                rho[:] = min(rho[0], one), max(rho[1], one)


def _guard(spec, level, planned, pairs, bare, metrics, out):
    """Whether each guardrail clears, at any look, a true loss equal to its margin."""
    tests = {scale: Test(level, "greater", null, scale) for scale, null in GUARDS.items()}
    for k, metric in metrics.items():
        found = []
        for one in (metric, bare):
            cells = [_look(spec, one, tests["lift"], pair) for pair in pairs]
            found.append(cells)
        for scale, test in tests.items():
            firsts = [
                _first(
                    bool((c.row if scale == "lift" else sequential._row(c, test)).rejected)
                    for c in cells
                )
                for cells in found
            ]
            _tally(out, f"G|{k}|{scale}|{planned}|{level:g}", firsts)


# --- Blocks ---------------------------------------------------------------------------------------


def _add(into, more):
    """Counts add, lists of widths join, and `R` keeps the least and the largest."""
    for key, value in more.items():
        if key not in into:
            into[key] = value
        elif key[0] == "R":
            into[key] = [min(into[key][0], value[0]), max(into[key][1], value[1])]
        elif key[0] == "W":
            into[key] += value
        else:
            into[key] = [a + b for a, b in zip(into[key], value, strict=True)]


def _folder(out, name, seed, size):
    return Path(out) / name / f"seed{seed}-block{size}"


def _run_block(job):
    name, seed, size, b, out = job
    path = _folder(out, name, seed, size) / f"block-{b:05d}.json"
    if path.exists():
        return
    t0, counts = time.perf_counter(), {}
    for h in range(b * size, (b + 1) * size):
        with _memoized():
            _run(SETTINGS[name], name, seed, h, counts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    body = {"seconds": time.perf_counter() - t0, "runs": size, "counts": counts}
    tmp.write_text(json.dumps(body, default=lambda v: v.item()))
    tmp.rename(path)


def _load(out, name, seed, size):
    """The counts of all blocks on disk, their runs and their seconds."""
    counts, runs, seconds = {}, 0, 0.0
    for path in sorted(_folder(out, name, seed, size).glob("block-*.json")):
        held = json.loads(path.read_text())
        _add(counts, held["counts"])
        runs, seconds = runs + held["runs"], seconds + held["seconds"]
    return counts, runs, seconds


def simulate(args, names):
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in names:
            t0, blocks = time.perf_counter(), math.ceil(args.runs / args.block)
            done = 0
            while done < blocks:
                jobs = [(name, args.seed, args.block, b, args.out) for b in range(done, blocks)]
                list(pool.map(_run_block, jobs))
                done = blocks
                if args.learned:  # go on until every length has that many learned histories
                    counts, _, _ = _load(args.out, name, args.seed, args.block)
                    least = min(counts[f"K|{k}"][0] for k in SETTINGS[name].ks)
                    if least < args.learned and blocks * args.block < args.most:
                        share = max(least, 1) / (blocks * args.block)
                        more = math.ceil((args.learned - least) / share / args.block)
                        blocks = min(blocks + max(more, 1), math.ceil(args.most / args.block))
            print(f"{name}: {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)


# --- Report ---------------------------------------------------------------------------------------


def _bar(level, runs):
    return 0.060 if level == 0.05 else level + 3 * math.sqrt(level * (1 - level) / runs)


def _rate(count, runs):
    return f"{count / runs:.4f} ± {math.sqrt(count / runs * (1 - count / runs) / runs):.4f}"


def _judged(counts, runs, level):
    """Met or failed at looks 1 to 5 and 1 to 15, from the calibrated row's two counts."""
    bar = _bar(level, runs)
    return f"{bar:.4f} | " + " / ".join("met" if c / runs <= bar else "FAILED" for c in counts)


def _table(title, head, lines):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for line in lines:
        print("| " + " | ".join(map(str, line)) + " |")


def report(args, names):
    for name in names:
        s = SETTINGS[name]
        counts, runs, seconds = _load(args.report, name, args.seed, args.block)
        if not runs:
            print(f"## {name}: no blocks")
            continue
        print(f"\n## {name}: {runs} runs, {seconds / runs:.2f} s each")
        left = ", ".join(f"K={k}: {counts[f'K|{k}'][1]}" for k in s.ks)
        print(f"Histories that taught no slope, left out of the calibrated counts: {left}")
        keys = lambda letter: [k.split("|")[1:] for k in counts if k.startswith(letter + "|")]  # noqa: B023, E731
        order = lambda one: (int(one[0]), one[1], int(one[2]), -float(one[3]))  # noqa: E731
        for letter, title, beside in (
            ("C", "True lift outside the interval at any look", ("today", "no history part")),
            ("B", "`better` at any look where the true lift is 0 or less", ("today",)),
            ("G", "Guardrail clears a true loss equal to its margin at any look", ("today",)),
        ):
            lines = []
            for key in sorted(keys(letter), key=order):
                n, *c = counts["|".join((letter, *key))]
                pairs = [c[i : i + 2] for i in range(0, len(c), 2)]
                line = [
                    *key,
                    n,
                    *(_rate(x, n) for x in pairs[0]),
                    _judged(pairs[0], n, float(key[3])),
                ]
                lines.append(line + [f"{a / n:.4f} / {b / n:.4f}" for a, b in pairs[1:]])
            second = "margin" if letter == "G" else "new"
            head = ["K", second, "planned", "level", "runs", "looks 1-5", "looks 1-15"]
            _table(title, [*head, "bar", "1-5 / 1-15", *beside], lines)
            if letter == "C":
                none = [
                    (c[5] / n, _bar(float(k.rsplit("|", 1)[1]), n))
                    for k, (n, *c) in counts.items()
                    if k.startswith("C|")
                ]
                above = sum(rate > bar for rate, bar in none)
                print(
                    f"\nSelf-check: without the history's part of the variance, {above} of "
                    f"{len(none)} cells are above their bar over looks 1-15, the highest "
                    f"{max(rate for rate, _ in none):.4f}."
                )
        lines = []
        for key in sorted(keys("D"), key=order):
            n, cal, today = counts["|".join(("D", *key))]
            widths = np.median(np.array(counts["|".join(("W", *key))]), axis=0)
            k, _, planned, level = key
            lo, hi = counts[f"R|{k}|{level}"]
            odd, of = counts[f"S|{k}|{planned}|{level}"]
            lines.append(
                [*key, n, f"{cal / n:.3f}", f"{today / n:.3f}", f"{widths[0] / widths[1]:.3f}"]
                + [f"{lo:.3f} to {hi:.3f}", f"{odd / of:.3f}"]
            )
        head = ["K", "new", "planned", "level", "runs", "decides by look 5", "today decides"]
        head += ["median width / today's", "rho (over all new)", "slope_cannot_settle"]
        _table("At the last planned look", head, lines)
        _by_size(counts)


def _by_size(counts):
    """Misses by the new change's size, over the kinds and plans that draw it at random."""
    pooled = {}
    for key, value in counts.items():
        if key.startswith("Z|"):
            k, level, size, beyond, *_ = key.split("|")[1:]
            _add(
                pooled,
                {
                    (
                        int(k),
                        -float(level),
                        ("under 1", "1 to 2", "above 2").index(size),
                        size,
                        beyond,
                    ): value
                },
            )
    lines = [
        [k, -level, size, beyond, n, f"{c5 / n:.4f}", f"{c15 / n:.4f}"]
        for (k, level, _, size, beyond), (n, c5, c15) in sorted(pooled.items())
    ]
    title = "Calibrated misses by the new change's size against the usual one (`like` and `far`)"
    head = ["K", "level", "times the usual spread", "beyond_checked", "cases"]
    _table(title, [*head, "looks 1-5", "looks 1-15"], lines)


# --- Self test ------------------------------------------------------------------------------------


def _close(got, want, what):
    assert got is not None and want is not None, (what, got, want)
    assert math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-9), (what, got, want)


def _same(mine, theirs, what):
    """A script's `Row` beside a row of the result, whose columns are flat."""
    _close(mine.lift.point, theirs.lift, (*what, "lift"))
    _close(mine.lift.lower, theirs.lift_lower, (*what, "lower"))
    _close(mine.lift.upper, theirs.lift_upper, (*what, "upper"))
    assert mine.diff is None and theirs.diff is None, (what, "a row tested on the lift")
    names = ("slope", "slope_se", "slope_df", "uncalibrated", "uncalibrated_lower")
    for name in (*names, "uncalibrated_upper"):
        _close(mine.extra[name], getattr(theirs, name), (*what, name))
    assert mine.extra["beyond_checked"] == theirs.beyond_checked, (what, "beyond_checked")


def _against_analyze(rng, h, mode):
    """Three looks of a table of users: the script's rows beside `incr.analyze`'s."""
    index, arms = _history(rng, VALID2, 5000, 12)
    index = _checked(index, arms)
    if index.learned() is None:
        return 0
    step, looks = 3200, 3
    effect = _effects(rng, VALID2, 1)[0] * (h % 3)
    values = _users(rng, VALID2, step * looks, np.array([(0, 0, 0), effect]))
    at = np.arange(len(values))
    parts = {"ten": [f"p{i}" for i in range(10)]}.get(mode)
    table = pl.DataFrame(values, schema=list(COLUMNS), orient="row").with_columns(
        arm=pl.Series(np.where(at % 2 == 1, "t", "c")),
        user=pl.Series(at),
        exposed=pl.Series(at),
        place=pl.Series([f"p{i}" for i in (at // 2) % 10]),
    )
    names = [f"m{i}" for i in range(5 if mode == "five" else 1)]
    role = "secondary" if mode == "five" else None
    metrics = [incr.long_term(index, name=one, role=role) for one in names]
    plan = {"method": "asymptotic", "expected_units": 16_000}
    given = {}
    if parts:
        plan["segments"] = {"place": parts}
        given = {"by": "place", "segment_fdr": 0.05}
    if mode == "five":
        given = {"fdr": 0.05}
    level = {"alone": 0.05, "ten": 0.005, "five": 0.01}[mode]
    first = given | {
        "metrics": metrics,
        "arm": "arm",
        "control": "c",
        "design": incr.Randomized(allocation={"c": 1, "t": 1}),
        "sequential": incr.Sequential(**plan),
        "unit": "user",
        "exposed": "exposed",
    }
    spec, previous, done = _spec(16_000), None, 0
    held = {}  # each segment's increments
    for k in range(looks):
        users = table.head(step * (k + 1))
        previous = (
            incr.analyze(users, **first)
            if previous is None
            else incr.analyze(users, previous=previous)
        )
        chunk = table.slice(step * k, step)
        for part in parts or [None]:
            mine = chunk if part is None else chunk.filter(place=part)
            held.setdefault(part, []).append(
                [_summed(mine.filter(arm=arm).select(COLUMNS).to_numpy()) for arm in ("c", "t")]
            )
        for row in previous.rows:
            increments = held[row.segment if parts else None]
            n, mean, scatter = _merged(
                *(np.array([[a[i] for a in one] for one in increments]) for i in range(3))
            )
            pair = tuple(
                _moments(index.columns, n[-1, a], mean[-1, a], scatter[-1, a]) for a in (0, 1)
            )
            metric = metrics[names.index(row.metric)]
            with _memoized():
                cell = _look(spec, metric, Test(level), pair)
                found = cell.row
                if row.selected and mode == "five":
                    cut = min(row.family_threshold, 0.05)
                    found = sequential._row(cell, replace(cell.test, level=cut, use="selected"))
            assert row.slope is not None, row  # the calibrated row
            _same(found, row, (h, mode, k, row.metric, row.segment))
            done += 1
    return done


def _check_drawn():
    """The drawn moments have the mean and covariance of drawn users."""
    for name, law in WORLDS.items():
        rng = np.random.default_rng(3)
        eff = (0.1, 0.05, 0.02)
        users = _users(rng, law, 2_000_000, [eff])
        sigma, mean = _sigma(law), _mean(eff)
        n, draws, n_users = 40, 200_000, len(users)
        _, centre, scatter = _drawn(rng, law, n, np.broadcast_to(mean, (draws, 4)))
        of_users = np.cov(users, rowvar=False)
        scale = np.sqrt(np.outer(np.diag(sigma), np.diag(sigma)))
        se = np.sqrt(np.diag(sigma) / n_users)
        assert np.all(np.abs(users.mean(0) - mean) < 5 * se), name
        assert np.all(np.abs(of_users - sigma) < 5 * scale * math.sqrt(2 / n_users)), name
        # Over the draws: means average to the mean with covariance sigma / n, scatters to sigma.
        assert np.all(np.abs(centre.mean(0) - mean) < 5 * np.sqrt(np.diag(sigma) / n / draws)), name
        assert np.all(
            np.abs(np.cov(centre, rowvar=False) * n - sigma) < 6 * scale * math.sqrt(2 / draws)
        )
        assert np.all(
            np.abs(scatter.mean(0) / (n - 1) - sigma) < 5 * scale * math.sqrt(2 / draws / 39)
        )
        # And their spread is a Wishart's: (sigma_ij^2 + sigma_ii sigma_jj) / (n - 1).
        var = (scatter / (n - 1)).var(0)
        assert np.all(np.abs(var / ((sigma**2 + scale**2) / (n - 1)) - 1) < 0.05), name
        print(f"drawn moments beside users, {name}: ok")


def self_test(runs=200):
    _check_drawn()
    for mode in ("alone", "ten", "five"):
        rows = learned = 0
        for h in range(runs):
            done = _against_analyze(np.random.default_rng([7, h]), h, mode)
            rows, learned = rows + done, learned + bool(done)
        assert learned > runs // 2, learned
        print(f"{mode}: {rows} rows of {learned} runs equal incr.analyze to 1e-9", flush=True)
    print("self-test ok")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-runs", type=int, default=200)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--runs", type=int, default=5000, help="histories per setting")
    ap.add_argument("--learned", type=int, help="then go on until each length learned this many")
    ap.add_argument("--most", type=int, default=50_000, help="with --learned, at most so many")
    ap.add_argument("--block", type=int, default=20, help="runs per file")
    ap.add_argument("--seed", type=int, default=0)
    held = int(os.environ.get("AGENT_SLOTS_HELD", 3))
    ap.add_argument("--jobs", type=int, default=min(3, held))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test(args.self_test_runs)
    if args.report:
        return report(args, args.settings)
    if args.out is None:
        ap.error("--out DIR is needed to simulate")
    return simulate(args, args.settings)


if __name__ == "__main__":
    main()
