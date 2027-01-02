"""The tables of a calibrated row from what simulate_calibration.py drew, by the package's slope.

`python scripts/score_calibration.py DIR [setting ...]`
"""

import gzip
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

from increment.surrogate.record import ArmGap
from increment.surrogate.slope import at_lift, learn

KS = {
    "base": (4, 6, 12, 30),
    "r1": (4, 6, 12),
    "r4": (4, 6, 12),
    "winners": (4, 6, 12, 30),
    "skewed": (12, 100),
    "base-large": (100,),
    **{
        f"fail-{n}": (12, 30)
        for n in ("one_way", "both_signs", "mostly_null", "direct", "direct_zero", "level")
    },
}


def calibrated(fit, new, alpha=0.05):
    """The ends of the calibrated lift, from today's log lift, its error and its degrees of freedom."""
    t = 1.0 + new["lift"]
    done = fit.applied(Fraction(1), Fraction(t), ((new["se"] * t) ** 2, 0.0, 0.0))
    moved = 1.0 + done.step
    se = math.sqrt(at_lift(done.variance, done.step)) / moved
    df = done.df(new["df"], alpha / 2)
    half = stats.t.isf(alpha / 2, df) * se
    return (
        math.expm1(math.log(moved) - half),
        math.expm1(math.log(moved) + half),
        done.columns["beyond_checked"],
    )


def read(path):
    name, out = path.parent.name, []
    for parts in json.load(gzip.open(path)):
        for part in parts:
            arms = [
                ArmGap(f"e{k}", "t", 9, 9, *(None,) * 5, y, sy, x, sx, gap, "inconclusive", call)
                for k, x, sx, y, sy, gap, call in part["arms"]
                if None not in (x, sx, y, sy, gap)
            ]
            for K in KS.get(name, (12,)):
                fit = learn([a for a in arms if int(a.experiment[1:]) <= K], 0.05)
                usual = math.sqrt(
                    np.mean([a.index_log**2 for a in arms if int(a.experiment[1:]) <= K])
                )
                for new in part["new"]:
                    if new["lift"] is None or new["se"] is None:
                        continue
                    low, high, truth = new["low"], new["high"], new["truth"]
                    r = [
                        K,
                        new["new"],
                        part["share"],
                        fit.slope is not None,
                        low <= truth <= high,
                        low > 0 or high < 0,
                        high - low,
                        new["wait"][1] - new["wait"][0],
                    ]
                    if fit.slope is not None:
                        a, b, beyond = calibrated(fit, new)
                        r += [
                            a <= truth <= b,
                            a > 0 or b < 0,
                            b - a,
                            beyond,
                            abs(math.log1p(new["lift"])) / usual,
                            (a > 0 and truth <= 0) or (b < 0 and truth >= 0),
                        ]
                    out.append(r)
    return name, out


def line(key, rows):
    got = [r for r in rows if r[3]]
    n = len(got)
    if not n:
        return f"| {key} | {len(rows)} | 0 | | | | | | | | |"

    def mean(i, of=got):
        return float(np.mean([r[i] for r in of]))

    cov, aa = mean(8), " aa " in key
    asread = float(np.mean([r[8] if r[3] else r[4] for r in rows]))
    today = float(np.mean([r[4] for r in rows]))
    bar = ("met" if mean(9) <= 0.060 else "FAILED") if aa else ("met" if cov >= 0.940 else "below")
    size = " / ".join(
        "-"
        if not (q := [r[8] for r in got if lo <= r[12] < hi])
        else f"{np.mean(q):.3f} ({len(q)})"
        for lo, hi in ((0, 1), (1, 2), (2, 99))
    )
    inside = [r[8] for r in got if not r[11]]
    return (
        f"| {key} | {len(rows)} | {n / len(rows):.3f} | {cov:.3f} ± {math.sqrt(cov * (1 - cov) / n):.3f} | {mean(4):.3f} | {asread:.3f} / {today:.3f} | {mean(9):.3f} / {mean(5):.3f} | "
        f"{np.median([r[10] / r[6] for r in got]):.2f} / {np.median([r[10] / r[7] for r in got]):.2f} | {mean(13):.4f} | {size} | {np.mean(inside) if inside else math.nan:.3f} ({len(inside)}) | {sum(r[9] and not r[5] for r in got)} | {bar} |"
    )


if __name__ == "__main__":
    base, names = Path(sys.argv[1]), sys.argv[2:]
    files = sorted(p for p in base.glob("*/*.json.gz") if not names or p.parent.name in names)
    held = {}
    with ProcessPoolExecutor(4) as pool:
        for name, rows in pool.map(read, files, chunksize=4):
            for r in rows:
                held.setdefault((name, r[0], r[1], r[2]), []).append(r)
    print(
        "| world, experiments, new change | histories | learned | calibrated holds | today holds | as read: calibrated / today | decides: calibrated / today | width over today / over waiting | wrong direction | holds by size of change: under usual / to twice / above | not beyond_checked | decides where today does not | bar |"
    )
    print("|" + "---|" * 13)
    for (name, K, new, share), rows in held.items():
        print(line(f"{name}{'' if share is None else f' ({share:g})'} {new} {K}", rows))
