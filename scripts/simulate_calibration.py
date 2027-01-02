"""Draw past experiments and a new one, and keep their numbers for score_calibration.py to count.

`python scripts/simulate_calibration.py DIR JOBS [setting ...]`; worlds and seeds are those of
calibration_worlds.py.
"""

import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import calibration_worlds as sim

import increment as incr

COUNT = {  # histories; the winners to 30 experiments, no more than 100 elsewhere
    "fail-both_signs": 5000,
    "fail-one_way": 5000,
    "base": 14000,
    "fail-direct": 5000,
    "fail-direct_zero": 5000,
    "fail-level": 5000,
    "fail-mostly_null": 5250,
    "direct-one-way": 1000,
    "r4": 5250,
    "sizes": 5500,
    "one-way": 6000,
    "three-arms": 5250,
    "past-500": 6000,
    "past-200000": 6000,
    "column": 1000,
    "shop-none": 1000,
    "shop-direct": 1000,
    "skewed-500": 1000,
    "r1": 20000,
    "winners": 3000,
    "skewed": 3000,
    "base-large": 2000,
}
SIZE = 25


def _arms(index, past):
    found = incr.surrogate.check(index, past, arm="arm", control="c").arms
    return [
        [
            int(a.experiment[1:]),
            a.index_log,
            a.index_log_se,
            a.outcome_log,
            a.outcome_log_se,
            a.gap_log_se,
            a.index_call,
        ]
        for a in found
    ]


def _new(s, name, h, j, new, index, share=None):
    rng = sim._rng(0, name, h, 1000 + j)
    if share is None:
        table, truth = sim._new(s, rng, new)
    else:
        m1, m2, _ = sim._effects(rng, sim.VALID2, 1)
        dr = (share - 1) * (2 * m1 + 1.5 * m2)
        table = sim._users(
            rng, sim.VALID2, sim.NEW_N.get(new, 16_000), 2, sim._pad(m1, m2, dr), 0.0
        )
        truth = (2 * m1[0] + 1.5 * m2[0] + dr[0]) / 8
    lt, wt = sim._read(table, index, sim._outcome(s))
    return {
        "new": new,
        "share": share,
        "truth": float(truth),
        "lift": lt.lift,
        "se": lt.log_lift_se,
        "df": lt.df,
        "low": lt.lift_lower,
        "high": lt.lift_upper,
        "wait": [wt.lift_lower, wt.lift_upper],
    }


def history(name, h):
    s = sim.SETTINGS[name]
    index = sim._index(s, name, 0, h, s.law)
    news = list(dict.fromkeys(n for _, n, _ in s.cells))
    most = min(max(K for K, _, _ in s.cells), 30 if s.kind == "winners" else 100)
    if s.kind == "winners":
        picked, c = [], 0
        while len(picked) < most:
            c += 1
            a = _arms(index, {"e1": sim._candidate(name, 0, h, c)})
            if a and a[0][-1] == "higher":
                picked.append(c)
        out = []
        for share in s.outcomes:
            past = {f"e{i}": sim._candidate(name, 0, h, c, share) for i, c in enumerate(picked, 1)}
            out.append(
                {
                    "share": share,
                    "arms": _arms(index, past),
                    "new": [_new(s, name, h, j, n, index, share) for j, n in enumerate(news)],
                }
            )
        return out
    past = {}
    for k in range(1, most + 1):
        rng = sim._rng(0, name, h, k)
        past[f"e{k}"] = (
            sim._shop(rng, 16_000, rng.normal(0, 0.01), rng.normal(*s.law.direct))
            if s.kind == "shop"
            else sim._past(s, rng)
        )
    return [
        {
            "share": None,
            "arms": _arms(index, past),
            "new": [_new(s, name, h, j, n, index) for j, n in enumerate(news)],
        }
    ]


def block(job):
    name, b, out = job
    path = Path(out, name, f"{b:05d}.json.gz")
    if path.exists():
        return 0.0
    t0 = time.perf_counter()
    held = [history(name, h) for h in range(b * SIZE, (b + 1) * SIZE)]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(held, f, default=lambda v: v.item())
    tmp.rename(path)
    return time.perf_counter() - t0


if __name__ == "__main__":
    out, jobs = sys.argv[1], int(sys.argv[2])
    todo = [(n, b, out) for n in sys.argv[3:] or COUNT for b in range(COUNT[n] // SIZE)]
    with ProcessPoolExecutor(jobs) as pool:
        for i, _ in enumerate(pool.map(block, todo, chunksize=1)):
            if i % 50 == 0:
                print(i, len(todo), todo[i][0], time.strftime("%H:%M"), flush=True)
