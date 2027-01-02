"""The worlds in which a long-term row calibrated on past experiments is simulated.

`uv run python scripts/simulate_calibration.py --self-test` checks the arithmetic; `--list` shows the
settings; `--settings NAME ... --out DIR` simulates; `--report DIR` reads the bars.
"""

import argparse
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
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
from scipy import integrate, special, stats

import increment as incr

ALPHA = 0.05
BLOCK = 25  # histories per file
COVERAGE, AA, TOLERANCE = 0.940, 0.060, 0.006
CLEAR = 0.02  # a guardrail's margin, on the lift
LABELS = ("c", "t", "u", "v")

_gx, _gw = np.polynomial.legendre.leggauss(128)
GL_X, GL_W = (_gx + 1) / 2, _gw / 2  # Gauss-Legendre on (0, 1)

ERR = math.sqrt(11.3125 * 4 / 16000)  # the standard error of the valid index's effect
SQ2 = math.sqrt(2.0)
SPEND_MEAN = 0.3 * math.exp(3 + 1.6**2 / 2)  # spend k: 0 for 70%, lognormal(3, 1.6) else
SPEND_2 = 0.3 * math.exp(2 * 3 + 2 * 1.6**2)
SPEND_SD = math.sqrt(SPEND_2 - SPEND_MEAN**2)
SPEND_SCALE = math.sqrt(100 + 30 * SPEND_MEAN + 2.25 * SPEND_2)
SHOP_REPEAT = 60 + 12 * 5 * math.gamma(2.5)  # 60 + 12 E sqrt(spend), spend ~ gamma(2, 25)
SHOP_CONTROL = 0.2 * (50 + SHOP_REPEAT) + 50
# (more buyers, repeat revenue) of each shop change; the note's lifts are -1.18% and -3.18%.
SHOP_CHANGE = {"hidden-primary": (0.01, -0.10), "hidden-guard": (0.0, -0.10)}
NEW_N = {"x10": 160_000, "x25": 400_000}
WINNERS, WINNER_CAP = 100, 20_000


# --- The slope and the spread -------------------------------------------------------------------


class Slope(NamedTuple):
    learned: bool
    reason: str | None  # "too_few_experiments" or "index_barely_moved", else None
    b: float
    var_b: float
    tau2: float  # the spread's mean, over experiments
    vbar: float  # the weighted mean of the arms' sampling variances
    K: int  # experiments


def _estimate(x, y, sx, sy, c):
    """The slope with its two-step weights; returns the slope and the final weights."""
    sx2, sy2, J = sx * sx, sy * sy, len(x)
    w = 1 / sy2
    b0 = np.sum(w * (x * y - c)) / np.sum(w * (x * x - sx2))
    v = sy2 - 2 * b0 * c + b0 * b0 * sx2
    r = y - b0 * x
    wv = 1 / v
    spare = wv.sum() - (wv * wv).sum() / wv.sum()
    tau0 = max(0.0, (np.sum(wv * r * r) - (J - 1)) / spare)
    w = 1 / (v + tau0)
    return np.sum(w * (x * y - c)) / np.sum(w * (x * x - sx2)), w


def _tau2(r2, v, n_group, K):
    """The mean spread: the integral of 1 - C(t), substituted onto (0, 1) and Gauss-Legendre."""
    s = v.mean() + r2.mean()
    t = s * (1 / GL_X**2 - 1)
    q = (r2[None, :] / (v[None, :] + t[:, None])) @ (1 / n_group)
    return float(np.sum(GL_W * special.chdtr(K - 1, q) * 2 * s / GL_X**3))


def learn(x, y, sx, sy, c, group) -> Slope:
    """The slope of arm outcomes on index effects; `group` names each arm's experiment."""
    groups, idx, counts = np.unique(group, return_inverse=True, return_counts=True)
    K = len(groups)
    if K < 4:
        return Slope(False, "too_few_experiments", math.nan, math.nan, math.nan, math.nan, K)
    b, w = _estimate(x, y, sx, sy, c)
    sx2 = sx * sx
    d = np.sum(w * (x * x - sx2))
    per = np.bincount(
        idx, weights=w * np.sqrt(2 * sx2 * sx2 + 4 * np.maximum(x * x - sx2, 0) * sx2)
    )
    if d <= stats.norm.isf(ALPHA / 2) * math.sqrt(np.sum(per * per)):
        return Slope(False, "index_barely_moved", math.nan, math.nan, math.nan, math.nan, K)
    left = np.array(
        [
            _estimate(x[idx != k], y[idx != k], sx[idx != k], sy[idx != k], c[idx != k])[0]
            for k in range(K)
        ]
    )
    var_b = (K - 1) / K * np.sum((left - left.mean()) ** 2)
    v = sy * sy - 2 * b * c + b * b * sx2
    tau2 = _tau2((y - b * x) ** 2, v, counts[idx], K)
    return Slope(True, None, b, var_b, tau2, float(np.sum(w * v) / np.sum(w)), K)


def calibrate(L, row) -> tuple[float, float]:
    """The calibrated interval of the log lift: `b e` with the t of Satterthwaite's degrees."""
    e, S, b, K = math.log1p(row.lift), row.log_lift_se, L["b"], L["K"]
    var_b, tau2, vbar, df_row = L["var_b"], L["tau2"], L["vbar"], row.df or math.inf
    bS2 = (b * S) ** 2
    ev = (e * e + S * S) * var_b
    V = bS2 + ev + tau2
    spread_df = min((tau2 + vbar) ** 2 / (K - 1), tau2 * tau2)
    nu = min(V * V / (bS2 * bS2 / df_row + ev * ev / (K - 1) + spread_df), df_row)
    half = stats.t.isf(ALPHA / 2, nu) * math.sqrt(V)
    return b * e - half, b * e + half


# --- Worlds ---------------------------------------------------------------------------------------


class Law(NamedTuple):
    m1: tuple[float, float] = (0.0, 0.0)  # mean and spread of an experiment's effect on s1
    m2: tuple[float, float] = (0.0, 0.0)  # and on s2
    direct: tuple[float, float] = (0.0, 0.0)  # and straight on y
    null: float = 0.0  # share of experiments whose s1 effect is zero
    absolute: bool = False  # the s1 effect is taken in absolute value
    level: float = 0.0
    confounded: bool = False
    skew: bool = False


def valid(r: float) -> Law:
    """Index effects as large as r times their standard error."""
    return Law(m1=(0.0, r * ERR / (2 * SQ2)), m2=(0.0, r * ERR / (1.5 * SQ2)))


VALID2 = valid(2.0)
FAIL = {
    "one_way": Law(m1=(0.10, 0.05), m2=(0.05, 0.0), confounded=True),
    "both_signs": Law(m1=(0.0, 0.15), m2=(0.05, 0.0), confounded=True),
    "mostly_null": Law(m1=(0.15, 0.10), m2=(0.05, 0.0), confounded=True, null=0.7),
    "direct": Law(m1=(0.10, 0.05), m2=(0.05, 0.0), direct=(0.10, 0.10)),
    "direct_zero": Law(m1=(0.10, 0.05), m2=(0.05, 0.0), direct=(0.0, 0.10)),
    "level": Law(m1=(0.10, 0.05), m2=(0.05, 0.0), level=2.4),
}
LABEL_LAW = Law(direct=(0.0, 0.0))  # shop: only the direct effect varies


def _effects(rng, law, k):
    m1 = rng.normal(*law.m1, k)
    if law.null:
        m1 = np.where(rng.random(k) < law.null, 0.0, m1)
    if law.absolute:
        m1 = np.abs(m1)
    return m1, rng.normal(*law.m2, k), rng.normal(*law.direct, k)


def _pad(*arrays):
    return tuple(np.concatenate(([0.0], a)) for a in arrays)


def _users(rng, law, n, arms, eff, level):
    """Users of one experiment whose arms take turns; `eff` has the control's zero first."""
    arm = np.arange(n) % arms
    m1, m2, dr = (e[arm] for e in eff)
    x = rng.standard_normal(n)
    u = rng.standard_normal(n) if law.confounded else np.zeros(n)
    if law.skew:
        k = np.where(rng.random(n) < 0.7, 0.0, rng.lognormal(3.0, 1.6, n))
        z1 = (k - SPEND_MEAN) / SPEND_SD
        zy = rng.standard_normal(n) * (10 + 1.5 * k) / SPEND_SCALE
    else:
        z1 = rng.standard_normal(n)
        zy = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    s1 = 1 + 0.5 * x + 0.7 * u + m1 + z1
    s2 = 2 + 0.3 * x + m2 + z2
    y = 3 + 2 * s1 + 1.5 * s2 + 0.8 * x + 2 * u + dr + level + 3 * zy
    labels = np.array(LABELS[:arms])[arm]
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x, "arm": labels})


def _shop(rng, n, more, direct):
    arm = np.arange(n) % 2
    treated = arm == 1
    bought = rng.random(n) < 0.2 + more * treated
    spend = bought * rng.gamma(2.0, 25.0, n)
    before = rng.gamma(2.0, 10.0, n)
    repeat = bought * (60.0 + 12.0 * np.sqrt(spend)) * rng.gamma(4.0, 0.25, n)
    repeat = repeat * (1.0 + direct * treated)
    revenue = spend + repeat + 2.0 * before + rng.gamma(2.0, 5.0, n)
    return pl.DataFrame(
        {
            "revenue_180d": revenue,
            "revenue_14d": spend,
            "bought_14d": bought.astype(float),
            "pre_revenue": before,
            "arm": np.where(treated, "t", "c"),
        }
    )


def _shop_lift(more, direct):
    treated = (0.2 + more) * (50 + SHOP_REPEAT * (1 + direct)) + 50
    return treated / SHOP_CONTROL - 1


def _size(rng, s):
    if s.sizes:
        return 2 * round(math.exp(rng.uniform(math.log(800), math.log(80_000))))
    return 16_000 if s.arms == 2 else 32_000


def _past(s, rng):
    n = _size(rng, s)
    return _users(rng, s.law, n, s.arms, _pad(*_effects(rng, s.law, s.arms - 1)), s.law.level)


def _new_effects(rng, law, kind):
    m1, m2, dr = _effects(rng, law, 1)
    zero = np.zeros(1)
    if kind == "aa":
        return zero, zero, zero
    if kind == "still":
        return zero, zero, dr
    if kind == "reversed":
        return -m1, -m2, dr
    if kind == "far":
        return 2.5 * m1, 2.5 * m2, dr
    if kind == "s2only":
        return zero, rng.normal(*VALID2.m2, 1), zero
    return m1, m2, dr


def _new(s, rng, kind):
    """A new experiment and its true lift."""
    if s.kind == "shop":
        more, direct = SHOP_CHANGE[kind]
        return _shop(rng, 16_000, more, direct), _shop_lift(more, direct)
    m1, m2, dr = _new_effects(rng, s.law, kind)
    n = NEW_N.get(kind, 16_000)
    table = _users(rng, s.law, n, 2, _pad(m1, m2, dr), s.law.level)
    return table, (2 * m1[0] + 1.5 * m2[0] + dr[0]) / (8 + s.law.level)


# --- One history ----------------------------------------------------------------------------------


def _rng(seed, name, h, k):
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode()), h, k]))


def _num(v):
    return None if v is None or not math.isfinite(v) else float(v)


def _learn(arms, K):
    """The slope over the arms of the first K experiments, with the calls those arms made."""
    sel = [a for a in arms if int(a.experiment[1:]) <= K]
    out = {
        "hi": bool(sel) and all(a.index_call == "higher" for a in sel),
        "lo": bool(sel) and all(a.index_call == "lower" for a in sel),
    }
    rows = [
        a
        for a in sel
        if None not in (a.index_log, a.index_log_se, a.outcome_log, a.outcome_log_se, a.gap_log_se)
    ]
    if not rows:
        return out | {
            "learned": False,
            "reason": "too_few_experiments",
            "b": None,
            "var_b": None,
            "tau2": None,
            "vbar": None,
            "K": 0,
        }
    x = np.array([a.index_log for a in rows], float)
    y = np.array([a.outcome_log for a in rows], float)
    sx = np.array([a.index_log_se for a in rows], float)
    sy = np.array([a.outcome_log_se for a in rows], float)
    gap = np.array([a.gap_log_se for a in rows], float)
    group = np.array([int(a.experiment[1:]) for a in rows])
    fit = learn(x, y, sx, sy, (sy * sy + sx * sx - gap * gap) / 2, group)
    return out | {
        "learned": fit.learned,
        "reason": fit.reason,
        "b": _num(fit.b),
        "var_b": _num(fit.var_b),
        "tau2": _num(fit.tau2),
        "vbar": _num(fit.vbar),
        "K": fit.K,
    }


def _width(row):
    return None if row.lift_lower is None else row.lift_upper - row.lift_lower


def _cell(L, lt, wt, truth):
    """One history's numbers for one cell; `lt` and `wt` are the long-term and waiting rows."""
    rec = {"learned": L["learned"], "hi": L["hi"], "lo": L["lo"], "w_wait": _width(wt)}
    if lt.lift is None or lt.log_lift_se is None:
        miss = {
            "cov_today": False,
            "dec_today": False,
            "cov_cal": False if L["learned"] else None,
            "dec_cal": False if L["learned"] else None,
            "cov_asread": False,
            "dec_asread": False,
            "viol": False,
            "no_lift": True,
            "w_cal": None,
            "w_today": None,
            "better_today": False,
            "clears_today": False,
            "better_asread": False,
            "clears_asread": False,
        }
        return rec | miss
    lo_t, hi_t = lt.lift_lower, lt.lift_upper
    cov_t, dec_t = lo_t <= truth <= hi_t, lo_t > 0 or hi_t < 0
    rec |= {
        "no_lift": False,
        "cov_today": cov_t,
        "dec_today": dec_t,
        "w_today": hi_t - lo_t,
        "better_today": lo_t > 0,
        "clears_today": lo_t > -CLEAR,
    }
    if not L["learned"]:
        return rec | {
            "cov_cal": None,
            "dec_cal": None,
            "viol": False,
            "w_cal": None,
            "cov_asread": cov_t,
            "dec_asread": dec_t,
            "better_asread": lo_t > 0,
            "clears_asread": lo_t > -CLEAR,
        }
    lo, hi = calibrate(L, lt)
    lo_l, hi_l = math.expm1(lo), math.expm1(hi)
    cov_c, dec_c = lo_l <= truth <= hi_l, lo_l > 0 or hi_l < 0
    return rec | {
        "cov_cal": cov_c,
        "dec_cal": dec_c,
        "viol": bool(dec_c and not dec_t),
        "w_cal": hi_l - lo_l,
        "cov_asread": cov_c,
        "dec_asread": dec_c,
        "better_asread": lo_l > 0,
        "clears_asread": lo_l > -CLEAR,
    }


def _row(res, metric):
    for row in res.rows:
        if row.metric == metric and row.arm == "t":
            return row
    raise LookupError(metric)


def _read(table, index, outcome):
    lt = incr.long_term(index, name="long")
    wt = incr.mean(outcome, name="waiting")
    res = incr.analyze(table, metrics=[lt, wt], arm="arm", control="c")
    return _row(res, "long"), _row(res, "waiting")


def _index(s, name, seed, h, law):
    rng = _rng(seed, name, h, 0)
    if s.kind == "shop":
        df = _shop(rng, s.past, 0.0, 0.0)
        return incr.surrogate.fit(
            df,
            outcome="revenue_180d",
            short_term=["revenue_14d", "bought_14d"],
            covariate=["pre_revenue"],
        )
    zeros = (np.zeros(1), np.zeros(1), np.zeros(1))
    df = _users(rng, law, s.past, 1, zeros, 0.0).select(["y", "s1", "s2", "x"])
    return incr.surrogate.fit(df, outcome="y", short_term=["s1", "s2"], covariate=["x"])


def _outcome(s):
    return "revenue_180d" if s.kind == "shop" else "y"


def _history(name, seed, h):
    s = SETTINGS[name]
    index = _index(s, name, seed, h, s.law)
    if s.kind == "winners":
        return _winners(s, name, seed, h, index)
    Ks = sorted({K for K, _, _ in s.cells})
    past = {}
    for k in range(1, Ks[-1] + 1):
        rng = _rng(seed, name, h, k)
        if s.kind == "shop":
            past[f"e{k}"] = _shop(rng, 16_000, rng.normal(0, 0.01), rng.normal(*s.law.direct))
        else:
            past[f"e{k}"] = _past(s, rng)
    arms = incr.surrogate.check(index, past, arm="arm", control="c").arms
    learned = {K: _learn(arms, K) for K in Ks}
    cells = {}
    for j, new in enumerate(dict.fromkeys(n for _, n, _ in s.cells)):
        table, truth = _new(s, _rng(seed, name, h, 1000 + j), new)
        lt, wt = _read(table, index, _outcome(s))
        for K, n, _ in s.cells:
            if n == new:
                cells[f"{K}|{new}"] = _cell(learned[K], lt, wt, truth)
    return {"h": h, "cells": cells}


def _candidate(name, seed, h, c, share=None):
    rng = _rng(seed, name, h, 10_000 + c)
    m1, m2, dr = _effects(rng, VALID2, 1)
    if share is not None:
        dr = (share - 1) * (2 * m1 + 1.5 * m2)
    return _users(rng, VALID2, 16_000, 2, _pad(m1, m2, dr), 0.0)


def _winners(s, name, seed, h, index):
    """Past experiments kept for a short-term win: those whose index call is higher."""
    picked, c = [], 0
    while len(picked) < WINNERS and c < WINNER_CAP:
        c += 1
        arms = incr.surrogate.check(
            index, {"c": _candidate(name, seed, h, c)}, arm="arm", control="c"
        ).arms
        if arms and arms[0].index_call == "higher":
            picked.append(c)
    if len(picked) < WINNERS:
        raise RuntimeError(f"only {len(picked)} winners in {c} candidates")
    Ks = sorted({K for K, _, _ in s.cells})
    cells = {}
    for share in s.outcomes:
        past = {
            f"e{i}": _candidate(name, seed, h, c, share) for i, c in enumerate(picked[: Ks[-1]], 1)
        }
        arms = incr.surrogate.check(index, past, arm="arm", control="c").arms
        learned = {K: _learn(arms, K) for K in Ks}
        for j, new in enumerate(dict.fromkeys(n for _, n, _ in s.cells)):
            rng = _rng(seed, name, h, 1000 + j)
            m1, m2, _ = _effects(rng, VALID2, 1)
            dr = (share - 1) * (2 * m1 + 1.5 * m2)
            table = _users(rng, VALID2, NEW_N.get(new, 16_000), 2, _pad(m1, m2, dr), 0.0)
            lt, wt = _read(table, index, "y")
            truth = (2 * m1[0] + 1.5 * m2[0] + dr[0]) / 8
            for K, n, _ in s.cells:
                if n == new:
                    cells[f"{K}|{new}|{share:g}"] = _cell(learned[K], lt, wt, truth)
    return {"h": h, "cells": cells}


# --- Settings -------------------------------------------------------------------------------------


class Setting(NamedTuple):
    law: Law
    cells: tuple  # (K, new experiment, barred)
    past: int = 5000  # users in the index's fit
    arms: int = 2
    sizes: bool = False  # past experiments of log-uniform sizes
    kind: str = "normal"  # "normal", "shop", or "winners"
    outcomes: tuple = (1.0,)  # winners: the outcome's share of the index's effect
    far_bar: bool = True


def G(ks, news, *, barred=True):
    return tuple((k, n, barred) for k in ks for n in news)


MEASURED = ("like", "aa")
SETTINGS = {
    "base": Setting(VALID2, G((4, 6, 12, 30), MEASURED) + G((12,), ("x10", "x25", "far"))),
    "base-large": Setting(VALID2, G((100, 300), MEASURED)),
    "r0.5": Setting(valid(0.5), G((12,), MEASURED) + G((4, 6), ("like",), barred=False)),
    "r1": Setting(valid(1.0), G((12,), MEASURED) + G((4, 6), ("like",), barred=False)),
    "r4": Setting(valid(4.0), G((12,), MEASURED) + G((4, 6), ("like",), barred=False)),
    "one-way": Setting(VALID2._replace(absolute=True), G((12,), MEASURED)),
    "three-arms": Setting(VALID2, G((12,), MEASURED), arms=4),
    "sizes": Setting(VALID2, G((12,), MEASURED), sizes=True),
    "skewed": Setting(VALID2._replace(skew=True), G((12, 100), MEASURED)),
    "past-500": Setting(VALID2, G((12,), MEASURED), past=500),
    "past-200000": Setting(VALID2, G((12,), MEASURED), past=200_000),
    "skewed-500": Setting(VALID2._replace(skew=True), G((12,), MEASURED, barred=False), past=500),
    "column": Setting(Law(m1=(0.0, 2 * ERR / 2)), G((12,), ("s2only",), barred=False)),
    "direct-one-way": Setting(
        Law(m1=(0.10, 0.05), m2=(0.05, 0.0), direct=(0.10, 0.10), absolute=True),
        G((12,), ("like", "still", "reversed"), barred=False),
    ),
    "loss": Setting(VALID2, G(range(12, 41), ("like",), barred=False)),
    "winners": Setting(
        VALID2, G((4, 6, 12, 30, 100), ("like", "x25")), kind="winners", outcomes=(1.0, 0.5, 0.0)
    ),
    "shop-none": Setting(
        LABEL_LAW, G((12,), ("hidden-primary", "hidden-guard"), barred=False), kind="shop"
    ),
    "shop-direct": Setting(
        Law(direct=(0.0, 0.10)),
        G((12,), ("hidden-primary", "hidden-guard"), barred=False),
        kind="shop",
    ),
}
for _name, _held in FAIL.items():
    SETTINGS[f"fail-{_name}"] = Setting(
        _held,
        G((12, 30), ("like", "aa", "x25")) + G((12, 30), ("far",)),
        far_bar=_name in ("one_way", "both_signs"),
    )


def cell_keys(s):
    for K, new, barred in s.cells:
        for share in s.outcomes if s.kind == "winners" else (None,):
            key = f"{K}|{new}" if share is None else f"{K}|{new}|{share:g}"
            yield key, new, barred


def bar_kind(s, new, barred):
    if not barred:
        return None
    if s.kind == "winners":
        return "winners"
    if new == "aa":
        return "aa"
    if new == "far" and not s.far_bar:
        return None
    return "coverage"


# --- Blocks, stop rule, report -------------------------------------------------------------------


def _run_block(job):
    name, seed, block, b, out = job
    path = Path(out) / name / f"seed{seed}-block{block}" / f"block-{b:05d}.json"
    if path.exists():
        return
    t0 = time.perf_counter()
    hs = [_history(name, seed, h) for h in range(b * block, (b + 1) * block)]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    body = {"seconds": time.perf_counter() - t0, "histories": hs}
    tmp.write_text(json.dumps(body, default=lambda v: v.item()))
    tmp.rename(path)


def load(out, name, seed, block, known=()):
    """The histories of the contiguous blocks on disk after those `known`, and their seconds."""
    base = Path(out) / name / f"seed{seed}-block{block}"
    hist, seconds = list(known), 0.0
    b = len(hist) // block
    while (path := base / f"block-{b:05d}.json").exists():
        held = json.loads(path.read_text())
        hist += held["histories"]
        seconds += held["seconds"]
        b += 1
    return hist, seconds


def cutoffs(s, hist, most, learned, runs):
    """Per cell: the number of histories to use, or None while undetermined; and unreached."""
    P = min(len(hist), most)
    out = {}
    for key, new, barred in cell_keys(s):
        if bar_kind(s, new, barred) is None:
            out[key] = (runs if P >= runs else None, False)
            continue
        seen, cut = 0, None
        for i in range(P):
            seen += hist[i]["cells"][key]["learned"]
            if seen == learned:
                cut = i + 1
                break
        if cut is None and P >= most:
            out[key] = (P, True)
        else:
            out[key] = (cut, False)
    return out


def _rate(vals):
    v = np.array([bool(x) for x in vals if x is not None], float)
    if v.size == 0:
        return None, None
    m = v.mean()
    return m, math.sqrt(m * (1 - m) / v.size)


def _median(vals):
    v = [x for x in vals if x is not None]
    return float(np.median(v)) if v else None


def _fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def _verdict(value, bar, higher, viol):
    if value is None:
        return "unreached"
    ok = value >= bar if higher else value <= bar
    near = value >= bar - TOLERANCE if higher else value <= bar + TOLERANCE
    if viol:
        return "failed"
    return "met" if ok else ("rerun" if near else "failed")


def _cell_stats(s, key, new, barred, recs, unreached):
    learned = [r for r in recs if r["learned"]]
    cov_c, cov_c_se = _rate([r["cov_cal"] for r in learned])
    cov_a, _ = _rate([r["cov_asread"] for r in recs])
    cov_t_l, _ = _rate([r["cov_today"] for r in learned])
    cov_t, _ = _rate([r["cov_today"] for r in recs])
    dec_c, _ = _rate([r["dec_cal"] for r in learned])
    dec_a, _ = _rate([r["dec_asread"] for r in recs])
    dec_t, _ = _rate([r["dec_today"] for r in recs])
    viol = sum(bool(r["viol"]) for r in learned)
    diff = [float(r["cov_asread"]) - float(r["cov_today"]) for r in recs]
    bar = bar_kind(s, new, barred)
    if bar == "coverage":
        verdict = _verdict(cov_c, COVERAGE, True, viol)
    elif bar == "aa":
        verdict = _verdict(dec_c, AA, False, viol)
    elif bar == "winners":
        verdict = _verdict(float(np.mean(diff)), 0.0, True, viol)
    else:
        verdict = "-"
    if unreached and bar:
        verdict = "unreached"
    return {
        "n": len(recs),
        "learned": len(learned) / len(recs) if recs else None,
        "cov_cal": cov_c,
        "se": cov_c_se,
        "cov_asread": cov_a,
        "cov_today_learned": cov_t_l,
        "cov_today": cov_t,
        "dec_cal": dec_c,
        "dec_asread": dec_a,
        "dec_today": dec_t,
        "viol": viol,
        "no_lift": sum(bool(r["no_lift"]) for r in recs),
        "w_cal": _median([r["w_cal"] for r in learned]),
        "w_today": _median([r["w_today"] for r in learned]),
        "w_wait": _median([r["w_wait"] for r in learned]),
        "hi": _rate([r["hi"] for r in learned])[0],
        "lo": _rate([r["lo"] for r in learned])[0],
        "better": (
            _rate([r["better_asread"] for r in recs])[0],
            _rate([r["better_today"] for r in recs])[0],
        ),
        "clears": (
            _rate([r["clears_asread"] for r in recs])[0],
            _rate([r["clears_today"] for r in recs])[0],
        ),
        "diff_mean": float(np.mean(diff)) if diff else None,
        "diff_se": float(np.std(diff, ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else None,
        "bar": bar or "-",
        "verdict": verdict,
    }


def _line(key, st):
    return (
        f"| {key.replace('|', ' ')} | {st['n']} | {_fmt(st['learned'])} | {_fmt(st['cov_cal'])} ± {_fmt(st['se'])}"
        f" | {_fmt(st['cov_asread'])} | {_fmt(st['cov_today_learned'])} | {_fmt(st['cov_today'])}"
        f" | {_fmt(st['dec_cal'])} | {_fmt(st['dec_asread'])} | {_fmt(st['dec_today'])}"
        f" | {st['viol']} | {st['no_lift']} | {_fmt(st['w_cal'], 4)} | {_fmt(st['w_today'], 4)}"
        f" | {_fmt(st['w_wait'], 4)} | {_fmt(st['hi'])} | {_fmt(st['lo'])}"
        f" | {_fmt(st['better'][0])} / {_fmt(st['better'][1])}"
        f" | {_fmt(st['clears'][0])} / {_fmt(st['clears'][1])}"
        f" | {st['bar']} | {st['verdict']} |"
    )


def report(out, names, args):
    for name in names:
        s = SETTINGS[name]
        hist, seconds = load(out, name, args.seed, args.block)
        if not hist:
            print(f"## {name}: no blocks in {out}")
            continue
        cuts = cutoffs(s, hist, args.most, args.learned, args.runs)
        print(f"## {name}: {len(hist)} histories on disk, {seconds / len(hist):.3f} s each\n")
        print(
            "| cell | n | learned | cov calibrated | cov as read | cov today (learned)"
            " | cov today | decide calibrated | decide as read | decide today | violations | no lift"
            " | width calibrated | width today | width waiting | all higher | all lower"
            " | better as read / today | clears as read / today | bar | verdict |"
        )
        print("|" + "---|" * 21)
        for key, new, barred in cell_keys(s):
            cut, unreached = cuts[key]
            if cut is None:
                print(
                    f"| {key.replace('|', ' ')} | incomplete | | | | | | | | | | | | | | | | | | {bar_kind(s, new, barred) or '-'} | incomplete |"
                )
                continue
            recs = [h["cells"][key] for h in hist[:cut]]
            st = _cell_stats(s, key, new, barred, recs, unreached)
            print(_line(key, st))
        print()


# --- Self test and listing --------------------------------------------------------------------


def _quad(r2, v, n_group, K):
    def f(t):
        return special.chdtr(K - 1, float(np.sum(r2 / (v + t) / n_group)))

    return integrate.quad(f, 0, math.inf, limit=500, epsabs=0, epsrel=1e-11)[0]


def self_test():
    rng = np.random.default_rng(1)
    worst = 0.0
    for K in (4, 5, 12, 100, 300):
        n_group = rng.integers(1, 3, K).astype(float)
        r2, v = rng.chisquare(1, K) * 1.0, rng.lognormal(0, 0.8, K)
        got = _tau2(r2, v, n_group, K)
        ref = _quad(r2, v, n_group, K)
        worst = max(worst, abs(got - ref) / abs(ref))
        print(f"tau2 K={K}: gauss-legendre {got:.10g}  quad {ref:.10g}")
    assert worst < 1e-8, worst
    for K in (4, 12, 50):
        r2 = rng.chisquare(1, K) * 1.0
        v0 = 0.7
        ss = float(np.sum(r2))
        closed = ss * special.chdtr(K - 3, ss / v0) / (K - 3) - v0 * special.chdtr(K - 1, ss / v0)
        got = _tau2(r2, np.full(K, v0), np.ones(K), K)
        print(f"equal v K={K}: closed form {closed:.10g}  integral {got:.10g}")
        assert abs(got - closed) < 1e-7 * max(1.0, abs(closed)), (got, closed)
    # Known answers: a published estimator with no covariance, and four arms by hand.
    x = [0.031, -0.024, 0.047, 0.012, -0.038, 0.026, 0.041, -0.015, 0.055, 0.008, -0.029, 0.036]
    y = [0.027, -0.018, 0.035, 0.016, -0.033, 0.014, 0.039, -0.019, 0.041, 0.011, -0.016, 0.030]
    one = np.ones(12)
    L = learn(np.array(x), np.array(y), 0.010 * one, 0.012 * one, 0.0 * one, np.arange(12))
    assert abs(L.b - 0.87883101658013751) < 1e-12, L
    x, y, one = np.array([2.0, 4.0, -2.0, 6.0]), np.array([2.0, 2.0, -2.0, 4.0]), np.ones(4)
    L = learn(x, y, one, one, 0.5 * one, np.arange(4))
    for got, known in (
        (L.b, 38 / 56),
        (math.sqrt(L.var_b), 0.0660437567339),
        (L.tau2, 0.7999539223),
        (L.vbar, 1 - 38 / 56 + (38 / 56) ** 2),
    ):
        assert abs(got - known) < 1e-9, (got, known)
    # A row of log lift 0.1 and error 0.05 on 500 degrees, through that slope.
    row = argparse.Namespace(lift=math.expm1(0.1), log_lift_se=0.05, df=500.0)
    parts = (L.b**2 * 0.0025, 0.0125 * L.var_b, L.tau2)
    last = min((L.tau2 + L.vbar) ** 2 / 3, L.tau2**2)
    nu = sum(parts) ** 2 / (parts[0] ** 2 / 500 + parts[1] ** 2 / 3 + last)
    half = stats.t.isf(0.025, nu) * math.sqrt(sum(parts))
    assert np.allclose(calibrate(L._asdict(), row), (0.1 * L.b - half, 0.1 * L.b + half), 1e-12)
    print("known slopes and a calibrated row: ok")
    K = 200
    x = rng.normal(0, 1, K)
    sx = np.full(K, 0.05)
    sy = np.full(K, 0.1)
    y = 0.7 * x + rng.normal(0, 0.1, K)
    L = learn(x, y, sx, sy, np.zeros(K), np.arange(K))
    print(f"slope on a line through zero (truth 0.7): {L.b:.4f}, learned {L.learned}")
    assert L.learned and abs(L.b - 0.7) < 0.05
    assert not learn(x[:3], y[:3], sx[:3], sy[:3], np.zeros(3), np.arange(3)).learned
    for name in ("normal", "shop"):
        if name == "normal":
            eff = _pad(np.array([0.1]), np.array([0.05]), np.array([0.02]))
            t = _users(rng, LABEL_LAW, 2_000_000, 2, eff, 0.0)
            y = t["y"].to_numpy()
            treated = t["arm"].to_numpy() == "t"
            lift_hat = y[treated].mean() / y[~treated].mean() - 1
            truth = (2 * 0.1 + 1.5 * 0.05 + 0.02) / 8
        else:
            t = _shop(rng, 2_000_000, 0.0, -0.10)
            y = t["revenue_180d"].to_numpy()
            treated = t["arm"].to_numpy() == "t"
            lift_hat = y[treated].mean() / y[~treated].mean() - 1
            truth = _shop_lift(0.0, -0.10)
        se = math.sqrt(y[treated].var() / treated.sum() + y[~treated].var() / (~treated).sum())
        se /= y[~treated].mean()
        print(f"{name} truth {truth:.5f}, drawn {lift_hat:.5f} (se {se:.5f})")
        assert abs(lift_hat - truth) < 4 * se
    for kind, (more, direct) in SHOP_CHANGE.items():
        print(f"shop {kind}: true lift {_shop_lift(more, direct):+.5f}")
    print("self-test ok")


def describe(names):
    for name in names:
        s = SETTINGS[name]
        print(f"{name}: kind {s.kind}, past {s.past} users, arms {s.arms}")
        for key, new, barred in cell_keys(s):
            print(f"  {key:<24} bar {bar_kind(s, new, barred) or '-'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--settings", nargs="+", metavar="NAME", help="default: all")
    ap.add_argument("--learned", type=int, default=5000)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--most", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--block", type=int, default=BLOCK, help="histories per file")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(argv)
    names = args.settings or list(SETTINGS)
    unknown = [n for n in names if n not in SETTINGS]
    if unknown:
        ap.error(f"unknown settings: {', '.join(unknown)}")
    if args.self_test:
        return self_test()
    if args.list:
        return describe(names)
    if args.report:
        return report(args.report, names, args)
    if args.out is None:
        ap.error("--out DIR is needed to simulate")
    blocks = math.ceil(args.most / args.block)
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in names:
            s = SETTINGS[name]
            t0, hist = time.perf_counter(), []
            while True:
                hist, _ = load(args.out, name, args.seed, args.block, hist)
                ready = cutoffs(s, hist, args.most, args.learned, args.runs)
                if all(cut is not None for cut, _ in ready.values()) or len(hist) >= args.most:
                    break
                nb = len(hist) // args.block
                if nb >= blocks:
                    break
                jobs = [
                    (name, args.seed, args.block, b, args.out)
                    for b in range(nb, min(nb + 2 * args.jobs, blocks))
                ]
                list(pool.map(_run_block, jobs))
            print(
                f"{name}: {len(hist)} histories, {time.perf_counter() - t0:.1f} s", file=sys.stderr
            )
    return None


if __name__ == "__main__":
    main()
