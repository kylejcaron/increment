"""Brute-force reference for the two-group model of a program's effects.

Model, in the units of the inputs, with ``a = 3 * median(se)``:

    y_i ~ N(theta_i, se_i^2)
    theta_i ~ (1 - p) N(mu, s^2) + p N(mu, b^2),  b > s
    mu ~ N(0, a^2);  s, b ~ HalfNormal(a);  p ~ Uniform(0, 1/2)

The hyperparameters are integrated on a dense tensor grid in ``(mu, s, d = b - s, p)``
over a box that holds the posterior mass: trapezoid steps in ``mu``, composite
Gauss-Legendre panels in ``s`` and ``d``, and one Gauss-Legendre rule in ``p``, which is
exact because every integrand is a polynomial of degree at most ``K + 1`` in ``p``.

The next experiment's true effect is the mixture of Normals averaged over the grid. The
mean true effect of the rows, and a weighted total of them, are read from their
characteristic function: given the hyperparameters each true effect is a two-part Normal
mixture, so the conditional characteristic function is a product over rows. Gil-Pelaez
inversion with midpoint frequencies gives its distribution function.

Every stored value is computed twice, the second time with every step halved; the
fixture records the largest change. Uses no increment code.

Regenerate with ``uv run python -m tests.oracles.generate.gen_program_effects_oracle``.
"""

from __future__ import annotations

import datetime
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import ndtr

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "program_effects.json"
ORDER = 6
TAIL = 1e-12
KEEP = 1e-11
CF_FLOOR = 1e-9


def cases():
    rng = np.random.default_rng(20261222)
    big = np.zeros(30, dtype=bool)
    big[rng.choice(30, size=2, replace=False)] = True
    theta = np.where(big, 5.0, 0.5 * rng.standard_normal(30))
    winners = theta + rng.standard_normal(30)
    return {
        "ten": (
            [0.1, -0.2, 0.3, 0.0, -0.1, 0.2, -0.3, 0.1, 0.0, 10.0],
            [1.0] * 10,
        ),
        "mixed_sizes": (
            [0.08, 0.21, -0.12, 0.45, 1.3, -0.9, 3.1, 7.5],
            [0.1, 0.17, 0.3, 0.55, 0.9, 1.6, 2.9, 5.0],
        ),
        "big_winners": ([round(float(v), 6) for v in winners], [1.0] * 30),
    }


# Weighted totals: units of one, two and every experiment.
WEIGHTS = {
    "mixed_sizes": {
        "one": [0, 0, 0, 0, 0, 0, 25, 0],
        "two": [0, 0, 0, 60, 0, 0, 0, 2],
        "all": [30, 3, 50, 1, 20, 7, 2, 100],
    }
}


def panels(lo, hi, count, *, graded=False):
    """Composite Gauss-Legendre; graded panels grow geometrically away from ``lo``."""
    nodes, weights = leggauss(ORDER)
    if graded:
        edges = np.concatenate([[lo], lo + np.geomspace(1e-3 * (hi - lo), hi - lo, count)])
    else:
        edges = np.linspace(lo, hi, count + 1)
    half = np.diff(edges)[:, None] / 2
    return (
        (edges[:-1, None] + half * (nodes + 1)).ravel(),
        (half * weights).ravel(),
    )


def trapezoid(lo, hi, count):
    x = np.linspace(lo, hi, count + 1)
    w = np.full(count + 1, (hi - lo) / count)
    w[[0, -1]] /= 2
    return x, w


def normal_log_density(x, variance):
    return -0.5 * (np.log(2 * np.pi * variance) + x * x / variance)


def log_weights(y, se, a, grid):
    """Log posterior mass of every node, unnormalized, shape (mu, s, d, p)."""
    (mu, wm), (s, ws), (d, wd), (p, wp) = grid
    s4 = s[None, :, None, None]
    b4 = (s[:, None] + d[None, :])[None, :, :, None]
    lp0 = np.log1p(-p)[None, None, None, :]
    lp1 = np.log(p)[None, None, None, :]
    out = np.empty((len(mu), len(s), len(d), len(p)))
    for start in range(0, len(mu), 8):
        m4 = mu[start : start + 8, None, None, None]
        total = -0.5 * (m4 / a) ** 2 - 0.5 * (s4**2 + b4**2) / a**2
        for yi, si in zip(y, se, strict=True):
            r = yi - m4
            total = total + np.logaddexp(
                lp0 + normal_log_density(r, si**2 + s4**2),
                lp1 + normal_log_density(r, si**2 + b4**2),
            )
        out[start : start + 8] = total
    return (
        out
        + np.log(wm)[:, None, None, None]
        + np.log(ws)[None, :, None, None]
        + np.log(wd)[None, None, :, None]
        + np.log(wp)[None, None, None, :]
    )


def axis_box(w, axis, x, *, floor):
    """The interval outside which the posterior holds less than TAIL on each side."""
    other = tuple(i for i in range(4) if i != axis)
    marginal = w.sum(axis=other)
    low = np.flatnonzero(np.cumsum(marginal) > TAIL)[0]
    high = np.flatnonzero(np.cumsum(marginal[::-1]) > TAIL)[0]
    if (low == 0 and not floor) or high == 0:
        raise RuntimeError(f"posterior mass reaches the edge of axis {axis}")
    step = np.diff(x).max()
    return (0.0 if floor else x[low] - 2 * step), x[len(x) - 1 - high] + 2 * step


def find_box(y, se, a):
    mu_box = (min(min(y), 0.0) - 8 * a, max(max(y), 0.0) + 8 * a)
    s_box = d_box = (0.0, 9 * a)
    p_rule = leggauss(6)
    for _ in range(2):
        coarse = (
            trapezoid(mu_box[0], mu_box[1], 400),
            panels(s_box[0], s_box[1], 10),
            panels(d_box[0], d_box[1], 10),
            (0.25 * (p_rule[0] + 1), 0.25 * p_rule[1]),
        )
        logw = log_weights(y, se, a, coarse)
        w = np.exp(logw - logw.max())
        w /= w.sum()
        mu_box = axis_box(w, 0, coarse[0][0], floor=False)
        s_box = axis_box(w, 1, coarse[1][0], floor=True)
        d_box = axis_box(w, 2, coarse[2][0], floor=True)
    mu = coarse[0][0][:, None, None, None]
    sd_mu = float(np.sqrt((w * mu**2).sum() - (w * mu).sum() ** 2))
    return mu_box, s_box, d_box, sd_mu


def node_table(y, se, a, grid):
    logw = log_weights(y, se, a, grid)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    (mu, _), (s, _), (d, _), (p, _) = grid
    shape = w.shape
    order = np.argsort(w, axis=None)[::-1]
    mass = np.cumsum(w.ravel()[order])
    keep = order[: np.searchsorted(mass / mass[-1], 1 - KEEP) + 1]
    i, j, k, m = np.unravel_index(keep, shape)
    weight = w.ravel()[keep]
    return {
        "w": weight / weight.sum(),
        "mu": mu[i],
        "s": s[j],
        "b": s[j] + d[k],
        "p": p[m],
        "nodes": int(np.prod(shape)),
        "kept": len(keep),
    }


def inverted(cf, *, mass, center, sd, period, nyquist):
    """Lower and upper tails of a sub-distribution of total ``mass`` from its centred
    characteristic function, by Gil-Pelaez inversion at midpoint frequencies."""
    du = 2 * np.pi / (period * sd)
    blocks = []
    while True:
        u = (len(blocks) * 8 + np.arange(8) + 0.5) * du
        if u[-1] > nyquist:
            raise RuntimeError("characteristic function has not decayed below the grid's limit")
        blocks.append(cf(u))
        if np.abs(blocks[-1]).max() < CF_FLOOR * mass:
            break
    phi = np.concatenate(blocks)
    u = (np.arange(len(phi)) + 0.5) * du
    reach = 0.375 * period * sd

    def body(x):
        x = min(max(x - center, -reach), reach)
        return (du / np.pi) * float(np.sum((np.exp(-1j * u * x) * phi).imag / u))

    return (lambda x: 0.5 * mass - body(x)), (lambda x: 0.5 * mass + body(x)), [float(du), len(u)]


def next_effect(t, *, step, frequencies):
    """Parts narrower than four ``mu`` steps are read from their characteristic
    function; summing them over ``mu`` nodes directly would give a staircase."""
    w, mu, s, b, p = (t[k] for k in ("w", "mu", "s", "b", "p"))
    narrow = [(w * (1 - p) * (s < 4 * step), s), (w * p * (b < 4 * step), b)]
    wide = [(w * (1 - p) * (s >= 4 * step), s), (w * p * (b >= 4 * step), b)]
    mass = sum(float(part.sum()) for part, _ in narrow)
    tails = (lambda x: 0.0), (lambda x: 0.0)
    used = [0.0, 0]
    if mass > 0:
        center = sum(float(part @ mu) for part, _ in narrow) / mass
        second = sum(float(part @ ((mu - center) ** 2 + sd**2)) for part, sd in narrow) / mass

        def cf(u):
            out = np.zeros(len(u), dtype=complex)
            for part, sd in narrow:
                live = np.flatnonzero(part > 0)
                for start in range(0, len(live), 4096):
                    nodes = live[start : start + 4096]
                    out += part[nodes] @ np.exp(
                        1j * u * (mu[nodes, None] - center) - 0.5 * (u * sd[nodes, None]) ** 2
                    )
            return out

        period, nyquist = frequencies
        *tails, used = inverted(
            cf, mass=mass, center=center, sd=np.sqrt(second), period=period, nyquist=nyquist
        )

    def lower_tail(x):
        return tails[0](x) + sum(float(part @ ndtr((x - mu) / sd)) for part, sd in wide)

    def upper_tail(x):
        return tails[1](x) + sum(float(part @ ndtr((mu - x) / sd)) for part, sd in wide)

    span = float(np.abs(mu).max() + 12 * b.max())
    return {
        "probability_increase": upper_tail(0.0),
        "lower": brentq(lambda x: lower_tail(x) - 0.025, -span, span, xtol=1e-13),
        "upper": brentq(lambda x: upper_tail(x) - 0.025, -span, span, xtol=1e-13),
        "narrow_mass": mass,
        "frequencies": used,
    }


def row_parts(y, se, t, sl):
    mu = t["mu"][sl, None]
    s = t["s"][sl, None]
    b = t["b"][sl, None]
    p = t["p"][sl, None]
    v = se[None, :] ** 2
    r = y[None, :] - mu
    l0 = np.log1p(-p) + normal_log_density(r, v + s**2)
    l1 = np.log(p) + normal_log_density(r, v + b**2)
    r1 = np.exp(l1 - np.logaddexp(l0, l1))
    c0, c1 = s**2 / (s**2 + v), b**2 / (b**2 + v)
    return r1, mu + c0 * r, mu + c1 * r, c0 * v, c1 * v


def average_effect(y, se, t, *, frequencies, weights=None):
    """Posterior of ``sum_i weights[i] theta_i``, by default the mean of every row.

    It is solved for weights summing to one, the scale the frequency grid is set for,
    and scaled back."""
    y, se = np.asarray(y), np.asarray(se)
    k = len(y)
    weights = np.full(k, 1 / k) if weights is None else np.asarray(weights, dtype=float)
    used = weights > 0
    mass = float(weights.sum())
    y, se, weights = y[used], se[used], weights[used] / mass
    first = second = 0.0
    for start in range(0, len(t["w"]), 4096):
        sl = slice(start, start + 4096)
        r1, m0, m1, v0, v1 = row_parts(y, se, t, sl)
        mean = (((1 - r1) * m0 + r1 * m1) * weights).sum(axis=1)
        var = (1 - r1) * (v0 + m0**2) + r1 * (v1 + m1**2) - ((1 - r1) * m0 + r1 * m1) ** 2
        var = (var * weights**2).sum(axis=1)
        first += t["w"][sl] @ mean
        second += t["w"][sl] @ (var + mean**2)
    center = float(first)
    sd = float(np.sqrt(second - first**2))

    def cf(u):
        out = np.zeros(len(u), dtype=complex)
        for start in range(0, len(t["w"]), 512):
            sl = slice(start, start + 512)
            r1, m0, m1, v0, v1 = row_parts(y, se, t, sl)
            uk = u[None, None, :] * weights[None, :, None]
            base = (
                1j * u * (m0 * weights).sum(axis=1)[:, None]
                - 1j * u * center
                - 0.5 * u**2 * (v0 * weights**2).sum(axis=1)[:, None]
            )
            step = np.exp(1j * uk * (m1 - m0)[:, :, None] - 0.5 * uk**2 * (v1 - v0)[:, :, None])
            factor = np.prod(1 - r1[:, :, None] + r1[:, :, None] * step, axis=1)
            out += t["w"][sl] @ (np.exp(base) * factor)
        return out

    period, nyquist = frequencies
    lower_tail, upper_tail, used = inverted(
        cf, mass=1.0, center=0.0, sd=sd, period=period, nyquist=nyquist
    )
    span = 12 * sd
    lower = center + brentq(lambda x: lower_tail(x) - 0.025, -span, span, xtol=1e-13)
    upper = center + brentq(lambda x: upper_tail(x) - 0.025, -span, span, xtol=1e-13)
    return {
        "estimate": mass * center,
        "lower": mass * lower,
        "upper": mass * upper,
        "frequencies": used,
    }


def solve(name, y, se, *, refine):
    y, se = np.asarray(y, dtype=float), np.asarray(se, dtype=float)
    a = 3 * float(np.median(se))
    p_rule = leggauss(len(y) // 2 + 3)
    p_nodes = (0.25 * (p_rule[0] + 1), 0.25 * p_rule[1])
    mu_box, s_box, d_box, sd_mu = find_box(y, se, a)
    mu_steps = int(np.ceil((mu_box[1] - mu_box[0]) / (sd_mu / 12))) * refine
    step = (mu_box[1] - mu_box[0]) / mu_steps
    frequencies = (40.0 * refine, 0.5 * np.pi / step)
    grid = (
        trapezoid(mu_box[0], mu_box[1], mu_steps),
        panels(s_box[0], s_box[1], 8 * refine, graded=True),
        panels(d_box[0], d_box[1], 8 * refine, graded=True),
        p_nodes,
    )
    table = node_table(y, se, a, grid)
    return {
        "next_effect": next_effect(table, step=step, frequencies=frequencies),
        "average_effect": average_effect(y, se, table, frequencies=frequencies),
        "weighted_total": {
            label: average_effect(y, se, table, frequencies=frequencies, weights=weights)
            for label, weights in WEIGHTS.get(name, {}).items()
        },
        "grid": {
            "mu": [*mu_box, mu_steps],
            "s": [*s_box, 8 * refine * ORDER],
            "d": [*d_box, 8 * refine * ORDER],
            "p": len(p_nodes[0]),
            "nodes": table["nodes"],
            "kept": table["kept"],
        },
    }


def run(job):
    name, refine = job
    y, se = cases()[name]
    start = time.perf_counter()
    result = solve(name, y, se, refine=refine)
    result["seconds"] = round(time.perf_counter() - start, 1)
    return result


def main():
    fixture = {
        "generated": datetime.date.today().isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "convergence": "each value minus the value with every step halved, over the range width",
        "cases": {},
    }
    jobs = [(name, refine) for name in cases() for refine in (1, 2)]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = dict(zip(jobs, pool.map(run, jobs), strict=True))
    for name, (y, se) in cases().items():
        base, fine = results[name, 1], results[name, 2]
        change = {}
        for part in ("next_effect", "average_effect"):
            width = fine[part]["upper"] - fine[part]["lower"]
            for key in ("lower", "upper"):
                change[f"{part}.{key}"] = abs(fine[part][key] - base[part][key]) / width
        change["next_effect.probability_increase"] = abs(
            fine["next_effect"]["probability_increase"]
            - base["next_effect"]["probability_increase"]
        )
        change["average_effect.estimate"] = abs(
            fine["average_effect"]["estimate"] - base["average_effect"]["estimate"]
        ) / (fine["average_effect"]["upper"] - fine["average_effect"]["lower"])
        totals = {}
        for label, weights in WEIGHTS.get(name, {}).items():
            got, rough = fine["weighted_total"][label], base["weighted_total"][label]
            width = got["upper"] - got["lower"]
            for key in ("estimate", "lower", "upper"):
                change[f"weighted_total.{label}.{key}"] = abs(got[key] - rough[key]) / width
            totals[label] = {"weights": weights, "total": got["estimate"]} | {
                key: got[key] for key in ("lower", "upper")
            }
        stored = ("probability_increase", "estimate", "lower", "upper")
        fixture["cases"][name] = {
            "y": list(y),
            "se": list(se),
            "next_effect": {k: v for k, v in fine["next_effect"].items() if k in stored},
            "average_effect": {k: v for k, v in fine["average_effect"].items() if k in stored},
            **({"weighted_total": totals} if totals else {}),
            "grid": {
                **fine["grid"],
                "next_effect_narrow_mass": fine["next_effect"]["narrow_mass"],
                "next_effect_frequencies": fine["next_effect"]["frequencies"],
                "average_effect_frequencies": fine["average_effect"]["frequencies"],
                "seconds": [base["seconds"], fine["seconds"]],
            },
            "largest_change_when_halved": max(change.values()),
            "change_when_halved": change,
        }
        print(
            name,
            json.dumps(fixture["cases"][name]["next_effect"]),
            json.dumps(fixture["cases"][name]["average_effect"]),
            f"largest change {max(change.values()):.2e}",
            json.dumps(fixture["cases"][name]["grid"]),
            flush=True,
        )
    OUT.write_text(json.dumps(fixture, indent=1) + "\n")


if __name__ == "__main__":
    main()
