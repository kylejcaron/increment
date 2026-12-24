"""Write cases/{mean,ratio,conversion,cuped}.json from the Kernel formulas of SPEC.md.

Run from pilot/:  ../.venv/bin/python cases/generate/runtime.py

Moments are exact rationals of the decimal inputs; square roots, logs and expm1 are taken
at 50 digits; Student-t quantiles and tails come from R. Plain mean rows are also checked
against R's t.test(var.equal = FALSE), and two are reused from tests/oracles.
"""

import json
from fractions import Fraction
from pathlib import Path

from reference import dec, exact, r, write

FIELDS = (
    "control_level",
    "treatment_level",
    "diff",
    "diff_se",
    "diff_df",
    "diff_lower",
    "diff_upper",
    "lift",
    "lift_lower",
    "lift_upper",
    "p_value",
    "reason",
)
SOURCE = (
    "pilot/cases/generate/runtime.py: SPEC.md Kernel formulas on exact rational moments at "
    "50 digits, Student-t quantiles and tails from R; infinite bounds are 'inf' and '-inf'"
)
TOLERANCE = {"rel": 1e-9}
LIMIT = Fraction(10**30)


def moments(arm, columns):
    """Exact n, mean vector and ddof-1 covariance matrix (None for one unit) of an arm."""
    z = [[exact(v) for v in arm[c]] for c in columns]
    n = len(z[0])
    m = [sum(col) / n for col in z]
    k = range(len(columns))
    s = n > 1 and [
        [sum((z[a][i] - m[a]) * (z[b][i] - m[b]) for i in range(n)) / (n - 1) for b in k] for a in k
    ]
    return n, m, s or None


def student(f, parts, n, alpha, alternative):
    """Standard error, Welch df and Student-t bounds (None on an open side) of a contrast."""
    v = sum(parts)
    df = float(v**2 / sum(p**2 / (k - 1) for p, k in zip(parts, n, strict=True)))
    se = dec(v).sqrt()
    tail = alpha if alternative != "two-sided" else alpha / 2
    half = r(f"qt({tail!r}, {df!r}, lower.tail=FALSE)") * se
    lower = None if alternative == "less" else f - half
    upper = None if alternative == "greater" else f + half
    return se, df, lower, upper


def tail(f, se, df, alternative):
    """The p-value of the Student-t test that a contrast is zero."""
    stat = float(f / se)
    p = {
        "two-sided": f"2 * pt({-abs(stat)!r}, {df!r})",
        "greater": f"pt({stat!r}, {df!r}, lower.tail=FALSE)",
        "less": f"pt({stat!r}, {df!r})",
    }[alternative]
    return float(r(p))


def pair(control, treatment, kind, adjusted, alpha, alternative):
    """The Kernel of SPEC.md for one (control, treatment) pair of exact moments."""
    out = dict.fromkeys(FIELDS)
    n, m, s = zip(control, treatment, strict=True)
    parts = (0, 1) if kind == "ratio" else (0,)
    arms, columns = (0, 1), range(len(m[0]))
    x = columns[-1]
    few = min(n) < 2
    zero = kind == "ratio" and 0 in (m[0][1], m[1][1])
    if few and (adjusted or zero):
        return out | {"reason": "too_few_units"}
    if zero:
        return out | {"reason": "zero_denominator"}
    theta = dict.fromkeys(parts, Fraction(0))
    if adjusted:
        spread = sum(s[k][x][x] / n[k] for k in arms)
        if spread == 0:
            return out | {"reason": "constant_covariate"}
        theta = {v: sum(s[k][v][x] / n[k] for k in arms) / spread for v in parts}
    share = [Fraction(k, sum(n)) for k in n]
    pooled = sum(share[k] * m[k][x] for k in arms)

    def adjusted_mean(j, v):
        """Column v's adjusted mean in arm j and its gradient [k][c] in every arm's means."""
        gradient = [
            [(c == v) * (j == k) - theta[v] * (c == x) * ((j == k) - share[k]) for c in columns]
            for k in arms
        ]
        return m[j][v] - theta[v] * (m[j][x] - pooled), gradient

    def level(j):
        """The level of arm j and its gradient [k][c] in every arm's means."""
        y, dy = adjusted_mean(j, 0)
        if kind != "ratio":
            return y, dy
        w, dw = adjusted_mean(j, 1)
        return y / w, [[(dy[k][c] - y / w * dw[k][c]) / w for c in columns] for k in arms]

    def variances(g):
        """Each arm's share g' S g / n of the variance of a contrast with gradient g(k, c)."""
        return [
            sum(g(k, a) * s[k][a][b] * g(k, b) for a in columns for b in columns) / n[k]
            for k in arms
        ]

    (lc, dlc), (lt, dlt) = level(0), level(1)
    d = lt - lc
    levels = {"control_level": float(lc), "treatment_level": float(lt), "diff": float(d)}
    if few:
        return out | levels | {"reason": "too_few_units"}
    spreads = [s[k][c][c] for k in arms for c in columns]
    if max(abs(lc), abs(lt)) > LIMIT or any(
        v and not 1 / LIMIT**2 <= v <= LIMIT**2 for v in spreads
    ):
        return out | {"reason": "out_of_range"}
    out |= levels
    d_parts = variances(lambda k, c: dlt[k][c] - dlc[k][c])
    if sum(d_parts) == 0:
        return out | {"reason": "zero_variance"}
    se, df, lower, upper = student(dec(d), d_parts, n, alpha, alternative)
    out |= {
        "diff_se": float(se),
        "diff_df": df,
        "diff_lower": "-inf" if lower is None else float(lower),
        "diff_upper": "inf" if upper is None else float(upper),
    }
    if lc <= 0 or lt <= 0:
        p = tail(dec(d), se, df, alternative)
        return out | {"p_value": p, "reason": "nonpositive_level"}
    g = dec(lt / lc).ln()
    g_parts = variances(lambda k, c: dlt[k][c] / lt - dlc[k][c] / lc)
    se, df, lower, upper = student(g, g_parts, n, alpha, alternative)
    return out | {
        "lift": float(g.exp() - 1),
        "lift_lower": -1.0 if lower is None else float(lower.exp() - 1),
        "lift_upper": "inf" if upper is None else float(upper.exp() - 1),
        "p_value": tail(g, se, df, alternative),
    }


def check_welch(control, treatment, alpha, alternative, expected):
    """Assert a plain mean row equals R's t.test(var.equal = FALSE) to the file tolerance."""
    c, t = (", ".join(map(repr, arm["y"])) for arm in (control, treatment))
    side = alternative.replace("-", ".")
    r(
        f"{{tt <- t.test(c({t}), c({c}), var.equal=FALSE, conf.level={1 - alpha!r}, "
        f"alternative='{side}'); 0}}"
    )
    theirs = {
        "diff": "tt$estimate[1] - tt$estimate[2]",
        "diff_se": "tt$stderr",
        "diff_df": "tt$parameter",
        "diff_lower": "tt$conf.int[1]",
        "diff_upper": "tt$conf.int[2]",
    }
    if expected["lift"] is None:
        theirs["p_value"] = "tt$p.value"
    for field, expression in theirs.items():
        ours, value = float(expected[field]), float(r(expression))
        assert ours == value or abs(ours - value) <= 1e-9 * abs(value), (field, ours, value)


def case(
    id, arms, kind="mean", *, covariate=False, alpha=0.05, alternative="two-sided", control="C"
):
    """One runtime case: the input as given and the expected row of every treatment arm."""
    columns = ["y"] + ["w"] * (kind == "ratio") + ["x"] * covariate
    arms = {label: {c: arm[c] for c in columns} for label, arm in arms.items()}
    exact_moments = {label: moments(arm, columns) for label, arm in arms.items()}
    expected = {
        label: pair(
            exact_moments[control], exact_moments[label], kind, covariate, alpha, alternative
        )
        for label in sorted(arms)
        if label != control
    }
    for label, row in expected.items():
        if kind == "mean" and not covariate and row["diff_se"] is not None:
            check_welch(arms[control], arms[label], alpha, alternative, row)
    metric = {"kind": kind, "covariate": covariate}
    given = {"arms": arms, "control": control, "metric": metric}
    return {
        "id": id,
        "input": given | {"alpha": alpha, "alternative": alternative},
        "expected": expected,
    }


def reused(welch):
    """A case of tests/oracles/fixtures/welch_t.json with R's own five numbers kept."""
    given = welch["input"]
    names = {"C": "control", "T": "treatment"}
    arms = {label: {"y": [float(v) for v in given[name]]} for label, name in names.items()}
    row = case("r_" + welch["id"], arms, alpha=given["alpha"])
    theirs = {
        "diff": "diff",
        "diff_se": "se",
        "diff_df": "df",
        "diff_lower": "lower",
        "diff_upper": "upper",
    }
    for field, name in theirs.items():
        assert abs(row["expected"]["T"][field] - welch[name]) <= 1e-12 * abs(welch[name])
        row["expected"]["T"][field] = welch[name]
    return row


def ones(successes, n):
    """A 0/1 outcome column."""
    return {"y": [1] * successes + [0] * (n - successes)}


SMALL_C = {"y": [5.2, 6.1, 4.8, 5.9, 5.5]}
SMALL_T = {"y": [6.0, 6.9, 5.4, 6.6, 6.3, 5.8]}
SMALL_U = {"y": [6.89, 9.18, 10.44, 7.34, 11.36, 10.49, 8.8, 9.31, 11.0]}
SMALL_V = {"y": [6.4, 5.1, 6.8, 5.7, 6.2, 5.6, 7.0]}
OFFSET_C = {
    "y": [
        999983133,
        1000014240,
        1000016515,
        1000012590,
        1000013710,
        999994433,
        1000016107,
        1000008369,
        1000015610,
        999987653,
    ]
}
OFFSET_T = {
    "y": [
        1000012992,
        1000026431,
        1000013136,
        1000012718,
        1000012562,
        1000039315,
        1000019242,
        1000020588,
        1000019757,
        1000027321,
        1000031264,
        1000014090,
    ]
}
NEGATIVE_C = {"y": [-0.54, -1.61, -0.54, -1.84, 1.97, -2.45, 0.06, -4.8, -0.99]}
NEGATIVE_T = {"y": [3.46, -2.8, 1.05, 1.12, 1.93, -0.24, 0.37, -3.13, -1.61, 1.77, -2.8]}

RATIO_C = {
    "y": [3.82, 7.36, 8.96, 1.96, 6.41, 18.94, 13.75, 2.03, 4.21, 7.76],
    "w": [3, 3, 3, 1, 2, 7, 7, 2, 1, 4],
    "x": [1.5, 3.2, 6.7, 2.4, 7.4, 15.4, 9.9, 0.1, 4.9, 9.5],
}
RATIO_T = {
    "y": [24.01, 8.33, 21.55, 21.0, 19.38, 8.19, 14.42, 12.57, 20.88, 14.33],
    "w": [8, 3, 7, 8, 6, 3, 5, 4, 7, 7],
    "x": [19.8, 4.2, 15.3, 20.0, 15.9, 3.1, 11.4, 7.7, 15.4, 10.5],
}
RATIO_U = {
    "y": [6.2, 9.1, 2.93, 10.78, 4.57, 10.78, 7.0, 18.06, 12.06, 5.27, 0.32, 14.71, 20.69]
    + [10.83, 21.82, 18.91],
    "w": [4, 4, 1, 5, 2, 4, 3, 7, 4, 2, 1, 6, 8, 4, 8, 7],
}
RATIO_V = {
    "y": [4.18, 9.7, 6.37, 14.83, 10.75, 10.0, 17.26, 11.21, 13.83],
    "w": [2, 4, 1, 5, 5, 4, 7, 5, 5],
}
RATIO_ZERO = {"y": [0.5, 1.25, 0.0, 2.0, 0.75, 1.5], "w": [0, 0, 0, 0, 0, 0]}
RATIO_X = {
    "y": [5.71, 13.02, 8.64, 15.33, 3.12, 10.05, 19.46, 7.58],
    "w": [2, 5, 3, 6, 1, 4, 7, 3],
}
PRICE_C = {"y": [29.97, 79.92, 9.99, 69.93, 39.96], "w": [3, 8, 1, 7, 4]}
PRICE_T = {"y": [26.97, 8.99, 71.92, 17.98, 80.91], "w": [3, 1, 8, 2, 9]}

WEAK_C = {
    "y": [12.35, 13.06, 7.61, 19.58, 12.1, 8.06, 13.03, 18.17, 11.58, 18.85, 17.33, 11.13],
    "x": [4.1, 2.0, 5.3, 14.6, 13.4, 13.9, 6.4, 9.0, 5.7, 11.0, 3.3, 8.6],
}
WEAK_T = {
    "y": [16.62, 15.23, 19.03, 13.81, 14.74, 12.82, 15.82, 14.5, 21.83, 13.86, 16.57, 20.69],
    "x": [1.7, 16.1, 3.7, 9.2, 14.0, 5.4, 4.7, 4.7, 23.6, 12.6, 13.5, 9.4],
}
STRONG_C = {
    "y": [13.47, 11.4, 9.66, 12.67, 13.22, 8.64, 13.29, 12.51, 19.65, 10.83, 5.74, 9.33],
    "x": [13.9, 10.4, 8.8, 12.9, 13.3, 7.2, 10.7, 12.8, 19.4, 8.3, 4.5, 8.3],
}
STRONG_T = {
    "y": [10.21, 13.92, 13.98, 13.96, 8.28, 5.39, 8.83, 13.28, 10.67, 17.18, 10.84, 10.85],
    "x": [8.3, 12.7, 11.5, 12.6, 5.4, 2.6, 5.9, 10.6, 7.9, 16.6, 5.8, 9.2],
}
STRONG_U = {
    "y": [8.77, 9.77, 7.02, 13.36, 7.32, 10.27, 18.89, 14.46, 17.59, 10.12, 6.92, 15.54, 16.0]
    + [8.0, 13.11, 12.3, 10.04, 13.43, 13.4, 16.57],
    "x": [6.9, 11.2, 3.9, 11.5, 6.1, 8.8, 21.5, 13.1, 14.9, 8.2, 6.5, 9.5, 11.9, 3.8, 6.2, 11.1]
    + [5.6, 12.0, 5.2, 12.9],
}
STRONG_V = {
    "y": [15.07, 9.66, 15.12, 14.84, 19.31, 7.33, 9.18, 23.91, 9.74, 8.58],
    "x": [10.3, 7.1, 14.0, 13.5, 13.6, 7.4, 12.1, 22.3, 9.8, 6.2],
}
STRONG_W = {
    "y": [11.62, 15.4, 9.31, 13.05, 8.1, 18.2, 10.74, 14.33, 12.0, 9.95, 15.48],
    "x": [9.1, 14.2, 6.3, 11.8, 4.9, 17.5, 8.0, 12.4, 10.6, 7.2, 15.1],
}
BINARY_C = {
    "y": [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1],
    "x": [2, 4, 1, 0, 5, 2, 2, 1, 3, 1, 3, 2, 2, 1, 6, 3, 2, 2, 2, 4],
}
BINARY_T = {
    "y": [1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0],
    "x": [4, 3, 1, 3, 1, 3, 0, 4, 4, 1, 3, 2, 1, 6, 3, 2, 1, 6, 2, 2],
}


def constant(arm, value):
    """The arm with its covariate replaced by one value."""
    return {"y": arm["y"], "x": [value] * len(arm["y"])}


def main():
    """Write the four runtime families."""
    oracle = Path(__file__).parents[3] / "tests/oracles/fixtures/welch_t.json"
    small = {"C": SMALL_C, "T": SMALL_T}
    negative = {"C": NEGATIVE_C, "T": NEGATIVE_T}
    huge = {"y": [2e30, 2.5e30, 3e30]}
    mean = [reused(welch) for welch in json.loads(oracle.read_text())["cases"]] + [
        case("offset_1e9", {"C": OFFSET_C, "T": OFFSET_T}),
        case("three_arms", {"A": SMALL_V, "B": SMALL_C, "D": SMALL_U}, control="B"),
        case("greater", small, alternative="greater"),
        case("less", small, alternative="less"),
        case("alpha_0.01", small, alpha=0.01),
        case(
            "constant_control", {"C": {"y": [4.0] * 5}, "T": {"y": [4.6, 5.3, 3.9, 5.0, 4.4, 5.8]}}
        ),
        case("zero_variance", {"C": {"y": [3.0] * 4}, "T": {"y": [3.5] * 5}}),
        case("nonpositive_level", negative),
        case("nonpositive_level_less", negative, alternative="less"),
        case("too_few_units", {"C": {"y": [1.0, 2.0, 3.0]}, "T": {"y": [4.0]}}),
        case("out_of_range", {"C": SMALL_C, "T": huge}),
    ]
    typical = {"C": RATIO_C, "T": RATIO_T}
    ratio = [
        case("typical", typical, "ratio"),
        case("unequal_n", {"C": RATIO_C, "T": RATIO_U}, "ratio"),
        case("three_arms", {"C": RATIO_C, "V": RATIO_V, "X": RATIO_X}, "ratio"),
        case("greater", typical, "ratio", alternative="greater"),
        case("one_ratio_per_arm", {"C": PRICE_C, "T": PRICE_T}, "ratio"),
        case("zero_denominator", {"C": RATIO_C, "T": RATIO_ZERO}, "ratio"),
    ]
    tenth = {"C": ones(12, 120), "T": ones(18, 120)}
    conversion = [
        case("rate_10", tenth, "conversion"),
        case("rate_50", {"C": ones(30, 60), "T": ones(36, 60)}, "conversion"),
        case("unequal_n", {"C": ones(20, 200), "T": ones(9, 60)}, "conversion"),
        case("no_successes", {"C": ones(6, 50), "T": ones(0, 40)}, "conversion"),
        case("all_successes", {"C": ones(30, 50), "T": ones(50, 50)}, "conversion"),
        case("sparse", {"C": ones(3, 100), "T": ones(5, 100)}, "conversion"),
        case("less", tenth, "conversion", alternative="less"),
    ]
    strong = {"C": STRONG_C, "T": STRONG_T}
    flat = {"C": constant(STRONG_C, 5.0), "T": constant(STRONG_T, 5.0)}
    cuped = [
        case("weak_covariate", {"C": WEAK_C, "T": WEAK_T}, covariate=True),
        case("strong_covariate", strong, covariate=True),
        case("unequal_n", {"C": STRONG_C, "T": STRONG_U}, covariate=True),
        case("three_arms", {"C": STRONG_C, "V": STRONG_V, "W": STRONG_W}, covariate=True),
        case("greater", strong, covariate=True, alternative="greater"),
        case("ratio", typical, "ratio", covariate=True),
        case("conversion", {"C": BINARY_C, "T": BINARY_T}, "conversion", covariate=True),
        case("constant_covariate", flat, covariate=True),
    ]
    families = {"mean": mean, "ratio": ratio, "conversion": conversion, "cuped": cuped}
    for family, cases in families.items():
        write(family, SOURCE, TOLERANCE, cases)


if __name__ == "__main__":
    main()
