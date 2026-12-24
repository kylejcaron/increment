"""Write cases/planning.json from the Planning formulas of SPEC.md.

Run from pilot/:  ../.venv/bin/python cases/generate/planning.py

Variances are exact rationals of the decimal inputs; the square root and log are taken at
50 digits; Normal quantiles and tails come from R.
"""

import math
from decimal import Decimal

from reference import dec, exact, r, write

SOURCE = (
    "pilot/cases/generate/planning.py: SPEC.md Planning formulas on exact rationals at "
    "50 digits, Normal quantiles and tails from R"
)
TOLERANCE = {
    "n_control": {"abs": 0},
    "n_treatment": {"abs": 0},
    "power": {"abs": 1e-9},
    "lift": {"rel": 1e-6},
}
MEAN = {"kind": "mean", "mean": 20.0, "sd": 20.0}
RATE = {"kind": "conversion", "rate": 0.3}
RATIO = {
    "kind": "ratio",
    "numerator_mean": 10.0,
    "denominator_mean": 4.0,
    "numerator_sd": 3.0,
    "denominator_sd": 1.0,
    "correlation": 0.5,
}


def cv2(baseline, scale):
    """Squared coefficient of variation with the metric's mean multiplied by scale."""
    b = {name: exact(value) for name, value in baseline.items() if name != "kind"}
    if baseline["kind"] == "mean":
        return b["sd"] ** 2 / (b["mean"] * scale) ** 2
    if baseline["kind"] == "conversion":
        return (1 - b["rate"] * scale) / (b["rate"] * scale)
    ratio = b["numerator_mean"] / b["denominator_mean"]
    y, w = b["numerator_sd"], ratio * b["denominator_sd"]
    variance = (y**2 - 2 * b["correlation"] * y * w + w**2) / b["denominator_mean"] ** 2
    return variance / (ratio * scale) ** 2


def achieved(baseline, lift, n_control, n_treatment, alpha, alternative):
    """Power of the Normal test on the log ratio."""
    lift = exact(lift)
    rho = exact(baseline.get("rho", 0))
    spread = cv2(baseline, 1) / n_control + cv2(baseline, 1 + lift) / (n_treatment or n_control)
    shift = dec(1 + lift).ln() / dec((1 - rho**2) * spread).sqrt()
    tail = alpha if alternative != "two-sided" else alpha / 2
    z = r(f"qnorm({tail!r}, lower.tail=FALSE)")
    if alternative == "two-sided":
        near, far = float(abs(shift) - z), float(-abs(shift) - z)
        return r(f"pnorm({near!r}) + pnorm({far!r})")
    return r(f"pnorm({float((shift if alternative == 'greater' else -shift) - z)!r})")


def sample_size(baseline, lift, power, alpha, alternative, allocation):
    """Smallest n_control, with its n_treatment, whose power reaches the target."""
    odds = exact(allocation) / (1 - exact(allocation))

    def margin(n):
        """Power at n_control = n, minus the target."""
        n_treatment = math.ceil(n * odds)
        return achieved(baseline, lift, n, n_treatment, alpha, alternative) - dec(exact(power))

    low, high = 0, 1
    while margin(high) < 0:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if margin(middle) >= 0 else (middle, high)
    assert min(margin(high), -margin(high - 1)) > Decimal("1e-9")
    return {"n_control": high, "n_treatment": math.ceil(high * odds)}


def power(baseline, **arguments):
    """Power at the given lift and sizes."""
    return {"power": float(achieved(baseline, **arguments))}


def mde(baseline, n_control, n_treatment, power, alpha, alternative):
    """Lift of smallest magnitude whose power reaches the target; power rises with it up to 0.5."""
    sign = -1 if alternative == "less" else 1

    def reached(magnitude):
        """Whether the power at this magnitude reaches the target."""
        lift = sign * magnitude
        return achieved(baseline, lift, n_control, n_treatment, alpha, alternative) >= dec(
            exact(power)
        )

    low, high = Decimal("1e-6"), Decimal("0.5")
    assert reached(high) and not reached(low)
    while high - low > Decimal("1e-12") * high:
        middle = (low + high) / 2
        low, high = (low, middle) if reached(middle) else (middle, high)
    return {"lift": float(sign * high)}


def case(id, solve, baseline, **arguments):
    """One planning case with every argument written out."""
    given = {"alpha": 0.05, "alternative": "two-sided"}
    given |= {"power": 0.8, "allocation": 0.5} if solve == "sample_size" else {"n_treatment": None}
    given |= {"power": 0.8} if solve == "mde" else {}
    given |= arguments
    expected = {"sample_size": sample_size, "power": power, "mde": mde}[solve](baseline, **given)
    return {"id": id, "input": {"solve": solve, "baseline": baseline} | given, "expected": expected}


def main():
    """Write the planning family."""
    anchor = {"kind": "mean", "mean": 1.0, "sd": math.sqrt(2)}
    tenth = {"kind": "conversion", "rate": 0.1}
    cases = [
        case("size_mean_anchor", "sample_size", anchor, lift=0.2),
        case("size_conversion_anchor", "sample_size", tenth, lift=0.05),
        case("size_conversion_sparse", "sample_size", tenth, lift=0.1),
        case("size_ratio", "sample_size", RATIO, lift=0.1),
        case("size_negative_lift", "sample_size", MEAN, lift=-0.05),
        case("size_greater", "sample_size", MEAN, lift=0.05, alternative="greater"),
        case("size_less", "sample_size", MEAN, lift=-0.05, alternative="less"),
        case("size_power_0.9", "sample_size", MEAN, lift=0.05, power=0.9),
        case("size_alpha_0.01", "sample_size", MEAN, lift=0.05, alpha=0.01),
        case("size_allocation_0.2", "sample_size", MEAN, lift=0.05, allocation=0.2),
        case("size_rho_0.6", "sample_size", MEAN | {"rho": 0.6}, lift=0.05),
        case("power_mean", "power", MEAN, lift=0.05, n_control=5000),
        case("power_unequal_n", "power", MEAN, lift=0.05, n_control=6000, n_treatment=2000),
        case("power_conversion", "power", RATE, lift=0.05, n_control=20000),
        case("power_ratio", "power", RATIO, lift=0.1, n_control=100),
        case("mde_mean", "mde", MEAN, n_control=5000),
        case("mde_less", "mde", MEAN, n_control=5000, alternative="less"),
        case("mde_unequal_n", "mde", MEAN, n_control=6000, n_treatment=2000),
        case("mde_conversion", "mde", RATE, n_control=20000),
        case("mde_ratio", "mde", RATIO, n_control=100),
    ]
    sizes = {c["id"]: c["expected"].get("n_control") for c in cases}
    assert (sizes["size_mean_anchor"], sizes["size_conversion_anchor"]) == (801, 57780)
    write("planning", SOURCE, TOLERANCE, cases)


if __name__ == "__main__":
    main()
