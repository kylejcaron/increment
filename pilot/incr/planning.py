"""Sample size, power and minimum detectable lift, under a normal reference on the log ratio."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, log1p, sqrt
from numbers import Real

from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr, ndtri

from incr.errors import InvalidArgument, OutOfRange, check_alpha, check_alternative, refuse

MAX_UNITS = 10**9
SMALLEST, LARGEST = 1e-30, 1e30
MIN_LIFT, MAX_LIFT = 1e-6, 100.0


def _check(
    field: str, value: object, allowed: str, route: str | None = None, *, ok: Callable[..., bool]
) -> None:
    """Refuse a declared value that is not a number, or that its range test does not pass."""
    if not isinstance(value, Real):
        route = f"pass {field} as a number"
        raise InvalidArgument("invalid_option", field=field, value=value, route=route)
    if not ok(value):
        route = route or f"pass {allowed}"
        raise OutOfRange("out_of_range", field=field, value=value, allowed=allowed, route=route)


@dataclass(frozen=True, slots=True)
class Baseline:
    """A metric before the experiment: its level, sd and covariate rho; a binary one has no sd."""

    level: float
    sd: float | None
    rho: float
    binary: bool = False

    def __post_init__(self) -> None:
        """Refuse a level or sd outside the operating range, or a rho that leaves no variance."""
        if self.binary:
            _check("rate", self.level, "1e-30 <= rate < 1", ok=lambda v: SMALLEST <= v < 1)
        else:
            for field, value in {"mean": self.level, "sd": self.sd}.items():
                allowed = f"1e-30 <= {field} <= 1e30"
                _check(field, value, allowed, ok=lambda v: SMALLEST <= v <= LARGEST)
        _check("rho", self.rho, "-1 < rho < 1", ok=lambda v: -1 < v < 1)

    @classmethod
    def mean(cls, mean: float, sd: float, *, rho: float = 0.0) -> "Baseline":
        """A mean metric."""
        return cls(mean, sd, rho)

    @classmethod
    def conversion(cls, rate: float, *, rho: float = 0.0) -> "Baseline":
        """A conversion metric, whose spread follows from its rate."""
        return cls(rate, None, rho, binary=True)

    @classmethod
    def ratio(
        cls,
        numerator_mean: float,
        denominator_mean: float,
        numerator_sd: float,
        denominator_sd: float,
        correlation: float,
        *,
        rho: float = 0.0,
    ) -> "Baseline":
        """A ratio-of-means metric, planned as the mean of its linearized ratio."""
        means = {"numerator_mean": numerator_mean, "denominator_mean": denominator_mean}
        for field, value in means.items():
            allowed = f"1e-30 <= {field} <= 1e30"
            _check(field, value, allowed, ok=lambda v: SMALLEST <= v <= LARGEST)
        sds = {"numerator_sd": numerator_sd, "denominator_sd": denominator_sd}
        for field, value in sds.items():
            allowed = f"{field} = 0 or 1e-30 <= {field} <= 1e30"
            _check(field, value, allowed, ok=lambda v: v == 0 or SMALLEST <= v <= LARGEST)
        _check("correlation", correlation, "-1 <= correlation <= 1", ok=lambda v: -1 <= v <= 1)
        level = numerator_mean / denominator_mean
        # σ_y² − 2Rρσ_yσ_w + R²σ_w² with the square completed, so rounding cannot make it negative.
        across = numerator_sd - correlation * level * denominator_sd
        within = (level * denominator_sd) ** 2 * (1 - correlation**2)
        return cls.mean(level, sqrt(across**2 + within) / denominator_mean, rho=rho)


@dataclass(frozen=True, slots=True)
class Plan:
    """A design: arm sizes, the lift it detects, and the power with which it does."""

    n_control: int
    n_treatment: int
    lift: float
    power: float
    alpha: float
    alternative: str

    @property
    def n_total(self) -> int:
        """Both arms together."""
        return self.n_control + self.n_treatment


def _cv2(baseline: Baseline, scale: float) -> float:
    """Squared coefficient of variation of an arm whose mean is the baseline's times scale."""
    mean = baseline.level * scale
    return (1 - mean) / mean if baseline.binary else (baseline.sd / mean) ** 2


def _power(
    base: Baseline, lift: float, n_c: float, n_t: float, z: float, alternative: str
) -> float:
    """Power to detect a lift, given the critical value z of the test."""
    variance = (1 - base.rho**2) * (_cv2(base, 1.0) / n_c + _cv2(base, 1.0 + lift) / n_t)
    effect = log1p(lift) / sqrt(variance)
    if alternative == "two-sided":
        return float(ndtr(abs(effect) - z) + ndtr(-abs(effect) - z))
    return float(ndtr((effect if alternative == "greater" else -effect) - z))


def _critical(alpha: float, alternative: str) -> float:
    """The critical value of the test, after refusing an alpha or alternative it cannot use."""
    check_alpha(alpha)
    check_alternative(alternative)
    if alternative != "two-sided" and alpha >= 0.5:
        reason = "a one-sided test needs a level below one half"
        refuse("out_of_range", field="alpha", value=alpha, route="alpha=0.05", reason=reason)
    return -float(ndtri(alpha / 2 if alternative == "two-sided" else alpha))


def _check_target(power: float) -> None:
    """Refuse a power target outside the operating range."""
    _check("power", power, "0.01 <= power <= 0.9999", ok=lambda v: 0.01 <= v <= 0.9999)


def _check_lift(baseline: Baseline, lift: float) -> None:
    """Refuse a lift outside the operating range, or one that takes a rate above 1."""
    allowed = "lift > -1 and 1e-6 <= |lift| <= 100"
    _check("lift", lift, allowed, ok=lambda v: v > -1 and MIN_LIFT <= abs(v) <= MAX_LIFT)
    if baseline.binary:
        _check("lift", lift, "rate * (1 + lift) <= 1", ok=lambda v: baseline.level * (1 + v) <= 1)


def _check_arms(n_control: float, n_treatment: float | None) -> tuple[int, int]:
    """Both arm sizes, treatment's being control's unless given, after refusing unusable ones."""
    n_treatment = n_control if n_treatment is None else n_treatment
    for field, n in {"n_control": n_control, "n_treatment": n_treatment}.items():
        _check(field, n, f"1 <= {field} <= 1e9", ok=lambda v: 1 <= v <= MAX_UNITS)
        if n % 1:
            route = f"pass {field} as a whole number of units"
            raise InvalidArgument("invalid_option", field=field, value=n, route=route)
    return int(n_control), int(n_treatment)


def sample_size(
    baseline: Baseline,
    *,
    lift: float,
    power: float = 0.8,
    alpha: float = 0.05,
    alternative: str = "two-sided",
    allocation: float = 0.5,
) -> Plan:
    """The smallest arms, treatment taking the allocation share, that reach the target power."""
    z = _critical(alpha, alternative)
    _check_lift(baseline, lift)
    _check_target(power)
    allowed = "0.01 <= allocation <= 0.99"
    _check("allocation", allocation, allowed, ok=lambda v: 0.01 <= v <= 0.99)
    allowed = f"a lift on the side of alternative={alternative!r}"
    toward = alternative == "two-sided" or (lift > 0) == (alternative == "greater")
    _check("lift", lift, allowed, ok=lambda _: toward)

    # The effect in standard errors that reaches the target: closed form one-sided, a root two-sided.
    reach = z + float(ndtri(power)) if power > alpha else 0.0
    if alternative == "two-sided" and reach:
        reach = brentq(lambda q: ndtr(q - z) + ndtr(-q - z) - power, 0.0, reach)
    odds = allocation / (1 - allocation)
    variance = (1 - baseline.rho**2) * (_cv2(baseline, 1.0) + _cv2(baseline, 1.0 + lift) / odds)

    def arms(n_control: int) -> tuple[int, int]:
        """Both arm sizes; the factor keeps rounding error in the odds from adding a unit."""
        return n_control, ceil(n_control * odds * (1 - 1e-12))

    def reached(n_control: int) -> bool:
        """Whether the design with this many control units reaches the target."""
        return _power(baseline, lift, *arms(n_control), z, alternative) >= power

    # The size that suffices before the treatment arm is rounded up; rounding up can save at most
    # 1/odds + 1 control units, so the exact answer is a short walk away even where power is flat.
    enough = min(variance * (reach / log1p(lift)) ** 2, 2 * MAX_UNITS)
    n = max(1, ceil(enough))
    if n < enough + 1 and not reached(n):
        n += 1
    while n > max(1, enough - 1 / odds - 2) and reached(n - 1):
        n -= 1
    allowed = "a lift that at most 1e9 units per arm can detect"
    route = "pass a larger lift, a lower power or a more even allocation"
    _check("lift", lift, allowed, route, ok=lambda _: max(arms(n)) <= MAX_UNITS)
    achieved = _power(baseline, lift, *arms(n), z, alternative)
    return Plan(*arms(n), lift, achieved, alpha, alternative)


def power(
    baseline: Baseline,
    *,
    lift: float,
    n_control: int,
    n_treatment: int | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> Plan:
    """The power with which arms of the given sizes detect the lift."""
    z = _critical(alpha, alternative)
    _check_lift(baseline, lift)
    n_control, n_treatment = _check_arms(n_control, n_treatment)
    achieved = _power(baseline, lift, n_control, n_treatment, z, alternative)
    return Plan(n_control, n_treatment, lift, achieved, alpha, alternative)


def mde(
    baseline: Baseline,
    *,
    n_control: int,
    n_treatment: int | None = None,
    power: float = 0.8,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> Plan:
    """The lift of smallest magnitude that arms of the given sizes detect with the target power."""
    z = _critical(alpha, alternative)
    n_control, n_treatment = _check_arms(n_control, n_treatment)
    _check_target(power)

    def excess(lift: float) -> float:
        """Power at a lift, over the target."""
        return _power(baseline, lift, n_control, n_treatment, z, alternative) - power

    # Power rises with a positive lift; towards -1 it peaks and falls back, so bracket up to the peak.
    if alternative == "less":
        near = -MIN_LIFT
        far = minimize_scalar(lambda lift: -excess(lift), bounds=(-1.0, near), method="bounded").x
    else:
        near, far = MIN_LIFT, MAX_LIFT
        if baseline.binary:
            far = min(far, 1 / baseline.level - 1)
    allowed, route = "a power these arms can reach", "pass larger arms or a lower power"
    reachable = abs(far) >= MIN_LIFT and excess(far) >= 0
    _check("power", power, allowed, route, ok=lambda _: reachable)
    lift = near if excess(near) >= 0 else brentq(excess, near, far, xtol=1e-14, rtol=1e-10)
    achieved = _power(baseline, lift, n_control, n_treatment, z, alternative)
    return Plan(n_control, n_treatment, lift, achieved, alpha, alternative)
