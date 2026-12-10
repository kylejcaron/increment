"""Variance models for the delta-method SE of log(mean) / log(ratio).

``se_log_mean`` is the one formula every mean-type variance model uses;
``RatioVarianceModel`` adds the -2*Cov cross term for ratio metrics. The
``Registry`` is a small generic dispatch class shared by the metric-type
and variance-reduction axes.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NoReturn, Protocol

from increment._moment_plan import X_ROLE_VARIABLES, X_SLOT_ROLES
from increment.declarations import VARIANCE_REDUCTION as VARIANCE_REDUCTION
from increment.declarations import Registry
from increment.errors import InvalidRequestError, raiser, refusals
from increment.estimation.armstats import (
    _EPS,
    ArmStats,
    _float_or_inf,
    exact_quadratic,
    scaled_sqrt,
    variance_slack,
)

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.variance.metric_group_log": "metric={metric!r} group={group_id!r}: {what} {mean:.6g} <= 0; log-scale relative-lift inference is undefined (zero events, or a signed metric that needs an absolute-scale estimand)",
        "estimation.variance.mean_positive_log": "mean must be positive for log(mean), got {mean}",
        "estimation.variance.positive_se_log": "n must be positive for se_log_mean, got {n}",
        "estimation.variance.var_non_negative": "var must be non-negative, got {var}",
        "estimation.variance.se_log_mean_out_of_range": "se_log_mean(var={var:.6g}, mean={mean:.6g}, n={n:.6g}): the true standard error is outside the float64 exponent range (log SE = {half:.6g}); it is not representable at this scale",
        "estimation.variance.se_log_mean_not_representable": "se_log_mean(var={var:.6g}, mean={mean:.6g}, n={n:.6g}) is {se!r} for a positive variance; the true standard error is not representable in float64",
        "estimation.variance.ratio_moments_needs_ref_den": "ratio-family moments require ref_den/cden1/cden2/cyden (not None)",
        "estimation.variance.ratio_moments_least_two_units": "n must be at least 2 to compute ddof=1 ratio moments (metric {metric!r}, arm {group_id!r} has n={n}); drop or merge arm {group_id!r}",
        "estimation.variance.ratio_moments_nonpositive_denominator_mean": "ratio metric {metric!r} arm {group_id!r}: nonpositive denominator mean ({d_bar!r}); the ratio estimand sum(num)/sum(den) is undefined or sign-ambiguous; check the denominator fact/window",
        "estimation.variance.non_finite_moment": (
            "{what}: a variance input is not finite; a variance built from non-finite moments is undefined, so the input is corrupt",
            (
                "group_id",
                "metric",
                "num_bar",
                "den_bar",
                "var_num",
                "var_den",
                "cov_num_den",
                "slope",
                "var_y",
                "cross",
                "var_x",
            ),
        ),
        "estimation.variance.ratio_residual_variance_negative": "{what}: ratio residual variance is {residual:.6g} of its terms' own scale, negative beyond floating-point rounding -- these moments are corrupt or were not produced together",
        "estimation.variance.ratio_se_representable": (
            "{what}: ratio SE is not representable in float64 for num_bar={num_bar:.6g}, den_bar={den_bar:.6g}; a positive residual variance (about 1e{residual_log10:.0f}) underflows to a zero standard error at this scale",
            ("clamped",),
        ),
        "estimation.variance.ratio_se_final_not_representable": "{what}: ratio SE is not representable in float64 (R={r!r}, se={se!r}) for num_bar={num_bar:.6g}, den_bar={den_bar:.6g}; the ratio or its variance has overflowed at this scale",
        "estimation.variance.cluster_robust_late": "cluster-robust LATE needs a cluster uptake family, but this row declares x_role={x_role!r} (x carries {carries}, not a cluster uptake total); the cluster-robust LATE first stage cannot be computed. Rebuild the summary with a declared cluster AND uptake fact on an Encouragement design.",
        "estimation.variance.cluster_robust_late_needs_cluster_uptake_family": "cluster-robust LATE needs the cluster-grain uptake family (ref_x/cx1/cx2/cxy); rebuild the summary with a declared cluster AND uptake fact on an Encouragement design.",
        "estimation.variance.cluster_robust_late_needs_cxden": "cluster-robust LATE needs cxden (cov of cluster uptake total and cluster size); rebuild the summary through group_summary(cluster=...) / from_unit_summary(cluster=...).",
        "estimation.variance.cluster_outcome_moments_least_two_units": "n must be at least 2 to compute ddof=1 cluster-outcome moments (metric {metric!r}, arm {group_id!r} has n={n})",
        "estimation.variance.cluster_outcome_moments_nonpositive_size": "cluster metric {metric!r} arm {group_id!r}: nonpositive mean cluster size ({size_bar!r}); corrupt cluster moments",
        "estimation.variance.cluster_uptake_moments_least_two_units": "n must be at least 2 to compute ddof=1 cluster-uptake moments (metric {metric!r}, arm {group_id!r} has n={n})",
        "estimation.variance.cluster_uptake_moments_needs_ref_den": "ratio-family moments require ref_den/cden1/cden2 (not None)",
        "estimation.variance.ratio_variance.variance_scale_not_representable": "var_log_r for metric={metric!r} group={group_id!r}: log-ratio variance is {value:.6g} of the terms' own scale (log scale {log_scale:.6g}), negative beyond their floating-point rounding (~{variance_slack:.3g}); the numerator and denominator moments are inconsistent (mis-aggregated upstream or not produced together), not merely cancelled.",
        "estimation.variance.ratio_variance.correlation_not_representable": (
            "{what}: the covariance {cov_num_den:.6g} exceeds the Cauchy-Schwarz bound sqrt(var_num * var_den) for var_num={var_num:.6g} and var_den={var_den:.6g} (log magnitude of the implied correlation {log_rho:.6g}); no sample produces it, so these moments are corrupt or were not produced together",
            ("group_id", "metric"),
        ),
        "estimation.variance.ratio_variance.true_se_out_of_range": "var_log_r for metric={metric!r} group={group_id!r}: the true standard error is outside the float64 exponent range (log SE = {log_se:.6g}); it is not representable at this scale",
        "estimation.variance.ratio_variance.se_not_representable": "var_log_r for metric={metric!r} group={group_id!r} is {se!r} for a positive variance; the true standard error is not representable in float64",
    },
)
_raise = raiser(_REFUSALS)


def refuse_non_finite_moment(
    what: str,
    *,
    group_id: str | None = None,
    metric: str | None = None,
    num_bar: float | None = None,
    den_bar: float | None = None,
    var_num: float | None = None,
    var_den: float | None = None,
    cov_num_den: float | None = None,
    slope: float | None = None,
    var_y: float | None = None,
    cross: float | None = None,
    var_x: float | None = None,
) -> NoReturn:
    """Refuse a variance built from a non-finite input, naming every moment supplied.

    Moments the caller does not have are recorded as ``None`` so every site reports the same keys.
    """
    _raise(
        "estimation.variance.non_finite_moment",
        what=what,
        group_id=group_id,
        metric=metric,
        num_bar=num_bar,
        den_bar=den_bar,
        var_num=var_num,
        var_den=var_den,
        cov_num_den=cov_num_den,
        slope=slope,
        var_y=var_y,
        cross=cross,
        var_x=var_x,
    )


def _refuse_implied_correlation(
    what: str,
    group_id: str | None,
    metric: str | None,
    cov_num_den: float,
    var_num: float,
    var_den: float,
) -> NoReturn:
    # A zero variance makes the implied correlation unbounded; the log is undefined there.
    if var_num <= 0.0 or var_den <= 0.0:
        log_rho = math.inf
    else:
        log_rho = math.log(abs(cov_num_den)) - 0.5 * math.log(var_num) - 0.5 * math.log(var_den)
    _raise(
        "estimation.variance.ratio_variance.correlation_not_representable",
        what=what,
        group_id=group_id,
        metric=metric,
        cov_num_den=cov_num_den,
        var_num=var_num,
        var_den=var_den,
        log_rho=log_rho,
    )


def _log_term_scale(
    var_num: float, var_den: float, num_bar: float, den_bar: float, n: int
) -> float:
    """Log of the larger normalized variance term of ``ratio_log_mean_se``.

    A term is ``sd / (|mean| * sqrt(n))``, so its log is
    ``0.5*log(var) - log|mean| - 0.5*log(n)``. A zero variance contributes ``-inf``.
    """
    half_log_n = 0.5 * math.log(n)
    log_a = (
        0.5 * math.log(var_num) - math.log(abs(num_bar)) - half_log_n
        if var_num > 0.0
        else -math.inf
    )
    log_b = (
        0.5 * math.log(var_den) - math.log(abs(den_bar)) - half_log_n
        if var_den > 0.0
        else -math.inf
    )
    return max(log_a, log_b)


def ratio_residual_slack(magnitude: float, n: int) -> float:
    """Rounding tolerance for a delta-method ratio variance.

    :func:`~increment.estimation.armstats.variance_slack` budgets the
    accumulation of ``n`` addends into each moment. The residual
    ``Var(Num - R*Den)`` is evaluated exactly over the stored floats, with
    ``R = num_bar / den_bar`` taken as an exact rational, so the tolerance covers
    only the rounding already present in those moments. ``8 * eps * magnitude``
    is a margin on the same scale, carried as ``8 * eps`` to leave room on the
    estimate.

    The tolerance stays ~1e-15 RELATIVE, far tighter than any genuine
    Cauchy-Schwarz violation, which is an O(1) relative deficit. The residual's
    exact value depends on the order the warehouse summed the moments, so this
    must be an error bound rather than a tolerance fitted to an observed value.
    """
    return variance_slack(magnitude, n) + 8.0 * _EPS * magnitude


def _covariance_beyond_cauchy_schwarz(
    var_num: float,
    var_den: float,
    cov: float,
    num_bar: float,
    den_bar: float,
    n: int,
    cov_rounding_bound_sq: Fraction,
) -> bool:
    """True when no sample has covariance ``cov`` against variances ``var_num`` and ``var_den``.

    A stored variance can sit below its true value by the ingest noise floor (see
    :func:`_nonnegative_variance_bound`), so a covariance within that headroom is feasible and is
    accepted before the residual is read.

    Otherwise the residual ``Var(Num - R*Den)`` is smallest at ``R = cov/var_den``, where it equals
    ``var_num - cov**2/var_den``. A negative value there is the Cauchy-Schwarz violation. It is
    tested with the same exact quadratic and tolerance as the residual check, so the two agree
    on what is rounding.

    A covariance summed from larger terms (an adjusted CUPED moment) also carries the rounding of
    those terms, bounded by ``cov_rounding_bound_sq``. A covariance within that rounding of the
    Cauchy-Schwarz bound is accepted, so the bound is ``sqrt(var_num * var_den)`` widened by
    ``tolerance * sqrt(cov_rounding_bound_sq)``, decided exactly in rational arithmetic.
    """
    headroom = _nonnegative_variance_bound(var_num, num_bar, n) * _nonnegative_variance_bound(
        var_den, den_bar, n
    )
    if Fraction(cov) ** 2 <= headroom:
        return False
    quadratic, value, magnitude = exact_quadratic(
        Fraction(1), -Fraction(cov) / Fraction(var_den), var_num, cov, var_den
    )
    if quadratic >= 0 or -value <= ratio_residual_slack(magnitude, n):
        return False
    tolerance = Fraction(ratio_residual_slack(1.0, n))
    product = Fraction(var_num) * Fraction(var_den)
    rounding_sq = tolerance**2 * cov_rounding_bound_sq
    # |cov| <= sqrt(product) + sqrt(rounding_sq), squared and rearranged without a root.
    excess = Fraction(cov) ** 2 - product - rounding_sq
    return not (excess <= 0 or excess**2 <= 4 * product * rounding_sq)


def _clamp_cancellation_quadratic(
    quadratic: Fraction,
    a: Fraction,
    b: Fraction,
    num_bar: float,
    den_bar: float,
    n: int,
    cov_rounding_bound_sq: Fraction,
) -> Fraction:
    """Zero a negative quadratic that the rounding of its stored moments can explain.

    Two roundings are allowed for. The cross term ``2*a*b*cov`` carries an error of at most
    ``2*|a*b|*tolerance*sqrt(bound)``. Each stored positive variance may also sit below its true
    value by its ingest floor, which lowers the quadratic by at most ``a**2*floor_num +
    b**2*floor_den``. A quadratic within either allowance is rounding and is clamped to zero.
    """
    if quadratic >= 0:
        return quadratic
    tolerance = Fraction(ratio_residual_slack(1.0, n))
    floor_allowance = a**2 * _ingest_noise_floor(num_bar, n) + b**2 * _ingest_noise_floor(
        den_bar, n
    )
    if -quadratic <= floor_allowance:
        return Fraction(0)
    if quadratic**2 <= (2 * a * b * tolerance) ** 2 * cov_rounding_bound_sq:
        return Fraction(0)
    return quadratic


def _ingest_noise_floor(bar: float, n: int) -> Fraction:
    """Rounding floor of a centered sum of squares at mean ``bar`` over ``n`` units.

    Ingest clamps a sum below its noise to zero. That noise is measured against the two
    cancelled terms, about ``2 * n * bar**2``, so the per-unit floor is
    :func:`~increment.estimation.armstats.variance_slack` of that magnitude over ``n - 1``.
    """
    return Fraction(variance_slack(1.0, n)) * 2 * n * Fraction(bar) ** 2 / max(n - 1, 1)


def _nonnegative_variance_bound(var: float, bar: float, n: int) -> Fraction:
    """Largest variance a stored value can stand for.

    Ingest can store a variance below its true value by up to the noise floor, whether it clamps
    the sum to an exact zero or leaves a small positive remainder. A stored positive variance
    therefore stands for itself plus that floor, as an exact zero does. A negative variance admits
    no covariance and bounds nothing.
    """
    if var < 0.0:
        return Fraction(0)
    return Fraction(var) + _ingest_noise_floor(bar, n)


def _refuse_covariance_against_nonpositive_variance(
    what: str,
    group_id: str | None,
    metric: str | None,
    num_bar: float,
    den_bar: float,
    cov_num_den: float,
    var_num: float,
    var_den: float,
    n: int,
    cov_rounding_bound_sq: Fraction,
) -> None:
    """Refuse a covariance no sample can have against a variance that is not positive.

    Cauchy-Schwarz bounds the covariance by ``sqrt(var_num * var_den)``, so a zero variance forces
    a zero covariance and a negative one admits none beyond rounding. An exact zero can also be a
    variance clamped at ingest, which is below its rounding floor rather than zero; the covariance
    then fits under that floor and is accepted. A cross moment is bounded by the raw second moments
    it is built from, ``sqrt((var_num + num_bar**2) * (var_den + den_bar**2))``, and a caller whose
    covariance was summed from larger terms passes an exact bound on its squared magnitude as
    ``cov_rounding_bound_sq``; the larger of the two bounds sets the tolerance.
    The check is exact in rational arithmetic.
    """
    if cov_num_den == 0.0:
        return
    raw_num = Fraction(max(var_num, 0.0)) + Fraction(num_bar) ** 2
    raw_den = Fraction(max(var_den, 0.0)) + Fraction(den_bar) ** 2
    scale_sq = max(raw_num * raw_den, cov_rounding_bound_sq)
    tolerance = Fraction(ratio_residual_slack(1.0, n))
    cov_sq = Fraction(cov_num_den) ** 2
    if cov_sq <= tolerance**2 * scale_sq:
        return
    num_bound = _nonnegative_variance_bound(var_num, num_bar, n)
    den_bound = _nonnegative_variance_bound(var_den, den_bar, n)
    if cov_sq <= num_bound * den_bound:
        return
    _refuse_implied_correlation(what, group_id, metric, cov_num_den, var_num, var_den)


# Delta-method SE of log(mean)


def check_positive_mean(metric: str, group_id: str, mean: float, *, what: str = "arm mean") -> None:
    """Refuse a non-positive mean before it reaches ``math.log``.

    Shared by the unadjusted mean-family path (``MeanVarianceModel``) and
    CUPED's adjusted-mean path so both name the metric, arm, and value
    instead of a bare ``math domain error``.
    """
    if mean <= 0:
        _raise(
            "estimation.variance.metric_group_log",
            metric=metric,
            group_id=group_id,
            what=what,
            mean=mean,
        )


def stable_log_ratio(mean_c: float, mean_t: float) -> float:
    """Return ``log(mean_t / mean_c)`` stably from two raw arm means.

    For means within a factor of two, ``log1p((mean_t - mean_c) / mean_c)``
    avoids cancellation when the effect is tiny.  Outside that range,
    subtracting the two arm logs avoids rounding a large decrease to
    ``log1p(-1)`` and is more accurate.  Quantile paths call it directly;
    mean paths reach it through ``stable_log_ratio_from_difference`` only
    when their exact difference exceeds half the control level.  Ratio
    metrics instead preserve their numerator/denominator cross-ratio before
    applying the equivalent one-log conversion.

    Either mean at or below zero is refused by name
    (``estimation.variance.mean_positive_log``, as ``se_log_mean`` does)
    rather than surfacing a bare ``ZeroDivisionError`` or ``math domain
    error``; production callers already refuse it with the metric and arm
    attached (``check_positive_mean``) before reaching here.
    """
    if mean_c <= 0:
        _raise("estimation.variance.mean_positive_log", mean=mean_c)
    if mean_t <= 0:
        _raise("estimation.variance.mean_positive_log", mean=mean_t)
    if min(mean_c, mean_t) >= max(mean_c, mean_t) / 2.0:
        return math.log1p((mean_t - mean_c) / mean_c)
    return math.log(mean_t) - math.log(mean_c)


def stable_log_ratio_from_difference(delta: float, mean_c: float, mean_t: float) -> float:
    """Return ``log(mean_t / mean_c)`` given the exact additive difference ``delta``.

    ``delta`` is ``mean_t - mean_c`` formed exactly by the caller and rounded once, so
    a difference far below the float spacing of the levels survives. Within half the
    control level the ratio is ``log1p(delta / mean_c)``. Farther out, and for any
    refused mean, this is ``stable_log_ratio`` on the levels, which carries the refusal.
    """
    if mean_c > 0.0 and abs(delta) <= 0.5 * mean_c:
        return math.log1p(delta / mean_c)
    return stable_log_ratio(mean_c, mean_t)


def se_log_mean(var: float, mean: float, n: float) -> float:
    """SE of log(mean) under the delta method: ``sqrt(var / (n * mean**2))``.

    Estimation calls this forward (n known); power analysis inverts it.
    First-order accuracy degrades with expected event count: <1.5% error
    above ~50 events, ~8.5% at n*p~10, ~30% at n*p~2 - see ``infer_lift``
    for the matching point-estimate bias in that regime.
    """
    if mean <= 0:
        _raise("estimation.variance.mean_positive_log", mean=mean)
    if n <= 0:
        _raise("estimation.variance.positive_se_log", n=n)
    if var < 0:
        _raise("estimation.variance.var_non_negative", var=var)
    if var == 0.0:
        return 0.0
    # Work in logs: `mean**2` overflows before the SE does (mean ~ 1e200, var ~ 1e308 and n=2
    # give SE ~ 7e-47), and an infinite square would report se=0.0.
    log_se2 = math.log(var) - math.log(n) - 2.0 * math.log(mean)
    half = 0.5 * log_se2
    # Judge the exponentiated result, not a guessed log bound: `math.exp` stays finite to 709.78
    # and nonzero to -744, so a safe constant would refuse representable answers. Overflow and
    # zero (maximal confidence from a positive variance) are refused by name.
    try:
        se = math.exp(half)
    except OverflowError:
        _raise("estimation.variance.se_log_mean_out_of_range", half=half, mean=mean, n=n, var=var)
    if not math.isfinite(se) or se == 0.0:
        _raise("estimation.variance.se_log_mean_not_representable", mean=mean, n=n, se=se, var=var)
    return se


def log_mean_interval(log_mean: float, se: float, z: float) -> tuple[float, float] | None:
    """Return ``(exp(log_mean - z*se), exp(log_mean + z*se))``, or None when an endpoint is
    not finite. A lower endpoint that underflows to 0.0 is kept: ``[0, ub]`` still contains
    the true interval. Nothing is clipped; the caller keeps the point estimate and reports the
    interval as unavailable when None is returned.
    """
    try:
        lb = math.exp(log_mean - z * se)
        ub = math.exp(log_mean + z * se)
    except OverflowError:
        return None
    if not (math.isfinite(lb) and math.isfinite(ub)):
        return None
    return lb, ub


# Shared by RatioVarianceModel.log_mean_se (log scale) and
# engine._ratio_abs_diff_se (absolute scale); same ddof=1 convention.


def ratio_moments(arm: ArmStats) -> tuple[float, float, float, float, float]:
    """Per-arm (n_bar, d_bar, var_n, var_d, cov_nd) for a ratio-family metric.

    ddof=1 (Bessel-corrected), matching every variance reduction on
    ``ArmStats``. Callers clamp their own derived variance separately:
    ``RatioVarianceModel`` clamps the log-scale ``var_log_r``,
    ``_ratio_abs_diff_se`` the absolute-scale ``var_r`` - they can diverge
    under floating point, so neither substitutes for the other.
    """
    if arm.ref_den is None or arm.cden1 is None or arm.cden2 is None or arm.cyden is None:
        _raise("estimation.variance.ratio_moments_needs_ref_den")
    if arm.n < 2:
        _raise(
            "estimation.variance.ratio_moments_least_two_units",
            group_id=arm.group_id,
            metric=arm.metric,
            n=arm.n,
        )

    n_bar = arm.mean_y()
    d_bar = arm.mean_den()
    require_positive_denominator_mean(metric=arm.metric, group_id=arm.group_id, d_bar=d_bar)

    # ddof=1 moments, every one an analytic expansion in the centered fields
    var_n = arm.var_y()
    var_d = arm.var_den()
    cov_nd = arm.cov_yden()

    return n_bar, d_bar, var_n, var_d, cov_nd


def require_positive_denominator_mean(*, metric: str, group_id: str, d_bar: float) -> None:
    """Refuse a ratio arm whose denominator mean cannot form ``sum(num) / sum(den)``.

    The one owner of this rule for aggregate moments and per-unit evidence
    alike, so an adjusted and an unadjusted row refuse the same arm with the
    same code and context.
    """
    if d_bar <= 0.0:
        _raise(
            "estimation.variance.ratio_moments_nonpositive_denominator_mean",
            group_id=group_id,
            metric=metric,
            d_bar=d_bar,
        )


#: Heuristic threshold for the relative standard error of the denominator mean.
#: Exceeding it flags potential delta-method approximation error, not a
#: particular ratio interval's coverage.
RATIO_DENOMINATOR_PRECISION_THRESHOLD = 0.15


def ratio_denominator_precision(arm: ArmStats) -> float:
    """Relative standard error of the arm's denominator mean.

    ``sqrt(var_d / n) / d_bar``: the denominator's coefficient of variation
    over ``sqrt(n)``. The delta method linearises ``1 / d_bar``; a larger
    value indicates potential nonlinearity that second-order moments can
    reveal without measuring skew itself. This is a heuristic, not a
    coverage guarantee: numerator-denominator dependence also matters.
    Shares :func:`ratio_moments`' domain (positive means, ``n >= 2``);
    float division overflow yields ``inf`` rather than raising.
    """
    _, d_bar, _, _, _ = ratio_moments(arm)
    return arm.se_mean_den() / d_bar


#: Threshold for the denominator-mean skew heuristic, ``g1 / sqrt(n)``.
#: ``calibration/ratio_skew.py`` studies lognormal denominators with independent
#: Normal numerators; its coverage measurements do not determine coverage
#: for other joint numerator-denominator distributions.
RATIO_DENOMINATOR_SKEW_THRESHOLD = 0.30


def ratio_denominator_mean_skewness(arm: ArmStats) -> float:
    """Standardized skewness of the arm's denominator mean, ``g1 / sqrt(n)``.

    ``g1`` is the arm's sample skewness ``m3 / m2**1.5`` (:meth:`ArmStats.skew_den`);
    scaling by ``sqrt(n)`` estimates the skewness of ``d_bar`` under independent
    units. This first-order diagnostic of departure from normality does not
    determine a ratio interval's coverage. Requires a carried, finite third
    moment consistent with the second moment.
    """
    return arm.skew_den() / math.sqrt(arm.n)


def ratio_log_mean_se(
    num_bar: float,
    den_bar: float,
    var_num: float,
    var_den: float,
    cov_num_den: float,
    n: int,
    *,
    group_id: str,
    metric: str,
    cov_rounding_bound_sq: Fraction = Fraction(0),
) -> tuple[float, float]:
    """Log-scale ``(log R, SE(log R))`` for ``R = num_bar / den_bar`` from one
    arm's ddof=1 moments -- the -2*Cov delta method :class:`RatioVarianceModel`
    documents.

    Separate from :class:`RatioVarianceModel` so a caller holding adjusted
    moments rather than an ``ArmStats`` (CUPED on a ratio metric, which
    replaces all five moments) reaches the same interval, not a second one.

    Delta-method variance of log(R). The gradient of ``log(num) - log(den)`` is
    ``(1/num_bar, -1/den_bar)``, so ``n * var_log_r`` is the quadratic
    ``var_num/num_bar**2 - 2*cov/(num_bar*den_bar) + var_den/den_bar**2`` over
    the stored floats. It is evaluated in rational arithmetic, so a perfectly
    proportional pair gives an exact zero. A covariance whose magnitude exceeds
    ``sqrt(var_num * var_den)`` beyond rounding is refused on either sign; that screen is
    exact, and the implied correlation never enters the SE. The screen applies when a variance is
    zero or negative too: a covariance beyond the rounding of the raw second moments is refused
    there with the same code, and a rounding-scale covariance is zeroed when a variance is exactly
    zero, since a zero variance forces a zero covariance. When both variances are positive, a
    negative quadratic within the ingest noise floor of the stored variances is clamped to zero, as
    is one within the cross-term rounding that a positive ``cov_rounding_bound_sq`` allows. Only the
    square root is formed in float, held as a mantissa and exponent so a representable standard
    error is never lost to scale.
    """
    if not all(math.isfinite(x) for x in (num_bar, den_bar, var_num, var_den, cov_num_den)):
        # Non-finite moments would reach the rational arithmetic below as a bare exception.
        refuse_non_finite_moment(
            f"var_log_r for metric={metric!r} group={group_id!r}",
            group_id=group_id,
            metric=metric,
            num_bar=num_bar,
            den_bar=den_bar,
            var_num=var_num,
            var_den=var_den,
            cov_num_den=cov_num_den,
        )
    log_mean = math.log(num_bar / den_bar)
    if var_num <= 0.0 or var_den <= 0.0:
        _refuse_covariance_against_nonpositive_variance(
            f"var_log_r for metric={metric!r} group={group_id!r}",
            group_id,
            metric,
            num_bar,
            den_bar,
            cov_num_den,
            var_num,
            var_den,
            n,
            cov_rounding_bound_sq,
        )
    if var_num <= 0.0 and var_den <= 0.0:
        return log_mean, 0.0
    # A covariance beyond the Cauchy-Schwarz bound is corrupt whatever the residual's sign, so
    # it is refused before that sign is read.
    if (
        var_num > 0.0
        and var_den > 0.0
        and _covariance_beyond_cauchy_schwarz(
            var_num, var_den, cov_num_den, num_bar, den_bar, n, cov_rounding_bound_sq
        )
    ):
        _refuse_implied_correlation(
            f"var_log_r for metric={metric!r} group={group_id!r}",
            group_id,
            metric,
            cov_num_den,
            var_num,
            var_den,
        )
    # A zero variance zeroes the rounding-scale covariance that survived the check above.
    cov = 0.0 if var_num == 0.0 or var_den == 0.0 else cov_num_den
    a = Fraction(1) / Fraction(num_bar)
    b = -Fraction(1) / Fraction(den_bar)
    quadratic, value, magnitude = exact_quadratic(a, b, var_num, cov, var_den)
    if var_num > 0.0 and var_den > 0.0:
        quadratic = _clamp_cancellation_quadratic(
            quadratic, a, b, num_bar, den_bar, n, cov_rounding_bound_sq
        )
    # Scaling the quadratic by n scales its value and tolerance alike, so the test is unchanged.
    if quadratic < 0 and -value > ratio_residual_slack(magnitude, n):
        _raise(
            "estimation.variance.ratio_variance.variance_scale_not_representable",
            group_id=group_id,
            metric=metric,
            value=value,
            log_scale=_log_term_scale(var_num, var_den, num_bar, den_bar, n),
            variance_slack=ratio_residual_slack(magnitude, n),
        )
    if quadratic <= 0:
        return log_mean, 0.0
    mantissa, exponent = scaled_sqrt(quadratic / n)
    try:
        se = math.ldexp(mantissa, exponent)
    except OverflowError:
        se = math.inf
    if not math.isfinite(se):
        _raise(
            "estimation.variance.ratio_variance.true_se_out_of_range",
            group_id=group_id,
            metric=metric,
            log_se=exponent * math.log(2.0) + math.log(mantissa),
        )
    if se == 0.0:
        _raise(
            "estimation.variance.ratio_variance.se_not_representable",
            group_id=group_id,
            metric=metric,
            se=se,
        )
    return log_mean, se


def _log10_positive(value: Fraction) -> float:
    """``log10`` of a positive rational, finite however large or small it is."""
    return math.log10(value.numerator) - math.log10(value.denominator)


def ratio_abs_diff_se(
    num_bar: float,
    den_bar: float,
    var_num: float,
    var_den: float,
    cov_num_den: float,
    n: int,
    *,
    what: str = "ratio absolute-scale SE",
    cov_rounding_bound_sq: Fraction = Fraction(0),
) -> tuple[float, float]:
    """Absolute-scale ``(R, SE)`` for ``R = num_bar / den_bar``, from the
    "ratio-residual" delta-method form:
    ``Var(R) = Var(Num - R*Den) / (n * den_bar**2)``.

    The residual is evaluated exactly over the stored floats, as a rational
    quadratic in ``R``. It never divides by ``den_bar**3``, so a tiny
    ``den_bar`` that underflows ``den_bar**3`` to exactly ``0.0`` cannot raise
    ``ZeroDivisionError``. Only the square root is formed in floating point, within
    about one ulp for normal results, so a residual
    that is identically zero (a numerator proportional to its denominator)
    gives exactly zero, and a small positive residual is the genuine answer and
    is not zeroed. A negative residual is refused or clamped by the
    magnitude-relative rounding tolerance of :func:`ratio_residual_slack`. When both variances are
    positive, a negative residual within the ingest noise floor of the stored variances (see
    :func:`_clamp_cancellation_quadratic`) is clamped to zero too, as is one within the cross-term
    rounding that a positive ``cov_rounding_bound_sq`` allows.

    Refuses by code, never returning ``inf``, when the ratio ``R`` or its SE is
    not representable in float64, the stored moments are non-finite, or the covariance
    exceeds ``sqrt(var_num * var_den)`` beyond rounding.
    """
    r = num_bar / den_bar
    if not all(math.isfinite(x) for x in (num_bar, den_bar, var_num, var_den, cov_num_den)):
        # NaN fails every comparison below, so a non-finite input would slip past
        # the sign check and report a zero SE: maximal confidence from a broken number.
        refuse_non_finite_moment(
            what,
            num_bar=num_bar,
            den_bar=den_bar,
            var_num=var_num,
            var_den=var_den,
            cov_num_den=cov_num_den,
        )
    if not math.isfinite(r):
        # R can overflow while its standard error stays finite, so refuse on R itself.
        _raise(
            "estimation.variance.ratio_se_final_not_representable",
            what=what,
            num_bar=num_bar,
            den_bar=den_bar,
            r=r,
            se=math.nan,
        )
    if var_num <= 0.0 or var_den <= 0.0:
        _refuse_covariance_against_nonpositive_variance(
            what,
            None,
            None,
            num_bar,
            den_bar,
            cov_num_den,
            var_num,
            var_den,
            n,
            cov_rounding_bound_sq,
        )
    # A zero variance zeroes the rounding-scale covariance that survived the check above.
    cov = 0.0 if var_num == 0.0 or var_den == 0.0 else cov_num_den
    # Var(Num - R*Den) = var_num - 2*R*cov + R**2*var_den, evaluated exactly over the
    # stored floats so the terms cancel in rational arithmetic, not in float64.
    a = Fraction(1)
    b = -Fraction(num_bar) / Fraction(den_bar)
    quadratic, value, magnitude = exact_quadratic(a, b, var_num, cov, var_den)
    # A covariance beyond the Cauchy-Schwarz bound is corrupt whatever the residual's sign, so
    # it is refused before that sign is read.
    if (
        var_num > 0.0
        and var_den > 0.0
        and _covariance_beyond_cauchy_schwarz(
            var_num, var_den, cov_num_den, num_bar, den_bar, n, cov_rounding_bound_sq
        )
    ):
        _refuse_implied_correlation(what, None, None, cov_num_den, var_num, var_den)
    if var_num > 0.0 and var_den > 0.0:
        quadratic = _clamp_cancellation_quadratic(
            quadratic, a, b, num_bar, den_bar, n, cov_rounding_bound_sq
        )
    if quadratic < 0 and -value > ratio_residual_slack(magnitude, n):
        _raise("estimation.variance.ratio_residual_variance_negative", what=what, residual=value)
    if quadratic <= 0:
        return r, 0.0
    # sqrt(residual / (n * den_bar**2)) as a mantissa and exponent of the exact
    # rational, so neither the residual nor den_bar**2 is rounded or overflowed.
    mantissa, exponent = scaled_sqrt(quadratic / (n * Fraction(den_bar) ** 2))
    try:
        se = math.ldexp(mantissa, exponent)
    except OverflowError:
        se = math.inf
    if not math.isfinite(se):
        _raise(
            "estimation.variance.ratio_se_final_not_representable",
            what=what,
            num_bar=num_bar,
            den_bar=den_bar,
            r=r,
            se=se,
        )
    if se == 0.0:
        _raise(
            "estimation.variance.ratio_se_representable",
            what=what,
            num_bar=num_bar,
            den_bar=den_bar,
            clamped=_float_or_inf(quadratic),
            residual_log10=_log10_positive(quadratic),
        )
    return r, se


def cluster_uptake_moments(arm: ArmStats) -> tuple[float, float, float, float, float]:
    """Cluster uptake-ratio (D_j / M_j) moments for the LATE first stage. Refuses unless the x
    slot carries the uptake total (a size there collapses LATE to ITT); uptake_bar may be 0."""
    # Only a declared uptake total can name the first-stage x family. Refuse
    # other declarations before constructing the moments view, which asserts
    # when a copied row has a partial non-uptake family.
    if arm.x_role is not None and arm.x_role not in X_ROLE_VARIABLES:
        _raise(
            "estimation.variance.cluster_robust_late",
            x_role=arm.x_role,
            carries=f"an unrecognized role {arm.x_role!r}",
        )
    if arm.x_role != X_SLOT_ROLES["uptake"]:
        if arm.x_role == X_SLOT_ROLES["size"]:
            carries = "a cluster size"
        elif arm.x_role == X_SLOT_ROLES["x"]:
            carries = "a covariate"
        else:
            carries = "no declared role (a summary predating the declaration)"
        _raise("estimation.variance.cluster_robust_late", x_role=arm.x_role, carries=carries)
    if arm.ref_x is None or arm.cx1 is None or arm.cx2 is None or arm.cxy is None:
        _raise("estimation.variance.cluster_robust_late_needs_cluster_uptake_family")
    if not arm.moments.has("uptake"):
        _raise(
            "estimation.variance.cluster_robust_late",
            x_role=arm.x_role,
            carries="no declared role (a summary predating the declaration)",
        )
    if arm.cxden is None:
        _raise("estimation.variance.cluster_robust_late_needs_cxden")
    if arm.ref_den is None or arm.cden1 is None or arm.cden2 is None:
        _raise("estimation.variance.cluster_uptake_moments_needs_ref_den")
    if arm.n < 2:
        _raise(
            "estimation.variance.cluster_uptake_moments_least_two_units",
            group_id=arm.group_id,
            metric=arm.metric,
            n=arm.n,
        )

    uptake_bar = arm.mean_x()
    size_bar = arm.mean_den()
    if size_bar <= 0.0:
        _raise(
            "estimation.variance.cluster_outcome_moments_nonpositive_size",
            group_id=arm.group_id,
            metric=arm.metric,
            size_bar=size_bar,
        )

    var_uptake = arm.var_x()
    var_size = arm.var_den()
    cov_uptake_size = arm.cov_xden()

    return uptake_bar, size_bar, var_uptake, var_size, cov_uptake_size


def cluster_outcome_moments(arm: ArmStats) -> tuple[float, float, float, float, float]:
    """Per-arm (mean_bar, size_bar, var_mean, var_size, cov_mean_size) for
    the cluster outcome ratio Y_j / M_j - the LATE additive numerator's
    cluster-robust analogue of :func:`ratio_moments`. Unlike that
    function, ``mean_bar`` need not be positive: this is the additive
    Wald-ratio numerator, which never takes ``log()``, so a signed or
    near-zero outcome (profit, an already-differenced metric) must not
    refuse here.
    """
    if arm.ref_den is None or arm.cden1 is None or arm.cden2 is None or arm.cyden is None:
        _raise("estimation.variance.ratio_moments_needs_ref_den")
    if arm.n < 2:
        _raise(
            "estimation.variance.cluster_outcome_moments_least_two_units",
            group_id=arm.group_id,
            metric=arm.metric,
            n=arm.n,
        )

    mean_bar = arm.mean_y()
    size_bar = arm.mean_den()
    if size_bar <= 0.0:
        _raise(
            "estimation.variance.cluster_outcome_moments_nonpositive_size",
            group_id=arm.group_id,
            metric=arm.metric,
            size_bar=size_bar,
        )

    var_mean = arm.var_y()
    var_size = arm.var_den()
    cov_mean_size = arm.cov_yden()

    return mean_bar, size_bar, var_mean, var_size, cov_mean_size


# VarianceModel Protocol


class VarianceModel(Protocol):
    """A variance model for one metric *family*.

    Stateless protocol (not ABC): any object satisfying the interface works.
    """

    consumes: str  # "moments" | "unit_totals" (percentile declares "unit_totals")

    def log_mean_se(self, arm: ArmStats) -> tuple[float, float]:
        """Return (log_mean, se_of_log_mean) for *arm*."""
        ...


# Concrete models


class MeanVarianceModel:
    """Variance model for mean / conversion / retention metrics.

    These differ at the query layer (0/1 vs real-valued) but share the same
    delta-method SE on the log scale::
        Var(log(Y_bar)) approx Var(Y) / (n * Y_bar**2)
    """

    consumes = "moments"
    # The variance is estimated from the arms, so the sampling reference is
    # Welch-Satterthwaite t, not the known-variance Normal.
    supports_welch_reference = True

    def log_mean_se(self, arm: ArmStats) -> tuple[float, float]:
        s = arm.to_summary()
        check_positive_mean(arm.metric, arm.group_id, s.mean)
        return math.log(s.mean), se_log_mean(s.var, s.mean, s.n)


class RatioVarianceModel:
    """Delta-method variance of log(R), R = numerator / denominator.

    Uses the -2*Cov form::

        Var(log(R)) approx (1/n) * [
            Var(Num) / Num_bar**2
            + Var(Den) / Den_bar**2
            - 2 * Cov(Num, Den) / (Num_bar * Den_bar)
        ]

    An asymptotic approximation whose finite-sample accuracy depends on the
    joint numerator-denominator distribution. ``calibration/ratio_skew.py``
    studies lognormal denominators with independent Normal numerators; its
    coverage measurements do not apply to every ratio with denominator skew.
    The engine emits the coded ``estimation.engine.ratio_denominator_skew``
    warning and attaches a ``ratio_denominator_skew`` row note when either
    arm's :func:`ratio_denominator_mean_skewness` exceeds
    ``RATIO_DENOMINATOR_SKEW_THRESHOLD``, and attaches a
    ``ratio_denominator_precision`` note when either arm's
    :func:`ratio_denominator_precision` exceeds
    ``RATIO_DENOMINATOR_PRECISION_THRESHOLD``. These are heuristic cautions,
    not measurements of a particular row's coverage. The estimate and
    interval are unchanged.
    """

    consumes = "moments"
    # Variance is estimated from the arms, so the reference is Welch t. That
    # does not correct nonlinear approximation error; the denominator checks
    # only flag potential problems heuristically.
    supports_welch_reference = True

    def log_mean_se(self, arm: ArmStats) -> tuple[float, float]:
        n_bar, d_bar, var_n, var_d, cov_nd = ratio_moments(arm)
        check_positive_mean(arm.metric, arm.group_id, n_bar, what="ratio numerator mean")
        return ratio_log_mean_se(
            n_bar, d_bar, var_n, var_d, cov_nd, arm.n, group_id=arm.group_id, metric=arm.metric
        )


class ClusterVarianceModel(RatioVarianceModel):
    """Cluster-robust variance for a metric randomized at a coarser grain
    than it is measured at.

    A clustered ``group_summary`` row is a ratio row over clusters
    (numerator ``g_j`` cluster total of y, denominator ``m_j`` cluster
    unit count), so this model adds nothing to
    :class:`RatioVarianceModel` - it reduces exactly to
    :class:`MeanVarianceModel` when every cluster is a singleton. A
    clustered ratio metric reuses the same shape with its own
    per-cluster denominator total in place of ``m_j``.

    Selected by the declared cluster, never inferred from row shape.
    Additive intervals use Welch-Satterthwaite degrees of freedom; relative
    Fieller sets use a fixed ``min(K_T - 1, K_C - 1)`` reference. Both are
    working approximations. Each arm needs at least two clusters; fewer
    than 40 total clusters produces a qualified-reference warning, not a
    further admission floor or a finite-sample coverage guarantee.
    """

    consumes = "moments"


# Pre-built registries

# Metric-type -> VarianceModel dispatch
VARIANCE_MODELS: Registry[VarianceModel] = Registry("variance model")
VARIANCE_MODELS.register("mean", MeanVarianceModel())
VARIANCE_MODELS.register("conversion", MeanVarianceModel())
VARIANCE_MODELS.register("retention", MeanVarianceModel())
VARIANCE_MODELS.register("ratio", RatioVarianceModel())
# Selected via the declared cluster (never a metric type on the wire).
VARIANCE_MODELS.register("cluster", ClusterVarianceModel())
