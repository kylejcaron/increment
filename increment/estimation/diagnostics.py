"""Experiment diagnostics — sample-ratio mismatch (SRM) detection, allocation bands
and CUPED covariate balance.

``sample_ratio_mismatch`` performs a chi-square goodness-of-fit test of
observed group counts against expected allocation proportions.

``allocation_posterior_bands`` computes per-arm Beta posterior credible
bands on allocation share over time — a descriptive complement to the SRM
test, not a substitute for it.

``covariate_balance`` compares a CUPED covariate's arm means with a Welch t test;
``covariate_balance_crosses_boundary`` is its count-clock form for sequential looks.
``multicovariate_balance`` compares a mixed CUPED fit's encoded covariate means
with a Hotelling T² test.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import narwhals as nw
from narwhals.typing import IntoDataFrame
from pydantic import BaseModel, ConfigDict, field_serializer, field_validator

from increment._labels import MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL
from increment.errors import (
    IncrementRuntimeWarning,
    InvalidRequestError,
    RefusalSpec,
    WarningSpec,
    raiser,
    refusals,
)
from increment.estimation._tails import tail_isf
from increment.estimation.armstats import welch_satterthwaite_df
from increment.estimation.asymptotic_mean import count_boundary

if TYPE_CHECKING:
    from increment._evidence_types import RowValue

_ALWAYS_SRM_PREDECLARED = RefusalSpec(
    "estimation.diagnostics.always_srm_predeclared",
    InvalidRequestError,
    template="inference='always_valid' requires predeclared allocation support; {route}",
)
_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.diagnostics.expected_allocation_contain": "expected allocation cannot contain accounting labels {accounting}",
        "estimation.diagnostics.always_srm_predeclared": _ALWAYS_SRM_PREDECLARED,
        "estimation.diagnostics.alpha": "alpha must be in (0, 1), got {alpha}",
        "estimation.diagnostics.inference_always_valid": "inference must be 'always_valid' or 'fixed', got {inference!r}",
        "estimation.diagnostics.counts_whole_unit": "counts must be whole unit counts, got fractional values {fractional}",
        "estimation.diagnostics.expected_keys_do": "expected keys {expected_keys} do not match counts keys {counts_keys}",
        "estimation.diagnostics.need_least_groups": "Need at least 2 groups for SRM test",
        "estimation.diagnostics.total_observed_count": "Total observed count must be > 0",
        "estimation.diagnostics.counts_non_negative": "counts must be non-negative, got {negative}",
        "estimation.diagnostics.predeclared_allocation_support": "predeclared allocation support via expected is required for both fixed and always_valid inference; always_valid validity also requires known, constant conditional assignment probabilities",
        "estimation.diagnostics.every_expected_share_finite": "every expected share must be finite, got {nonfinite}",
        "estimation.diagnostics.every_expected_share_positive": "every expected share must be > 0; a zero-share arm makes the chi-square statistic undefined for any observed count there (and negative shares are meaningless); got {expected}",
        "estimation.diagnostics.expected_share_normalization": "expected-share normalization produced nonpositive or nonfinite shares; got {invalid_normalized}",
        "estimation.diagnostics.credible_level": "credible_level must be in (0, 1), got {credible_level!r}",
        "estimation.diagnostics.prior_alpha_finite": "prior alpha must be finite and positive, got {prior_a!r}",
        "estimation.diagnostics.prior_beta_finite": "prior beta must be finite and positive, got {prior_b!r}",
        "estimation.diagnostics.credible_level_too": "credible_level={credible_level!r} is too close to 1 to resolve a tail probability in floating point; request a less extreme credible_level",
        "estimation.diagnostics.counts_missing_columns": "counts missing required columns: {missing}",
        "estimation.diagnostics.n_cumulative_whole": "n_cumulative must be a whole unit count, got {n_raw!r} for (ds={ds!r}, group_id={group_id!r}); silently truncating would misstate the posterior",
        "estimation.diagnostics.n_cumulative_non": "n_cumulative must be non-negative, got {n_raw!r} for (ds={ds!r}, group_id={group_id!r})",
        "estimation.diagnostics.allocation_posterior_bands": "allocation_posterior_bands computes bands for one experiment at a time (it pools n_total per ds across every row it sees), but got rows spanning multiple experiment_id values: {experiment_ids!r}. Filter to a single experiment before calling.",
        "estimation.diagnostics.duplicate_ds_group": "duplicate (ds, group_id) row {ds_group!r}: n_total would double-count this arm and every band that day would be wrong",
        "estimation.diagnostics.allocation_band_ds": "allocation band (ds={ds!r}, group_id={group_id!r}) is [{lower!r}, {upper!r}], which touches 0 or 1; at credible_level={credible_level!r} this posterior (Beta({a}, {b})) cannot resolve a proper interval, and a bound of exactly 0 or 1 would read as certainty about the allocation; request a less extreme credible_level",
    },
)
_raise = raiser(_REFUSALS)


class SRMResult(BaseModel):
    """Result of an allocation sample-ratio-mismatch check.

    ``fixed_p_value`` is the ordinary Pearson fixed-look p-value.
    ``log_e_value`` is the current uniform-Dirichlet mixture evidence for a
    predeclared allocation. ``inference`` states which quantity controls
    ``is_srm``.

    ``unassigned_units`` and ``mixed_assignment_units`` are accounting
    entries, not arms: they contribute no chi-square degree of freedom
    and appear in neither ``observed`` nor ``expected``.
    ``mixed_assignment_units`` counts units observed in more than one
    arm, which shrinks every arm's count symmetrically and so must be
    surfaced separately to be seen.

    ``grain`` is ``"cluster"`` when randomization happened over
    clusters, so the chi-square belongs there; ``unit_counts`` then
    carries per-arm unit counts as descriptive context only (cluster
    size imbalance earns no degree of freedom). At ``grain="unit"``,
    ``unit_counts`` is empty.

    ``min_expected_count`` is the smallest per-arm expected count
    (the minimum over arms of ``expected[k] * total``), or ``None`` when
    unavailable. ``low_expected_count`` is True when that minimum falls
    below 5, the standard Cochran rule of thumb, flagging that the fixed
    asymptotic chi-square p-value may be unreliable there.
    """

    model_config = ConfigDict(frozen=True, validate_default=True)

    inference: Literal["always_valid", "fixed"]
    chi2_stat: float
    fixed_p_value: float
    log_e_value: float | None
    df: int
    is_srm: bool
    alpha: float
    observed: Mapping[str, int]
    expected: Mapping[str, float]
    unassigned_units: int = 0
    mixed_assignment_units: int = 0
    grain: Literal["unit", "cluster"] = "unit"
    unit_counts: Mapping[str, int] = {}
    min_expected_count: float | None = None
    low_expected_count: bool = False

    @field_validator("observed", "expected", "unit_counts")
    @classmethod
    def _own_counts(cls, value: Mapping[str, int | float]) -> Mapping[str, int | float]:
        return MappingProxyType(dict(value))

    @field_serializer("observed", "expected", "unit_counts")
    def _serialize_counts(self, value: Mapping[str, int | float]) -> dict[str, int | float]:
        return dict(value)

    def __repr__(self) -> str:
        evidence = (
            f", log_e_value={self.log_e_value:.4g}"
            if self.inference == "always_valid" and self.log_e_value is not None
            else (", log_e_value=None" if self.inference == "always_valid" else "")
        )
        accounting = "".join(
            f", {name}={value}"
            for name, value in (
                ("unassigned_units", self.unassigned_units),
                ("mixed_assignment_units", self.mixed_assignment_units),
            )
            if value
        )
        sparse_warning = ", low_expected_count=True" if self.low_expected_count else ""
        return (
            "SRMResult(\n"
            f"  inference={self.inference!r}, is_srm={self.is_srm}, "
            f"observed={dict(self.observed)!r}, expected={dict(self.expected)!r},\n"
            f"  chi2_stat={self.chi2_stat:.4g}, fixed_p_value={self.fixed_p_value:.4g}"
            f"{evidence}{sparse_warning}{accounting}, alpha={self.alpha:.4g}, "
            f"grain={self.grain!r}\n"
            ")"
        )

    __str__ = __repr__

    def __repr_args__(self) -> list[tuple[str, object]]:
        args: list[tuple[str, object]] = [
            ("inference", self.inference),
            ("is_srm", self.is_srm),
            ("observed", dict(self.observed)),
            ("expected", dict(self.expected)),
            ("chi2_stat", self.chi2_stat),
            ("fixed_p_value", self.fixed_p_value),
        ]
        if self.inference == "always_valid":
            args.append(("log_e_value", self.log_e_value))
        if self.low_expected_count:
            args.append(("low_expected_count", True))
        if self.unassigned_units:
            args.append(("unassigned_units", self.unassigned_units))
        if self.mixed_assignment_units:
            args.append(("mixed_assignment_units", self.mixed_assignment_units))
        args.extend(
            [
                ("alpha", self.alpha),
                ("grain", self.grain),
            ]
        )
        return args


class NotApplicable(BaseModel):
    """A diagnostic check that does not apply to the current design.

    Returned in place of a check's normal result (e.g. ``SRMResult``)
    when the design makes the check meaningless - a sample-ratio test
    presumes a target randomized allocation an observational design
    does not have.
    """

    model_config = ConfigDict(frozen=True)

    check: str
    reason: str


def _validate_srm_support(expected: Mapping[str, float] | None) -> None:
    if expected is None:
        return
    accounting = set(expected) & {UNASSIGNED_LABEL, MIXED_ASSIGNMENT_LABEL}
    if accounting:
        _raise("estimation.diagnostics.expected_allocation_contain", accounting=accounting)


def _normalize_expected_shares(expected: Mapping[str, float] | None) -> dict[str, float] | None:
    _validate_srm_support(expected)
    if expected is None:
        return None
    if not expected:
        _raise(
            "estimation.diagnostics.expected_keys_do",
            expected_keys=set(),
            counts_keys=set(),
        )
    nonfinite = {k: v for k, v in expected.items() if not math.isfinite(v)}
    if nonfinite:
        _raise("estimation.diagnostics.every_expected_share_finite", nonfinite=nonfinite)
    if any(v <= 0 for v in expected.values()):
        _raise("estimation.diagnostics.every_expected_share_positive", expected=expected)
    scale = max(expected.values())
    scaled_total = math.fsum(v / scale for v in expected.values())
    normalized = {k: (v / scale) / scaled_total for k, v in expected.items()}
    invalid = {k: v for k, v in normalized.items() if not math.isfinite(v) or v <= 0}
    if invalid:
        _raise("estimation.diagnostics.expected_share_normalization", invalid_normalized=invalid)
    return normalized


def resolve_srm_expected(
    expected: dict[str, float] | None,
    *,
    allocation: dict[str, float] | None,
    inference: Literal["always_valid", "fixed"],
) -> dict[str, float] | None:
    """Select and validate SRM allocation support before reading a population."""
    resolved = expected if expected is not None else allocation
    if resolved is None and inference == "always_valid":
        _raise(
            "estimation.diagnostics.always_srm_predeclared",
            route="pass expected=... or declare design.allocation",
        )
    _normalize_expected_shares(resolved)
    return resolved


def complete_srm_support(
    counts: Mapping[str, int],
    *,
    expected: Mapping[str, float] | None,
) -> dict[str, int]:
    """Add zero-count declared arms without hiding observed or accounting keys."""
    if expected is None:
        return dict(counts)
    return {**dict.fromkeys(expected, 0), **counts}


def _log_dirichlet_e_value(
    counts: Mapping[str, int],
    expected: Mapping[str, float],
) -> float:
    """Uniform-Dirichlet mixture log likelihood ratio against ``expected``."""
    n_total = sum(counts.values())
    n_groups = len(counts)
    terms = [
        math.lgamma(counts[group] + 1.0)
        - math.lgamma(1.0)
        - counts[group] * math.log(expected[group])
        for group in counts
    ]
    return math.lgamma(float(n_groups)) - math.lgamma(float(n_groups + n_total)) + math.fsum(terms)


def sample_ratio_mismatch(
    counts: Mapping[str, int],
    expected: Mapping[str, float] | None = None,
    alpha: float = 0.001,
    *,
    inference: Literal["always_valid", "fixed"] = "always_valid",
    grain: Literal["unit", "cluster"] = "unit",
    unit_counts: Mapping[str, int] | None = None,
) -> SRMResult:
    """Detect allocation sample-ratio mismatch with fixed or anytime-valid evidence.

    ``inference="always_valid"`` (default) evaluates the exact
    uniform-Dirichlet mixture e-process against the normalized expected
    allocation and alarms when its log evidence reaches ``-log(alpha)``.
    The time-uniform guarantee needs cumulative prefixes with the same
    known conditional arm probabilities at every assignment; static
    marginal shares alone do not suffice, and blocked, adaptive,
    dependent, quota, exact-balance, without-replacement, and ramped or
    reset assignment streams are unsupported (independently assigned
    clusters satisfy the contract at cluster grain). ``log_e_value`` is
    stateless and may decrease, since this result retains no historical
    maximum.

    ``inference="fixed"`` uses the ordinary Pearson chi-square p-value for
    one predeclared look or a caller-managed scheduled-look alpha budget.
    Both modes require an explicit expected allocation.

    Apply to all assigned or targeted units, or to a demonstrably
    pre-treatment, arm-invariant exposure - a treatment-affected
    triggered subset is selection or telemetry evidence, not evidence
    that randomization failed.

    ``counts``' ``"(unassigned)"``/``"(mixed assignment)"`` accounting
    keys are split out and never treated as arms. ``expected`` declares the
    target arm shares for both inference modes; missing observed arms receive
    zero counts. ``unit_counts`` is descriptive per-arm context for a
    cluster-grain test, never a second allocation sample.
    """
    from scipy.stats import chi2 as chi2_dist

    if not 0.0 < alpha < 1.0:
        _raise("estimation.diagnostics.alpha", alpha=alpha)
    if inference not in ("always_valid", "fixed"):
        _raise("estimation.diagnostics.inference_always_valid", inference=inference)
    unassigned = int(counts.get(UNASSIGNED_LABEL, 0))
    mixed = int(counts.get(MIXED_ASSIGNMENT_LABEL, 0))
    counts = {
        k: v for k, v in counts.items() if k not in (UNASSIGNED_LABEL, MIXED_ASSIGNMENT_LABEL)
    }
    fractional = {k: v for k, v in counts.items() if float(v) != int(v)}
    if fractional:
        _raise("estimation.diagnostics.counts_whole_unit", fractional=fractional)
    counts = {k: int(v) for k, v in counts.items()}
    expected_is_predeclared = expected is not None
    _validate_srm_support(expected)
    if expected is not None:
        unexpected_observed = set(counts) - set(expected)
        if unexpected_observed:
            _raise(
                "estimation.diagnostics.expected_keys_do",
                expected_keys=set(expected.keys()),
                counts_keys=set(counts.keys()),
            )
        counts = complete_srm_support(counts, expected=expected)

    n_groups = len(counts)
    if n_groups < 2:
        _raise("estimation.diagnostics.need_least_groups")

    total = sum(counts.values())
    if total <= 0:
        _raise("estimation.diagnostics.total_observed_count")
    negative = {k: v for k, v in counts.items() if v < 0}
    if negative:
        _raise("estimation.diagnostics.counts_non_negative", negative=negative)
    if expected is None:
        _raise("estimation.diagnostics.predeclared_allocation_support")
    nonfinite = {k: v for k, v in expected.items() if not math.isfinite(v)}
    if nonfinite:
        _raise("estimation.diagnostics.every_expected_share_finite", nonfinite=nonfinite)
    if any(v <= 0 for v in expected.values()):
        _raise("estimation.diagnostics.every_expected_share_positive", expected=expected)
    # Normalize exactly for both statistics. Scaling first keeps the total
    # finite even when individually finite shares would overflow in a sum.
    scale = max(expected.values())
    scaled_total = math.fsum(v / scale for v in expected.values())
    expected = {k: (v / scale) / scaled_total for k, v in expected.items()}
    invalid_normalized = {k: v for k, v in expected.items() if not math.isfinite(v) or v <= 0}
    if invalid_normalized:
        _raise(
            "estimation.diagnostics.expected_share_normalization",
            invalid_normalized=invalid_normalized,
        )

    # Chi-square statistic (every expected share is validated > 0 above,
    # so no term is ever dropped from the sum)
    chi2 = 0.0
    min_expected_count = math.inf
    for k in counts:
        e = expected[k] * total
        o = counts[k]
        chi2 += (o - e) ** 2 / e
        min_expected_count = min(min_expected_count, e)
    low_expected_count = min_expected_count < 5.0

    df = n_groups - 1
    # Survival function, not 1-cdf: real p-values routinely sit below
    # float epsilon of 1.0, and the magnitude is the severity signal.
    fixed_p_value = float(chi2_dist.sf(chi2, df))
    if inference == "always_valid":
        log_e_value = _log_dirichlet_e_value(counts, expected)
        is_srm = log_e_value >= -math.log(alpha)
    else:
        log_e_value = _log_dirichlet_e_value(counts, expected) if expected_is_predeclared else None
        is_srm = fixed_p_value < alpha

    return SRMResult(
        inference=inference,
        chi2_stat=chi2,
        fixed_p_value=fixed_p_value,
        log_e_value=log_e_value,
        df=df,
        is_srm=is_srm,
        alpha=alpha,
        observed=counts,
        expected=expected,
        unassigned_units=unassigned,
        mixed_assignment_units=mixed,
        grain=grain,
        unit_counts=dict(unit_counts or {}),
        min_expected_count=min_expected_count,
        low_expected_count=low_expected_count,
    )


def missing_by_arm_p_value(
    n_missing: Mapping[str, int], n_units: Mapping[str, int]
) -> float | None:
    """Pearson chi-square p-value of missing versus present units across arms.

    The 2 x k table holds each arm's missing and present counts. The statistic
    sums ``(observed - expected) ** 2 / expected`` with ``expected = row total x
    arm total / N`` and no continuity correction, on ``k - 1`` degrees of freedom;
    the p-value is the chi-square survival function. ``None`` when no value is
    missing, no value is present or fewer than two arms hold units (an empty
    margin leaves nothing to test), or when an expected count is below 5, where the
    chi-square approximation is not trusted.
    """
    from scipy.stats import chi2 as chi2_dist

    arms = [arm for arm, units in n_units.items() if units > 0]
    total = sum(n_units[arm] for arm in arms)
    missing = sum(n_missing[arm] for arm in arms)
    present = total - missing
    if len(arms) < 2 or missing == 0 or present == 0:
        return None
    cells = [
        (observed, margin * n_units[arm] / total)
        for arm in arms
        for observed, margin in (
            (n_missing[arm], missing),
            (n_units[arm] - n_missing[arm], present),
        )
    ]
    if min(expected for _observed, expected in cells) < 5:
        return None
    statistic = math.fsum((observed - expected) ** 2 / expected for observed, expected in cells)
    return float(chi2_dist.sf(statistic, len(arms) - 1))


#: The automatic sample-ratio check's alpha, applied per CUPED cell to its covariate means.
COVARIATE_BALANCE_ALPHA: Final = 0.001
# The same level, exact, for the count-clock boundary of a sequential look.
_COVARIATE_BALANCE_LEVEL: Final = Fraction(1, 1000)


@dataclass(frozen=True, slots=True)
class CovariateBalance:
    """Welch comparison of one covariate's arm means.

    ``difference`` is the treatment mean minus the control mean, ``statistic``
    its Welch t on ``dof`` Welch-Satterthwaite degrees of freedom, ``p_value`` the
    two-sided tail, and ``flagged`` whether that tail is below the nominal alpha.
    ``statistic`` is ``None`` when the difference is more standard errors than a
    float holds, with ``statistic_unavailable_reason="past_float_range"``.
    """

    difference: float
    standard_error: float
    statistic: float | None
    dof: float
    p_value: float
    flagged: bool
    statistic_unavailable_reason: Literal["past_float_range"] | None = None


def covariate_balance(
    *,
    n_control: int,
    mean_control: float,
    var_control: float,
    n_treatment: int,
    mean_treatment: float,
    var_treatment: float,
    alpha: float = COVARIATE_BALANCE_ALPHA,
) -> CovariateBalance | None:
    """Welch t test that a covariate fixed before assignment has equal arm means.

    ``var_*`` are ddof=1 variances. Randomization gives a pre-assignment
    covariate equal expected arm means, so the move ``theta * difference`` a CUPED
    adjustment makes is noise of this standard error; theta cancels from the ratio.
    The t reference is asymptotic, so ``alpha`` is a nominal threshold. ``None``
    when either arm has fewer than 2 units or both variances are zero, leaving no
    sampling error to compare against. A statistic past the float range is reported
    as a null with its reason; its two-sided tail, taken at infinity, is 0, so the
    covariate is flagged.
    """
    from scipy.stats import t as t_dist

    if min(n_control, n_treatment) < 2:
        return None
    se_treatment = math.sqrt(var_treatment / n_treatment)
    se_control = math.sqrt(var_control / n_control)
    standard_error = math.hypot(se_treatment, se_control)
    if standard_error <= 0.0:
        return None
    difference = mean_treatment - mean_control
    ratio = difference / standard_error
    statistic = ratio if math.isfinite(ratio) else None
    dof = welch_satterthwaite_df(
        (se_treatment / standard_error) ** 2,
        float(n_treatment - 1),
        (se_control / standard_error) ** 2,
        float(n_control - 1),
    )
    p_value = float(2.0 * t_dist.sf(math.inf if statistic is None else abs(statistic), dof))
    return CovariateBalance(
        difference=difference,
        standard_error=standard_error,
        statistic=statistic,
        dof=dof,
        p_value=p_value,
        flagged=p_value < alpha,
        statistic_unavailable_reason="past_float_range" if statistic is None else None,
    )


@dataclass(frozen=True, slots=True)
class MulticovariateBalance:
    """Hotelling comparison of a mixed CUPED fit's encoded covariate means.

    ``statistic`` is ``F = T²(ν - p + 1) / (p ν)`` on ``numerator_dof = p`` and
    ``denominator_dof = ν - p + 1`` degrees of freedom, ``ν = n_c + n_t - 2``;
    ``p_value`` is its upper tail and ``flagged`` whether that is below the nominal alpha.
    """

    statistic: float
    numerator_dof: int
    denominator_dof: int
    p_value: float
    flagged: bool


def multicovariate_balance(
    *,
    mean_control: Sequence[float],
    mean_treatment: Sequence[float],
    n_control: int,
    n_treatment: int,
    scatter_control: Sequence[Sequence[float]],
    scatter_treatment: Sequence[Sequence[float]],
    alpha: float = COVARIATE_BALANCE_ALPHA,
) -> MulticovariateBalance | None:
    """Hotelling T² test that covariates fixed before assignment have equal arm means.

    ``scatter_*`` are each arm's centered cross-product sums in the coordinates of
    the means. With ``S = (scatter_control + scatter_treatment) / ν`` and ``d`` the
    mean difference, ``T² = n_c n_t / (n_c + n_t) · dᵀ S⁻¹ d``, invariant to any
    affine change of coordinates. The F reference assumes a common within-arm
    covariance, so ``alpha`` is a nominal threshold. ``None`` without a scatter,
    with an arm below 2 units, with ``ν < p``, or when the pooled scatter is
    numerically singular.
    """
    import numpy as np
    from scipy.linalg import solve_triangular
    from scipy.stats import f as f_dist

    if not scatter_control or not scatter_treatment or min(n_control, n_treatment) < 2:
        return None
    difference = np.asarray(mean_treatment, dtype=float) - np.asarray(mean_control, dtype=float)
    p = difference.size
    nu = n_control + n_treatment - 2
    denominator_dof = nu - p + 1
    if p == 0 or denominator_dof < 1:
        return None
    pooled = np.add(scatter_control, scatter_treatment, dtype=float) / nu
    spread = np.sqrt(np.diag(pooled))
    if not (np.isfinite(pooled).all() and np.isfinite(difference).all() and (spread > 0.0).all()):
        return None
    # Unit-diagonal scaling leaves T² unchanged; a squared pivot at the fit's rank
    # threshold marks a numerically singular scatter.
    try:
        factor = np.linalg.cholesky(pooled / np.outer(spread, spread))
    except np.linalg.LinAlgError:
        return None
    if np.min(np.diag(factor)) ** 2 <= p * np.finfo(float).eps:
        return None
    whitened = solve_triangular(factor, difference / spread, lower=True)
    # Elementwise, so a statistic past the float range is infinite on every platform.
    with np.errstate(over="ignore"):
        distance = float(np.square(whitened).sum())
    t_squared = n_control * n_treatment / (n_control + n_treatment) * distance
    statistic = t_squared * denominator_dof / (p * nu)
    p_value = float(f_dist.sf(statistic, p, denominator_dof))
    return MulticovariateBalance(
        statistic=statistic,
        numerator_dof=p,
        denominator_dof=denominator_dof,
        p_value=p_value,
        flagged=p_value < alpha,
    )


def null_nonfinite(context: Mapping[str, object]) -> dict[str, object]:
    """*context* with each float past the float range (infinite) or undefined as ``None``."""
    return {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in context.items()
    }


def covariate_balance_boundary(count: int, rho: Fraction) -> Fraction:
    """``K_N = count_boundary(count, 1/1000, rho)``, the squared-statistic threshold of
    a sequential look's covariate balance at ``COVARIATE_BALANCE_ALPHA``."""
    return count_boundary(count, _COVARIATE_BALANCE_LEVEL, rho)


def covariate_balance_crosses_boundary(
    *,
    difference: Fraction,
    scatter_control: Fraction,
    n_control: int,
    scatter_treatment: Fraction,
    n_treatment: int,
    count: int,
    rho: Fraction,
    start_count: int,
) -> bool | None:
    """Whether a sequential look's covariate difference crosses the count-clock boundary.

    ``difference**2 > K_N * (S_t / n_t**2 + S_c / n_c**2)`` with ``S`` each arm's
    retained covariate scatter and ``K_N = covariate_balance_boundary(count, rho)``,
    the boundary of the cell's own sets at ``COVARIATE_BALANCE_ALPHA``. Like those
    sets, it is asymptotic: the level is nominal, not the chance of a flag at some
    look. For iid Normal covariates with ``rho = 1/10`` and ``start_count = 2``, the
    squared statistic at a first look of two units per arm is distributed as
    ``2 * t_2**2`` against ``K_4 ~ 360.2``, so that look alone flags with probability
    about 0.0055, a floor later looks cannot lower. ``None`` under inference's
    readiness rule (an arm below 2 or ``start_count`` units) or when both scatters
    are zero.
    """
    if min(n_control, n_treatment) < max(2, start_count) or not (
        scatter_control or scatter_treatment
    ):
        return None
    variance = scatter_treatment / n_treatment**2 + scatter_control / n_control**2
    return difference * difference > covariate_balance_boundary(count, rho) * variance


def _covariate_imbalance_message(**context: Any) -> str:
    """The covariate-imbalance warning: a mixed CUPED cell's joint test of its covariates,
    else one covariate's means."""
    if context.get("statistic_kind") == "hotelling":
        return _joint_covariate_imbalance_message(**context)
    return _single_covariate_imbalance_message(**context)


def _single_covariate_imbalance_message(
    *,
    metric_name: str,
    control_group: str,
    treatment_group: str,
    covariate: str | None,
    mean_control: float | None,
    mean_treatment: float | None,
    statistic: float | None,
    alpha: float,
    adjustment_shift: float | None = None,
    late_adjustment_shift: float | None = None,
    **_details: object,
) -> str:
    """The move is reported on the absolute scale it was made on, the LATE's own for a
    LATE; a ratio, whose move is not a multiple of the difference, reports none."""
    subject = "the covariate" if covariate is None else f"the covariate '{covariate}'"
    shift, moved_scale = (
        (adjustment_shift, "absolute difference")
        if late_adjustment_shift is None
        else (late_adjustment_shift, "LATE")
    )
    moved = (
        ""
        if shift is None
        else f" The adjustment moved the {moved_scale} by {abs(shift):.4g}; if the covariate "
        f"is at fault, the adjusted {moved_scale} is off by about that much."
    )
    # Past the float range the magnitude exceeds float_max, about 1.8e308.
    magnitude = "more than 1e308" if statistic is None else f"{abs(statistic):.3g}"
    treated, controlled = (
        "a value past the float range" if mean is None else f"{mean:.4g}"
        for mean in (mean_treatment, mean_control)
    )
    return (
        f"metric '{metric_name}', {treatment_group} vs {control_group}: {subject} used for "
        f"CUPED averages {treated} in {treatment_group} and {controlled} in "
        f"{control_group}, a difference of {magnitude} standard errors (nominal "
        f"p < {alpha:g}). A difference this large in a value measured before the experiment "
        "is unusual. It can arise by chance, and more often the more cells are checked. It is "
        "also what a covariate built differently for one arm produces (values lost or "
        "zero-filled in one arm, a rescaled join, a window that overlaps the experiment), and "
        f"what a failed assignment produces.{moved} Check how the covariate was built for each "
        "arm before relying on either estimate."
    )


def _joint_covariate_imbalance_message(
    *,
    metric_name: str,
    control_group: str,
    treatment_group: str,
    covariates: tuple[str, ...],
    statistic: float | None,
    numerator_dof: int,
    denominator_dof: int,
    alpha: float,
    **_details: object,
) -> str:
    names = ", ".join(f"'{name}'" for name in covariates)
    f_value = "F of more than 1e308" if statistic is None else f"F = {statistic:.3g}"
    return (
        f"metric '{metric_name}', {treatment_group} vs {control_group}: the means of the "
        f"CUPED covariates ({names}) differ between {treatment_group} and {control_group}, "
        f"tested jointly across {numerator_dof} encoded columns "
        f"({f_value} on {numerator_dof} and {denominator_dof} degrees of freedom, "
        f"nominal p < {alpha:g}). Differences this large in values measured before the "
        "experiment are unusual. They can arise by chance, and more often the more cells are "
        "checked. They are also what a covariate built differently for one arm produces "
        "(values lost or zero-filled in one arm, a rescaled join, a window that overlaps the "
        "experiment), and what a failed assignment produces. Check how each covariate was "
        "built for each arm before relying on either estimate."
    )


#: The warning a flagged covariate balance raises, fixed-horizon or at a sequential look.
COVARIATE_IMBALANCE = WarningSpec(
    "estimation.cuped.covariate_imbalance",
    IncrementRuntimeWarning,
    _covariate_imbalance_message,
    dedupe_fields=("metric_name", "treatment_group"),
)


class AllocationBand(BaseModel):
    """A Beta posterior credible band on one arm's allocation share at one ``ds``.

    Purely descriptive: unlike ``SRMResult``, this carries no pass/fail
    flag - ``sample_ratio_mismatch`` is the actual gate. ``posterior_a``/
    ``posterior_b`` are the Beta parameters the interval was derived
    from, carried so a caller can reconstruct the full posterior (they
    cannot be recovered from ``n``/``n_total`` alone without the prior,
    a call-site argument).
    """

    model_config = ConfigDict(frozen=True)

    ds: str
    group_id: str
    n: int
    n_total: int
    posterior_a: float
    posterior_b: float
    mean: float
    lower: float
    upper: float
    credible_level: float


def allocation_posterior_bands(
    counts: IntoDataFrame | Iterable[Mapping[str, RowValue]],
    *,
    credible_level: float = 0.95,
    prior: tuple[float, float] = (1.0, 1.0),
) -> list[AllocationBand]:
    """Compute per-arm Beta posterior credible bands on allocation share.

    ``counts`` carries ``ds``/``group_id``/``n_cumulative`` (the shape
    ``daily_exposure_counts`` produces, minus ``experiment_id``/
    ``n_daily``); accepts any narwhals-supported frame or an iterable
    of row mappings. ``prior`` is the ``Beta(a, b)`` prior on each
    arm's share (default uniform); both parameters must be finite and
    positive.

    Every ``ds`` is pooled across all arms present to compute that
    day's ``n_total`` - rows spanning more than one ``experiment_id``
    raise ``ValueError``, since silently mixing experiments sharing a
    date would inflate the total and produce spuriously narrow, wrong
    bands. Returns one band per input row, in input order.
    """
    from scipy.stats import beta as beta_dist

    if not (math.isfinite(credible_level) and 0.0 < credible_level < 1.0):
        _raise("estimation.diagnostics.credible_level", credible_level=credible_level)
    prior_a, prior_b = prior
    if not (math.isfinite(prior_a) and prior_a > 0.0):
        _raise("estimation.diagnostics.prior_alpha_finite", prior_a=prior_a)
    if not (math.isfinite(prior_b) and prior_b > 0.0):
        _raise("estimation.diagnostics.prior_beta_finite", prior_b=prior_b)
    # A structural check on the requested tail only: it must be a resolvable
    # probability in (0, 0.5). It cannot detect resolution loss, because every
    # representable credible_level below 1 yields a positive lower_q -- the
    # bounds themselves are judged where they are computed, below.
    lower_q = (1.0 - credible_level) / 2.0
    if not (math.isfinite(lower_q) and 0.0 < lower_q < 0.5):
        _raise("estimation.diagnostics.credible_level_too", credible_level=credible_level)

    required = ["ds", "group_id", "n_cumulative"]

    frame = nw.from_native(counts, eager_only=True, pass_through=True)
    if isinstance(frame, nw.DataFrame):
        missing = [c for c in required if c not in frame.columns]
        if missing:
            _raise("estimation.diagnostics.counts_missing_columns", missing=missing)
        rows: Iterable[Mapping[str, Any]] = frame.iter_rows(named=True)
    else:
        rows = cast("Iterable[Mapping[str, Any]]", counts)

    parsed: list[tuple[str, str, int]] = []
    experiment_ids: set[Any] = set()
    for row in rows:
        n_raw = row["n_cumulative"]
        if float(n_raw) != int(n_raw):
            _raise(
                "estimation.diagnostics.n_cumulative_whole",
                n_raw=n_raw,
                ds=row["ds"],
                group_id=row["group_id"],
            )
        if int(n_raw) < 0:
            _raise(
                "estimation.diagnostics.n_cumulative_non",
                n_raw=n_raw,
                ds=row["ds"],
                group_id=row["group_id"],
            )
        parsed.append((str(row["ds"]), str(row["group_id"]), int(n_raw)))
        if "experiment_id" in row:
            experiment_ids.add(row["experiment_id"])

    if len(experiment_ids) > 1:
        _raise(
            "estimation.diagnostics.allocation_posterior_bands",
            experiment_ids=sorted(experiment_ids),
        )

    totals: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    for ds, group_id, n_k in parsed:
        if (ds, group_id) in seen:
            _raise("estimation.diagnostics.duplicate_ds_group", ds_group=(ds, group_id))
        seen.add((ds, group_id))
        totals[ds] = totals.get(ds, 0) + n_k

    bands: list[AllocationBand] = []
    for ds, group_id, n_k in parsed:
        n_total = totals[ds]
        a = prior_a + n_k
        b = prior_b + (n_total - n_k)
        dist = beta_dist(a, b)
        lower = float(dist.ppf(lower_q))
        upper = tail_isf(
            dist.isf, lower_q, what=f"allocation band (ds={ds!r}, group_id={group_id!r})"
        )
        # Judge the output, not just the requested tail: every credible_level below 1 gives a
        # positive lower_q, yet an imbalanced Beta(N+1, 1) posterior can still collapse to a
        # bound of exactly 0 or 1, falsely claiming certainty about the allocation.
        if not (0.0 < lower <= upper < 1.0):
            _raise(
                "estimation.diagnostics.allocation_band_ds",
                ds=ds,
                group_id=group_id,
                lower=lower,
                upper=upper,
                credible_level=credible_level,
                a=a,
                b=b,
            )
        bands.append(
            AllocationBand(
                ds=ds,
                group_id=group_id,
                n=n_k,
                n_total=n_total,
                posterior_a=a,
                posterior_b=b,
                mean=a / (a + b),
                lower=lower,
                upper=upper,
                credible_level=credible_level,
            )
        )
    return bands


ESTIMATION_DIAGNOSTICS_ALPHA = _REFUSALS["estimation.diagnostics.alpha"]
