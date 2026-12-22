"""Boundary-crossing power for sequential designs.

Under a true log-lift ``delta`` with full-information standard error
``se_full``, the z-statistic at information fraction ``t_k`` has mean
``drift_z * sqrt(t_k)`` where ``drift_z = delta / se_full``, so the score
``S_k = Z_k * sqrt(t_k)`` gains independent ``N(drift_z * dt, dt)``
increments. Power is the probability the path exits a KNOWN boundary at
some look.

The recursion (Armitage-McPherson-Rowe / Jennison-Turnbull) integrates the
surviving sub-density on exactly ``[-b_k, b_k]`` with composite
Gauss-Legendre panels and takes every exit tail from the normal survival
function, so no finite-domain truncation exists. Its quadrature enclosure uses
the classical Gauss-Legendre remainder theorem on each panel. Derivatives of
the surviving density are bounded by derivatives of the most recent Gaussian
increment; Leibniz' rule then bounds each propagated density and exit integral.
The bound therefore covers every look rather than inferring the remaining
error from observed refinement differences.

Rounding and normal-tail allowances are added separately. Tiny probabilities
keep relative accuracy: no fixed absolute probability tolerance erases them.
Cheap bounds without quadrature (the first-look exit from below, the union of
marginal exceedances from above) remain valid pre-checks. An evaluation that
cannot meet the quadrature work ceiling is unresolved and no public point
estimate or inverse decision consumes it.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

import numpy as np
from scipy.special import ndtr as _ndtr

from increment.errors import InvalidRequestError, RefusalSpec, raiser, refusals
from increment.estimation.asymptotic_mean import mixture_r_star
from increment.estimation.sequential import (
    GaussianScoreMixture,
    _validate_information_fractions,
)
from increment.power._validation import _validate_planned_looks

DEFAULT_PLANNED_LOOKS = 14
PANEL_NODES = 8
NODES_MIN = 16
NODES_MAX = 4096
MAX_WALK_WORK = 300_000_000
MAX_WALK_LOOKS = 256
MATRIX_ROWS = 256
C_FP = 4.0
# cephes ndtr/erfc documented peak relative error 5.7e-14, rounded up.
SF_REL = 1e-13
# sup_A |E[1_A Z]| = phi(0); retained as a diagnostic slope clamp.
SLOPE_CAP = 1.0 / math.sqrt(2.0 * math.pi)
_EPS = 2.0**-53
_SUBNORMAL = 2.0**-1022
_ROOT_2PI = math.sqrt(2.0 * math.pi)
_LOG_FLOAT_MAX = math.log(float.fromhex("0x1.fffffffffffffp+1023"))
_NODE_FLOOR = "node floor exceeds the quadrature ceiling"

ExitSide = Literal["both", "upper"]
SequentialPlanningSpec = GaussianScoreMixture


_REFUSALS = refusals(
    InvalidRequestError,
    {
        "power.nodes_multiple": "nodes must be a multiple of {panel_nodes}, got {nodes}",
        "power.alpha_finite": "alpha must be finite and in (0, 1) (got {alpha!r})",
        "power.se_full_finite": "se_full must be finite and > 0 (got {se_full!r})",
        "power.boundary_crossing_quadrature": "boundary-crossing quadrature did not converge: {reason}",
        "power.sequential_mde.design_search_minimum": "sequential design cannot search for a minimum detectable effect when target_power={target} is at or below this boundary's own null-crossing probability ({estimate:.6g}); the zero-distance effect already meets it, so no positive relative lift is more detectable than the null itself",
    },
)
_raise = raiser(_REFUSALS)


@dataclass(frozen=True, slots=True)
class _PlannedLooks:
    """A nominal look request: a boundary family and its number of looks."""

    spec: SequentialPlanningSpec
    looks: int

    @property
    def fractions(self) -> tuple[float, ...]:
        """Equal information fractions of a count-free schedule."""
        return tuple(k / self.looks for k in range(1, self.looks + 1))


def _require_prospective(spec: object) -> SequentialPlanningSpec:
    """Brownian planning kernels cannot size a registered likelihood process."""
    if not isinstance(spec, GaussianScoreMixture):
        from increment.sequential_state import sequential_refuse

        sequential_refuse(
            "route.unsupported",
            "registered sequential power requires a matching count/model calculation; Gaussian score approximations do not size the deployed process",
        )
    return spec


def _resolve_looks(spec: SequentialPlanningSpec, planned_looks: int | None) -> _PlannedLooks:
    """Resolve the look request once, before any numerical work:
    ``planned_looks`` (default 14) nominal equal batches."""
    looks = (
        DEFAULT_PLANNED_LOOKS if planned_looks is None else _validate_planned_looks(planned_looks)
    )
    _require_prospective(spec)
    return _PlannedLooks(spec, looks)


@dataclass(frozen=True, slots=True)
class _CountSchedule:
    """Distinct nested treatment/control counts at which looks are analyzed."""

    pairs: tuple[tuple[int, int], ...]

    @property
    def costs(self) -> tuple[int, ...]:
        """Enrollment accrued by each look."""
        return tuple(n_t + n_c for n_t, n_c in self.pairs)

    @property
    def charged(self) -> tuple[float, ...]:
        """Each look's enrollment as a fraction of the final enrollment."""
        costs = self.costs
        return tuple(cost / costs[-1] for cost in costs)


def _resolve_counts(
    looks: int, final_treatment: int, arms: Callable[[int], tuple[int, int]]
) -> _CountSchedule:
    """Nominal look ``k`` of ``looks`` analyzes ``max(2, ceil(k M / looks))``
    treatment units, mapped through the allocation helper ``arms``. A
    fractional target moves forward; repeated pairs are one look."""
    pairs: list[tuple[int, int]] = []
    for k in range(1, looks + 1):
        pair = arms(max(2, -(-k * final_treatment // looks)))
        if not pairs or pairs[-1] != pair:
            pairs.append(pair)
    return _CountSchedule(tuple(pairs))


def _information_times(log_vars: Sequence[float]) -> tuple[float, ...]:
    """Gaussian information times ``t_j = V_K / V_j`` of nested looks from
    their log contrast variances. Nested counts never raise the variance,
    so a time below its predecessor is rounding and is raised to it; looks
    with equal times carry one statistic and exit together."""
    final = log_vars[-1]
    times: list[float] = []
    previous = 0.0
    for log_var in log_vars[:-1]:
        previous = max(previous, min(1.0, math.exp(final - log_var)))
        times.append(previous)
    times.append(1.0)
    return tuple(times)


def _sf(z: np.ndarray | float) -> np.ndarray | float:
    return _ndtr(-z)


def _pdf(z: np.ndarray | float) -> np.ndarray | float:
    """Standard-normal density without overflowing ``z * z`` in the tails."""
    magnitude = np.abs(z)
    safe = np.minimum(magnitude, 40.0)
    value = np.exp(-0.5 * safe * safe) / _ROOT_2PI
    return np.where(magnitude > 40.0, 0.0, value)


@functools.cache
def _legendre(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite eight-point Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    if nodes < PANEL_NODES or nodes % PANEL_NODES:
        _raise("power.nodes_multiple", panel_nodes=PANEL_NODES, nodes=nodes)
    local_x, local_w = np.polynomial.legendre.leggauss(PANEL_NODES)
    panels = nodes // PANEL_NODES
    width = 2.0 / panels
    centers = -1.0 + width * (np.arange(panels) + 0.5)
    x = (centers[:, None] + 0.5 * width * local_x[None, :]).reshape(-1)
    w = np.broadcast_to(0.5 * width * local_w, (panels, PANEL_NODES)).reshape(-1).copy()
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


@functools.cache
def _gaussian_derivative_log_bound(order: int) -> float:
    """Log of a Fourier-integral bound for ``sup |phi^(order)|``."""
    return 0.5 * (order - 1) * math.log(2.0) + math.lgamma(0.5 * (order + 1)) - math.log(math.pi)


def _product_derivative_log_bound(previous_sd: float, increment_sd: float, *, tail: bool) -> float:
    """Bound the 16th derivative of a surviving density times a Gaussian
    transition density or tail.

    The surviving density at a look is a sub-probability mixture of the most
    recent Gaussian increment, so its derivative bounds do not depend on an
    unobserved earlier density.
    """
    order = 2 * PANEL_NODES
    terms: list[float] = []
    for k in range(order + 1):
        left = _gaussian_derivative_log_bound(k) - (k + 1) * math.log(previous_sd)
        right_order = order - k
        if tail:
            right = (
                0.0
                if right_order == 0
                else _gaussian_derivative_log_bound(right_order - 1)
                - right_order * math.log(increment_sd)
            )
        else:
            right = _gaussian_derivative_log_bound(right_order) - (right_order + 1) * math.log(
                increment_sd
            )
        terms.append(
            math.lgamma(order + 1) - math.lgamma(k + 1) - math.lgamma(order - k + 1) + left + right
        )
    top = max(terms)
    return top + math.log(math.fsum(math.exp(term - top) for term in terms))


def _quadrature_remainder(
    interval_length: float,
    nodes: int,
    previous_sd: float,
    increment_sd: float,
    *,
    tail: bool,
) -> float:
    """Composite Gauss-Legendre remainder from the classical derivative bound."""
    panels = nodes // PANEL_NODES
    panel_width = interval_length / panels
    order = 2 * PANEL_NODES
    log_coefficient = (
        4.0 * math.lgamma(PANEL_NODES + 1) - math.log(order + 1) - 3.0 * math.lgamma(order + 1)
    )
    log_error = (
        math.log(panels)
        + (order + 1) * math.log(panel_width)
        + log_coefficient
        + _product_derivative_log_bound(previous_sd, increment_sd, tail=tail)
    )
    return math.inf if log_error >= _LOG_FLOAT_MAX else math.exp(log_error)


@dataclass(frozen=True, slots=True)
class _Walk:
    """Per-look first-exit masses and rigorous quadrature error bounds."""

    upper: tuple[float, ...]
    total: tuple[float, ...]
    upper_error: tuple[float, ...]
    total_error: tuple[float, ...]
    surviving: float
    z_max: float
    upper_score: tuple[float, ...]
    total_score: tuple[float, ...]
    score_abs: float


def _gl_walk(  # noqa: PLR0915
    bounds: Sequence[float], fractions: Sequence[float], drift_z: float, nodes: int
) -> _Walk:
    x_ref, w_ref = _legendre(nodes)
    prev_t = 0.0
    prev_b = 0.0
    prev_dt = 0.0
    density = density_error = grid = weights = None
    upper: list[float] = []
    total: list[float] = []
    upper_error: list[float] = []
    total_error: list[float] = []
    upper_score: list[float] = []
    total_score: list[float] = []
    score_abs = 0.0
    z_max = 0.0
    for c, t in zip(bounds, fractions, strict=True):
        dt = t - prev_t
        if dt == 0.0:
            # The same statistic against the same boundary exits nowhere new.
            for values in (upper, total, upper_error, total_error, upper_score, total_score):
                values.append(0.0)
            continue
        b = c * math.sqrt(t)
        sd = math.sqrt(dt)
        mean = drift_z * dt
        z_max = max(z_max, (b + prev_b + abs(mean)) / sd)
        new_grid = b * x_ref
        new_weights = b * w_ref
        if density is None:
            z_top = (b - mean) / sd
            z_bot = (b + mean) / sd
            top = float(_sf(z_top))
            bot = float(_sf(z_bot))
            new_density = _pdf((new_grid - mean) / sd) / sd
            new_density_error = np.zeros_like(new_density)
            top_error = bot_error = 0.0
            # y = x - drift * prev_t is zero at the first look.
            pdf_top = float(_pdf(z_top))
            pdf_bot = float(_pdf(z_bot))
            top_score = sd * pdf_top
            bot_score = -sd * pdf_bot
            score_abs += sd * (pdf_top + pdf_bot)
        else:
            assert density_error is not None and grid is not None and weights is not None
            weighted = weights * density
            weighted_error = weights * density_error
            density_remainder = _quadrature_remainder(
                2.0 * prev_b, nodes, math.sqrt(prev_dt), sd, tail=False
            )
            new_density = np.empty_like(new_grid)
            new_density_error = np.empty_like(new_grid)
            for start in range(0, nodes, MATRIX_ROWS):
                stop = min(nodes, start + MATRIX_ROWS)
                z = (new_grid[start:stop, None] - grid[None, :] - mean) / sd
                kernel = np.exp(-0.5 * z * z) / (sd * _ROOT_2PI)
                new_density[start:stop] = kernel @ weighted
                new_density_error[start:stop] = kernel @ weighted_error + density_remainder
            z_top = (b - grid - mean) / sd
            z_bot = (b + grid + mean) / sd
            sf_top = _sf(z_top)
            sf_bot = _sf(z_bot)
            top = float(np.dot(weighted, sf_top))
            bot = float(np.dot(weighted, sf_bot))
            tail_remainder = _quadrature_remainder(
                2.0 * prev_b, nodes, math.sqrt(prev_dt), sd, tail=True
            )
            top_error = float(np.dot(weighted_error, sf_top)) + tail_remainder
            bot_error = float(np.dot(weighted_error, sf_bot)) + tail_remainder
            y = grid - drift_z * prev_t
            pdf_top = _pdf(z_top)
            pdf_bot = _pdf(z_bot)
            top_score = float(np.dot(weighted, y * sf_top + sd * pdf_top))
            bot_score = float(np.dot(weighted, y * sf_bot - sd * pdf_bot))
            score_abs += float(
                np.dot(weighted, np.abs(y) * (sf_top + sf_bot) + sd * (pdf_top + pdf_bot))
            )
        upper.append(top)
        total.append(top + bot)
        upper_error.append(top_error)
        total_error.append(top_error + bot_error)
        upper_score.append(top_score)
        total_score.append(top_score + bot_score)
        density, density_error = new_density, new_density_error
        grid, weights, prev_t, prev_b, prev_dt = new_grid, new_weights, t, b, dt
    assert weights is not None and density is not None
    return _Walk(
        tuple(upper),
        tuple(total),
        tuple(upper_error),
        tuple(total_error),
        float(np.dot(weights, density)),
        z_max,
        tuple(upper_score),
        tuple(total_score),
        score_abs,
    )


def _nodes_floor(bounds: Sequence[float], fractions: Sequence[float]) -> int:
    """Smallest power of two giving at least one node per standard deviation
    of the integrand at every look.

    The first look samples a density of scale ``sd_1`` on ``[-b_1, b_1]``
    (interior node spacing ``~ pi b_1 / N``). Look ``k`` samples its kernel,
    of scale ``sd_k``, at the previous interval's nodes and integrates it
    against the previous density, whose narrowest feature has scale
    ``sd_{k-1}``; the product's scale is ``1 / sqrt(1/dt_{k-1} + 1/dt_k)``.
    Returns ``2 * NODES_MAX`` for a need beyond the ceiling.
    """
    need = float(NODES_MIN)
    prev_t = 0.0
    prev_b = 0.0
    prev_dt = 0.0
    for c, t in zip(bounds, fractions, strict=True):
        dt = t - prev_t
        if dt == 0.0:
            continue
        b = c * math.sqrt(t)
        if prev_t == 0.0:
            need = max(need, math.pi * b / math.sqrt(dt))
        else:
            need = max(need, math.pi * prev_b * math.sqrt(1.0 / prev_dt + 1.0 / dt))
        prev_t, prev_b, prev_dt = t, b, dt
    if not need <= NODES_MAX:
        return 2 * NODES_MAX
    nodes = NODES_MIN
    while nodes < need:
        nodes *= 2
    return nodes


def _cheap_bounds(
    bounds: Sequence[float], fractions: Sequence[float], drift_z: float, exit_side: ExitSide
) -> tuple[float, float]:
    """Certified bounds without quadrature: one-look marginal exits are
    subsets of either-side crossing (only the first upper tail is a subset of
    first-upper-exit power); their union contains the crossing event."""
    upper = 0.0
    lower = 0.0
    for k, (c, t) in enumerate(zip(bounds, fractions, strict=True)):
        mu = drift_z * math.sqrt(t)
        top = float(_sf(c - mu))
        bot = float(_sf(c + mu))
        exceed = top if exit_side == "upper" else top + bot
        upper += exceed
        if exit_side == "both":
            # Being outside at any one look implies an earlier-or-current
            # boundary crossing. For directional first-upper-exit power, only
            # the first-look upper tail has that subset relation.
            lower = max(lower, exceed)
        elif k == 0:
            lower = exceed
    return lower * (1.0 - SF_REL), min(1.0, upper * (1.0 + SF_REL))


@dataclass(frozen=True, slots=True)
class _CrossingEnclosure:
    """A crossing probability with explicit numerical error bounds.

    ``quadrature`` is the propagated composite Gauss-Legendre remainder;
    ``rounding`` and ``sf_rel`` cover floating arithmetic and normal tails.
    ``expected_fraction`` is the expected stopping resource as a fraction of
    the final look's (information, or enrollment on a resolved count
    schedule); ``expected_half`` independently bounds it.
    ``resolved`` means the enclosure itself is rigorous; ``converged`` and
    ``expected_converged`` certify the declared point-estimate tolerances.
    """

    estimate: float
    lower: float
    upper: float
    quadrature: float
    rounding: float
    sf_rel: float
    slope: float
    slope_half: float
    nodes: int
    resolved: bool
    converged: bool
    expected_converged: bool
    expected_fraction: float | None
    expected_half: float | None
    levels: tuple[float, float, float] | None
    resolution_reason: str | None = None

    @property
    def half_width(self) -> float:
        return self.quadrature + self.rounding + self.sf_rel

    @property
    def cheap(self) -> bool:
        return self.levels is None


def _enclosure_from_walks(
    bounds: Sequence[float],
    fractions: Sequence[float],
    exit_side: ExitSide,
    nodes: int,
    walks: tuple[_Walk, _Walk, _Walk],
    charged: Sequence[float] | None = None,
) -> _CrossingEnclosure:
    """Enclosure at ``nodes`` from rigorous per-integral remainder bounds.

    ``charged`` is each look's resource as a fraction of the final one
    (default: its information fraction); an exit at either side is charged
    its look's resource and a survivor the final look's."""
    charged = fractions if charged is None else charged
    looks = len(bounds)
    if exit_side == "upper":
        values = [math.fsum(w.upper) for w in walks]
        slopes = [math.fsum(w.upper_score) for w in walks]
        quadrature = math.fsum(walks[2].upper_error)
    else:
        values = [math.fsum(w.total) for w in walks]
        slopes = [math.fsum(w.total_score) for w in walks]
        quadrature = math.fsum(walks[2].total_error)
    estimate = values[2]
    finest = walks[2]
    scale = C_FP * looks * (nodes + finest.z_max * finest.z_max + 8.0) * _EPS
    subnormal = looks * nodes * _SUBNORMAL
    rounding = scale * estimate + subnormal
    sf_rel = SF_REL * estimate
    half = quadrature + rounding + sf_rel
    saved = [1.0 - share for share in charged]
    unused = math.fsum(mass * gain for mass, gain in zip(finest.total, saved, strict=True))
    expected = 1.0 - unused
    expected_rounding = scale * unused + C_FP * _EPS * max(1.0, abs(expected)) + subnormal
    expected_sf = SF_REL * unused
    expected_error = math.fsum(
        error * gain for error, gain in zip(finest.total_error, saved, strict=True)
    )
    expected_half = expected_error + expected_rounding + expected_sf
    resolved = (
        nodes >= _nodes_floor(bounds, fractions)
        and math.isfinite(half)
        and math.isfinite(expected_half)
    )
    expected_budget = C_FP * looks * (nodes + 8.0) * _EPS + SF_REL
    converged = resolved and quadrature <= rounding + sf_rel
    expected_converged = resolved and expected_half <= expected_budget
    s1 = abs(slopes[2] - slopes[1])
    slope_rounding = (scale + SF_REL) * finest.score_abs + subnormal
    return _CrossingEnclosure(
        estimate=estimate,
        lower=max(0.0, estimate - half),
        upper=min(1.0, estimate + half),
        quadrature=quadrature,
        rounding=rounding,
        sf_rel=sf_rel,
        slope=max(-SLOPE_CAP, min(SLOPE_CAP, slopes[2])),
        slope_half=s1 + slope_rounding,
        nodes=nodes,
        resolved=resolved,
        converged=converged,
        expected_converged=expected_converged,
        expected_fraction=min(1.0, max(0.0, expected)),
        expected_half=expected_half,
        levels=(values[0], values[1], values[2]),
    )


def _crossing_enclosure(
    bounds: Sequence[float],
    fractions: Sequence[float],
    drift_z: float,
    exit_side: ExitSide,
    nodes: int,
) -> _CrossingEnclosure:
    """Enclosure from fresh walks at ``nodes/4, nodes/2, nodes``."""
    fr = list(fractions)
    walks = (
        _gl_walk(bounds, fr, drift_z, nodes // 4),
        _gl_walk(bounds, fr, drift_z, nodes // 2),
        _gl_walk(bounds, fr, drift_z, nodes),
    )
    return _enclosure_from_walks(bounds, fr, exit_side, nodes, walks)


def _cheap_enclosure(
    bounds: Sequence[float],
    fractions: Sequence[float],
    drift_z: float,
    exit_side: ExitSide,
    reason: str | None = None,
) -> _CrossingEnclosure:
    lower, upper = _cheap_bounds(bounds, fractions, drift_z, exit_side)
    return _CrossingEnclosure(
        estimate=0.5 * (lower + upper),
        lower=lower,
        upper=upper,
        quadrature=0.0,
        rounding=0.0,
        sf_rel=0.5 * (upper - lower),
        slope=0.0,
        slope_half=math.inf,
        nodes=0,
        resolved=False,
        converged=False,
        expected_converged=False,
        expected_fraction=None,
        expected_half=None,
        levels=None,
        resolution_reason=reason,
    )


def _certified_crossing(
    bounds: Sequence[float],
    fractions: Sequence[float],
    drift_z: float,
    exit_side: ExitSide,
    nodes: int | None = None,
    *,
    tight: bool = True,
    charged: Sequence[float] | None = None,
) -> _CrossingEnclosure:
    """Return a rigorous enclosure, optionally refining its error budget.
    ``charged`` weighs expected resource as in ``_enclosure_from_walks``."""
    fr = list(fractions)
    first_charge = fr[0] if charged is None else charged[0]
    if math.isinf(drift_z):
        estimate = 1.0 if exit_side == "both" or drift_z > 0.0 else 0.0
        return _CrossingEnclosure(
            estimate=estimate,
            lower=estimate,
            upper=estimate,
            quadrature=0.0,
            rounding=0.0,
            sf_rel=0.0,
            slope=0.0,
            slope_half=0.0,
            nodes=0,
            resolved=True,
            converged=True,
            expected_converged=True,
            expected_fraction=first_charge,
            expected_half=0.0,
            levels=(estimate, estimate, estimate),
        )
    first_mu = drift_z * math.sqrt(fr[0])
    first_top = float(_sf(bounds[0] - first_mu))
    first_bottom = float(_sf(bounds[0] + first_mu))
    top_saturated = first_top == 1.0 and first_bottom == 0.0
    bottom_saturated = first_bottom == 1.0 and first_top == 0.0
    if top_saturated or bottom_saturated:
        detected = exit_side == "both" or top_saturated
        estimate = 1.0 if detected else 0.0
        expected_half = (1.0 - first_charge) * SF_REL
        return _CrossingEnclosure(
            estimate=estimate,
            lower=max(0.0, estimate - SF_REL),
            upper=min(1.0, estimate + SF_REL),
            quadrature=0.0,
            rounding=0.0,
            sf_rel=SF_REL,
            slope=0.0,
            slope_half=0.0,
            nodes=0,
            resolved=True,
            converged=True,
            expected_converged=True,
            expected_fraction=first_charge,
            expected_half=expected_half,
            levels=(estimate, estimate, estimate),
        )
    floor = _nodes_floor(bounds, fr)
    if floor > NODES_MAX:
        return _cheap_enclosure(
            bounds,
            fr,
            drift_z,
            exit_side,
            _NODE_FLOOR,
        )
    n = max(nodes or 0, floor, 4 * NODES_MIN)
    limit_reason = None
    if len(fr) > MAX_WALK_LOOKS:
        limit_reason = f"planned-look limit of {MAX_WALK_LOOKS} reached; use fewer or grouped looks"
    elif len(fr) * n * n > MAX_WALK_WORK:
        limit_reason = (
            f"quadrature work limit of {MAX_WALK_WORK} kernel elements reached; "
            "use fewer or grouped looks"
        )
    if limit_reason is not None:
        return _cheap_enclosure(bounds, fr, drift_z, exit_side, limit_reason)
    walks = (
        _gl_walk(bounds, fr, drift_z, n // 4),
        _gl_walk(bounds, fr, drift_z, n // 2),
        _gl_walk(bounds, fr, drift_z, n),
    )
    while True:
        enclosure = _enclosure_from_walks(bounds, fr, exit_side, n, walks, charged)
        accuracy_reached = enclosure.converged and enclosure.expected_converged
        if not tight:
            return enclosure
        if accuracy_reached:
            return enclosure
        if n >= NODES_MAX:
            return replace(
                enclosure,
                resolution_reason=f"quadrature node limit of {NODES_MAX} reached",
            )
        next_n = 2 * n
        if len(fr) * next_n * next_n > MAX_WALK_WORK:
            return replace(
                enclosure,
                resolution_reason=(
                    f"quadrature work limit of {MAX_WALK_WORK} kernel elements reached after a valid enclosure"
                ),
            )
        n = next_n
        walks = (walks[1], walks[2], _gl_walk(bounds, fr, drift_z, n))


def _always_valid_z_bound(
    information_fraction: float, alpha: float, exit_side: ExitSide, *, e_value_dual: bool = False
) -> float:
    """Always-valid z boundary at the mixture's own se-independent optimal
    tuning, computed from the RAW alpha. Its log term is built at the level
    estimation.asymptotic_mean.boundary_alpha gives the runtime cell: alpha
    for a two-sided exit or an ``e_value_dual`` family member (the dual of
    its sign-gated e-value), otherwise twice alpha for a one-sided exit --
    bit-identical to count_boundary at the runtime's derived rho for the same
    time argument. Planning passes information times, so on unequal arm
    counts an intermediate look's boundary can differ from the runtime's."""
    r_star = float(mixture_r_star(Fraction(alpha)))
    boundary_alpha = alpha if exit_side == "both" or e_value_dual else 2.0 * alpha
    log_r = math.log(information_fraction) + math.log(r_star)
    log_one_plus_r = (
        log_r + math.log1p(math.exp(-log_r)) if log_r > 0.0 else math.log1p(math.exp(log_r))
    )
    log_one_plus_inverse = (
        math.log1p(math.exp(-log_r)) if log_r >= 0.0 else -log_r + math.log1p(math.exp(log_r))
    )
    log_c_sq = log_one_plus_inverse + math.log(log_one_plus_r - 2.0 * math.log(boundary_alpha))
    return math.inf if 0.5 * log_c_sq >= _LOG_FLOAT_MAX else math.exp(0.5 * log_c_sq)


def _planning_bounds_from_log_se(
    spec: SequentialPlanningSpec,
    fractions: Sequence[float],
    log_se_sq: float,
    alpha: float,
    exit_side: ExitSide = "both",
    *,
    e_value_dual: bool = False,
) -> list[float]:
    """Sequential z boundaries with a log-scale full-information variance."""
    _require_prospective(spec)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        _raise("power.alpha_finite", alpha=alpha)
    fr = _validate_information_fractions(fractions)
    return [_always_valid_z_bound(t, alpha, exit_side, e_value_dual=e_value_dual) for t in fr]


def _standardized_drift(delta: float, log_se_sq: float) -> float:
    """``delta / sqrt(exp(log_se_sq))`` without underflowing the denominator."""
    if delta == 0.0:
        return 0.0
    log_abs = math.log(abs(delta)) - 0.5 * log_se_sq
    value = math.inf if log_abs >= _LOG_FLOAT_MAX else math.exp(log_abs)
    return math.copysign(value, delta)


def _sequential_enclosure_from_log_se(
    looks: _PlannedLooks,
    delta: float,
    log_se_sq: float,
    alpha: float,
    exit_side: ExitSide = "both",
    *,
    e_value_dual: bool = False,
) -> _CrossingEnclosure:
    """Internal log-variance entry point shared by all planning solvers."""
    bounds = _planning_bounds_from_log_se(
        looks.spec, looks.fractions, log_se_sq, alpha, exit_side, e_value_dual=e_value_dual
    )
    return _certified_crossing(
        bounds, looks.fractions, _standardized_drift(delta, log_se_sq), exit_side
    )


def _resolved_bounds(
    spec: SequentialPlanningSpec,
    times: Sequence[float],
    alpha: float,
    exit_side: ExitSide,
    *,
    e_value_dual: bool = False,
) -> tuple[float, ...]:
    """The boundary family's z boundaries at resolved information times."""
    _require_prospective(spec)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        _raise("power.alpha_finite", alpha=alpha)
    return tuple(
        _always_valid_z_bound(t, alpha, exit_side, e_value_dual=e_value_dual) for t in times
    )


def _resolved_enclosure(
    spec: SequentialPlanningSpec,
    schedule: _CountSchedule,
    log_vars: Sequence[float],
    delta: float,
    alpha: float,
    exit_side: ExitSide = "both",
    *,
    e_value_dual: bool = False,
) -> _CrossingEnclosure:
    """Crossing enclosure on a resolved count schedule.

    ``log_vars`` are the log contrast variances at the schedule's counts
    under the hypothesized effect. They set the information clock, the
    boundaries on it and the final standardized drift; the expected
    fraction is of the final enrollment, charging exits their look's count.
    """
    times = _information_times(log_vars)
    bounds = _resolved_bounds(spec, times, alpha, exit_side, e_value_dual=e_value_dual)
    drift = _standardized_drift(delta, log_vars[-1])
    return _certified_crossing(bounds, times, drift, exit_side, charged=schedule.charged)


def _resolved_estimates(enclosure: _CrossingEnclosure) -> tuple[float, float]:
    """``(power, expected fraction of final enrollment)`` point estimates of
    a resolved schedule's enclosure."""
    return (
        _point_estimate(enclosure, "estimate"),
        _point_estimate(enclosure, "expected_fraction"),
    )


def planning_bounds(
    spec: SequentialPlanningSpec,
    fractions: Sequence[float],
    se_full: float,
    alpha: float,
    exit_side: ExitSide = "both",
) -> list[float]:
    """Per-look z-scale boundary for a planned look schedule.

    ``exit_side="both"`` is the two-sided boundary at ``alpha``.
    ``exit_side="upper"`` is the boundary of a one-sided cell outside a
    registered family, which spends one tail of the two-sided boundary at
    ``2 * alpha``. A registered family member -- a sequential secondary or a
    registered breakout cell -- is built at ``alpha`` on its tested side
    instead; plan it with ``ArmPlanningProcedure.standard(role="secondary",
    ...)`` through the arm solvers, which use that boundary. ``fractions``
    may be a partial schedule.
    """
    _require_prospective(spec)
    if not math.isfinite(se_full) or se_full <= 0.0:
        _raise("power.se_full_finite", se_full=se_full)
    return _planning_bounds_from_log_se(spec, fractions, 2.0 * math.log(se_full), alpha, exit_side)


def sequential_power_enclosure(
    spec: SequentialPlanningSpec,
    delta: float,
    se_full: float,
    alpha: float,
    planned_looks: int | None = None,
    exit_side: ExitSide = "both",
) -> _CrossingEnclosure:
    """Certified enclosure of the sequential design's power at the resolved
    look schedule; see ``sequential_power``."""
    looks = _resolve_looks(spec, planned_looks)
    if not math.isfinite(se_full) or se_full <= 0.0:
        _raise("power.se_full_finite", se_full=se_full)
    return _sequential_enclosure_from_log_se(
        looks, delta, 2.0 * math.log(se_full), alpha, exit_side
    )


def _point_estimate(
    enclosure: _CrossingEnclosure, field: Literal["estimate", "expected_fraction"]
) -> float:
    value = getattr(enclosure, field)
    converged = enclosure.converged if field == "estimate" else enclosure.expected_converged
    if (
        not enclosure.resolved
        or not converged
        or value is None
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        reason = enclosure.resolution_reason or "declared point-estimate tolerance was not met"
        _raise("power.boundary_crossing_quadrature", reason=reason)
    return value


def sequential_power(
    spec: SequentialPlanningSpec,
    delta: float,
    se_full: float,
    alpha: float,
    planned_looks: int | None = None,
    exit_side: ExitSide = "both",
) -> float:
    """Power of the sequential design at its planned looks.

    ``GaussianScoreMixture`` uses equal batches (default 14 looks).

    ``exit_side="both"`` (default) is the either-side crossing probability:
    the two-sided sense of "power". ``exit_side="upper"`` is the probability
    that the FIRST boundary exit is through the top (``+c*sqrt(t)``):
    directional, one-sided power. A lower-boundary exit still stops the
    experiment (a harm-side stop is a real decision) but is not counted as
    a detection, matching the fixed-horizon one-sided power formula.
    The boundary doubles ``alpha`` itself for ``exit_side="upper"``, so pass
    the one-sided ``alpha``; for ``"less"``, negate ``delta`` (the boundary
    is symmetric, so a lower-exit probability at drift ``d`` equals an
    upper-exit probability at drift ``-d``). That one-sided boundary is the
    one a cell outside a registered family uses; a family member such as a
    sequential secondary is built at ``alpha`` on its tested side and is
    planned with ``ArmPlanningProcedure.standard(role="secondary", ...)``
    through the arm solvers (see ``planning_bounds``).

    Returns the point estimate only from a resolved numerical enclosure.
    A work or node ceiling raises rather than returning an arbitrary midpoint
    of cheap bounds. A supplied ``planned_looks`` must be a positive integer.
    """
    enclosure = sequential_power_enclosure(spec, delta, se_full, alpha, planned_looks, exit_side)
    return _point_estimate(enclosure, "estimate")


def sequential_expected_information_fraction(
    spec: SequentialPlanningSpec,
    delta: float,
    se_full: float,
    alpha: float,
    planned_looks: int | None = None,
    exit_side: ExitSide = "both",
) -> float:
    """E[T] in [0, 1]: expected information fraction the sequential design
    stops at, under true log-lift ``delta``.

    This count-free schedule places looks at equal information fractions;
    it is expected enrollment only when enrollment is proportional to
    information. The arm solvers instead resolve looks to integer arm
    counts and report ``expected_n_total`` from the counts each look
    actually accrues. The fraction is always <= 1 (a design that never
    crosses runs to the planned final look). Every look's first-exit mass
    is charged its own information fraction and the surviving mass the
    final planned look's.

    ``exit_side`` selects the SAME physical boundary
    ``sequential_power`` uses at this alpha (a one-sided decision tunes a
    narrower boundary -- see ``_always_valid_z_bound``); EITHER boundary
    exit halts the trial regardless of ``exit_side``, so this is not a
    directional crossing probability the way ``sequential_power``'s
    ``exit_side="upper"`` is.

    The look schedule resolves exactly as in ``sequential_power``.
    """
    enclosure = sequential_power_enclosure(spec, delta, se_full, alpha, planned_looks, exit_side)
    return _point_estimate(enclosure, "expected_fraction")


_SEQUENTIAL_MDE_UNREPRESENTABLE = RefusalSpec(
    "power.sequential_mde.unrepresentable",
    InvalidRequestError,
    template="sequential design at power={target_power}, se={se:.6g}: the minimum detectable log-effect ({mde_theta:.6g}) is too large to express as a relative lift in float64; the standard error is too large for a relative-scale minimum detectable effect",
)
_SEQUENTIAL_MDE_COMPLIANCE_UNREPRESENTABLE = RefusalSpec(
    "power.sequential_mde.compliance_unrepresentable",
    InvalidRequestError,
    template="sequential design at power={target_power}: the raw minimum detectable relative lift ({mde_relative:.6g}) adjusted onto the complier scale by compliance {compliance:.6g} overflows float64; the compliance is too small for a representable complier-scale effect",
)
_SEQUENTIAL_MDE_DECREASE_UNREPRESENTABLE = RefusalSpec(
    "power.sequential_mde.decrease_unrepresentable",
    InvalidRequestError,
    template="sequential design at power={target_power}: the raw minimum detectable relative lift ({mde_relative:.6g}) adjusted onto the complier scale by compliance {compliance:.6g} reaches or exceeds a 100% decrease, which is not a representable relative effect; the detectable decrease is too large to resolve at this standard error",
)

# Answers and resolution gaps resolve to this many reference half-widths.
RESOLUTION_MULTIPLE = 4.0
# Paid quadrature evaluations per inverse search: candidate points and
# certificate reference walks share it.
MAX_EVALUATIONS = 4096

_NODE_CEILING = "node ceiling reached without a certified quadrature remainder"
_FALLS_BELOW = (
    "an earlier interval straddles target within numerical accuracy and power then falls below it"
)
