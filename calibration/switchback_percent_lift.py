"""Calibration of percent-lift Fieller bounds for switchback replicate laws.

Each replicate draws a finite population, assigns orders or treatment windows,
and reports the per-unit contrast D_i = T_i - C_i and control level C_i. The
vectorized estimator reproduces ``increment.estimation.contrast`` on the same
moments; the campaign then measures coverage and reason shares over the grid.

Run ``python -m calibration.switchback_percent_lift --time-one`` to time one cell.
The full campaign runs from this module with ``--out``; see ``calibration/protocols``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

from increment._unit_cycle import unit_cycle_admission_rule
from increment.estimation._student_t import student_t_isf

ALPHA = 0.05
MU = 100.0
NOISE_SD = 0.3
NOISE_LOG_OFFSET = -(NOISE_SD**2) / 2
RHO_W = 0.7
RHO_B = 0.8
ROSTER = 10
CLIP_Q = 0.95
BASE_SEED = 20261201
COVERAGE_TARGET = 0.93
BOUNDED_FLOOR = 0.05
CONTINUOUS_REPS = 20_000
CONVERSION_REPS = 10_000

REASONS = (
    "zero_denominator",
    "nonpositive_arm_mean",
    "zero_standard_error",
    "zero_variance",
    "joint_covariance_indefinite",
    "zero_relative_variance",
    "joint_covariance_unrepresentable",
    "relative_unrepresentable",
)


@dataclass(frozen=True, slots=True)
class Law:
    """Assignment law: paired CT order (``p``) or fixed treated periods (``m`` of ``K``)."""

    shared: bool
    K: int
    cycles: int
    conversion_cycles: int
    p: float | None
    m: int | None


LAWS: dict[str, Law] = {
    "independent": Law(shared=False, K=2, cycles=2, conversion_cycles=8, p=0.5, m=None),
    "independent_p8": Law(shared=False, K=2, cycles=2, conversion_cycles=8, p=0.8, m=None),
    "shared": Law(shared=True, K=2, cycles=1, conversion_cycles=1, p=0.5, m=None),
    "fixed_count_unit": Law(shared=False, K=4, cycles=2, conversion_cycles=8, p=None, m=1),
    "fixed_count_shared": Law(shared=True, K=4, cycles=1, conversion_cycles=1, p=None, m=2),
}
CONTINUOUS_EFFECTS = ("null", "mult", "add", "het")
CONVERSION_EFFECT = "rate"


@dataclass(frozen=True, slots=True)
class Cell:
    id: str
    law: str
    outcome: str
    n: int
    cv: float
    effect: str
    base: float
    theta: float
    reps: int
    seed: int


@dataclass(frozen=True, slots=True)
class Draws:
    """Per-replicate arm moments, admission, control-event flags and realized target.

    ``admitted`` is the assignment-law admission alone. ``has_control_event`` is False when
    the population has no control-outcome event; its target is undefined (NaN).
    ``ct_cycles`` counts CT positions for paired laws and is None for fixed-count laws.
    """

    deltas: np.ndarray
    controls: np.ndarray
    admitted: np.ndarray
    has_control_event: np.ndarray
    theta: np.ndarray
    delta: np.ndarray
    cycles: int
    ct_cycles: np.ndarray | None


@dataclass(frozen=True, slots=True)
class LiftBatch:
    """Vectorized percent-lift estimates; one row per replicate."""

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    additive_lower: np.ndarray
    additive_upper: np.ndarray
    p_additive: np.ndarray
    bounded: np.ndarray
    reason: np.ndarray
    mean_delta: np.ndarray
    mean_control: np.ndarray
    var_delta: np.ndarray
    var_control: np.ndarray
    cov: np.ndarray
    q: float

    def contains(self, theta: np.ndarray) -> np.ndarray:
        """Membership in the Fieller set for per-row ratio ``theta``, any geometry."""
        a, c = self.mean_delta, self.mean_control
        with np.errstate(all="ignore"):
            var = self.var_delta - 2 * theta * self.cov + theta * theta * self.var_control
            return (a - theta * c) ** 2 <= self.q * self.q * var


@dataclass(frozen=True, slots=True)
class LiftMoments:
    """Per-replicate means, centered sums of squares, and the centered cross-product."""

    mean_delta: np.ndarray
    mean_control: np.ndarray
    m2_delta: np.ndarray
    m2_control: np.ndarray
    c2_delta_control: np.ndarray


def percent_lift_moments(deltas, controls) -> LiftMoments:
    """Row moments of the per-unit contrasts and control levels.

    The batch and the equivalence test read these same floats, so the degenerate
    decisions made exactly on them agree with the shipped estimator row by row.
    """
    d = np.asarray(deltas, dtype=float)
    ctl = np.asarray(controls, dtype=float)
    if d.ndim != 2 or d.shape != ctl.shape or d.shape[1] < 2:
        raise ValueError("deltas and controls must be matching (reps, n) arrays with n >= 2")
    if not (np.isfinite(d).all() and np.isfinite(ctl).all()):
        raise ValueError("deltas and controls must be finite")
    a = d.mean(axis=1)
    c = ctl.mean(axis=1)
    xd = d - a[:, None]
    xc = ctl - c[:, None]
    return LiftMoments(
        mean_delta=a,
        mean_control=c,
        m2_delta=(xd * xd).sum(axis=1),
        m2_control=(xc * xc).sum(axis=1),
        c2_delta_control=(xd * xc).sum(axis=1),
    )


# Relative size of the determinant beyond which float rounding cannot change its sign.
EXACT_DET_TOL = 1e-9


def _zero_relative_variance(a: float, c: float, m2_a: float, m2_c: float, c2: float) -> bool:
    """The shipped test, exactly: var_a·c² + var_c·a² == 2·cov·a·c (pair count cancels)."""
    point_a, point_c = Fraction(a), Fraction(c)
    return (
        Fraction(m2_a) * point_c * point_c + Fraction(m2_c) * point_a * point_a
        == 2 * Fraction(c2) * point_a * point_c
    )


def zero_in_set(batch: LiftBatch) -> np.ndarray:
    """Whether each row's relative set contains zero.

    Published bounded rows test the computed roots; other rows use the Fieller form.
    """
    published = (batch.reason == "") & batch.bounded
    from_roots = (batch.lower <= 0.0) & (0.0 <= batch.upper)
    return np.where(published, from_roots, batch.contains(np.zeros(batch.reason.shape)))


def percent_lift_batch(deltas, controls, alpha: float = ALPHA) -> LiftBatch:
    """Percent-lift Fieller bounds for each replicate row.

    ``deltas[r, i]`` is the per-unit treatment-minus-control contrast and
    ``controls[r, i]`` the per-unit control level. Reasons follow the precedence the runtime
    applies in ``increment.estimation.contrast._percent_lift_fields``; published bounds only
    where the reason is empty and the set is bounded.
    """
    mom = percent_lift_moments(deltas, controls)
    reps, n = np.shape(deltas)
    dof = n - 1
    q = float(student_t_isf(alpha / 2, dof))
    q2 = q * q

    a, c = mom.mean_delta, mom.mean_control
    pairs = n * dof
    var_a = mom.m2_delta / pairs
    var_c = mom.m2_control / pairs
    cov = mom.c2_delta_control / pairs

    with np.errstate(all="ignore"):
        det = var_a * var_c - cov * cov
        near = np.abs(det) <= EXACT_DET_TOL * (var_a * var_c + cov * cov)
        point = a / c
        A = c * c - q2 * var_c
        B = a * c - q2 * cov
        C0 = a * a - q2 * var_a
        disc = B * B - A * C0
        sq = np.sqrt(disc)
        lower = np.where(A > 0, (B - sq) / A, np.nan)
        upper = np.where(A > 0, (B + sq) / A, np.nan)
        se_a = np.sqrt(var_a)
        additive_lower = np.where(var_a > 0, a - q * se_a, np.nan)
        additive_upper = np.where(var_a > 0, a + q * se_a, np.nan)
        p_additive = np.where(var_a > 0, 2 * stats.t.sf(np.abs(a / se_a), dof), np.nan)
        det_sign = np.sign(det)

    # Away from zero the float determinant's sign is reliable; near zero, decide exactly
    # on the same float moments the shipped estimator reads.
    finite = np.isfinite(mom.m2_delta) & np.isfinite(mom.m2_control)
    finite &= np.isfinite(mom.c2_delta_control)
    zero_relative = np.zeros(reps, dtype=bool)
    for r in np.flatnonzero(near & finite):
        m2_a = float(mom.m2_delta[r])
        m2_c = float(mom.m2_control[r])
        c2 = float(mom.c2_delta_control[r])
        exact = Fraction(m2_a) * Fraction(m2_c) - Fraction(c2) * Fraction(c2)
        det_sign[r] = (exact > 0) - (exact < 0)
        zero_relative[r] = (
            exact == 0 and c[r] != 0 and _zero_relative_variance(a[r], c[r], m2_a, m2_c, c2)
        )

    bounded = (c > 0) & (A > 0) & (var_c > 0)
    finite_set = np.isfinite(lower) & np.isfinite(upper)
    conditions = [
        (c == 0, "zero_denominator"),
        (c < 0, "nonpositive_arm_mean"),
        (~np.isfinite(point), "relative_unrepresentable"),
        (var_a == 0, "zero_standard_error"),
        (var_c == 0, "zero_variance"),
        (det_sign < 0, "joint_covariance_indefinite"),
        (zero_relative, "zero_relative_variance"),
        (
            ~(np.isfinite(var_a) & np.isfinite(var_c) & np.isfinite(cov)),
            "joint_covariance_unrepresentable",
        ),
        ((A > 0) & ~finite_set, "relative_unrepresentable"),
    ]
    reason = np.full(reps, "", dtype="<U40")
    for condition, name in reversed(conditions):
        reason = np.where(condition, name, reason)

    published = (reason == "") & bounded
    lower = np.where(published, lower, np.nan)
    upper = np.where(published, upper, np.nan)
    point = np.where(
        np.isin(reason, ("zero_denominator", "nonpositive_arm_mean", "relative_unrepresentable")),
        np.nan,
        point,
    )
    return LiftBatch(
        point=point,
        lower=lower,
        upper=upper,
        additive_lower=additive_lower,
        additive_upper=additive_upper,
        p_additive=p_additive,
        bounded=bounded,
        reason=reason,
        mean_delta=a,
        mean_control=c,
        var_delta=var_a,
        var_control=var_c,
        cov=cov,
        q=q,
    )


def _ar1(shape: tuple[int, ...], rho: float, axis_len: int, rng: np.random.Generator) -> np.ndarray:
    """Standard-normal AR(1) along the last axis."""
    e = rng.standard_normal(shape + (axis_len,))
    out = np.empty_like(e)
    out[..., 0] = e[..., 0]
    s = np.sqrt(1 - rho**2)
    for t in range(1, axis_len):
        out[..., t] = rho * out[..., t - 1] + s * e[..., t]
    return out


def _level(reps: int, n: int, cv: float, *, shared: bool, rng: np.random.Generator) -> np.ndarray:
    """Lognormal unit (or block) level with mean one and coefficient of variation ``cv``."""
    sig = np.sqrt(np.log1p(cv**2))
    z = _ar1((reps,), RHO_B, n, rng) if shared else rng.standard_normal((reps, n))
    return np.exp(sig * z - sig**2 / 2)


def _assign(law: Law, cycles: int, reps: int, n: int, rng: np.random.Generator):
    """Return (Z, weights) with Z[..., k] True where position k is treated."""
    K = law.K
    if law.p is not None:
        ct = rng.random((reps, n, cycles)) < law.p
        Z = np.stack([~ct, ct], axis=-1)
        w = np.where(ct, 1 / (2 * law.p), 1 / (2 * (1 - law.p)))
        return Z, w
    keys = rng.random((reps, n, cycles, K))
    rank = np.argsort(np.argsort(keys, axis=-1), axis=-1)
    m = law.m
    assert m is not None
    return rank < m, None


def _admitted(law: Law, cycles: int, Z: np.ndarray, reps: int, n: int) -> np.ndarray:
    if law.p is not None:
        ct_total = Z[..., 1].sum(axis=(1, 2))
        rule = unit_cycle_admission_rule(n * cycles, law.p)
        ok = (ct_total >= rule.minimum_ct) & (ct_total <= rule.maximum_ct)
        if law.shared:
            ok &= (ct_total > 0) & (ct_total < n * cycles)
        return ok
    rows = Z.reshape(reps, -1, law.K)
    return rows.any(axis=1).all(axis=1) & (~rows).any(axis=1).all(axis=1)


def draw_cell(cell: Cell, rng: np.random.Generator) -> Draws:
    """Draw ``cell.reps`` populations, assign each under the cell's law, and summarize arms."""
    law = LAWS[cell.law]
    reps, n = cell.reps, cell.n
    K = law.K
    tau = 1 + 0.1 * np.arange(K) / (K - 1)
    level = _level(reps, n, cell.cv, shared=law.shared, rng=rng)

    if cell.outcome == "continuous":
        cycles = law.cycles
        eps = _ar1((reps, n), RHO_W, cycles * K, rng).reshape(reps, n, cycles, K)
        y0 = (MU * level)[:, :, None, None] * tau * np.exp(NOISE_SD * eps + NOISE_LOG_OFFSET)
        if cell.effect == "null":
            y1 = y0.copy()
        elif cell.effect == "mult":
            y1 = 1.1 * y0
        elif cell.effect == "add":
            y1 = y0 + 0.1 * MU
        elif cell.effect == "het":
            th = rng.normal(0.1, 0.15, size=(reps, n, 1, 1))
            y1 = y0 * (1 + th)
        else:
            raise ValueError(f"unknown effect {cell.effect!r}")
    else:
        cycles = law.conversion_cycles
        q0 = np.clip(cell.base * level[:, :, None, None] * tau, 0, CLIP_Q)
        q1 = np.clip(q0 * (1 + cell.theta), 0, 1)
        if law.shared:
            eps = _ar1((reps, n, ROSTER), RHO_W, cycles * K, rng).reshape(
                reps, n, ROSTER, cycles, K
            )
            u = stats.norm.cdf(eps)
            y0 = (u < q0[:, :, None]).mean(axis=2)
            y1 = (u < q1[:, :, None]).mean(axis=2)
        else:
            eps = _ar1((reps, n), RHO_W, cycles * K, rng).reshape(reps, n, cycles, K)
            u = stats.norm.cdf(eps)
            y0 = (u < q0).astype(float)
            y1 = (u < q1).astype(float)

    Z, w = _assign(law, cycles, reps, n, rng)
    observed = np.where(Z, y1, y0)
    if law.p is not None:
        treated = (w[..., None] * observed * Z).sum(axis=-1)
        control = (w[..., None] * observed * ~Z).sum(axis=-1)
        T = treated.mean(axis=2)
        C = control.mean(axis=2)
    else:
        m = law.m
        assert m is not None
        T = (np.where(Z, observed, 0.0).sum(axis=-1) / m).mean(axis=2)
        C = (np.where(~Z, observed, 0.0).sum(axis=-1) / (K - m)).mean(axis=2)

    s0 = y0.sum(axis=(1, 2, 3))
    has_control_event = s0 > 0
    with np.errstate(all="ignore"):
        ratio = y1.sum(axis=(1, 2, 3)) / np.where(has_control_event, s0, 1)
        theta = np.where(has_control_event, ratio - 1, np.nan)
    delta = (y1 - y0).mean(axis=(1, 2, 3))
    admitted = _admitted(law, cycles, Z, reps, n)
    ct_cycles = Z[..., 1].sum(axis=(1, 2)) if law.p is not None else None
    return Draws(
        deltas=T - C,
        controls=C,
        admitted=admitted,
        has_control_event=has_control_event,
        theta=theta,
        delta=delta,
        cycles=cycles,
        ct_cycles=ct_cycles,
    )


def cells() -> tuple[Cell, ...]:
    """The full grid in deterministic order; seeds follow the index."""
    out: list[Cell] = []
    for law in LAWS:
        for n in (4, 6, 10, 30):
            for cv in (0.1, 0.6, 1.0):
                for effect in CONTINUOUS_EFFECTS:
                    out.append(
                        Cell(
                            id=f"{law}-continuous-n{n}-cv{cv}-{effect}",
                            law=law,
                            outcome="continuous",
                            n=n,
                            cv=cv,
                            effect=effect,
                            base=0.0,
                            theta=0.0,
                            reps=CONTINUOUS_REPS,
                            seed=0,
                        )
                    )
        for n in (4, 6, 10, 30):
            for base in (0.05, 0.3):
                for cv in (0.1, 0.6):
                    for theta in (0.0, 0.2):
                        out.append(
                            Cell(
                                id=f"{law}-conversion-n{n}-b{base}-cv{cv}-t{theta}",
                                law=law,
                                outcome="conversion",
                                n=n,
                                cv=cv,
                                effect=CONVERSION_EFFECT,
                                base=base,
                                theta=theta,
                                reps=CONVERSION_REPS,
                                seed=0,
                            )
                        )
    return tuple(replace(cell, seed=BASE_SEED + index) for index, cell in enumerate(out))


def _eligible(cell: Cell) -> bool:
    order_ok = cell.law in ("independent", "shared", "fixed_count_unit", "fixed_count_shared")
    outcome_ok = cell.outcome == "continuous" or cell.base >= 0.3
    return order_ok and outcome_ok


def run_cell(cell: Cell) -> dict:
    """Coverage, bounded share, width and reason shares for one cell.

    ``admitted`` is the share of all replicates that pass the assignment law. Populations
    with no control-arm event are dropped and counted in ``dropped_no_events``; every other
    share is taken over the analysed replicates (admitted, with a control-arm event).
    """
    start = time.perf_counter()
    draws = draw_cell(cell, np.random.default_rng(cell.seed))
    admitted = draws.admitted
    analysed = admitted & draws.has_control_event
    dropped = admitted & ~draws.has_control_event
    n_analysed = int(analysed.sum())
    record: dict = {
        "cell": asdict(cell),
        "admitted": float(admitted.mean()),
        "dropped_no_events": float(dropped.mean()),
        "wall_seconds": None,
        "eligible": _eligible(cell),
    }
    if n_analysed == 0:
        record.update(
            bounded_share=None,
            bounded_count=0,
            unbounded_set_share=None,
            coverage_additive=None,
            coverage_relative=None,
            coverage_relative_all=None,
            median_width=None,
            disagreement=None,
            reason_shares={**dict.fromkeys(REASONS, 0.0), "kept": 0.0},
            judged=False,
            passes=False,
        )
        record["wall_seconds"] = time.perf_counter() - start
        return record

    batch = percent_lift_batch(draws.deltas[analysed], draws.controls[analysed])
    theta = draws.theta[analysed]
    delta = draws.delta[analysed]
    kept = batch.reason == ""
    published = kept & batch.bounded
    unbounded = kept & ~batch.bounded

    inside_published = (batch.lower[published] <= theta[published]) & (
        theta[published] <= batch.upper[published]
    )
    inside_kept = batch.contains(theta)[kept]
    additive_ok = np.isfinite(batch.additive_lower)
    inside_additive = (batch.additive_lower[additive_ok] <= delta[additive_ok]) & (
        delta[additive_ok] <= batch.additive_upper[additive_ok]
    )
    decide_add = batch.p_additive[kept] < ALPHA
    decide_rel = ~zero_in_set(batch)[kept]
    finite_p = np.isfinite(batch.p_additive[kept])
    widths = batch.upper[published] - batch.lower[published]

    shares = {reason: float((batch.reason == reason).mean()) for reason in REASONS}
    shares["kept"] = float(kept.mean())
    bounded_share = float(published.mean())
    coverage_relative = float(inside_published.mean()) if published.any() else None
    eligible = _eligible(cell)
    judged = eligible and bounded_share >= BOUNDED_FLOOR
    disagreement = int((decide_add[finite_p] != decide_rel[finite_p]).sum())
    passes = bool(
        judged
        and coverage_relative is not None
        and coverage_relative >= COVERAGE_TARGET
        and disagreement == 0
    )
    record.update(
        bounded_share=bounded_share,
        bounded_count=int(published.sum()),
        unbounded_set_share=float(unbounded.mean()),
        coverage_additive=float(inside_additive.mean()) if additive_ok.any() else None,
        coverage_relative=coverage_relative,
        coverage_relative_all=float(inside_kept.mean()) if kept.any() else None,
        median_width=float(np.median(widths)) if published.any() else None,
        disagreement=disagreement,
        reason_shares=shares,
        judged=judged,
        passes=passes,
    )
    record["wall_seconds"] = time.perf_counter() - start
    return record


def _share_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def cell_table(directory: Path) -> str:
    """Markdown table, one row per cell record in ``directory``, sorted by cell id."""
    records = [json.loads(path.read_text()) for path in directory.glob("*.json")]
    reasons = (*REASONS, "kept")
    header = [
        "cell",
        "judged",
        "passes",
        "coverage_relative",
        "coverage_additive",
        "bounded_share",
        "unbounded_set_share",
        "dropped_no_events",
        *reasons,
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for record in sorted(records, key=lambda item: item["cell"]["id"]):
        values = [
            record["cell"]["id"],
            "yes" if record["judged"] else "no",
            "yes" if record["passes"] else "no",
            _share_text(record["coverage_relative"]),
            _share_text(record["coverage_additive"]),
            _share_text(record["bounded_share"]),
            _share_text(record["unbounded_set_share"]),
            _share_text(record["dropped_no_events"]),
            *(_share_text(record["reason_shares"][reason]) for reason in reasons),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="directory for one JSON record per cell")
    parser.add_argument("--cells", help="comma-separated cell ids to run; default all")
    parser.add_argument("--time-one", action="store_true", help="time the first cell and exit")
    parser.add_argument(
        "--table", action="store_true", help="print the per-cell markdown table from --out"
    )
    args = parser.parse_args(argv)

    grid = cells()
    if args.time_one:
        cell = grid[0]
        start = time.perf_counter()
        run_cell(cell)
        seconds = time.perf_counter() - start
        print(json.dumps({"cell": cell.id, "seconds": seconds, "cells": len(grid)}))
        return 0

    if args.table:
        if args.out is None:
            parser.error("--table needs --out")
        print(cell_table(args.out))
        return 0

    if args.out is None:
        parser.error("--out is required unless --time-one is given")
    selected = grid
    if args.cells:
        wanted = set(args.cells.split(","))
        selected = tuple(cell for cell in grid if cell.id in wanted)
        missing = wanted - {cell.id for cell in selected}
        if missing:
            parser.error(f"unknown cell ids: {sorted(missing)}")
    args.out.mkdir(parents=True, exist_ok=True)
    for cell in selected:
        path = args.out / f"{cell.id}.json"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        with path.open("x") as handle:
            json.dump(run_cell(cell), handle, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
