"""Replay a fixed-horizon retention plan on two sealed, dated cohorts."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from functools import cache
from hashlib import sha256
from typing import Annotated, Literal

from numpy.random import PCG64, Generator, SeedSequence
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import beta

from increment.errors import CodedModel, InvalidRequestError, raiser, refusals
from increment.estimation import binomial_rr
from increment.estimation.arm_contract import ArmPlanningProcedure
from increment.estimation.armstats import SummaryStats
from increment.power import Baseline, PowerDesign, PowerResult, achieved_power, required_sample_size
from increment.semantics.models import _validate_day_boundary

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "retention_replay.band": "Use a finite day band with 0 <= start < end; got {band!r}.",
        "retention_replay.cohort_metadata": (
            "Cohort {cohort!r} needs a nonempty ID, roster and metric revisions, and an ordered"
            " exposure date range ending no later than its last complete day."
        ),
        "retention_replay.cutoff": (
            "Supply either a last complete date or a timezone-aware exclusive timestamp, got"
            " {watermark!r}."
        ),
        "retention_replay.invalid_unit": (
            "Cohort {cohort!r} needs dated rows with nonempty IDs and control or treatment arms,"
            " selected inside its exposure date range."
        ),
        "retention_replay.duplicate_unit": "Cohort {cohort!r} contains {duplicates} duplicate assigned rows.",
        "retention_replay.post_cut_return": (
            "Cohort {cohort!r} contains {units} units with returns after {last_complete_day}."
            " Use the extract available at the original cutoff."
        ),
        "retention_replay.seal_mismatch": (
            "Cohort {cohort!r} does not match its original extract hash {expected!r}."
            " Restore the sealed extract before replaying."
        ),
        "retention_replay.reused_cohort": "Use distinct cohort IDs and seals for pilot and evaluation.",
        "retention_replay.reused_units": (
            "The pilot and evaluation share {overlap} assigned units. Use disjoint rosters."
        ),
        "retention_replay.period_overlap": (
            "Evaluation exposure starts on {evaluation_start}, not after the pilot's last complete"
            " day ({pilot_cutoff}). Use a subsequent period."
        ),
        "retention_replay.revision_mismatch": (
            "Pilot and evaluation must share the same roster revision, metric revision and day"
            " boundary; mismatched fields: {fields!r}."
        ),
        "retention_replay.immature_units": "Some assigned units have not reached the last day of the band.",
        "retention_replay.unknown_outcomes": "Some mature assigned units have unknown outcomes.",
        "retention_replay.counts_do_not_match_plan": (
            "Evaluation arm sizes must match the prespecified control and treatment counts."
        ),
    },
)
_raise = raiser(_REFUSALS)
_Arm = Literal["control", "treatment"]
_Alternative = Literal["greater", "less", "two-sided"]
_CountPair = tuple[int, int]
_ArmSize = Annotated[int, Field(strict=True, ge=2, le=1_000)]
_BandOffset = Annotated[int, Field(strict=True, ge=0)]


@dataclass(frozen=True, slots=True)
class RetentionUnit:
    """One assigned unit; an empty return tuple differs from an unknown outcome (None)."""

    unit_id: str
    arm: _Arm
    exposure_date: date
    return_dates: tuple[date, ...] | None

    def __post_init__(self) -> None:
        if self.return_dates is not None:
            object.__setattr__(self, "return_dates", tuple(self.return_dates))


@dataclass(frozen=True, slots=True, kw_only=True)
class RetentionCohort:
    """A complete roster for an inclusive exposure date range, bound to its extract hash."""

    units: tuple[RetentionUnit, ...] = field(repr=False)
    cohort_id: str
    exposure_start: date
    exposure_end: date
    last_complete_day: date
    day_boundary: str
    roster_revision: str
    metric_revision: str
    extract_hash: str

    @classmethod
    def seal(
        cls,
        units: Iterable[RetentionUnit],
        *,
        cohort_id: str,
        exposure_start: date,
        exposure_end: date,
        watermark: date | datetime,
        day_boundary: str,
        roster_revision: str,
        metric_revision: str,
    ) -> RetentionCohort:
        """Seal the supplied roster; a timestamp marks the exclusive end of available data."""
        snapshot = cls(
            units=tuple(units),
            cohort_id=cohort_id,
            exposure_start=exposure_start,
            exposure_end=exposure_end,
            last_complete_day=_last_complete_day(watermark, day_boundary),
            day_boundary=day_boundary,
            roster_revision=roster_revision,
            metric_revision=metric_revision,
            extract_hash="",
        )
        _validate_cohort(snapshot)
        object.__setattr__(snapshot, "extract_hash", _extract_hash(snapshot))
        return snapshot


class RetentionReplayPlan(CodedModel, BaseModel):
    """Prespecify counts, lift, and error budgets before examining the evaluation cohort."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    band: tuple[_BandOffset, _BandOffset]
    n_control: _ArmSize
    n_treatment: _ArmSize
    relative_lift: float = Field(gt=-1.0, allow_inf_nan=False)
    seed: int = Field(strict=True, ge=0, lt=2**128)
    alternative: _Alternative = "two-sided"
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    target_power: float = Field(default=0.8, gt=0.0, lt=1.0)
    draws: int = Field(default=4_000, strict=True, ge=1, le=20_000)
    mc_error: float = Field(default=0.05, ge=1e-9, lt=1.0)
    power_tolerance: float = Field(default=0.03, ge=0.0, le=1.0)
    max_unavailable_rate: float = Field(default=0.01, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_band(self) -> RetentionReplayPlan:
        if self.band[0] >= self.band[1]:
            _raise("retention_replay.band", band=self.band)
        return self


@dataclass(frozen=True, slots=True)
class RetentionArmCounts:
    """Complete assigned denominator and the known outcomes in mature windows."""

    assigned: int
    mature: int
    unknown: int
    returns: int

    @property
    def immature(self) -> int:
        return self.assigned - self.mature


@dataclass(frozen=True, slots=True)
class RetentionCohortSummary:
    """Identity and counts, without assigned IDs or event dates."""

    cohort_id: str
    extract_hash: str
    exposure_start: date
    exposure_end: date
    last_complete_day: date
    day_boundary: str
    roster_revision: str
    metric_revision: str
    control: RetentionArmCounts
    treatment: RetentionArmCounts


@dataclass(frozen=True, slots=True)
class RetentionReplayDecision:
    """The fixed-horizon decision on the single observed evaluation trial."""

    rejected: bool | None = None
    p_value: float | None = None
    relative_lift: float | None = None
    unavailable_reason: str | None = None

    @property
    def attempts(self) -> Literal[1]:
        return 1


@dataclass(frozen=True, slots=True)
class RetentionReplayInterval:
    """Exact binomial Monte Carlo interval, adjusted for the four reported rates."""

    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class RetentionReplaySimulation:
    """Replay counts and Monte Carlo uncertainty using every prespecified draw."""

    draws: int
    rejections: int
    unavailable: int
    unavailable_reasons: tuple[tuple[str, int], ...]
    rejection_interval: RetentionReplayInterval
    unavailable_interval: RetentionReplayInterval

    @property
    def rejection_rate(self) -> float:
        return self.rejections / self.draws

    @property
    def unavailable_rate(self) -> float:
        return self.unavailable / self.draws

    @property
    def rejection_mcse(self) -> float:
        p = self.rejection_rate
        return math.sqrt(p * (1.0 - p) / self.draws)


@dataclass(frozen=True, slots=True)
class RetentionReplayReport:
    """Actual and simulated decisions, kept separate from the planning model's power."""

    plan: RetentionReplayPlan
    pilot: RetentionCohortSummary
    evaluation: RetentionCohortSummary
    observed: RetentionReplayDecision
    baseline: Baseline | None = None
    treatment_risk: float | None = None
    required: PowerResult | None = None
    achieved: PowerResult | None = None
    sharp_null: RetentionReplaySimulation | None = None
    bernoulli_alternative: RetentionReplaySimulation | None = None
    alternative_power_agrees: bool | None = None
    availability_passes: bool | None = None
    unavailable_reasons: tuple[str, ...] = ()
    randomization: Literal["pcg64-seedsequence-v1"] = field(
        default="pcg64-seedsequence-v1", init=False
    )
    binary_reference: Literal["finite_sample"] = field(default="finite_sample", init=False)


def _last_complete_day(watermark: date | datetime, day_boundary: str) -> date:
    _validate_day_boundary(day_boundary)
    if type(watermark) is date:
        return watermark
    if (
        not isinstance(watermark, datetime)
        or watermark.tzinfo is None
        or watermark.utcoffset() is None
    ):
        _raise("retention_replay.cutoff", watermark=watermark)
    offset = timedelta(0)
    if day_boundary != "UTC":
        hours, minutes = (int(part) for part in day_boundary[4:].split(":"))
        offset = timedelta(hours=hours, minutes=minutes) * (-1 if day_boundary[3] == "-" else 1)
    try:
        return watermark.astimezone(timezone(offset)).date() - timedelta(days=1)
    except OverflowError:
        _raise("retention_replay.cutoff", watermark=watermark)


def _validate_cohort(cohort: RetentionCohort) -> set[str]:
    if (
        not all(
            isinstance(text, str) and text.strip()
            for text in (cohort.cohort_id, cohort.roster_revision, cohort.metric_revision)
        )
        or any(
            type(day) is not date
            for day in (cohort.exposure_start, cohort.exposure_end, cohort.last_complete_day)
        )
        or not cohort.exposure_start <= cohort.exposure_end <= cohort.last_complete_day
    ):
        _raise("retention_replay.cohort_metadata", cohort=cohort.cohort_id)
    ids: set[str] = set()
    post_cut = 0
    for unit in cohort.units:
        if (
            not isinstance(unit.unit_id, str)
            or not unit.unit_id.strip()
            or unit.arm not in ("control", "treatment")
            or type(unit.exposure_date) is not date
            or not cohort.exposure_start <= unit.exposure_date <= cohort.exposure_end
            or any(type(day) is not date for day in unit.return_dates or ())
        ):
            _raise("retention_replay.invalid_unit", cohort=cohort.cohort_id)
        ids.add(unit.unit_id)
        post_cut += any(day > cohort.last_complete_day for day in unit.return_dates or ())
    if len(ids) != len(cohort.units):
        _raise(
            "retention_replay.duplicate_unit",
            cohort=cohort.cohort_id,
            duplicates=len(cohort.units) - len(ids),
        )
    if post_cut:
        _raise(
            "retention_replay.post_cut_return",
            cohort=cohort.cohort_id,
            units=post_cut,
            last_complete_day=cohort.last_complete_day.isoformat(),
        )
    return ids


def _extract_hash(cohort: RetentionCohort) -> str:
    digest = sha256()

    def add(record: tuple[object, ...]) -> None:
        digest.update(json.dumps(record, separators=(",", ":")).encode())
        digest.update(b"\n")

    add(
        (
            "retention-cohort-v1",
            cohort.cohort_id,
            cohort.exposure_start.isoformat(),
            cohort.exposure_end.isoformat(),
            cohort.last_complete_day.isoformat(),
            cohort.day_boundary,
            cohort.roster_revision,
            cohort.metric_revision,
        )
    )
    for unit in sorted(cohort.units, key=lambda unit: unit.unit_id):
        returns = (
            None
            if unit.return_dates is None
            else sorted(day.isoformat() for day in unit.return_dates)
        )
        add((unit.unit_id, unit.arm, unit.exposure_date.isoformat(), returns))
    return digest.hexdigest()


def _validate_pair(pilot: RetentionCohort, evaluation: RetentionCohort) -> None:
    pilot_ids = _validate_cohort(pilot)
    evaluation_ids = _validate_cohort(evaluation)
    for cohort in (pilot, evaluation):
        _validate_day_boundary(cohort.day_boundary)
        if _extract_hash(cohort) != cohort.extract_hash:
            _raise(
                "retention_replay.seal_mismatch",
                cohort=cohort.cohort_id,
                expected=cohort.extract_hash,
            )
    if pilot.cohort_id == evaluation.cohort_id or pilot.extract_hash == evaluation.extract_hash:
        _raise("retention_replay.reused_cohort")
    overlap = len(pilot_ids & evaluation_ids)
    if overlap:
        _raise("retention_replay.reused_units", overlap=overlap)
    if evaluation.exposure_start <= pilot.last_complete_day:
        _raise(
            "retention_replay.period_overlap",
            evaluation_start=evaluation.exposure_start.isoformat(),
            pilot_cutoff=pilot.last_complete_day.isoformat(),
        )
    fields = tuple(
        name
        for name in ("roster_revision", "metric_revision", "day_boundary")
        if getattr(pilot, name) != getattr(evaluation, name)
    )
    if fields:
        _raise("retention_replay.revision_mismatch", fields=fields)


def _summarize(cohort: RetentionCohort, band: tuple[int, int]) -> RetentionCohortSummary:
    start, end = band
    by_arm = {"control": [0, 0, 0, 0], "treatment": [0, 0, 0, 0]}
    for unit in cohort.units:
        counts = by_arm[unit.arm]
        counts[0] += 1
        if (cohort.last_complete_day - unit.exposure_date).days < end - 1:
            continue
        counts[1] += 1
        if unit.return_dates is None:
            counts[2] += 1
        elif any(start <= (day - unit.exposure_date).days < end for day in unit.return_dates):
            counts[3] += 1
    return RetentionCohortSummary(
        cohort_id=cohort.cohort_id,
        extract_hash=cohort.extract_hash,
        exposure_start=cohort.exposure_start,
        exposure_end=cohort.exposure_end,
        last_complete_day=cohort.last_complete_day,
        day_boundary=cohort.day_boundary,
        roster_revision=cohort.roster_revision,
        metric_revision=cohort.metric_revision,
        control=RetentionArmCounts(*by_arm["control"]),
        treatment=RetentionArmCounts(*by_arm["treatment"]),
    )


def _count_decision(
    x_c: int, n_c: int, x_t: int, n_t: int, plan: RetentionReplayPlan
) -> RetentionReplayDecision:
    try:
        point = binomial_rr.point_lift(x_c, n_c, x_t, n_t)
        p_value = binomial_rr.null_p_value(
            1.0,
            x_c,
            n_c,
            x_t,
            n_t,
            binomial_rr.nuisance_beta(plan.alpha),
            alternative=plan.alternative,
            tail=plan.alpha / 2.0 if plan.alternative == "two-sided" else plan.alpha,
        )
    except binomial_rr.BinomialDataError as err:
        return RetentionReplayDecision(unavailable_reason=err.code)
    return RetentionReplayDecision(
        rejected=p_value < plan.alpha, p_value=p_value, relative_lift=point
    )


def _sharp_null_frequencies(
    rng: Generator, n_c: int, n_t: int, returns: int, draws: int
) -> Counter[_CountPair]:
    treated = rng.hypergeometric(returns, n_c + n_t - returns, n_t, size=draws)
    return Counter((returns - int(x_t), int(x_t)) for x_t in treated)


def _binomial_interval(count: int, draws: int, tail: float) -> RetentionReplayInterval:
    return RetentionReplayInterval(
        lower=0.0 if count == 0 else float(beta.ppf(tail, count, draws - count + 1)),
        upper=1.0 if count == draws else float(beta.isf(tail, count + 1, draws - count)),
    )


def _summarize_draws(
    frequencies: Counter[_CountPair],
    decide: Callable[[int, int], RetentionReplayDecision],
    plan: RetentionReplayPlan,
) -> RetentionReplaySimulation:
    rejections = 0
    failures: Counter[str] = Counter()
    for (x_c, x_t), frequency in frequencies.items():
        result = decide(x_c, x_t)
        if result.unavailable_reason is not None:
            failures[result.unavailable_reason] += frequency
        elif result.rejected:
            rejections += frequency
    unavailable = failures.total()
    tail = plan.mc_error / 8.0  # Four rates, each with two tails.
    return RetentionReplaySimulation(
        draws=plan.draws,
        rejections=rejections,
        unavailable=unavailable,
        unavailable_reasons=tuple(sorted(failures.items())),
        rejection_interval=_binomial_interval(rejections, plan.draws, tail),
        unavailable_interval=_binomial_interval(unavailable, plan.draws, tail),
    )


def _planning_results(
    control: RetentionArmCounts, plan: RetentionReplayPlan
) -> tuple[Baseline | None, float | None, PowerResult | None, PowerResult | None, str | None]:
    n, x = control.assigned, control.returns
    if n == 0:
        return None, None, None, None, "power.baseline.summarystats_bound_pilot"
    variance = x * (n - x) / (n * (n - 1)) if n > 1 else 0.0
    try:
        baseline = Baseline.from_summary(
            SummaryStats(n=n, mean=x / n, var=variance),
            metric_type="retention",
        )
    except InvalidRequestError as err:
        if err.code not in (
            "power.baseline.summarystats_bound_pilot",
            "power.baseline.mean",
            "power.baseline.var_zero_variance",
        ):
            raise
        return None, None, None, None, err.code
    procedure = ArmPlanningProcedure.standard(
        "retention",
        alpha=plan.alpha,
        alternative=plan.alternative,
        conversion_inference="finite_sample",
    )
    share = plan.n_treatment / (plan.n_control + plan.n_treatment)
    # The native solver rounds the derived control count up; keep an exact
    # integer ratio on the intended side of that ceiling after float rounding.
    while plan.n_treatment * (1.0 - share) / share > plan.n_control:
        share = math.nextafter(share, 1.0)
    design = PowerDesign(power=plan.target_power, allocation=share)
    achieved = achieved_power(plan.n_treatment, plan.relative_lift, baseline, procedure, design)
    assert achieved.n_total == plan.n_control + plan.n_treatment
    reason = None
    try:
        required = required_sample_size(plan.relative_lift, baseline, procedure, design)
    except InvalidRequestError as exc:
        if exc.code != "power.binomial_probability_unresolved":
            raise
        required = None
        reason = exc.code
    p_t = float(Fraction(str(baseline.mean)) * (1 + Fraction(str(plan.relative_lift))))
    return baseline, p_t, required, achieved, reason


def _arm_issues(*counts: RetentionArmCounts) -> list[str]:
    reasons = []
    if any(arm.immature for arm in counts):
        reasons.append("retention_replay.immature_units")
    if any(arm.unknown for arm in counts):
        reasons.append("retention_replay.unknown_outcomes")
    return reasons


def _observed_decision(
    summary: RetentionCohortSummary, plan: RetentionReplayPlan, issues: list[str]
) -> RetentionReplayDecision:
    if issues:
        return RetentionReplayDecision(unavailable_reason=issues[0])
    c, t = summary.control, summary.treatment
    if c.assigned and t.assigned and (c.assigned, t.assigned) != (plan.n_control, plan.n_treatment):
        return RetentionReplayDecision(
            unavailable_reason="retention_replay.counts_do_not_match_plan"
        )
    return _count_decision(c.returns, c.assigned, t.returns, t.assigned, plan)


def _power_agrees(
    replay: RetentionReplaySimulation, achieved: PowerResult, tolerance: float
) -> bool:
    interval = replay.rejection_interval
    if interval.lower < achieved.power - tolerance:
        return False
    return achieved.power_basis == "lower_bound" or interval.upper <= achieved.power + tolerance


def replay_retention_plan(
    pilot: RetentionCohort, evaluation: RetentionCohort, *, plan: RetentionReplayPlan
) -> RetentionReplayReport:
    """Compare native retention planning with a sealed trial and two independent simulations."""
    plan = RetentionReplayPlan.model_validate(plan)
    _validate_pair(pilot, evaluation)
    pilot_summary, eval_summary = (_summarize(cohort, plan.band) for cohort in (pilot, evaluation))
    c, t = eval_summary.control, eval_summary.treatment
    eval_issues = _arm_issues(c, t)
    reasons = _arm_issues(pilot_summary.control, pilot_summary.treatment, c, t)
    observed = _observed_decision(eval_summary, plan, eval_issues)
    if observed.unavailable_reason is not None and observed.unavailable_reason not in reasons:
        reasons.append(observed.unavailable_reason)
    baseline = p_t = required = achieved = None
    if not _arm_issues(pilot_summary.control):
        baseline, p_t, required, achieved, reason = _planning_results(pilot_summary.control, plan)
        if reason is not None:
            reasons.append(reason)
    n_c, n_t = plan.n_control, plan.n_treatment

    @cache
    def decide(x_c: int, x_t: int) -> RetentionReplayDecision:
        return _count_decision(x_c, n_c, x_t, n_t, plan)

    null_seed, control_seed, treatment_seed = SeedSequence(plan.seed).spawn(3)
    sharp = alternative = None
    if not eval_issues and (c.assigned, t.assigned) == (n_c, n_t):
        sharp = _summarize_draws(
            _sharp_null_frequencies(
                Generator(PCG64(null_seed)), n_c, n_t, c.returns + t.returns, plan.draws
            ),
            decide,
            plan,
        )
    if baseline is not None and p_t is not None:
        control = Generator(PCG64(control_seed)).binomial(n_c, baseline.mean, size=plan.draws)
        treatment = Generator(PCG64(treatment_seed)).binomial(n_t, p_t, size=plan.draws)
        alternative = _summarize_draws(
            Counter((int(x_c), int(x_t)) for x_c, x_t in zip(control, treatment, strict=True)),
            decide,
            plan,
        )
    return RetentionReplayReport(
        plan,
        pilot_summary,
        eval_summary,
        observed,
        baseline=baseline,
        treatment_risk=p_t,
        required=required,
        achieved=achieved,
        sharp_null=sharp,
        bernoulli_alternative=alternative,
        alternative_power_agrees=(
            _power_agrees(alternative, achieved, plan.power_tolerance)
            if alternative is not None and achieved is not None
            else None
        ),
        availability_passes=(
            max(sharp.unavailable_interval.upper, alternative.unavailable_interval.upper)
            <= plan.max_unavailable_rate
            if sharp is not None and alternative is not None
            else None
        ),
        unavailable_reasons=tuple(reasons),
    )


__all__ = [
    "RetentionCohort",
    "RetentionReplayPlan",
    "RetentionReplayReport",
    "RetentionUnit",
    "replay_retention_plan",
]
