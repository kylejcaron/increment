"""Combine comparable terminal experiment results on a declared scale."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Self, get_args

import narwhals as nw
from narwhals.typing import IntoDataFrame
from pydantic import Field, PrivateAttr, model_validator

from increment._canonical import canonical_json_bytes
from increment._literals import Backend, default_frame_backend
from increment._replication_evidence import (
    _INCOMPLETE_ASSIGNED_OUTCOMES,
    _WIRE,
    EvidenceReason,
    Member,
    Replication,
    ReplicationSet,
    Scale,
    _has_incomplete_outcomes,
    _WireRecord,
    admit,
    capture,
    is_cuped_record,
)
from increment.declarations import _ReadoutModel, thaw
from increment.errors import InvalidRequestError, refuse
from increment.estimation._tails import resolvable_expm1
from increment.estimation.meta import ISquared, i_squared
from increment.estimation.percent_effects import (
    corrected_log_ratio,
    leftover_bias_ratio,
    percent_excess_variance,
)
from increment.estimation.replication import MeanFit, fit_mean, leave_one_out, study_interval
from increment.estimation.replication_prediction import predict_new_effect

__all__ = [
    "Member",
    "Replication",
    "ReplicationSet",
    "SummaryRows",
    "SynthesisResult",
    "capture",
    "synthesize",
]

_QUALIFICATION_VERSION: Final = "replication_v4"
_ADJUSTED_VERSION: Final = "replication_v5"
_Version = Literal["replication_v4", "replication_v5"]
_Finite = Annotated[float, Field(allow_inf_nan=False)]
_Component = Literal["common", "exchangeable", "prediction"]
# Classes with a checked interval, with or without a CUPED estimate. Common effects are
# withheld on both scales: on the percent scale, inverse-variance weights from estimated
# SEs correlate with skewed estimates (lognormal CV 3, arms 500 and 4,500: 60% coverage).
_QUALIFIED_INTERVALS: frozenset[tuple[Scale, _Component]] = frozenset(
    {
        ("difference", "exchangeable"),
        ("difference", "prediction"),
        ("percent", "exchangeable"),
        ("percent", "prediction"),
    }
)
# Every checked interval was measured up to 1,000 experiments and is kept past that with a
# caution: unadjusted difference sets in replication_synthesis_large_k, unadjusted percent
# sets and CUPED sets with equal groups in program_track_record and percent_scale.
_LARGE_K_MEASURED: Final = 1000
# The bias left in an average of corrected percent lifts, over its range's standard error:
# shown to .05, shown with a caution to .15, withheld above (percent_scale).
_PERCENT_SHOWN: Final = 0.05
_PERCENT_CAUTIONED: Final = 0.15
_NOT_CHECKED = frozenset({"not_checked_missing_declaration", "not_checked_missing_counts"})
# Covariate missing policies whose CUPED estimates the campaign measured; the fill
# policies were measured with 30% of units filled.
_QUALIFIED_MISSING_POLICIES = frozenset({"refuse", "zero", "impute"})
_FILL_POLICIES = frozenset({"zero", "impute"})
_MEASURED_FILL_SHARE: Final = 0.3
_COVARIATE_IMBALANCE = "estimation.cuped.covariate_imbalance"
_ReasonLabel = Literal[
    "assignment_integrity_missing",
    "assignment_not_checked",
    "monitored",
    "unfinished_units",
    "incomplete_roster",
    "too_few",
    "interval_not_qualified",
    "transformation_range",
    "not_applicable",
    "numeric_range",
    "metric_definitions_differ",
    "covariate_fill_share_unmeasured",
    "assumptions_defaulted",
    "study_count_beyond_measured",
    "percent_skew",
]
_ComponentQualification = Literal[
    "setting_effect_distribution_unspecified",
    "new_setting_not_an_independent_draw",
    "member_checks_not_met",
    "estimated_se_not_qualified",
    "percent_skew_too_large",
]
_SYNTHESIS_REASON_CODES = frozenset(
    {f"synthesis.{label}" for label in get_args(_ReasonLabel)} | {_INCOMPLETE_ASSIGNED_OUTCOMES}
)
_FRAME_COLUMNS = (
    "row_kind",
    "experiment_id",
    "setting",
    "scale",
    "status",
    "estimate",
    "lower",
    "upper",
    "display_estimate",
    "display_lower",
    "display_upper",
    "reason_code",
    "reason_context",
    "interval_reason_code",
    "interval_reason_context",
    "display_reason_code",
    "display_reason_context",
    "display_interval_reason_code",
    "display_interval_reason_context",
    "weight",
    "without_this_experiment_estimate",
    "without_this_experiment_reason_code",
    "without_this_experiment_reason_context",
    "n_control",
    "n_treat",
    "se",
    "reference",
    "reference_df",
    "summary_row",
    "cautions",
)
_FLOAT_COLUMNS = frozenset(
    {
        "estimate",
        "lower",
        "upper",
        "display_estimate",
        "display_lower",
        "display_upper",
        "weight",
        "without_this_experiment_estimate",
        "se",
        "reference_df",
    }
)
_COUNT_COLUMNS = frozenset({"n_control", "n_treat"})


class _Mean(_ReadoutModel):
    point: _Finite | None = None
    se: _Finite | None = None
    interval_scale: _Finite | None = None
    lower: _Finite | None = None
    upper: _Finite | None = None
    interval_reason: EvidenceReason | None = None
    display_point: _Finite | None = None
    display_reason: EvidenceReason | None = None
    display_lower: _Finite | None = None
    display_upper: _Finite | None = None
    display_interval_reason: EvidenceReason | None = None


class _Heterogeneity(_ReadoutModel):
    q: _Finite | None = None
    q_p_value: _Finite | None = None
    df: int | None = None
    tau2: _Finite | None = None
    tau: _Finite | None = None
    reason: EvidenceReason | None = None

    def _i_squared(self) -> ISquared:
        if self.q is None or self.df is None:
            return ISquared(None, None, None)
        return i_squared(self.q, self.df + 1)

    @property
    def i2(self) -> float | None:
        """I^2 point, withheld below five experiments."""
        return self._i_squared().point

    @property
    def i2_lb(self) -> float | None:
        """Lower end of the Higgins-Thompson 95% range for I^2."""
        return self._i_squared().lower

    @property
    def i2_ub(self) -> float | None:
        """Upper end of the Higgins-Thompson 95% range for I^2."""
        return self._i_squared().upper


class _Prediction(_ReadoutModel):
    target: Literal["new_true_effect"] = "new_true_effect"
    center: _Finite | None = None
    lower: _Finite | None = None
    upper: _Finite | None = None
    interval_reason: EvidenceReason | None = None
    variance_upper: _Finite | None = None
    method: Literal["q_profile_bonferroni"] | None = None
    display_lower: _Finite | None = None
    display_upper: _Finite | None = None
    display_interval_reason: EvidenceReason | None = None


class _Study(_ReadoutModel):
    experiment_id: str
    weight: _Finite | None = None
    omission_point: _Finite | None = None
    omission_reason: EvidenceReason | None = None


@dataclass(frozen=True, slots=True)
class SummaryRows:
    """Which experiments ``ExperimentArchive.combine`` took from a summary table.

    Each field lists experiment IDs in the set's order. ``used``: the estimate was
    computed from the experiment's row. ``without_assigned_counts``: of those, rows
    without ``assigned_*``, so every assigned unit is assumed analyzed.
    ``ignored_for_runs``: rows ignored because the experiment has a run.
    ``unmatched_rows``: how many rows matched no experiment of the set and its metric,
    such as rows for another program, or an ID or metric name spelled differently.
    """

    used: tuple[str, ...] = ()
    without_assigned_counts: tuple[str, ...] = ()
    ignored_for_runs: tuple[str, ...] = ()
    unmatched_rows: int = 0

    def _frame_value(self, experiment_id: str) -> str | None:
        if experiment_id in self.ignored_for_runs:
            return "ignored_for_run"
        if experiment_id in self.without_assigned_counts:
            return "used_without_assigned_counts"
        return "used" if experiment_id in self.used else None


class SynthesisResult(_WireRecord):
    """The combined effect, experiment spread and reasons for missing results.

    A result ``ExperimentArchive.combine`` computed with a summary table notes which
    experiments came from the table in ``summary_rows``. The notes last for the
    session: ``to_json`` leaves them out, so a result read back with ``from_json`` has
    none.
    """

    roster: ReplicationSet
    records: tuple[Replication, ...]
    k_declared: int
    k_estimable: int
    mean: _Mean
    heterogeneity: _Heterogeneity
    prediction: _Prediction
    studies: tuple[_Study, ...]
    qualifications: tuple[EvidenceReason, ...]
    method: Literal["common_inverse_variance", "exchangeable_equal_weight"]
    guarantee: Literal["descriptive", "approximate"] = "descriptive"
    qualification_version: _Version = _QUALIFICATION_VERSION
    alpha: float = Field(default=0.05, ge=0.05, le=0.05)
    # Runtime-only: a private attribute is never dumped, so the wire format is unchanged.
    _summary_rows: SummaryRows = PrivateAttr(default_factory=SummaryRows)

    @property
    def summary_rows(self) -> SummaryRows:
        """Experiments taken from a summary table, for a result ``combine`` just returned."""
        return self._summary_rows

    @property
    def cautions(self) -> tuple[EvidenceReason, ...]:
        """Name differing metric definitions, unchecked assignments, experiments checked
        repeatedly or stopped early, those with assigned units not analyzed, filled
        covariates, assumed setting declarations, a percent mean whose leftover bias needs
        a caution, and a study count past the measured range.

        All but the first four are named only when the result has an interval.
        """
        cautions = []
        groups: dict[str, list[str]] = {}
        for record in self.records:
            if (
                record.binding is not None
                and (key := record.binding.identity.metric_hash) is not None
            ):
                groups.setdefault(key, []).append(record.member.experiment_id)
        if len(groups) >= 2:
            experiment_groups = tuple(tuple(ids) for ids in groups.values())
            cautions.append(
                _reason("metric_definitions_differ", experiment_groups=experiment_groups)
            )
        if unchecked := _assignment_verdicts(self.records)[1]:
            cautions.append(_reason("assignment_not_checked", experiment_ids=unchecked))
        # One stopped after a good result overstates its effect, so the average leans high.
        if monitored := tuple(r.member.experiment_id for r in self.records if r.monitored):
            cautions.append(_reason("monitored", experiment_ids=monitored))
        if unfinished := tuple(filter(None, map(_unfinished_units, self.records))):
            cautions.append(_reason("unfinished_units", experiments=unfinished))
        # A record keeps no count of filled units; the campaign measured one share.
        filled = tuple(
            record.member.experiment_id
            for record in self.records
            if is_cuped_record(record)
            and record.y is not None
            and record.member.method is not None
            and record.member.method.covariate.missing in _FILL_POLICIES
        )
        if filled and self.guarantee == "approximate":
            cautions.append(
                _reason(
                    "covariate_fill_share_unmeasured",
                    experiment_ids=filled,
                    measured_share=_MEASURED_FILL_SHARE,
                )
            )
        roster, emitted = self.roster, _emitted(self)
        assumed = []
        if roster.model == "exchangeable" and emitted and roster.setting_effects is None:
            assumed.append("setting_effects")
        if "prediction" in emitted and roster.new_setting_independent_draw is None:
            assumed.append("new_setting_independent_draw")
        if assumed:
            cautions.append(_reason("assumptions_defaulted", assumptions=tuple(assumed)))
        if (
            roster.scale == "percent"
            and roster.model in emitted
            and self.mean.interval_scale is not None
            and (skew := percent_range_reason(self.records, self.mean.interval_scale)) is not None
        ):
            cautions.append(skew)
        k = len(self.records)
        if emitted and k > _LARGE_K_MEASURED:
            cautions.append(
                _reason("study_count_beyond_measured", k=k, k_measured=_LARGE_K_MEASURED)
            )
        return tuple(cautions)

    def to_frame(self, *, backend: Backend | None = None) -> IntoDataFrame:
        """Return one row per experiment, then the combined estimate and new-setting rows.

        Experiment rows follow ``records``; a ``new_setting`` row follows only an
        exchangeable set. An experiment's ``lower`` and ``upper`` are its own 95%
        interval on the set's scale, not adjusted for multiple comparisons. Each
        ``*_reason_code`` and ``*_reason_context`` pair explains its own null value.
        ``summary_row`` shows ``summary_rows`` per experiment. ``cautions`` joins the
        result's caution codes with semicolons on summary rows.
        """
        rows = [
            _experiment_row(self.roster, record, study, self.alpha)
            | {
                "summary_row": self._summary_rows._frame_value(record.member.experiment_id),
                "cautions": None,
            }
            for record, study in zip(self.records, self.studies, strict=True)
        ]
        mean, prediction = self.mean, self.prediction
        cautions = ";".join(caution.code for caution in self.cautions) or None
        rows.append(
            _summary_row(
                "combined",
                self.roster,
                (mean.point, mean.lower, mean.upper),
                (mean.display_point, mean.display_lower, mean.display_upper),
                (mean.interval_reason, mean.display_reason, mean.display_interval_reason),
            )
            | {"cautions": cautions}
        )
        if self.roster.model == "exchangeable":
            display, display_reason = (
                (None, None)
                if prediction.center is None
                else _display(self.roster, prediction.center)
            )
            rows.append(
                _summary_row(
                    "new_setting",
                    self.roster,
                    (prediction.center, prediction.lower, prediction.upper),
                    (display, prediction.display_lower, prediction.display_upper),
                    (
                        prediction.interval_reason,
                        display_reason,
                        prediction.display_interval_reason,
                    ),
                )
                | {"cautions": cautions}
            )
        return _native_frame(rows, default_frame_backend(backend))

    @model_validator(mode="after")
    def _validate_alignment(self) -> Self:
        if (
            self.records != admit(self.roster, self.records)
            or self.k_declared != len(self.records)
            or self.k_estimable != sum(record.y is not None for record in self.records)
            or tuple(study.experiment_id for study in self.studies)
            != tuple(record.member.experiment_id for record in self.records)
            or self.method != _method(self.roster)
        ):
            refuse(_WIRE, record="synthesis result", reason="result and roster do not align")
        _validate_intervals(self)
        return self


def _method(
    roster: ReplicationSet,
) -> Literal["common_inverse_variance", "exchangeable_equal_weight"]:
    return "common_inverse_variance" if roster.model == "common" else "exchangeable_equal_weight"


def _reason(label: _ReasonLabel, **context: object) -> EvidenceReason:
    return EvidenceReason(code=f"synthesis.{label}", context=context)


def _valid_bounds(
    lower: float | None,
    upper: float | None,
    point: float | None,
    reason: EvidenceReason | None,
) -> bool:
    if reason is not None:
        return lower is None and upper is None
    return lower is not None and upper is not None and point is not None and lower < point < upper


def _valid_display_bounds(interval: _Mean | _Prediction) -> bool:
    lower, upper = interval.display_lower, interval.display_upper
    reason = interval.display_interval_reason
    if interval.lower is None:
        return lower is None and upper is None and reason is None
    if reason is not None:
        return lower is None and upper is None
    return lower is not None and upper is not None and lower <= upper


def _has_aggregate_values(result: SynthesisResult) -> bool:
    mean, prediction, spread = result.mean, result.prediction, result.heterogeneity
    return any(
        value is not None
        for value in (
            mean.point,
            mean.se,
            mean.interval_scale,
            mean.display_point,
            prediction.center,
            spread.q,
            spread.q_p_value,
            spread.df,
            spread.tau2,
            spread.tau,
        )
    ) or any(
        study.weight is not None or study.omission_point is not None for study in result.studies
    )


def _validate_intervals(result: SynthesisResult) -> None:
    if result.qualification_version != _version(result.records):
        refuse(_WIRE, record="synthesis result", reason="qualification version does not match")
    mean, prediction = result.mean, result.prediction
    have_mean, have_prediction = mean.lower is not None, prediction.lower is not None
    approximate = have_mean or have_prediction
    if (
        not _valid_bounds(mean.lower, mean.upper, mean.point, mean.interval_reason)
        or not _valid_bounds(
            prediction.lower, prediction.upper, prediction.center, prediction.interval_reason
        )
        or not _valid_display_bounds(mean)
        or not _valid_display_bounds(prediction)
        or approximate != (result.guarantee == "approximate")
        or have_prediction
        != (prediction.method is not None and prediction.variance_upper is not None)
        or (prediction.variance_upper is not None and prediction.variance_upper < 0)
    ):
        refuse(_WIRE, record="synthesis result", reason="inconsistent intervals")
    blocked = _aggregate_reason(result.records)
    if blocked is not None and _has_aggregate_values(result):
        refuse(_WIRE, record="synthesis result", reason=blocked.code)
    if not approximate:
        return
    checks = _assignment_verdicts(result.records)[0] + _native_interval_reasons(result.records)
    if any(
        _qualification_reason(
            result.roster, result.records, checks, component, result.mean.interval_scale
        )
        is not None
        for component in _emitted(result)
    ):
        refuse(
            _WIRE,
            record="synthesis result",
            reason="interval does not meet its recorded qualification",
        )


def _emitted(result: SynthesisResult) -> tuple[_Component, ...]:
    """The classes whose interval ``result`` holds."""
    present = (
        (result.mean.lower is not None, result.roster.model),
        (result.prediction.lower is not None, "prediction"),
    )
    return tuple(component for shown, component in present if shown)


def _version(records: Sequence[Replication]) -> _Version:
    """The qualification a set's intervals follow: v5 with a CUPED estimate, else v4."""
    return (
        _ADJUSTED_VERSION
        if any(is_cuped_record(record) for record in records)
        else _QUALIFICATION_VERSION
    )


HazardCode = Literal[
    "assignment_not_checked",
    "assignment_check_failed",
    "arm_counts_missing",
    "smaller_group",
    "finite_variance_not_declared",
    "positive_ratio_scale_not_declared",
    "covariate_imbalance",
    "cuped_groups_unequal",
    "cuped_groups_unregistered",
    "covariate_missing_not_qualified",
]
_ASSIGNMENT_HAZARDS: frozenset[HazardCode] = frozenset(
    {"assignment_not_checked", "assignment_check_failed"}
)


@dataclass(frozen=True, slots=True)
class Hazard:
    """A property of one record that can limit what its estimate supports.

    ``measured`` is the smaller group's analyzed units for ``smaller_group``, the planned
    (control, treatment) units for ``cuped_groups_unequal`` and the analyzed ones, when
    both are known, for ``cuped_groups_unregistered``.
    """

    code: HazardCode
    measured: int | tuple[int, int] | None = None


def record_hazards(record: Replication) -> tuple[Hazard, ...]:
    """Each hazard of ``record``: its assignment check, then those of its estimate.

    ``smaller_group`` is listed for every estimate with both counts, so each caller
    applies its own size rule.
    """
    hazards: list[Hazard] = []
    if record.binding is not None:
        check = record.integrity
        if check is None or check.status in _NOT_CHECKED:
            hazards.append(Hazard("assignment_not_checked"))
        elif check.status == "failed":
            hazards.append(Hazard("assignment_check_failed"))
    if record.y is None:
        return tuple(hazards)
    member, counts = record.member, (record.n_control, record.n_treat)
    if counts[0] is None or counts[1] is None:
        hazards.append(Hazard("arm_counts_missing"))
        observed = None
    else:
        observed = (counts[0], counts[1])
        hazards.append(Hazard("smaller_group", min(observed)))
    if member.finite_variance is not True:
        hazards.append(Hazard("finite_variance_not_declared"))
    if record.scale == "percent" and member.positive_ratio_scale is not True:
        hazards.append(Hazard("positive_ratio_scale_not_declared"))
    if not is_cuped_record(record):
        return tuple(hazards)
    if any(item.code == _COVARIATE_IMBALANCE for item in record.advisories):
        hazards.append(Hazard("covariate_imbalance"))
    planned = (member.planned_n_control, member.planned_n_treat)
    if planned[0] is None or planned[1] is None:
        hazards.append(Hazard("cuped_groups_unregistered", observed))
    elif planned[0] != planned[1]:
        hazards.append(Hazard("cuped_groups_unequal", (planned[0], planned[1])))
    missing = None if member.method is None else member.method.covariate.missing
    # Fail-closed guard for policies added later; every scalar CUPED accepts is qualified.
    if missing not in _QUALIFIED_MISSING_POLICIES:
        hazards.append(Hazard("covariate_missing_not_qualified"))
    return tuple(hazards)


# What ``combine`` does with each hazard: name the experiment in a caution, or withhold
# its intervals for the reason given. The campaign measured equal arms of at least 200
# units; only equal planned counts make equal arms known.
_COMBINE_SMALL_GROUP: Final = 200
_COMBINE_OUTCOMES: dict[HazardCode, str] = {
    "assignment_not_checked": "caution",
    "assignment_check_failed": "assignment_check_failed",
    "arm_counts_missing": "observed_arm_counts_missing",
    "smaller_group": "observed_arm_below_200",
    "finite_variance_not_declared": "finite_variance_not_declared",
    "positive_ratio_scale_not_declared": "positive_ratio_scale_not_declared",
    "covariate_imbalance": "covariate_imbalance",
    "cuped_groups_unequal": "allocation_not_qualified",
    "cuped_groups_unregistered": "allocation_not_qualified",
    "covariate_missing_not_qualified": "covariate_missing_not_qualified",
}


def _combine_outcome(hazard: Hazard) -> str | None:
    """``combine``'s outcome for ``hazard``; None for a group of at least 200 units."""
    if (
        hazard.code == "smaller_group"
        and isinstance(hazard.measured, int)
        and hazard.measured >= _COMBINE_SMALL_GROUP
    ):
        return None
    return _COMBINE_OUTCOMES[hazard.code]


# What a track record does with each hazard. Simulated averages kept their coverage from
# 2,000 units in the smaller group; a CUPED slope fitted to unequal groups biases it more as
# such experiments are added, and m of them with 1,000 units in a set of K kept coverage
# while m * m <= 100 * K.
SMALL_GROUP: Final = 2000
CUPED_UNEQUAL_MIN_GROUP: Final = 1000
CUPED_UNEQUAL_LOAD: Final = 100
# m monitored experiments in K included, with the average corrected for them, covered
# about .93 at m * m / K = 25 to 45, .90 at 100, .88 at 125 and .75 at 500 (8 simulated
# programs, calibration/program_track_record_share.py); a caution names them past 50.
MANY_MONITORED_LOAD: Final = 50
# Without registered planned counts, groups are unequal past this observed ratio.
_UNEQUAL_RATIO: Final = 1.25
TrackOutcome = Literal[
    "left_out",
    "not_checked",
    "small_group",
    "finite_variance",
    "covariate_imbalance",
    "cuped_unequal",
    "unadjusted",
]
_TRACK_RECORD_OUTCOMES: dict[HazardCode, TrackOutcome | None] = {
    "assignment_not_checked": "not_checked",
    "assignment_check_failed": "left_out",
    "arm_counts_missing": "small_group",
    "smaller_group": "small_group",
    "finite_variance_not_declared": "finite_variance",
    # A metric's declaration, judged once for the whole set.
    "positive_ratio_scale_not_declared": None,
    "covariate_imbalance": "covariate_imbalance",
    "cuped_groups_unequal": "cuped_unequal",
    "cuped_groups_unregistered": "cuped_unequal",
    # Fail-closed guard, as in ``record_hazards``: an unchecked missing-covariate rule
    # gives up its CUPED estimate.
    "covariate_missing_not_qualified": "unadjusted",
}


def track_record_outcome(hazard: Hazard) -> TrackOutcome | None:
    """A track record's outcome for ``hazard``; None for a group of at least
    ``SMALL_GROUP`` units or observed groups within 1.25 to 1."""
    measured = hazard.measured
    if hazard.code == "smaller_group" and isinstance(measured, int) and measured >= SMALL_GROUP:
        return None
    if (
        hazard.code == "cuped_groups_unregistered"
        and isinstance(measured, tuple)
        and min(measured) > 0
        and max(measured) <= _UNEQUAL_RATIO * min(measured)
    ):
        return None
    return _TRACK_RECORD_OUTCOMES[hazard.code]


def unequal_cuped_kept(smaller_groups: Mapping[str, int | None], k: int) -> frozenset[str]:
    """Which CUPED experiments with unequal groups keep CUPED in a set of ``k``.

    Each needs at least ``CUPED_UNEQUAL_MIN_GROUP`` units in its smaller group; while the
    number m of those has ``m * m <= CUPED_UNEQUAL_LOAD * k`` they all keep it, and past
    that none does.
    """
    large = frozenset(
        eid for eid, n in smaller_groups.items() if n is not None and n >= CUPED_UNEQUAL_MIN_GROUP
    )
    return large if len(large) ** 2 <= CUPED_UNEQUAL_LOAD * k else frozenset()


def _assignment_verdicts(
    records: Sequence[Replication],
) -> tuple[tuple[EvidenceReason, ...], tuple[str, ...]]:
    """Qualifications from assignment checks, and experiments whose assignment was not checked.

    A failed check withholds the intervals; a check that did not run leaves them, with a
    caution. Learned priors admit only a check that ran and passed
    (``_integrity_qualifications``).
    """
    qualifications: list[EvidenceReason] = []
    unchecked: list[str] = []
    for record in records:
        eid = record.member.experiment_id
        for hazard in record_hazards(record):
            if hazard.code not in _ASSIGNMENT_HAZARDS:
                continue
            outcome = _combine_outcome(hazard)
            if outcome == "caution":
                unchecked.append(eid)
            elif outcome is not None:
                qualifications.append(
                    _reason("interval_not_qualified", reason=outcome, experiment_id=eid)
                )
    return tuple(qualifications), tuple(unchecked)


def _integrity_qualifications(records: Sequence[Replication]) -> tuple[EvidenceReason, ...]:
    """A reason for each record whose assignment check did not run and pass."""
    qualifications = []
    for record in records:
        if record.binding is None:
            continue
        eid = record.member.experiment_id
        check = record.integrity
        if check is None:
            qualifications.append(_reason("assignment_integrity_missing", experiment_id=eid))
        elif check.status != "not_rejected":
            qualifications.append(
                EvidenceReason(
                    code=check.code or f"synthesis.assignment_integrity_{check.status.value}",
                    context={
                        "experiment_id": eid,
                        "status": check.status.value,
                        **thaw(check.context),
                    },
                )
            )
    return tuple(qualifications)


def _incomplete_outcomes(record: Replication) -> bool:
    return (
        record.reason is not None and record.reason.code == _INCOMPLETE_ASSIGNED_OUTCOMES
    ) or _has_incomplete_outcomes(
        record.member,
        (record.n_control, record.n_treat),
        record.integrity,
        unfinished=_unfinished(record),
    )


def _unfinished(record: Replication) -> bool:
    return record.monitored or record.unmeasured_only_while_open


def _unfinished_units(record: Replication) -> dict[str, object] | None:
    """Each arm's assigned and analyzed counts of an estimate that left some assigned units
    unanalyzed: a monitored one, whose window was still open or whose outcome is missing,
    or one whose declaration shows that their window was still open."""
    check, member = record.integrity, record.member
    if not _unfinished(record) or record.y is None or check is None or check.observed is None:
        return None
    arms = (member.control, member.treatment)
    analyzed = dict(zip(arms, (record.n_control, record.n_treat), strict=True))
    assigned = {arm: check.observed.get(arm) for arm in arms}
    if None in assigned.values() or assigned == analyzed:
        return None
    return {"experiment_id": member.experiment_id, "assigned": assigned, "analyzed": analyzed}


def _aggregate_reason(records: Sequence[Replication]) -> EvidenceReason | None:
    incomplete = tuple(
        record.member.experiment_id for record in records if _incomplete_outcomes(record)
    )
    if incomplete:
        return EvidenceReason(
            code=_INCOMPLETE_ASSIGNED_OUTCOMES, context={"experiment_ids": incomplete}
        )
    if missing := tuple(record.member.experiment_id for record in records if record.y is None):
        return _reason("incomplete_roster", experiment_ids=missing)
    if len(records) < 2:
        return _reason("too_few", experiments=len(records))
    return None


def _native_interval_reasons(records: Sequence[Replication]) -> tuple[EvidenceReason, ...]:
    """The first reason, if any, each estimate's own hazards withhold the intervals."""
    reasons = []
    for record in records:
        outcomes = (
            _combine_outcome(hazard)
            for hazard in record_hazards(record)
            if hazard.code not in _ASSIGNMENT_HAZARDS
        )
        if reason := next((outcome for outcome in outcomes if outcome is not None), None):
            reasons.append(
                _reason(
                    "interval_not_qualified",
                    reason=reason,
                    experiment_id=record.member.experiment_id,
                )
            )
    return tuple(reasons)


def _qualification_reason(
    roster: ReplicationSet,
    records: Sequence[Replication],
    qualifications: tuple[EvidenceReason, ...],
    component: _Component,
    mean_scale: float | None,
) -> EvidenceReason | None:
    """Why ``component``'s interval is withheld, if it is; ``mean_scale`` is the standard
    error of the mean's interval."""
    # Fewer than two experiments never reaches here: the aggregate itself is withheld.
    reason: _ComponentQualification
    # An unstated declaration (None) is assumed and named in ``cautions``.
    if roster.model == "exchangeable" and roster.setting_effects == "unspecified":
        return _reason("interval_not_qualified", reason="setting_effect_distribution_unspecified")
    if component == "prediction" and (
        roster.model != "exchangeable" or roster.new_setting_independent_draw is False
    ):
        return _reason("interval_not_qualified", reason="new_setting_not_an_independent_draw")
    if qualifications:
        reason = "member_checks_not_met"
    elif (roster.scale, component) not in _QUALIFIED_INTERVALS:
        reason = "estimated_se_not_qualified"
    elif (
        roster.scale == "percent"
        and component == "exchangeable"
        and mean_scale is not None
        and (skew := percent_range_reason(records, mean_scale)) is not None
        and skew.code == "synthesis.interval_not_qualified"
    ):
        return skew
    else:
        return None
    return _reason("interval_not_qualified", reason=reason)


def _unadjusted_percent(
    records: Sequence[Replication],
) -> tuple[list[float], list[tuple[float, float]]]:
    """Corrected lifts and relative variances of the unadjusted percent records."""
    kept = [(r, q) for r in records if (q := r.relative_variances) is not None]
    return [_effect(record) for record, _ in kept], [q for _, q in kept]


def percent_range_reason(records: Sequence[Replication], se: float) -> EvidenceReason | None:
    """What the bias left in an average of the records' corrected percent lifts does to a
    range for it with standard error ``se``.

    None while the bias is at most .05 ``se``; the caution ``synthesis.percent_skew`` to
    .15 ``se``; past that, the reason the range is withheld, ``percent_skew_too_large``.
    Each carries the ratio as ``leftover_bias``. Only unadjusted records hold the relative
    variances that measure it, so their bias counts by their share of the set, and a set
    of CUPED records has none.
    """
    lifts, relative = _unadjusted_percent(records)
    if not lifts:
        return None
    ratio = len(lifts) / len(records) * leftover_bias_ratio(lifts, se, relative)
    if ratio <= _PERCENT_SHOWN:
        return None
    if ratio <= _PERCENT_CAUTIONED:
        return _reason("percent_skew", leftover_bias=ratio)
    return _reason("interval_not_qualified", reason="percent_skew_too_large", leftover_bias=ratio)


def percent_average_excess(records: Sequence[Replication]) -> float:
    """Variance to add to an equal-weight average of the records' percent lifts: each
    unadjusted record's log ratio varies more than its standard error says, by
    ``percent_excess_variance`` on average, and the K records' average by that over K for
    each one's share of the set."""
    lifts, relative = _unadjusted_percent(records)
    if not lifts:
        return 0.0
    return len(lifts) * percent_excess_variance(lifts, relative) / len(records) ** 2


def _display(
    roster: ReplicationSet,
    point: float,
) -> tuple[float | None, EvidenceReason | None]:
    if roster.scale == "difference":
        return point, None
    try:
        return resolvable_expm1(point, what="fractional lift"), None
    except InvalidRequestError:
        return None, _reason("transformation_range", scale="fractional_lift")


def _display_bounds(
    roster: ReplicationSet,
    lower: float | None,
    upper: float | None,
) -> tuple[float | None, float | None, EvidenceReason | None]:
    if lower is None or upper is None:
        return None, None, None
    lo, lo_reason = _display(roster, lower)
    hi, hi_reason = _display(roster, upper)
    if lo_reason or hi_reason:
        return None, None, lo_reason or hi_reason
    return lo, hi, None


_Triple = tuple[float | None, float | None, float | None]
_Reasons = tuple[
    EvidenceReason | None, EvidenceReason | None, EvidenceReason | None, EvidenceReason | None
]
_EXPERIMENT_ONLY = (
    "weight",
    "without_this_experiment_estimate",
    "without_this_experiment_reason_code",
    "without_this_experiment_reason_context",
    "n_control",
    "n_treat",
    "se",
    "reference",
    "reference_df",
    "summary_row",
)


def _pair(name: str, reason: EvidenceReason | None) -> dict[str, str | None]:
    if reason is None:
        return {f"{name}_code": None, f"{name}_context": None}
    return {
        f"{name}_code": reason.code,
        f"{name}_context": canonical_json_bytes(reason.context).decode(),
    }


def _values(values: _Triple, display: _Triple, reasons: _Reasons) -> dict[str, object]:
    # Each reason fills only when its own value is null and the value it derives from is not.
    (estimate, lower, upper), (shown, shown_lower, shown_upper) = values, display
    point_reason, interval_reason, display_reason, display_interval_reason = reasons
    return {
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "display_estimate": shown,
        "display_lower": shown_lower,
        "display_upper": shown_upper,
        **_pair("reason", point_reason if estimate is None else None),
        **_pair(
            "interval_reason",
            interval_reason if estimate is not None and lower is None else None,
        ),
        **_pair(
            "display_reason",
            display_reason if estimate is not None and shown is None else None,
        ),
        **_pair(
            "display_interval_reason",
            display_interval_reason if lower is not None and shown_lower is None else None,
        ),
    }


def _experiment_row(
    roster: ReplicationSet,
    record: Replication,
    study: _Study,
    alpha: float,
) -> dict[str, object]:
    member, y = record.member, record.y
    lower = upper = shown = None
    interval_reason = display_reason = None
    if y is not None and record.se is not None and record.reference is not None:
        interval = study_interval(
            y,
            record.se,
            reference=record.reference,
            reference_df=record.reference_df,
            alpha=alpha,
        )
        lower, upper = interval.lower, interval.upper
        if interval.reason is not None:
            interval_reason = EvidenceReason(
                code=interval.reason, context={"experiment_id": member.experiment_id}
            )
        shown, display_reason = _display(roster, y)
    shown_lower, shown_upper, display_interval_reason = _display_bounds(roster, lower, upper)
    omission_reason = study.omission_reason if study.omission_point is None else None
    return {
        "row_kind": "experiment",
        "experiment_id": member.experiment_id,
        "setting": member.setting,
        "scale": roster.scale,
        "status": record.status,
        **_values(
            (y, lower, upper),
            (shown, shown_lower, shown_upper),
            (record.reason, interval_reason, display_reason, display_interval_reason),
        ),
        "weight": study.weight,
        "without_this_experiment_estimate": study.omission_point,
        **_pair("without_this_experiment_reason", omission_reason),
        "n_control": record.n_control,
        "n_treat": record.n_treat,
        "se": record.se,
        "reference": record.reference,
        "reference_df": record.reference_df,
    }


def _summary_row(
    kind: Literal["combined", "new_setting"],
    roster: ReplicationSet,
    values: _Triple,
    display: _Triple,
    reasons: tuple[EvidenceReason | None, EvidenceReason | None, EvidenceReason | None],
) -> dict[str, object]:
    # One interval reason explains a withheld point or, with a point, a withheld interval.
    interval_reason, display_reason, display_interval_reason = reasons
    return {
        "row_kind": kind,
        "experiment_id": None,
        "setting": None,
        "scale": roster.scale,
        "status": "unavailable" if values[0] is None else "available",
        **_values(
            values,
            display,
            (interval_reason, interval_reason, display_reason, display_interval_reason),
        ),
        **dict.fromkeys(_EXPERIMENT_ONLY),
    }


def _native_frame(
    rows: Sequence[dict[str, object]],
    backend: Backend,
    columns: Sequence[str] = _FRAME_COLUMNS,
    floats: Collection[str] = _FLOAT_COLUMNS,
    counts: Collection[str] = _COUNT_COLUMNS,
) -> IntoDataFrame:
    """``columns`` of ``rows``: ``floats`` as nullable floats, ``counts`` as nullable
    integers and the rest as strings."""
    data = {name: [row[name] for row in rows] for name in columns}
    kinds = {
        name: "float" if name in floats else "count" if name in counts else "string"
        for name in columns
    }
    if backend == "pandas":
        import pandas as pd

        # Extension dtypes hold a null as <NA>: numpy int64 cannot hold one and float64 shows NaN.
        dtypes = {"float": "Float64", "count": "Int64", "string": "string"}
        return pd.DataFrame(
            {name: pd.array(values, dtype=dtypes[kinds[name]]) for name, values in data.items()}
        )
    schema = {
        name: {"float": nw.Float64(), "count": nw.Int64(), "string": nw.String()}[kind]
        for name, kind in kinds.items()
    }
    return nw.from_dict(data, schema=schema, backend=backend).to_native()


def _mean_result(
    roster: ReplicationSet,
    fit: MeanFit,
    interval_reason: EvidenceReason | None,
) -> _Mean:
    display, display_reason = _display(roster, fit.estimate)
    if interval_reason is None and fit.interval_reason is not None:
        interval_reason = _reason(fit.interval_reason)
    lower, upper = (fit.lower, fit.upper) if interval_reason is None else (None, None)
    display_lower, display_upper, display_interval_reason = _display_bounds(roster, lower, upper)
    return _Mean(
        point=fit.estimate,
        se=fit.se,
        interval_scale=fit.interval_scale,
        lower=lower,
        upper=upper,
        interval_reason=interval_reason,
        display_point=display,
        display_reason=display_reason,
        display_lower=display_lower,
        display_upper=display_upper,
        display_interval_reason=display_interval_reason,
    )


def _prediction(
    roster: ReplicationSet,
    effects: Sequence[float],
    errors: Sequence[float],
    center: float,
    reason: EvidenceReason | None,
) -> _Prediction:
    if roster.model == "common":
        return _Prediction(interval_reason=_reason("not_applicable"))
    if reason is not None:
        return _Prediction(center=center, interval_reason=reason)
    fit = predict_new_effect(effects, errors)
    if fit.reason is not None:
        return _Prediction(center=fit.center, interval_reason=_reason(fit.reason))
    display_lower, display_upper, display_interval_reason = _display_bounds(
        roster, fit.lower, fit.upper
    )
    return _Prediction(
        center=fit.center,
        lower=fit.lower,
        upper=fit.upper,
        method=fit.method,
        variance_upper=fit.variance_upper,
        display_lower=display_lower,
        display_upper=display_upper,
        display_interval_reason=display_interval_reason,
    )


def _note_summary_rows(result: SynthesisResult, rows: SummaryRows) -> None:
    """Record on ``result``, for this session, which experiments came from a summary table."""
    # ty: ignore[invalid-assignment] -- pydantic PrivateAttr; frozen applies to fields, not this
    result._summary_rows = rows


def _effect(record: Replication) -> float:
    """The estimate ``record`` contributes: an unadjusted percent lift less its
    small-sample bias, else the estimate as recorded."""
    assert record.y is not None  # only records with an estimate are combined
    if record.relative_variances is None:
        return record.y
    return corrected_log_ratio(record.y, *record.relative_variances)


def synthesize(roster: ReplicationSet, records: Sequence[Replication]) -> SynthesisResult:
    """Combine a complete roster without dropping missing or unfavorable experiments."""
    ordered = admit(roster, records)
    qualifications = _assignment_verdicts(ordered)[0] + _native_interval_reasons(ordered)
    blocked = _aggregate_reason(ordered)
    if blocked is not None:
        mean = _Mean(interval_reason=blocked)
        heterogeneity = _Heterogeneity(reason=blocked)
        prediction = _Prediction(
            interval_reason=_reason("not_applicable") if roster.model == "common" else blocked,
        )
        studies = tuple(
            _Study(experiment_id=r.member.experiment_id, omission_reason=blocked) for r in ordered
        )
    else:
        pairs = [(_effect(r), r.se) for r in ordered if r.y is not None and r.se is not None]
        effects, errors = zip(*pairs, strict=True)
        fit = fit_mean(effects, errors, model=roster.model)
        mean = _mean_result(
            roster,
            fit,
            _qualification_reason(
                roster, ordered, qualifications, roster.model, fit.interval_scale
            ),
        )
        prediction = _prediction(
            roster,
            effects,
            errors,
            fit.estimate,
            _qualification_reason(
                roster, ordered, qualifications, "prediction", fit.interval_scale
            ),
        )
        heterogeneity = _Heterogeneity(
            q=fit.q,
            q_p_value=fit.q_p_value,
            df=fit.df,
            tau2=fit.tau2,
            tau=fit.tau,
            reason=None if fit.heterogeneity_reason is None else _reason(fit.heterogeneity_reason),
        )
        omissions = leave_one_out(effects, errors, model=roster.model)
        studies = tuple(
            _Study(
                experiment_id=r.member.experiment_id,
                weight=weight,
                omission_point=point,
                omission_reason=_reason("too_few", experiments=1) if point is None else None,
            )
            for r, weight, point in zip(ordered, fit.weights, omissions, strict=True)
        )
    return SynthesisResult(
        roster=roster,
        records=ordered,
        k_declared=len(ordered),
        k_estimable=sum(r.y is not None for r in ordered),
        mean=mean,
        heterogeneity=heterogeneity,
        prediction=prediction,
        studies=studies,
        qualifications=qualifications,
        method=_method(roster),
        guarantee="approximate"
        if mean.lower is not None or prediction.lower is not None
        else "descriptive",
        qualification_version=_version(ordered),
    )
