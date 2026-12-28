"""Declarations-backed switchback source over warehouse relations."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from numbers import Integral
from typing import Any, NoReturn, cast

import ibis
import numpy as np

from increment._assignment_refusals import refuse_assignment_selection
from increment._evidence_refusals import refuse_operation
from increment._fact_resolution_refusals import FACT_DECLARED_ANY
from increment._frame_switchback_calendar import EventHorizon
from increment._frame_validation import SwitchbackSchedule
from increment._metric_specs import MetricSpec
from increment._source_types import EvidenceCapabilities, refuse_switchback_live_read
from increment._study import derive_window_allocation
from increment._switchback_refusals import (
    SWITCHBACK_ASSIGNMENT_UNRECORDED,
    SWITCHBACK_COLUMNS,
    SWITCHBACK_DOMAIN,
    SWITCHBACK_FLOAT_FACT,
    SWITCHBACK_IDENTIFICATION,
    SWITCHBACK_METRIC,
    SWITCHBACK_MISSINGNESS,
    SWITCHBACK_NUMERIC,
    SWITCHBACK_SCHEDULE,
    SWITCHBACK_UNITS,
    refuse_switchback_calendar,
)
from increment.errors import CodedError, refuse
from increment.estimation.contrast import UnavailableContrastStats
from increment.query._relation_resolver import resolve_relation_table
from increment.query._switchback_calendar import (
    calendar_steps,
    horizon_counts,
    horizon_filter,
    horizon_from_counts,
)
from increment.semantics.assignment import BernoulliWindowOrder, FixedCountOrder
from increment.semantics.design import Encouragement, Observational, Randomized
from increment.semantics.models import Metric, SwitchbackDeclaration
from increment.switchback import (
    MissingForecast,
    MissingSwitchbackResponse,
    RetainedPeriodSummaries,
    SwitchbackAssignmentDiagnostic,
    _frame_groups,
    _reduce_switchback_assignment_schedule,
    admit_switchback_assignment,
    classify_forecast_values,
    reduce_switchback_period_summaries,
    unobserved_arm_comparisons,
)


def _is_numeric_out_of_range(error: Exception) -> bool:
    """Recognize backend range errors without masking unrelated query failures."""
    if isinstance(error, OverflowError):
        return True
    if type(error).__name__ in {
        "NumericOutOfRangeError",
        "NumericValueOutOfRange",
        "OutOfRangeException",
    }:
        return True
    return any(
        getattr(candidate, attribute, None) == "22003"
        for candidate in (error, getattr(error, "orig", None))
        if candidate is not None
        for attribute in ("sqlstate", "pgcode")
    )


def _numeric_overflow_limit(dtype: Any) -> float:
    if dtype.is_decimal() and dtype.precision is not None:
        scale = dtype.scale if dtype.scale is not None else 0
        return float(10 ** (dtype.precision - scale))
    return float(10**38)


@dataclass(frozen=True, slots=True)
class SwitchbackRelations:
    """Resolved or pinned relations; forecasts exist only when a metric adjusts by them."""

    roster: Any
    schedule: Any
    observations: Any | None
    forecasts: Any | None
    period: str
    step: str
    horizon_counts: Any | None = None


@dataclass(frozen=True, slots=True)
class PreparedSwitchback:
    """Relations checked once per scope: schedule evidence and forecasts by column."""

    relations: SwitchbackRelations
    schedule: tuple[Any, ...]
    forecasts: dict[str, np.ndarray | MissingForecast]


def _stand_in_column(role: str, reserved: frozenset[str], *relations: Any) -> str:
    """Name a constant column that no reserved name or involved relation already uses."""
    taken = set(reserved)
    for relation in relations:
        if relation is not None:
            taken.update(relation.columns)
    name = role
    while name in taken:
        name = f"_{name}"
    return name


def _with_constant_column(relation: Any, name: str) -> Any:
    return relation.mutate(**{name: ibis.literal(0, type="int64")})


def _fact_names(metric: Metric) -> tuple[str, ...]:
    """The fact names a metric reads: numerator and denominator for a ratio."""
    if metric.type == "ratio":
        return (metric.numerator.fact, metric.denominator.fact)
    return (metric.fact,)


def _period_quotas(assignment: Any, sequence: Any, treatments: tuple[str, ...]) -> dict[str, int]:
    if isinstance(sequence, BernoulliWindowOrder):
        return {}
    if assignment.per_arm_fixed_count:
        assert isinstance(sequence, FixedCountOrder)
        assert isinstance(sequence.treated_periods, dict)
        return dict(sequence.treated_periods)
    return {treatments[0]: sequence.single_count if isinstance(sequence, FixedCountOrder) else 1}


def _refuse_unbalanced_periods(
    quotas: Mapping[str, int],
    *,
    per_arm: bool,
    treated_by_arm: Mapping[str, np.ndarray],
    assigned: Mapping[tuple[object, int, int], str],
    units: tuple[Any, ...],
    cycles: tuple[Any, ...],
    periods: int,
    period: str,
) -> None:
    for arm, required in quotas.items():
        invalid = np.flatnonzero(treated_by_arm[arm].sum(axis=2).ravel() != required)
        if invalid.size:
            unit_index, cycle_index = np.unravel_index(int(invalid[0]), (len(units), len(cycles)))
            observed_arms = tuple(
                assigned[(units[unit_index], cycles[cycle_index], current_period)]
                for current_period in range(periods)
            )
            quota = f"{required} {arm!r} period(s)" if per_arm else f"{required} treated period(s)"
            refuse(
                SWITCHBACK_SCHEDULE,
                message=(
                    f"switchback schedule requires exactly {quota} "
                    f"per unit-cycle; got {observed_arms!r}"
                ),
                unit=units[unit_index],
                cycle=cycles[cycle_index],
                period=period,
                observed_arms=observed_arms,
                reason="invalid_period_assignment",
            )


class SwitchbackWarehouseSource:
    """Switchback relation owner with a run-wide warehouse capture."""

    def __init__(self, session: Any, declaration: SwitchbackDeclaration, context: Any) -> None:
        self._session = session
        self._declaration = declaration
        self._diagnostics: SwitchbackAssignmentDiagnostic | None = None
        self._assignment_evidence: Any = None
        self._order_cycles: tuple[tuple[str, str, str], ...] = ()
        self.context = context

        for metric in context.metrics:
            facts = (
                (metric.numerator.fact, metric.denominator.fact)
                if metric.type == "ratio"
                else (metric.fact,)
            )
            for fact_name in facts:
                fact = self._fact(fact_name)
                if fact.missing != "error":
                    refuse(
                        SWITCHBACK_METRIC,
                        message=(
                            f"metric fact {fact.name!r} declares missing={fact.missing!r}, "
                            "which switchback aggregation does not apply"
                        ),
                        metric=metric.name,
                        fact=fact.name,
                        field="missing",
                        policy=fact.missing,
                        reason="ignored_metric_option",
                    )

    def _fact(self, fact_name: str) -> Any:
        for source in self._session.defs.fact_sources:
            for fact in source.facts:
                if fact.name == fact_name:
                    return fact
        available = [
            fact.name for source in self._session.defs.fact_sources for fact in source.facts
        ]
        refuse(FACT_DECLARED_ANY, fact_name=fact_name, available=available)

    def _fact_column(self, fact_name: str) -> str:
        """Resolve a metric fact to its declared observations value column."""
        fact = self._fact(fact_name)
        if fact.column is not None:
            return fact.column
        return self._occurrence_column if self._calendar_declared() else fact_name

    @cached_property
    def _occurrence_column(self) -> str:
        """Value column of a calendar occurrence fact, equal to one on every event row.

        Warehouses may ignore case in names, so a declared name is avoided in any case.
        """
        declared = frozenset(name.casefold() for name in self._declared_column_names())
        return _stand_in_column("__events", declared)

    def _declared_column_names(self) -> set[str]:
        """Declared roles, metric fact columns and forecast columns."""
        columns = self._declaration.columns
        roles = (
            ()
            if columns is None
            else (
                columns.unit,
                columns.cycle,
                columns.period,
                columns.step,
                columns.group,
                columns.timestamp,
            )
        )
        facts = (
            self._fact(fact).column
            for metric in self.context.metrics
            for fact in _fact_names(metric)
        )
        names = {name for name in (*roles, *facts) if name is not None}
        names.update(self._forecast_columns(tuple(self.context.metrics)).values())
        return names

    def _reserved_column_names(self) -> frozenset[str]:
        """Names a stand-in column must avoid: declared columns and those read for each fact."""
        return frozenset(self._declared_column_names()).union(
            self._fact_column(fact)
            for metric in self.context.metrics
            for fact in _fact_names(metric)
        )

    @property
    def evidence(self) -> EvidenceCapabilities:
        return EvidenceCapabilities(
            kind="switchback",
            grains=frozenset(),
            breakouts=(),
            shape=None,
            operations=frozenset(),
            unit_rows=False,
            raw_outcomes=False,
            method_fit="none",
            compliance_axis="none",
            count_grains=frozenset(),
            populations=frozenset({"assigned"}),
            sequential_capture="none",
            scalar=None,
            available_covariates=None,
            assignment_relation="reduced",
            capture="snapshot",
        )

    def close(self) -> None:
        self._session.drop_materialized()

    def declaration_identity(self) -> dict[str, object]:
        return self._declaration.model_dump(mode="json", by_alias=True)

    def _design_metadata(self, control: str, treatment: str | None) -> dict[str, Any]:
        assert self._diagnostics is not None
        metadata = self._diagnostics.model_dump(
            exclude={
                "schedule_complete",
                "washout_rows",
                "burnout_steps",
                "burnout_rows",
                "observation_rows",
                "retained_rows",
                "integrity_failures",
                "events_before_start",
                "events_after_end",
            }
        )
        metadata.update(control_group=control, treatment_group=treatment)
        return metadata

    def resolve_relations(self) -> SwitchbackRelations:
        """Resolve the declared names through Ibis' identifier-aware table API.

        A role the declaration sets to null becomes a constant column that every
        window reads the same, so the schedule needs no declared column for it.
        """
        con = self._session.con
        declaration = self._declaration
        roster = resolve_relation_table(con, declaration.roster)
        schedule = resolve_relation_table(con, declaration.schedule)
        observations = resolve_relation_table(con, declaration.observations)
        forecasts = (
            None
            if declaration.forecasts is None
            else resolve_relation_table(con, declaration.forecasts)
        )
        reserved = self._reserved_column_names()
        period, step = declaration.period_column, declaration.step_column
        if period is None:
            period = _stand_in_column("period", reserved, schedule, observations, forecasts)
            schedule = _with_constant_column(schedule, period)
            observations = _with_constant_column(observations, period)
            if forecasts is not None:
                forecasts = _with_constant_column(forecasts, period)
        if step is None:
            step = _stand_in_column("step", reserved, schedule, observations, forecasts)
            observations = _with_constant_column(observations, step)
        return SwitchbackRelations(
            roster=roster,
            schedule=schedule,
            observations=observations,
            forecasts=forecasts,
            period=period,
            step=step,
        )

    def prepare_schedule_for_relations(self, relations: SwitchbackRelations) -> tuple[Any, ...]:
        """Validate assignment evidence once for a pinned relation scope."""
        roster, schedule = relations.roster, relations.schedule
        unit, cycle, period, _step, group = self._role_columns(relations)
        self._require_relation_columns(roster, (unit,), "roster")
        self._require_relation_columns(schedule, (unit, cycle, period, group), "schedule")
        prepared = self._validate_schedule(
            roster.select(unit),
            schedule.select(unit, cycle, period, group),
            unit,
            cycle,
            period,
            group,
        )
        if relations.horizon_counts is not None:
            assert self._diagnostics is not None
            horizon = self._check_horizon(relations.horizon_counts)
            self._diagnostics = self._diagnostics.model_copy(
                update={
                    "events_before_start": horizon.before_start,
                    "events_after_end": horizon.after_end,
                }
            )
        return prepared

    def _role_columns(self, relations: SwitchbackRelations) -> tuple[str, str, str, str, str]:
        columns = self._declaration.columns
        return (
            "unit" if columns is None else columns.unit,
            "cycle" if columns is None else columns.cycle,
            relations.period,
            relations.step,
            "group" if columns is None else columns.group,
        )

    def _calendar_declared(self) -> bool:
        return self._declaration.assignment.calendar is not None

    def _timestamp_column(self) -> str:
        columns = self._declaration.columns
        return "timestamp" if columns is None or columns.timestamp is None else columns.timestamp

    def _event_keys(self, unit: str, cycle: str, period: str, step: str) -> tuple[str, ...]:
        """Observation key columns; a calendar keys each event by its timestamp instead."""
        if self._calendar_declared():
            return (unit, self._timestamp_column())
        return (unit, cycle, period, step)

    def _value_facts(self, metrics: tuple[Metric, ...]) -> tuple[str, ...]:
        """Fact names read from value columns; calendar occurrence facts read none."""
        names = dict.fromkeys(fact for metric in metrics for fact in _fact_names(metric))
        if not self._calendar_declared():
            return tuple(names)
        return tuple(name for name in names if self._fact(name).column is not None)

    def _require_timestamp_type(self, observations: Any) -> None:
        """Refuse a calendar whose event-time column is not a timestamp."""
        column = self._timestamp_column()
        dtype = observations[column].type()
        if not dtype.is_timestamp():
            refuse_switchback_calendar("not_a_timestamp", column=column, dtype=str(dtype))

    @staticmethod
    def _require_relation_columns(relation: Any, required: tuple[str, ...], field: str) -> None:
        missing = tuple(name for name in required if name not in relation.columns)
        if missing:
            refuse(
                SWITCHBACK_COLUMNS,
                message=f"switchback {field} relation is missing columns {missing!r}",
                field=field,
                missing=missing,
                reason="missing_columns",
            )

    def validate_fact_types(self, metrics: tuple[Metric, ...], observations: Any) -> None:
        """Refuse unsupported floating facts before schedule queries."""
        for fact_name in self._value_facts(metrics):
            column = self._fact_column(fact_name)
            fact_type = observations[column].type()
            if fact_type.is_floating():
                refuse(SWITCHBACK_FLOAT_FACT, fact=column, dtype=str(fact_type))

    def contrast_stats_for_relations(
        self,
        metric: Metric,
        prepared: PreparedSwitchback,
    ) -> Any:
        """Reduce captured warehouse inputs to keyed period evidence."""
        relations = prepared.relations
        roster, schedule = relations.roster, relations.schedule
        observations = relations.observations
        assert observations is not None
        unit, cycle, period, step, group = self._role_columns(relations)
        conversion = metric.type == "conversion"
        ratio = metric.type == "ratio"
        aggregation = "any" if conversion else "ratio" if ratio else "sum"
        measure_columns = (
            tuple(
                self._fact_column(fact) for fact in (metric.numerator.fact, metric.denominator.fact)
            )
            if ratio
            else (self._fact_column(metric.fact),)
        )
        ratio_columns = cast(tuple[str, str], measure_columns) if ratio else None
        schedule_values = prepared.schedule
        forecast_columns = self._forecast_columns((metric,))
        forecast_column = forecast_columns.get(metric.name)
        (
            units,
            assignment,
            sequence,
            cycles,
            periods,
            control,
            treatments,
            assigned,
            expected_keys,
        ) = schedule_values
        per_arm = assignment.per_arm_fixed_count
        treatment = None if per_arm else treatments[0]
        design_metadata = self._design_metadata(control, treatment)
        roster = roster.select(unit)
        schedule = schedule.select(unit, cycle, period, group)
        observations = observations.select(unit, cycle, period, step, *measure_columns)

        (
            step_totals,
            observed,
            missing_periods,
            missing_by_key,
            expected_steps,
            retained_start,
            retained_end,
        ) = self._aggregate_periods(
            observations,
            unit,
            cycle,
            period,
            step,
            measure_columns,
            ratio_columns,
            metric,
            expected_keys,
            assignment,
        )

        def first_missing_step(key: tuple[object, int, int]) -> int:
            step_rows = (
                step_totals.filter(
                    (step_totals[unit] == key[0])
                    & (step_totals[cycle] == key[1])
                    & (step_totals[period] == key[2])
                )
                .select(step, "__nulls__")
                .order_by(step)
                .execute()
                .to_dict("records")
            )
            present = {int(row[step]): int(row["__nulls__"] or 0) for row in step_rows}
            if metric.name in self._declaration.complete_event_metrics and not ratio:
                return next(
                    current_step
                    for current_step in range(retained_start, retained_end)
                    if present.get(current_step, 0) > 0
                )
            return next(
                current_step
                for current_step in range(retained_start, retained_end)
                if current_step not in present or present[current_step] > 0
            )

        response_missing = bool(missing_periods) and (
            metric.name not in self._declaration.complete_event_metrics or ratio
        )
        unobserved = (
            missing_periods
            if response_missing
            else tuple(key for key in expected_keys if (observed.get(key, (0, 0, 0))[1] or 0) > 0)
        )
        if unobserved and not per_arm:
            key = unobserved[0]
            return UnavailableContrastStats(
                metric=metric.name,
                aggregation=aggregation,
                forecast_column=forecast_column,
                failure_code="source.frame.switchback.response_unobserved",
                failure_context={
                    "metric": metric.name,
                    "reason": "unobserved_response",
                    "missing_count": sum(missing_by_key[item] for item in unobserved),
                    "first_missing_key": (*key, first_missing_step(key)),
                    "arm": assigned[key],
                },
                **design_metadata,
            )
        summaries, spec = self._transfer_period_summaries(
            metric,
            expected_keys,
            observed,
            measure_columns,
            ratio_columns,
            (units, cycles, periods, assigned, control, treatment, assignment),
            prepared.forecasts,
        )
        stats, _ = reduce_switchback_period_summaries(
            (spec,),
            sequence,
            assignment,
            summaries,
            design_metadata,
            forecast_columns=forecast_columns,
        )
        estimated = stats[metric.name]
        if not unobserved:
            return estimated
        by_arm: list[tuple[str, int, tuple[Any, ...]]] = []
        for arm in dict.fromkeys(assigned[key] for key in unobserved):
            arm_keys = [key for key in unobserved if assigned[key] == arm]
            by_arm.append(
                (
                    arm,
                    sum(missing_by_key[key] for key in arm_keys),
                    (*arm_keys[0], first_missing_step(arm_keys[0])),
                )
            )
        first = unobserved[0]
        failure = MissingSwitchbackResponse(
            metric=metric.name,
            missing_count=sum(missing_by_key[key] for key in unobserved),
            first_missing_key=(*first, first_missing_step(first)),
            arm=assigned[first],
            by_arm=tuple(by_arm),
        )
        return unobserved_arm_comparisons(
            spec,
            failure,
            estimated,
            assignment,
            control=control,
            units=len(units),
            cycles=len(cycles),
            forecast_column=forecast_column,
        )

    def validate_observations_for_relations(
        self,
        relations: SwitchbackRelations,
        prepared_schedule: tuple[Any, ...],
    ) -> None:
        """Validate metric-independent observation keys for a captured schedule."""
        schedule, observations = relations.schedule, relations.observations
        assert observations is not None
        unit, cycle, period, step, _ = self._role_columns(relations)
        self._validate_observations(
            observations.select(unit, cycle, period, step),
            schedule.select(unit, cycle, period),
            unit,
            cycle,
            period,
            step,
            prepared_schedule[1],
        )

    def _validate_observations(
        self,
        observations: Any,
        schedule: Any,
        unit: str,
        cycle: str,
        period: str,
        step: str,
        assignment: Any,
    ) -> None:
        axis_fields = (("cycle", cycle), ("period", period), ("step", step))
        for field, column in axis_fields:
            axis_type = observations[column].type()
            if not axis_type.is_integer():
                refuse(
                    SWITCHBACK_DOMAIN,
                    message=f"switchback {field} column {column!r} must contain exact integers",
                    column=column,
                    dtype=str(axis_type),
                    field=field,
                    values=[],
                    reason="non_integral_domain",
                )
        row_count = observations.count()
        null_counts = (
            observations.aggregate(
                __cycle_nulls__=row_count - observations[cycle].count(),
                __period_nulls__=row_count - observations[period].count(),
                __step_nulls__=row_count - observations[step].count(),
            )
            .execute()
            .to_dict("records")[0]
        )
        for field, column in axis_fields:
            null_count = null_counts[f"__{field}_nulls__"]
            if null_count is not None and null_count > 0:
                refuse(
                    SWITCHBACK_DOMAIN,
                    message=f"switchback {field} column {column!r} must contain exact integers",
                    column=column,
                    field=field,
                    values=[None],
                    reason="non_integral_domain",
                )
        schedule_keys = schedule.select(unit, cycle, period).distinct()
        outside_schedule = observations.join(schedule_keys, [unit, cycle, period], how="anti")
        step_limit = assignment.window.steps_per_period
        outside_window = observations.filter(
            observations[step].isnull()
            | (observations[step] < 0)
            | (observations[step] >= step_limit)
        )
        for invalid in (outside_schedule, outside_window):
            rows = (
                invalid.group_by(unit, cycle, period, step)
                .aggregate(__rows__=invalid[unit].count())
                .order_by(unit, cycle, period, step)
                .limit(1)
                .execute()
                .to_dict("records")
            )
            if rows:
                row = rows[0]
                refuse(
                    SWITCHBACK_SCHEDULE,
                    message=(
                        "A response lies outside the logged assignments or declared step range."
                    ),
                    unit=row[unit],
                    cycle=row[cycle],
                    period=row[period],
                    step=row[step],
                    reason="off_schedule_observation",
                )

    def _aggregate_periods(
        self,
        observations: Any,
        unit: str,
        cycle: str,
        period: str,
        step: str,
        measure_columns: tuple[str, ...],
        ratio_columns: tuple[str, str] | None,
        metric: Metric,
        expected_keys: tuple[tuple[object, int, int], ...],
        assignment: Any,
    ) -> tuple[Any, ...]:
        ratio = metric.type == "ratio"
        conversion = metric.type == "conversion"
        retained_start = assignment.window.washout_steps + assignment.window.carryover_order
        retained_end = assignment.window.washout_steps + assignment.window.observation_steps
        retained = observations.filter(
            (observations[step] >= retained_start) & (observations[step] < retained_end)
        )
        if ratio:
            assert ratio_columns is not None

            step_totals = retained.group_by(unit, cycle, period, step).aggregate(
                __numerator__=retained[ratio_columns[0]].sum(),
                __denominator__=retained[ratio_columns[1]].sum(),
                __nulls__=(
                    retained[ratio_columns[0]].isnull() | retained[ratio_columns[1]].isnull()
                ).any(),
            )
            period_totals = step_totals.group_by(unit, cycle, period).aggregate(
                __numerator__=step_totals["__numerator__"].sum(),
                __denominator__=step_totals["__denominator__"].sum(),
                __nulls__=step_totals["__nulls__"].sum(),
                __steps__=step_totals[step].count(),
            )
        else:
            value_column = measure_columns[0]
            if conversion:
                column = retained[value_column]
                conversion_value = (
                    column.any() if column.type().is_boolean() else (column != 0).any()
                )
                step_totals = retained.group_by(unit, cycle, period, step).aggregate(
                    __value__=conversion_value,
                    __nulls__=column.isnull().any(),
                )
                period_totals = step_totals.group_by(unit, cycle, period).aggregate(
                    __value__=step_totals["__value__"].any(),
                    __nulls__=step_totals["__nulls__"].sum(),
                    __steps__=step_totals[step].count(),
                )
            else:
                step_totals = retained.group_by(unit, cycle, period, step).aggregate(
                    __value__=retained[value_column].sum(),
                    __nulls__=retained[value_column].isnull().any(),
                )
                period_totals = step_totals.group_by(unit, cycle, period).aggregate(
                    __value__=step_totals["__value__"].sum(),
                    __nulls__=step_totals["__nulls__"].sum(),
                    __steps__=step_totals[step].count(),
                )
        if ratio:
            numerator_type = period_totals["__numerator__"].type()
            denominator_type = period_totals["__denominator__"].type()
            numerator_limit = _numeric_overflow_limit(numerator_type)
            denominator_limit = _numeric_overflow_limit(denominator_type)
            decimal_output = numerator_type.is_decimal() or denominator_type.is_decimal()
        else:
            aggregate_type = period_totals["__value__"].type()
            overflow_limit = _numeric_overflow_limit(aggregate_type)
            decimal_output = aggregate_type.is_decimal()
        try:
            observed_rows = period_totals.execute().to_dict("records")
        except Exception as error:
            if not (
                _is_numeric_out_of_range(error) or (isinstance(error, TypeError) and decimal_output)
            ):
                raise
            if isinstance(error, TypeError):
                # Only the conversion failed, so the exact warehouse totals locate the period.
                probe = period_totals
            elif ratio:
                assert ratio_columns is not None
                probe = retained.group_by(unit, cycle, period).aggregate(
                    __numerator__=retained[ratio_columns[0]].cast("float64").sum(),
                    __denominator__=retained[ratio_columns[1]].cast("float64").sum(),
                )
            else:
                # The warehouse sum itself overflowed; re-aggregate in binary64 to locate it.
                probe = retained.group_by(unit, cycle, period).aggregate(
                    __value__=retained[value_column].cast("float64").sum()
                )
            overflowing = (
                (probe["__numerator__"].abs().cast("float64") >= numerator_limit)
                | (probe["__denominator__"].abs().cast("float64") >= denominator_limit)
                if ratio
                else probe["__value__"].abs().cast("float64") >= overflow_limit
            )
            try:
                overflow_rows = (
                    probe.filter(overflowing)
                    .select(unit, cycle, period)
                    .execute()
                    .to_dict("records")
                )
            except Exception:
                overflow_rows = []
            context: dict[str, object] = {
                "metric": metric.name,
                "reason": "aggregated_outcome_overflow",
            }
            flagged = {(row[unit], row[cycle], row[period]) for row in overflow_rows}
            first = next((key for key in expected_keys if key in flagged), None)
            if first is not None:
                context.update(unit=first[0], cycle=first[1], period=first[2])
            refuse(
                SWITCHBACK_NUMERIC,
                message=f"metric {metric.name!r}: aggregated switchback outcome overflowed",
                **context,
            )
        observed = {
            (row[unit], row[cycle], row[period]): (
                (
                    row["__numerator__"],
                    row["__denominator__"],
                )
                if ratio
                else row["__value__"],
                row["__nulls__"],
                row["__steps__"],
            )
            for row in observed_rows
        }
        expected_steps = retained_end - retained_start
        missing_periods = tuple(
            key
            for key in expected_keys
            if key not in observed
            or observed[key][2] < expected_steps
            or (observed[key][1] or 0) > 0
        )
        complete_event = metric.name in self._declaration.complete_event_metrics and not ratio
        missing_by_key = {
            key: (
                0
                if complete_event
                else max(0, expected_steps - int(observed.get(key, (0, 0, 0))[2] or 0))
            )
            + int(observed.get(key, (0, 0, 0))[1] or 0)
            for key in missing_periods
        }
        return (
            step_totals,
            observed,
            missing_periods,
            missing_by_key,
            expected_steps,
            retained_start,
            retained_end,
        )

    def _transfer_period_summaries(
        self,
        metric: Metric,
        expected_keys: tuple[tuple[object, int, int], ...],
        observed: dict[tuple[object, int, int], tuple[Any, Any, Any]],
        measure_columns: tuple[str, ...],
        ratio_columns: tuple[str, str] | None,
        schedule_values: tuple[Any, ...],
        forecasts: Mapping[str, np.ndarray | MissingForecast],
    ) -> tuple[RetainedPeriodSummaries, MetricSpec]:
        units, cycles, periods, assigned, control, treatment, assignment = schedule_values
        ratio = metric.type == "ratio"
        conversion = metric.type == "conversion"
        buckets: dict[str, np.ndarray | list[Any]] = (
            {column: [] for column in measure_columns} if ratio else {metric.name: []}
        )
        missing_value: Any = (0, 0) if ratio else 0
        for key in expected_keys:
            raw_value = observed[key][0] if key in observed else missing_value
            period_values = raw_value if ratio else (raw_value,)
            for column, value in zip(
                measure_columns if ratio else (metric.name,),
                period_values,
                strict=True,
            ):
                if value is None:
                    value = 0
                if isinstance(value, np.generic):
                    value = value.item()
                try:
                    finite = math.isfinite(float(cast(Any, value)))
                except (TypeError, ValueError, OverflowError):
                    finite = False
                if not finite or (isinstance(value, bool) and not conversion):
                    refuse(
                        SWITCHBACK_NUMERIC,
                        message=f"metric {metric.name!r}: period total is not representable",
                        metric=metric.name,
                        unit=key[0],
                        cycle=key[1],
                        period=key[2],
                        reason="aggregated_outcome_nonfinite",
                    )
                cast(list[Any], buckets[column]).append(value)
        summaries = RetainedPeriodSummaries(
            units=units,
            cycles=cycles,
            periods_per_cycle=periods,
            keys=expected_keys,
            arms=tuple(assigned[key] for key in expected_keys),
            control_group=control,
            treatment_group=treatment,
            values={} if ratio else buckets,
            column_totals=buckets if ratio else {},
            window=assignment.window,
            forecasts=forecasts,
        )
        spec = MetricSpec(
            name=metric.name,
            type="ratio" if ratio else "conversion" if conversion else "mean",
            numerator=ratio_columns[0] if ratio_columns is not None else None,
            denominator=ratio_columns[1] if ratio_columns is not None else None,
            value_column=None if ratio else measure_columns[0],
        )
        return summaries, spec

    def _validate_schedule(
        self,
        roster: Any,
        schedule: Any,
        unit: str,
        cycle: str,
        period: str,
        group: str,
    ) -> tuple[Any, ...]:
        roster_rows = roster.select(unit).execute().to_dict("records")
        roster_values = [row[unit] for row in roster_rows]
        if any(value is None for value in roster_values):
            refuse(
                SWITCHBACK_MISSINGNESS,
                message=f"switchback roster column {unit!r} contains null values",
                column=unit,
                reason="null_unit",
            )
        duplicate_units = tuple(
            value for value, count in Counter(roster_values).items() if count > 1
        )
        if duplicate_units:
            refuse(
                SWITCHBACK_SCHEDULE,
                message="switchback roster contains duplicate units",
                column=unit,
                duplicate_units=len(duplicate_units),
                reason="duplicate_roster_units",
            )
        units = tuple(sorted(roster_values, key=repr))
        if not units:
            refuse(
                SWITCHBACK_UNITS,
                message="switchback roster must contain at least one unit",
                column=unit,
                unit_count=0,
                reason="empty_roster",
            )
        unit_set = frozenset(units)

        assignment = self._declaration.assignment
        sequence = assignment.sequence
        cycles = tuple(range(self._declaration.cycles))
        periods = assignment.periods_per_cycle
        identification = self.context.study.identification
        control = identification.control_group
        if assignment.per_arm_fixed_count:
            control, treatments = _frame_groups(identification, assignment)
        else:
            treatments = (next(arm for arm in identification.allocation if arm != control),)
        allowed = (control, *treatments)
        assigned: dict[tuple[object, int, int], str] = {}
        rows = schedule.select(unit, cycle, period, group).execute().to_dict("records")
        for row in rows:
            current_unit, current_cycle, current_period = row[unit], row[cycle], row[period]
            if not isinstance(current_unit, str):
                refuse(
                    SWITCHBACK_SCHEDULE,
                    message="Assignment-log unit IDs must be text.",
                    unit=current_unit,
                    cycle=current_cycle,
                    period=current_period,
                    reason="unit_not_text",
                )
            for role, column, value in (
                ("cycle", cycle, current_cycle),
                ("period", period, current_period),
            ):
                if isinstance(value, bool) or not isinstance(value, Integral):
                    refuse(
                        SWITCHBACK_DOMAIN,
                        message=f"switchback {role} column {column!r} must contain exact integers",
                        column=column,
                        field=role,
                        values=[value],
                        reason="non_integral_domain",
                    )
            current = (current_unit, int(current_cycle), int(current_period))
            if (
                current[0] not in unit_set
                or current[1] not in cycles
                or current[2] not in range(periods)
            ):
                refuse(
                    SWITCHBACK_SCHEDULE,
                    message="switchback assignment lies outside the declared roster, cycles or periods",
                    unit=current[0],
                    cycle=current[1],
                    period=current[2],
                    reason="off_schedule_assignment",
                )
            if current in assigned:
                refuse(
                    SWITCHBACK_SCHEDULE,
                    message="more than one assignment was logged for the same unit, cycle and period",
                    unit=current[0],
                    cycle=current[1],
                    period=current[2],
                    reason="duplicate_assignment_cells",
                )
            assigned[current] = _checked_arm_label(row[group], group)
        expected_keys = tuple(
            (member, current_cycle, current_period)
            for member in units
            for current_cycle in cycles
            for current_period in range(periods)
        )
        missing = tuple(key for key in expected_keys if key not in assigned)
        if missing:
            refuse(
                SWITCHBACK_ASSIGNMENT_UNRECORDED,
                unit=missing[0][0],
                cycle=missing[0][1],
                period=missing[0][2],
                missing_cells=len(missing),
            )
        unknown = next((key for key in expected_keys if assigned[key] not in allowed), None)
        if unknown is not None:
            refuse(
                SWITCHBACK_SCHEDULE,
                message="switchback schedule contains an unrecognized arm",
                unit=unknown[0],
                cycle=unknown[1],
                period=unknown[2],
                observed_arms=(assigned[unknown],),
                reason="third_arm",
            )

        treated_by_arm = {
            arm: np.asarray([assigned[key] == arm for key in expected_keys], dtype=bool).reshape(
                len(units), len(cycles), periods
            )
            for arm in treatments
        }
        schedule_state = SwitchbackSchedule(units=units, treated_by_arm=treated_by_arm)
        _refuse_unbalanced_periods(
            _period_quotas(assignment, sequence, treatments),
            per_arm=assignment.per_arm_fixed_count,
            treated_by_arm=treated_by_arm,
            assigned=assigned,
            units=units,
            cycles=cycles,
            periods=periods,
            period=period,
        )
        treatment = None if assignment.per_arm_fixed_count else treatments[0]
        self._diagnostics = admit_switchback_assignment(
            schedule_state, assignment, cycles, control, treatment
        )
        self._assignment_evidence, self._order_cycles = _reduce_switchback_assignment_schedule(
            experiment=self.context.study_id,
            schedule=schedule_state,
            cycles=cycles,
            assignment=assignment,
            control_arm=control,
            treatment_arm=treatment,
        )
        return (
            units,
            assignment,
            sequence,
            cycles,
            periods,
            control,
            treatments,
            assigned,
            expected_keys,
        )

    def _prepare_assignment_evidence(self) -> None:
        pinned, relations = self.pin_sources(assignment_only=True)
        try:
            self.prepare_schedule_for_relations(relations)
        finally:
            pinned.drop_materialized()

    @property
    def diagnostics(self) -> SwitchbackAssignmentDiagnostic | None:
        self._prepare_assignment_evidence()
        return self._diagnostics

    def diagnostic_report(self) -> dict[str, object]:
        """Return assignment diagnostics accumulated from the captured schedule."""
        diagnostic = self.diagnostics
        return {} if diagnostic is None else diagnostic.as_dict()

    def assignment_evidence(self, request: Any) -> Any:
        """Return the selected rows from the reduced assignment ledger."""
        if (
            request.experiment != self.context.study_id
            or request.version not in (None, 1)
            or request.population != "assigned"
        ):
            refuse_assignment_selection(
                self,
                requested={
                    "experiment": request.experiment,
                    "version": request.version,
                    "population": request.population,
                },
                offered={
                    "experiment": self.context.study_id,
                    "version": (1,),
                    "population": "assigned",
                },
            )
        self._prepare_assignment_evidence()
        evidence = self._assignment_evidence
        assert evidence is not None
        if request.period is not None:
            selected = (request.period,)
        elif request.all_periods or len(evidence.periods) == 1:
            selected = evidence.periods
        else:
            refuse_assignment_selection(
                self,
                requested={"period": None},
                offered={"periods": evidence.periods, "route": "set all_periods=True"},
            )
        if any(period not in evidence.periods for period in selected):
            refuse_assignment_selection(
                self,
                requested={"period": tuple(p for p in selected if p not in evidence.periods)},
                offered={"periods": evidence.periods},
            )
        selected_cycles = {period.split(":period=", maxsplit=1)[0] for period in selected}
        return replace(
            evidence,
            periods=selected,
            arm_counts=tuple(item for item in evidence.arm_counts if item[1] in selected),
            order_draws=tuple(
                (block, order)
                for cycle, block, order in self._order_cycles
                if cycle in selected_cycles
            ),
        )

    def _forecast_columns(self, metrics: tuple[Metric, ...]) -> dict[str, str]:
        """Forecast column per CUPED metric, as admission resolved it for this declaration."""
        columns: dict[str, str] = {}
        for metric in metrics:
            procedure = self.context.procedures.get(metric.name)
            if procedure is not None and procedure.forecast_column is not None:
                columns[metric.name] = procedure.forecast_column
        return columns

    @staticmethod
    def _refuse_forecast(**context: object) -> NoReturn:
        refuse(SWITCHBACK_METRIC, **context)

    def _require_forecast_schema(
        self,
        forecasts: Any,
        unit: str,
        cycle: str,
        period: str,
        columns: tuple[str, ...],
    ) -> None:
        """Refuse forecast names, key types and clocks before any relation is pinned."""
        required = (unit, cycle, period, "forecast_at", "assigned_at", *columns)
        if len(set(required)) != len(required) or not set(required) <= set(forecasts.columns):
            self._refuse_forecast(
                message=(
                    "Provide distinct unit, cycle, period, forecast_at, assigned_at and "
                    "forecast columns in the forecasts relation."
                ),
                required=required,
                reason="forecast_columns",
            )
        schema = forecasts.schema()
        if not schema[unit].is_string():
            self._refuse_forecast(
                message=f"Forecast unit column {unit!r} must be a string.",
                column=unit,
                reason="forecast_keys",
            )
        for key in (cycle, period):
            if not schema[key].is_integer() or schema[key].is_boolean():
                self._refuse_forecast(
                    message=f"Forecast column {key!r} must be an integer.",
                    column=key,
                    reason="forecast_keys",
                )
        before, after = schema["forecast_at"], schema["assigned_at"]
        same_dates = before.is_date() and after.is_date()
        same_zone = (
            before.is_timestamp() and after.is_timestamp() and before.timezone == after.timezone
        )
        if not (same_dates or same_zone):
            self._refuse_forecast(
                message=(
                    "Cast forecast_at and assigned_at to DATE in the view, or both to "
                    "TIMESTAMP with one time zone."
                ),
                forecast_at_dtype=str(before),
                assigned_at_dtype=str(after),
                reason="forecast_clock_dtype",
            )
        for column in columns:
            dtype = schema[column]
            if not dtype.is_numeric() or dtype.is_boolean():
                self._refuse_forecast(
                    message=f"Forecast column {column!r} must be numeric.",
                    column=column,
                    reason="nonnumeric_forecast",
                )

    def check_forecasts_for_relations(
        self,
        relations: SwitchbackRelations,
        prepared_schedule: tuple[Any, ...],
        forecast_columns: Mapping[str, str],
    ) -> dict[str, np.ndarray | MissingForecast]:
        """Check forecast timing and keys in SQL, then freeze each column in schedule order."""
        columns = tuple(dict.fromkeys(forecast_columns.values()))
        if not columns:
            return {}
        forecasts = relations.forecasts
        assert forecasts is not None
        unit, cycle, period, _step, _group = self._role_columns(relations)
        (
            units,
            _assignment,
            _sequence,
            cycles,
            periods,
            _control,
            _treatment,
            _assigned,
            expected_keys,
        ) = prepared_schedule
        decimal_columns = tuple(
            column for column in columns if forecasts.schema()[column].is_decimal()
        )
        non_finite = {}
        for column in decimal_columns:
            as_float = forecasts[column].cast("float64")
            non_finite[column] = as_float.isnan() | as_float.isinf()
        summary = (
            forecasts.aggregate(
                rows=forecasts.count(),
                unclocked=(forecasts["forecast_at"].isnull() | forecasts["assigned_at"].isnull())
                .ifelse(1, 0)
                .cast("int64")
                .sum(),
                ordered=forecasts["forecast_at"].max() < forecasts["assigned_at"].min(),
                **{
                    f"nonfinite_{index}": non_finite[column].ifelse(1, 0).cast("int64").sum()
                    for index, column in enumerate(decimal_columns)
                },
            )
            .to_pyarrow()
            .to_pylist()[0]
        )
        if summary["rows"] == 0 or summary["unclocked"] or not summary["ordered"]:
            self._refuse_forecast(
                message="Every forecast_at must be present and strictly before every assigned_at.",
                reason="forecast_not_pre_assignment",
            )
        counts = (
            forecasts.group_by([unit, cycle, period]).agg(n=forecasts.count()).to_pyarrow()
        ).to_pylist()
        expected = set(expected_keys)
        seen: set[tuple[object, int, int]] = set()
        outside: list[tuple[object, int, int]] = []
        repeated: list[tuple[object, int, int]] = []
        for row in counts:
            raw = (row[unit], row[cycle], row[period])
            if None in raw:
                self._refuse_forecast(
                    message="Forecast unit, cycle and period must not be null.",
                    reason="forecast_keys",
                )
            key = (raw[0], int(raw[1]), int(raw[2]))
            if key not in expected:
                outside.append(key)
                continue
            if row["n"] > 1:
                repeated.append(key)
            seen.add(key)
        if outside:
            key = min(outside)
            self._refuse_forecast(
                message=f"Forecast row {key!r} is outside the scheduled units and periods.",
                unit=key[0],
                cycle=key[1],
                period=key[2],
                reason="forecast_keys",
            )
        if repeated:
            key = min(repeated)
            self._refuse_forecast(
                message=f"Forecast key {key!r} has more than one row.",
                unit=key[0],
                cycle=key[1],
                period=key[2],
                reason="forecast_keys",
            )
        if len(seen) != len(expected):
            key = min(expected - seen)
            self._refuse_forecast(
                message="Every scheduled unit, cycle and period needs exactly one forecast row.",
                unit=key[0],
                cycle=key[1],
                period=key[2],
                reason="forecast_keys",
            )
        for index, column in enumerate(decimal_columns):
            if summary[f"nonfinite_{index}"]:
                self._refuse_forecast(
                    message=f"Forecast column {column!r} must be finite.",
                    column=column,
                    reason="nonfinite_forecast",
                )
        rows = forecasts.select(unit, cycle, period, *columns).to_pyarrow().to_pylist()
        by_key = {(row[unit], int(row[cycle]), int(row[period])): row for row in rows}
        shape = (len(units), len(cycles), periods)
        return {
            column: classify_forecast_values(
                column,
                expected_keys,
                [by_key[key][column] for key in expected_keys],
                shape,
                self._refuse_forecast,
            )
            for column in columns
        }

    def prepare_relations(
        self, relations: SwitchbackRelations, metrics: tuple[Metric, ...]
    ) -> PreparedSwitchback:
        """Check schedule, forecasts and observation keys once, before any outcome read."""
        if self._calendar_declared():
            relations = self._with_calendar_steps(relations, metrics)
        schedule = self.prepare_schedule_for_relations(relations)
        forecasts = self.check_forecasts_for_relations(
            relations, schedule, self._forecast_columns(metrics)
        )
        self.validate_observations_for_relations(relations, schedule)
        return PreparedSwitchback(relations=relations, schedule=schedule, forecasts=forecasts)

    def _with_calendar_steps(
        self, relations: SwitchbackRelations, metrics: tuple[Metric, ...]
    ) -> SwitchbackRelations:
        """Place each captured event on its cycle, period and step, once per scope."""
        observations = relations.observations
        assert observations is not None
        unit, cycle, period, step, _group = self._role_columns(relations)
        occurrence = any(
            self._fact(fact).column is None for metric in metrics for fact in _fact_names(metric)
        )
        stepped = calendar_steps(
            observations,
            timestamp=self._timestamp_column(),
            assignment=self._declaration.assignment,
            roles=(unit, cycle, period, step),
            occurrence=self._occurrence_column if occurrence else None,
        )
        return replace(relations, observations=stepped)

    def _pin(self, projected: dict[str, Any]) -> Any:
        """Pin the projected relations; a snapshot that cannot materialize is a live read."""
        try:
            return self._session.pin_sources((), extra_relations=projected)
        except CodedError as error:
            if error.code == "query.session.snapshot.materialization_failed":
                refuse_switchback_live_read()
            raise

    def _check_horizon(self, counts: Any) -> EventHorizon:
        """Read the one horizon counts row from the captured relation; refuse an unusable horizon."""
        row = counts.to_pyarrow().to_pylist()[0]
        return horizon_from_counts(
            row,
            timestamp=self._timestamp_column(),
            assignment=self._declaration.assignment,
            cycles=self._declaration.cycles,
        )

    def pin_sources(
        self, metrics: tuple[Metric, ...] = (), *, assignment_only: bool = False
    ) -> tuple[Any, SwitchbackRelations]:
        """Capture only roles and requested outcomes; assignment checks omit outcomes.

        A calendar's event horizon counts are captured with the outcomes and checked in
        prepare_schedule_for_relations, after schedule admission and before any outcome read.
        """
        relations = self.resolve_relations()
        unit, cycle, period, step, group = self._role_columns(relations)
        calendar = self._calendar_declared()
        timestamp = self._timestamp_column()
        assignment = self._declaration.assignment
        cycles = self._declaration.cycles
        projected: dict[str, Any] = {}
        if assignment_only or (calendar and not metrics):
            self._require_relation_columns(relations.roster, (unit,), "roster")
            self._require_relation_columns(
                relations.schedule, (unit, cycle, period, group), "schedule"
            )
            if calendar:
                assert relations.observations is not None
                self._require_relation_columns(
                    relations.observations, (unit, timestamp), "observations"
                )
                self._require_timestamp_type(relations.observations)
            projected = {
                "switchback:roster": relations.roster.select(unit),
                "switchback:schedule": relations.schedule.select(unit, cycle, period, group),
            }
        elif metrics:
            value_facts = self._value_facts(metrics)
            fact_columns = tuple(dict.fromkeys(self._fact_column(fact) for fact in value_facts))
            observations = relations.observations
            assert observations is not None
            self._require_relation_columns(relations.roster, (unit,), "roster")
            self._require_relation_columns(
                relations.schedule, (unit, cycle, period, group), "schedule"
            )
            keys = self._event_keys(unit, cycle, period, step)
            self._require_relation_columns(observations, (*keys, *fact_columns), "observations")
            if calendar:
                self._require_timestamp_type(observations)
            self.validate_fact_types(metrics, observations)
            if calendar:
                observations = horizon_filter(
                    observations, timestamp=timestamp, assignment=assignment, cycles=cycles
                )
            projected = {
                "switchback:roster": relations.roster.select(unit),
                "switchback:schedule": relations.schedule.select(unit, cycle, period, group),
                "switchback:observations": observations.select(*keys, *fact_columns),
            }
            forecast_map = self._forecast_columns(metrics)
            if forecast_map:
                forecasts = relations.forecasts
                assert forecasts is not None
                columns = tuple(dict.fromkeys(forecast_map.values()))
                self._require_forecast_schema(forecasts, unit, cycle, period, columns)
                projected["switchback:forecasts"] = forecasts.select(
                    unit, cycle, period, "forecast_at", "assigned_at", *columns
                )
        else:
            observations = relations.observations
            assert observations is not None
            projected = {
                "switchback:roster": relations.roster,
                "switchback:schedule": relations.schedule,
                "switchback:observations": observations,
            }
        if calendar:
            assert relations.observations is not None
            projected["switchback:event_horizon"] = horizon_counts(
                relations.observations, timestamp=timestamp, assignment=assignment, cycles=cycles
            )
        pinned = self._pin(projected)

        def captured(key: str) -> Any:
            return pinned.source_sql(key) if key in projected else None

        return pinned, SwitchbackRelations(
            roster=captured("switchback:roster"),
            schedule=captured("switchback:schedule"),
            observations=captured("switchback:observations"),
            forecasts=captured("switchback:forecasts"),
            period=relations.period,
            step=relations.step,
            horizon_counts=captured("switchback:event_horizon"),
        )

    def contrast_stats(self, metric: Any) -> Any:
        refuse_operation(
            self,
            "switchback contrast statistics",
            (),
            route="run(experiment, reader)",
            request=metric.name,
        )

    def planning_baseline(self, metric: Any) -> Any:
        refuse_operation(
            self,
            "switchback planning baseline",
            (),
            route="build switchback planning evidence with from_switchback_frame",
            request=metric.name,
        )


def _checked_arm_label(arm: object, group: str) -> str:
    """Return a logged arm label, refusing nulls and non-text or empty labels."""
    if arm is None:
        refuse(
            SWITCHBACK_MISSINGNESS,
            message=f"switchback group column {group!r} contains null/NaN values",
            column=group,
            reason="null_group",
        )
    if not isinstance(arm, str) or not arm:
        refuse(
            SWITCHBACK_COLUMNS,
            message="logged arms must have nonempty string labels",
            column=group,
            field="group",
            values=[arm],
            reason="empty_label" if arm == "" else "non_string_label",
        )
    return arm


def resolve_window_identification(
    con: Any,
    declaration: SwitchbackDeclaration,
    design: Randomized | Encouragement | Observational,
) -> Randomized | Encouragement | Observational:
    """Fill an omitted per-window allocation from the arms the schedule relation logs.

    Runs at build time, before any observation is read, so the study envelope carries the
    derived allocation. Designs that declare their allocation, and orders other than a
    per-window coin, pass through unchanged. The treatment label is the single non-control
    arm; zero or several refuse with ``invalid_allocation``.
    """
    sequence = declaration.assignment.sequence
    if not (
        isinstance(design, Randomized)
        and design.allocation is None
        and isinstance(sequence, BernoulliWindowOrder)
    ):
        return design
    group = "group" if declaration.columns is None else declaration.columns.group
    schedule = resolve_relation_table(con, declaration.schedule)
    SwitchbackWarehouseSource._require_relation_columns(schedule, (group,), "schedule")
    labels = sorted(
        {
            _checked_arm_label(arm, group)
            for arm in schedule.select(group).distinct().execute()[group]
        },
        key=repr,
    )
    allocation = derive_window_allocation(
        sequence.two_arm_probability(), control_group=design.control_group, realized_labels=labels
    )
    if allocation is None:
        expected_control_weight, expected_treatment_weight = declaration.assignment.exposure
        refuse(
            SWITCHBACK_IDENTIFICATION,
            message="the schedule must realize exactly one non-control arm for a window law",
            control_group=design.control_group,
            realized_labels=tuple(labels),
            expected_control_weight=expected_control_weight,
            expected_treatment_weight=expected_treatment_weight,
            reason="invalid_allocation",
        )
    return Randomized(
        control_group=design.control_group,
        allocation=allocation,
        allocation_scheme=design.allocation_scheme,
    )
