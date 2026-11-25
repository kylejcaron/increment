"""Declarations-backed switchback source over warehouse relations."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from numbers import Integral
from typing import Any, cast

import numpy as np

from increment._assignment_refusals import refuse_assignment_selection
from increment._evidence_refusals import OPERATION_UNAVAILABLE
from increment._metric_specs import MetricSpec
from increment._source_types import EvidenceCapabilities
from increment._switchback_refusals import (
    SWITCHBACK_ASSIGNMENT_UNRECORDED,
    SWITCHBACK_COLUMNS,
    SWITCHBACK_DOMAIN,
    SWITCHBACK_FLOAT_FACT,
    SWITCHBACK_MISSINGNESS,
    SWITCHBACK_NUMERIC,
    SWITCHBACK_SCHEDULE,
    SWITCHBACK_UNITS,
)
from increment.errors import refuse
from increment.estimation.contrast import UnavailableContrastStats
from increment.query._relation_resolver import resolve_relation_table
from increment.semantics.assignment import FixedCountOrder
from increment.semantics.models import Metric, SwitchbackDeclaration
from increment.switchback import (
    SwitchbackAssignmentDiagnostic,
    _admit_fixed_count,
    _admit_paired_schedule,
    _build_shared_stats,
    _build_stats,
    _fixed_count_stats,
    _reduce_switchback_assignment_schedule,
    _reject_metric,
    _reject_numeric,
    _reject_units,
    _RetainedPeriodSummaries,
    _validate_period_summary_schedule,
    reduce_joint_metrics,
)


class _ScheduleState:
    def __init__(self, units: tuple[object, ...], treated: np.ndarray) -> None:
        self.units = units
        self.treated = treated

    @property
    def control_first(self) -> np.ndarray:
        return ~self.treated[..., 0]

    @property
    def ct_cycles(self) -> int:
        return int(self.control_first.sum())

    @property
    def tc_cycles(self) -> int:
        return int(self.control_first.size) - self.ct_cycles


class SwitchbackWarehouseSource:
    """Switchback relation owner with a run-wide warehouse capture."""

    _RELATION_KEYS = ("switchback:roster", "switchback:schedule", "switchback:observations")

    def __init__(self, session: Any, declaration: SwitchbackDeclaration, context: Any) -> None:
        self._session = session
        self._declaration = declaration
        self._diagnostics: SwitchbackAssignmentDiagnostic | None = None
        self._assignment_evidence: Any = None
        self._order_cycles: tuple[tuple[str, str, str], ...] = ()
        self.context = context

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

    def _design_metadata(self, control: str, treatment: str) -> dict[str, Any]:
        assert self._diagnostics is not None
        metadata = self._diagnostics.model_dump(
            exclude={
                "schedule_complete",
                "washout_rows",
                "observation_rows",
                "retained_rows",
                "integrity_failures",
            }
        )
        metadata.update(control_group=control, treatment_group=treatment)
        return metadata

    def resolve_relations(self) -> tuple[Any, Any, Any]:
        """Resolve the declared names through Ibis' identifier-aware table API."""
        return (
            resolve_relation_table(self._session.con, self._declaration.roster),
            resolve_relation_table(self._session.con, self._declaration.schedule),
            resolve_relation_table(self._session.con, self._declaration.observations),
        )

    def prepare_schedule_for_relations(self, relations: tuple[Any, Any, Any]) -> tuple[Any, ...]:
        """Validate assignment evidence once for a pinned relation scope."""
        roster, schedule, _observations = relations
        columns = self._declaration.columns
        unit = "unit" if columns is None else columns.unit
        cycle = "cycle" if columns is None else columns.cycle
        period = "period" if columns is None else columns.period
        group = "group" if columns is None else columns.group
        for relation, required, field in (
            (roster, (unit,), "roster"),
            (schedule, (unit, cycle, period, group), "schedule"),
        ):
            missing = tuple(name for name in required if name not in relation.columns)
            if missing:
                refuse(
                    SWITCHBACK_COLUMNS,
                    message=f"switchback {field} relation is missing columns {missing!r}",
                    field=field,
                    missing=missing,
                    reason="missing_columns",
                )
        return self._validate_schedule(
            roster.select(unit),
            schedule.select(unit, cycle, period, group),
            unit,
            cycle,
            period,
            group,
        )

    def _role_columns(self) -> tuple[str, str, str, str, str]:
        columns = self._declaration.columns
        return (
            "unit" if columns is None else columns.unit,
            "cycle" if columns is None else columns.cycle,
            "period" if columns is None else columns.period,
            "step" if columns is None else columns.step,
            "group" if columns is None else columns.group,
        )

    def contrast_stats_for_relations(
        self,
        metric: Metric,
        relations: tuple[Any, Any, Any],
        prepared_schedule: tuple[Any, ...] | None = None,
    ) -> Any:
        """Reduce captured warehouse inputs to keyed period evidence."""
        roster, schedule, observations = relations
        unit, cycle, period, step, group = self._role_columns()
        conversion = metric.type == "conversion"
        ratio = metric.type == "ratio"
        aggregation = "any" if conversion else "ratio" if ratio else "sum"
        measure_columns = (
            (metric.numerator.fact, metric.denominator.fact) if ratio else (metric.fact,)
        )
        ratio_columns = cast(tuple[str, str], measure_columns) if ratio else None
        for relation, required, field in (
            (roster, (unit,), "roster"),
            (schedule, (unit, cycle, period, group), "schedule"),
            (observations, (unit, cycle, period, step, *measure_columns), "observations"),
        ):
            missing = tuple(name for name in required if name not in relation.columns)
            if missing:
                refuse(
                    SWITCHBACK_COLUMNS,
                    message=f"switchback {field} relation is missing columns {missing!r}",
                    field=field,
                    missing=missing,
                    reason="missing_columns",
                )
        for fact in measure_columns:
            fact_type = observations[fact].type()
            if fact_type.is_floating():
                refuse(SWITCHBACK_FLOAT_FACT, fact=fact, dtype=str(fact_type))
        schedule_values = (
            prepared_schedule
            if prepared_schedule is not None
            else self.prepare_schedule_for_relations(relations)
        )
        (
            units,
            assignment,
            sequence,
            cycles,
            periods,
            control,
            treatment,
            assigned,
            expected_keys,
            schedule_state,
        ) = schedule_values
        roster = roster.select(unit)
        schedule = schedule.select(unit, cycle, period, group)
        observations = observations.select(unit, cycle, period, step, *measure_columns)

        design_metadata = self._design_metadata(control, treatment)
        self._validate_observations(observations, schedule, unit, cycle, period, step, assignment)

        (
            step_totals,
            observed,
            missing_periods,
            missing_count,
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

        if missing_periods and (
            metric.name not in self._declaration.complete_event_metrics or ratio
        ):
            key = missing_periods[0]
            return UnavailableContrastStats(
                metric=metric.name,
                aggregation=aggregation,
                failure_code="source.frame.switchback.response_unobserved",
                failure_context={
                    "metric": metric.name,
                    "reason": "unobserved_response",
                    "missing_count": missing_count,
                    "first_missing_key": (*key, first_missing_step(key)),
                    "arm": assigned[key],
                },
                **design_metadata,
            )
        null_keys = tuple(
            key for key in expected_keys if (observed.get(key, (0, 0, 0))[1] or 0) > 0
        )
        if null_keys:
            key = null_keys[0]
            return UnavailableContrastStats(
                metric=metric.name,
                aggregation=aggregation,
                failure_code="source.frame.switchback.response_unobserved",
                failure_context={
                    "metric": metric.name,
                    "reason": "unobserved_response",
                    "missing_count": missing_count,
                    "first_missing_key": (*key, first_missing_step(key)),
                    "arm": assigned[key],
                },
                **design_metadata,
            )
        schedule_values = (
            units,
            cycles,
            periods,
            assigned,
            control,
            treatment,
            assignment,
            schedule_state,
        )
        summaries, spec = self._transfer_period_summaries(
            metric, expected_keys, observed, measure_columns, ratio_columns, schedule_values
        )
        return self._reduce_period_summaries(
            metric, sequence, assignment, summaries, spec, (unit, cycle, period), design_metadata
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
        schedule_keys = schedule.select(unit, cycle, period).distinct()
        outside_schedule = observations.join(schedule_keys, [unit, cycle, period], how="anti")
        step_limit = assignment.window.washout_steps + assignment.window.observation_steps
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
                ).sum(),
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
                    __nulls__=column.isnull().sum(),
                )
                period_totals = step_totals.group_by(unit, cycle, period).aggregate(
                    __value__=step_totals["__value__"].any(),
                    __nulls__=step_totals["__nulls__"].sum(),
                    __steps__=step_totals[step].count(),
                )
            else:
                step_totals = retained.group_by(unit, cycle, period, step).aggregate(
                    __value__=retained[value_column].sum(),
                    __min__=retained[value_column].min(),
                    __max__=retained[value_column].max(),
                    __nulls__=retained[value_column].isnull().sum(),
                )
                period_totals = step_totals.group_by(unit, cycle, period).aggregate(
                    __value__=step_totals["__value__"].sum(),
                    __min__=step_totals["__min__"].min(),
                    __max__=step_totals["__max__"].max(),
                    __nulls__=step_totals["__nulls__"].sum(),
                    __steps__=step_totals[step].count(),
                )
        try:
            observed_rows = period_totals.execute().to_dict("records")
        except Exception as error:
            if (
                type(error).__module__ == "_duckdb"
                and type(error).__name__ == "OutOfRangeException"
            ):
                refuse(
                    SWITCHBACK_NUMERIC,
                    message=f"metric {metric.name!r}: aggregated switchback outcome overflowed",
                    metric=metric.name,
                    reason="aggregated_outcome_overflow",
                )
            raise
        if not ratio and not conversion:
            for row in observed_rows:
                if row["__value__"] is None:
                    continue
                try:
                    total_finite = math.isfinite(float(row["__value__"]))
                    inputs_finite = math.isfinite(float(row["__min__"])) and math.isfinite(
                        float(row["__max__"])
                    )
                except (TypeError, ValueError, OverflowError):
                    total_finite = False
                    inputs_finite = False
                if not total_finite:
                    refuse(
                        SWITCHBACK_NUMERIC,
                        message=f"metric {metric.name!r}: aggregated switchback outcome overflowed",
                        metric=metric.name,
                        unit=row[unit],
                        cycle=row[cycle],
                        period=row[period],
                        reason=(
                            "aggregated_outcome_overflow"
                            if inputs_finite
                            else "aggregated_outcome_nonfinite"
                        ),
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
        missing_count = sum(
            (
                0
                if complete_event
                else max(0, expected_steps - int(observed.get(key, (0, 0, 0))[2] or 0))
            )
            + int(observed.get(key, (0, 0, 0))[1] or 0)
            for key in missing_periods
        )
        return (
            step_totals,
            observed,
            missing_periods,
            missing_count,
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
    ) -> tuple[_RetainedPeriodSummaries, MetricSpec]:
        units, cycles, periods, assigned, control, treatment, assignment, schedule_state = (
            schedule_values
        )
        ratio = metric.type == "ratio"
        conversion = metric.type == "conversion"
        values: dict[str, np.ndarray | list[Any]] = (
            {column: [] for column in measure_columns} if ratio else {metric.name: []}
        )
        for key in expected_keys:
            raw_value = observed.get(key, (0, 0, 0))[0]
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
                cast(list[Any], values[column]).append(value)
        summaries = _RetainedPeriodSummaries(
            units=units,
            cycles=cycles,
            periods_per_cycle=periods,
            keys=expected_keys,
            arms=tuple(assigned[key] for key in expected_keys),
            control_group=control,
            treatment_group=treatment,
            values=values,
            coverage_failures={},
            window=assignment.window,
        )
        _validate_period_summary_schedule(summaries, schedule_state)
        spec = MetricSpec(
            name=metric.name,
            type="ratio" if ratio else "conversion" if conversion else "mean",
            numerator=ratio_columns[0] if ratio_columns is not None else None,
            denominator=ratio_columns[1] if ratio_columns is not None else None,
            value_column=None if ratio else measure_columns[0],
        )
        return summaries, spec

    def _reduce_period_summaries(
        self,
        metric: Metric,
        sequence: Any,
        assignment: Any,
        summaries: _RetainedPeriodSummaries,
        spec: MetricSpec,
        keys: tuple[str, str, str],
        metadata: dict[str, Any],
    ) -> Any:
        if spec.type == "ratio":
            assert spec.denominator is not None
            treated = (np.asarray(summaries.arms) == summaries.treatment_group).reshape(
                len(summaries.units), len(summaries.cycles), summaries.periods_per_cycle
            )
            stats = reduce_joint_metrics(
                (spec,),
                assignment=assignment,
                totals={
                    spec.y_column: np.asarray(summaries.values[spec.y_column]),
                    spec.denominator: np.asarray(summaries.values[spec.denominator]),
                },
                treated=treated,
                forecast_columns={},
                forecast_frame=None,
                keys=keys,
                units=summaries.units,
                cycles=summaries.cycles,
                metadata=metadata,
                reject=_reject_metric,
            )
            return stats[metric.name]
        if isinstance(sequence, FixedCountOrder):
            return _fixed_count_stats(assignment, (spec,), summaries)[metric.name]
        if sequence.independence_unit == "shared_block":
            stats, _ = _build_shared_stats(
                summaries,
                specs=(spec,),
                probability_ct=sequence.probability_ct,
                randomization_law=sequence.scheme,
                independence_grain=sequence.independence_unit,
                reject_numeric=_reject_numeric,
            )
        else:
            stats, _ = _build_stats(
                summaries,
                specs=(spec,),
                probability_ct=sequence.probability_ct,
                randomization_law=sequence.scheme,
                independence_grain=sequence.independence_unit,
                reject_numeric=_reject_numeric,
                reject_units=_reject_units,
            )
        return stats[metric.name]

    def _validate_schedule(
        self, roster: Any, schedule: Any, unit: str, cycle: str, period: str, group: str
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

        assignment = self._declaration.assignment
        sequence = assignment.sequence
        cycles = tuple(range(self._declaration.cycles))
        periods = assignment.periods_per_cycle
        control = self.context.study.identification.control_group
        treatment = next(
            arm for arm in self.context.study.identification.allocation if arm != control
        )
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
                current[0] not in units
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
            arm = row[group]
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
            assigned[current] = arm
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
        unknown = next(
            (key for key in expected_keys if assigned[key] not in (control, treatment)), None
        )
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

        treated = np.asarray(
            [assigned[key] == treatment for key in expected_keys], dtype=bool
        ).reshape(len(units), len(cycles), periods)
        schedule_state = _ScheduleState(units, treated)
        ct_cycles = tc_cycles = None
        treated_periods = sequence.treated_periods if isinstance(sequence, FixedCountOrder) else 1
        if isinstance(sequence, FixedCountOrder):
            _admit_fixed_count(treated, shared=sequence.independence_unit == "shared_block")
        invalid = np.flatnonzero(treated.sum(axis=2).ravel() != treated_periods)
        if invalid.size:
            unit_index, cycle_index = np.unravel_index(int(invalid[0]), treated.shape[:2])
            cycle_assignment = tuple(treated[unit_index, cycle_index].tolist())
            observed_arms = tuple(treatment if value else control for value in cycle_assignment)
            refuse(
                SWITCHBACK_SCHEDULE,
                message=(
                    f"switchback schedule requires exactly {treated_periods} treated "
                    f"period(s) per unit-cycle; got {observed_arms!r}"
                ),
                unit=units[unit_index],
                cycle=cycles[cycle_index],
                period=period,
                observed_arms=observed_arms,
                reason="invalid_period_assignment",
            )
        if not isinstance(sequence, FixedCountOrder):
            ct_cycles, tc_cycles = _admit_paired_schedule(
                cast(Any, schedule_state),
                cycles,
                control,
                treatment,
                is_shared=sequence.independence_unit == "shared_block",
                p_ct=sequence.probability_ct,
            )
        scheduled_periods = len(units) * len(cycles) * periods
        window = assignment.window
        shared = sequence.independence_unit == "shared_block"
        self._diagnostics = SwitchbackAssignmentDiagnostic(
            probability_ct=(
                None if isinstance(sequence, FixedCountOrder) else sequence.probability_ct
            ),
            periods_per_cycle=periods if isinstance(sequence, FixedCountOrder) else None,
            treated_periods=(
                sequence.treated_periods if isinstance(sequence, FixedCountOrder) else None
            ),
            treatment_probability=(
                assignment.exposure[1] if isinstance(sequence, FixedCountOrder) else None
            ),
            randomization_law=sequence.scheme,
            independence_grain=sequence.independence_unit,
            schedule_complete=True,
            n_units=len(units),
            n_cycles=len(units) * len(cycles),
            ct_cycles=ct_cycles,
            tc_cycles=tc_cycles,
            n_blocks=len(cycles) if shared else None,
            washout_steps=window.washout_steps,
            observation_steps=window.observation_steps,
            retained_steps=window.observation_steps - window.carryover_order,
            washout_rows=scheduled_periods * window.washout_steps,
            observation_rows=scheduled_periods * window.observation_steps,
            retained_rows=scheduled_periods * (window.observation_steps - window.carryover_order),
            carryover_order=window.carryover_order,
            integrity_failures=(),
        )
        self._assignment_evidence, self._order_cycles = _reduce_switchback_assignment_schedule(
            experiment=self.context.study_id,
            schedule=cast(Any, schedule_state),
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
            treatment,
            assigned,
            expected_keys,
            schedule_state,
        )

    @property
    def diagnostics(self) -> SwitchbackAssignmentDiagnostic | None:
        if self._diagnostics is None:
            self.prepare_schedule_for_relations(self.resolve_relations())
        return self._diagnostics

    def diagnostic_report(self) -> dict[str, object]:
        """Return assignment diagnostics accumulated from the captured schedule."""
        return {} if self._diagnostics is None else self._diagnostics.as_dict()

    def assignment_evidence(self, request: Any) -> Any:
        """Return the selected rows from the reduced assignment ledger."""
        evidence = self._assignment_evidence
        if evidence is None:
            refuse_assignment_selection(
                self, requested={"experiment": request.experiment}, offered={}
            )
        if (
            request.experiment != evidence.experiment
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
                    "experiment": evidence.experiment,
                    "version": (1,),
                    "population": "assigned",
                },
            )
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

    def pin_sources(self, metrics: tuple[Metric, ...] = ()) -> tuple[Any, tuple[Any, Any, Any]]:
        """Capture only the roles and outcome columns needed by this run."""
        relations = self.resolve_relations()
        columns = self._declaration.columns
        unit = "unit" if columns is None else columns.unit
        cycle = "cycle" if columns is None else columns.cycle
        period = "period" if columns is None else columns.period
        step = "step" if columns is None else columns.step
        group = "group" if columns is None else columns.group
        if not metrics:
            pinned = self._session.pin_sources(
                (),
                extra_relations=dict(zip(self._RELATION_KEYS, relations, strict=True)),
            )
            try:
                return pinned, tuple(pinned.source_sql(key) for key in self._RELATION_KEYS)
            except BaseException:
                pinned.drop_materialized()
                raise
        role_columns = ((unit,), (unit, cycle, period, group), (unit, cycle, period, step))
        fact_columns = tuple(
            dict.fromkeys(
                fact
                for metric in metrics
                for fact in (
                    (metric.numerator.fact, metric.denominator.fact)
                    if metric.type == "ratio"
                    else (metric.fact,)
                )
            )
        )
        projected: list[Any] = []
        relation_names = ("roster", "schedule", "observations")
        for index, (relation, roles) in enumerate(zip(relations, role_columns, strict=True)):
            required = roles + (fact_columns if index == 2 else ())
            missing = tuple(name for name in required if name not in relation.columns)
            if missing:
                refuse(
                    SWITCHBACK_COLUMNS,
                    message=f"switchback {relation_names[index]} relation is missing columns {missing!r}",
                    field=relation_names[index],
                    missing=missing,
                    reason="missing_columns",
                )
            projected.append(relation.select(*required))
        pinned = self._session.pin_sources(
            (),
            extra_relations=dict(zip(self._RELATION_KEYS, projected, strict=True)),
        )
        try:
            return pinned, tuple(pinned.source_sql(key) for key in self._RELATION_KEYS)
        except BaseException:
            pinned.drop_materialized()
            raise

    def contrast_stats(self, metric: Any) -> Any:
        refuse(
            OPERATION_UNAVAILABLE,
            constructor=type(self).__name__,
            requested="switchback contrast statistics",
            offered=(),
            route=(
                "run the from_definitions experiment with its configured reader; "
                "warehouse switchback contrasts are supported"
            ),
            request=metric.name,
        )

    def planning_baseline(self, metric: Any) -> Any:
        return self.contrast_stats(metric)
