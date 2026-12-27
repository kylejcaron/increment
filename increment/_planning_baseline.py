"""Planning baselines for arm experiments: a power-solver Baseline derived
from a pilot's own control arm and declared design.

The analyzed population is the one the solvers read ``Baseline.mean``/``var``
as: under a declared trigger that is the triggered population, with
``trigger_rate`` its observed share of the assigned control arm; otherwise the
assigned population at the default rate. Outcome moments and score correlation
use that analyzed population; recruitment metadata retains assigned membership.
A metric that leaves out units without a value (``missing="skip"``, an average
per event) has moments of the others alone, and ``observed_rate`` is their share:

- mean/var from the control arm's moments (a ratio metric's linearized
  moments; a quantile metric's control-arm values instead). Under a declared
  cluster they come from the control arm's per-unit rows, since a clustered
  source's moments are cluster totals. Every moment variance is raised to
  its 80% one-sided chi-square upper bound on control units - 1 degrees of
  freedom, or contributing control clusters - 1 under a cluster; a quantile
  baseline is not bounded, since its solvers re-read the pilot values;
- ``cuped_rho`` from the runtime's own CUPED fit over the pilot's arms,
  evaluated on the control arm, when the metric's decision method is CUPED;
- ``compliance`` from the source's design-level uptake state under an
  encouragement;
- ``cluster_icc``/``cluster_size_cv`` from contributing control clusters,
  with ICC measured on the analyzed score (a ratio's linearized score);
- ``avg_cluster_size`` from assigned control units per randomized cluster,
  and ``cluster_participation`` from contributing versus assigned clusters.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

from increment._analysis_config import select_metrics
from increment._evidence_types import (
    ComplianceRequest,
    CountsRequest,
    MomentsRequest,
    UnitRowsRequest,
)
from increment._trigger_integrity import validate_trigger_fires_in_every_arm
from increment.compatibility import Unsupported, refuse_unsupported
from increment.errors import (
    PACKAGE_FRAMES,
    CapabilityError,
    IncrementWarning,
    RefusalSpec,
    WarningSpec,
    raiser,
    refusals,
    warn,
)
from increment.readouts._evidence import (
    acquire_custom_triggered_population,
    load_compliance,
    load_counts,
    load_eligible_units,
    load_moments,
    load_unit_rows,
)
from increment.sources import require_operation

if TYPE_CHECKING:
    import numpy as np

    from increment.estimation.armstats import ArmStats
    from increment.power import Baseline
    from increment.semantics.design import Encouragement
    from increment.semantics.models import Metric, QuantileMetric
    from increment.sources import _BuiltinMomentSource


_REFUSALS = refusals(
    CapabilityError,
    {
        "analysis.planning_baseline.quantile_source_unavailable": "metric {metric!r} has no per-unit control-arm values on this source; quantile planning baselines need from_definitions, from_unit_day_artifact, or from_unit_summary",
        "analysis.planning_baseline.quantile_insufficient_data": "metric {metric!r}: fewer than 2 control-arm values on this source; a quantile planning baseline needs at least 2 observations",
        "analysis.planning_baseline.design_unavailable": "metric {metric!r}: no declared design on this source; planning_baseline needs a control group",
        "analysis.planning_baseline.covariate_source_unavailable": "metric {metric!r} declares CUPED but this source's moments do not carry the covariate",
        "analysis.planning_baseline.cuped_no_residual_variance": "metric {metric!r}: its CUPED covariate explains all of the control arm's variance, which usually means the covariate repeats the outcome; declare a pre-period covariate, or plan without CUPED",
        "analysis.planning_baseline.cluster_icc_not_estimable": "cluster ICC is not estimable from the control arm's {control_clusters} cluster(s) over {control_units} units; needs at least 2 clusters, and not exactly one unit per cluster; pass cluster_icc explicitly to Baseline instead",
        "analysis.planning_baseline.trigger_membership_unavailable": RefusalSpec(
            "analysis.planning_baseline.trigger_membership_unavailable",
            CapabilityError,
            template="metric {metric!r}: clustered triggered planning needs assigned and contributing cluster memberships to derive participation; republish source evidence with assigned and triggered counts",
            keys=frozenset({"control_group", "assigned_clusters", "analyzed_clusters", "route"}),
        ),
        "analysis.planning_baseline.ambiguous_compliance": RefusalSpec(
            "analysis.planning_baseline.ambiguous_compliance",
            CapabilityError,
            template="the pilot's treatment arms give different sample uptake contrasts against control {control_group!r} ({candidates!r}), so a scalar compliance would depend on which arm is used; restrict the source to control and the one treatment arm the plan targets",
            keys=frozenset({"control_group", "candidates"}),
        ),
        "analysis.planning_baseline.trigger_population_inconsistent": RefusalSpec(
            "analysis.planning_baseline.trigger_population_inconsistent",
            CapabilityError,
            template="metric {metric!r}: assigned/analyzed cluster memberships imply analyzed mean size {derived_mean}, but analyzed rows report {observed_mean}; retain both memberships from the same pilot",
            keys=frozenset(
                {
                    "assigned_units",
                    "assigned_clusters",
                    "analyzed_clusters",
                    "trigger_rate",
                    "route",
                }
            ),
        ),
        "analysis.planning_baseline.trigger_metric_population_unavailable": RefusalSpec(
            "analysis.planning_baseline.trigger_metric_population_unavailable",
            CapabilityError,
            template="metric {metric!r}: this source supplies outcomes for {observed_units} of {eligible_units} trigger-eligible control units; {route}",
            keys=frozenset({"control_group", "trigger", "route"}),
        ),
        "analysis.planning_baseline.trigger_evidence_unavailable": RefusalSpec(
            "analysis.planning_baseline.trigger_evidence_unavailable",
            CapabilityError,
            lambda *, metric, trigger, missing: (
                f"metric {metric!r}: the experiment declares trigger {trigger!r}, but this "
                f"source carries no {' or '.join(missing)} evidence, so neither the triggered "
                "population's moments nor its trigger rate can be read. Republish the unit-day "
                f"artifact with TriggerPopulationRequest(trigger_name={trigger!r}) and "
                "AssignmentCountsRequest(populations=('assigned', 'triggered')), or plan from "
                "an experiment built by from_definitions"
            ),
        ),
    },
)
_raise = raiser(_REFUSALS)

_OBSERVED_RATE_UNKNOWN = WarningSpec(
    "analysis.planning_baseline.observed_rate_unknown",
    IncrementWarning,
    lambda *, metric, observed_units, assigned_units: (
        f"metric {metric!r}: "
        + (
            f"{observed_units} control units have a value and this source does not count the others"
            if assigned_units is None
            else f"{observed_units} of {assigned_units} control units have a value and this source "
            "does not tell whether the others lack one or only have an unfinished window"
        )
        + ". Sizes planned from this baseline count units with a value, not assigned units: plan "
        "from the pilot's own rows or definitions, or set the share of assigned units that will "
        "have a value with "
        "Baseline.model_validate({**baseline.model_dump(), 'observed_rate': <share>})"
    ),
)


# Source operations the triggered population needs, and the artifact
# extension that supplies each.
_TRIGGER_EVIDENCE = (
    ("triggered_source", "trigger_population"),
    ("triggered_counts", "assignment_counts"),
)


def planning_baseline(
    source: _BuiltinMomentSource,
    metric: str,
    *,
    trigger: str | None,
    trigger_rates: Callable[[], dict[str, float]],
) -> Baseline:
    """The Baseline for *metric* from *source*'s control arm.

    Mean, conversion, retention and ratio variances are at the pilot's 80%
    one-sided chi-square upper bound (``df / chi2.isf(0.80, df)`` times the
    control arm's ddof=1 variance), with ``df`` control units - 1, or
    contributing control clusters - 1 under a declared cluster. A quantile
    baseline carries the pilot values and is not bounded.

    *trigger* is the experiment's declared trigger (``None`` when it declares
    none); *trigger_rates* reads the source's observed per-arm trigger rates
    and is called only under a declared trigger.
    """
    context = source.context
    spec = select_metrics(
        cast("Sequence[Metric]", context.metrics), [metric], caller="planning_baseline"
    )[0]
    design = context.design
    if design is None:
        _raise("analysis.planning_baseline.design_unavailable", metric=metric)
    control_group = design.control_group
    if trigger is not None:
        triggered_population = acquire_custom_triggered_population(
            source, trigger=trigger, control_group=control_group, metric=spec
        )
        if triggered_population is not None:
            population_scope, trigger_rate = triggered_population
            with population_scope as population_source:
                return _baseline_from_population(
                    source,
                    population_source,
                    spec=spec,
                    control_group=control_group,
                    trigger=trigger,
                    population="triggered",
                    trigger_rate=trigger_rate,
                )
    population_source, population, trigger_rate = _analyzed_population(
        source, metric=metric, control_group=control_group, trigger=trigger, rates=trigger_rates
    )
    return _baseline_from_population(
        source,
        population_source,
        spec=spec,
        control_group=control_group,
        trigger=trigger,
        population=population,
        trigger_rate=trigger_rate,
    )


def _baseline_from_population(
    source: Any,
    population_source: Any,
    *,
    spec: Metric,
    control_group: str,
    trigger: str | None,
    population: Literal["assigned", "triggered"],
    trigger_rate: float,
) -> Baseline:
    context = source.context
    design = context.design
    if design is None:
        _raise("analysis.planning_baseline.design_unavailable", metric=spec.name)
    if spec.type == "quantile":
        quantile = _quantile_baseline(population_source, spec, control_group, population=population)
        return _with_trigger_rate(quantile, trigger_rate)
    if context.cluster is not None:
        baseline = _clustered_baseline(
            population_source, spec, control_group, trigger=trigger, population=population
        )
        if trigger is not None:
            baseline = _with_cluster_participation(
                source,
                population_source,
                baseline,
                metric=spec.name,
                control_group=control_group,
                trigger_rate=trigger_rate,
            )
    else:
        config = next(c for c in context.configs if c.metric.name == spec.name)
        wants_cuped = config.decision_method.variance_reduction == "cuped"
        baseline = _unit_baseline(
            population_source, spec, control_group, wants_cuped=wants_cuped, population=population
        )
    if design.mechanism == "encouragement":
        compliance = _compliance(population_source, design, population=population)
        baseline = baseline.model_copy(update={"compliance": compliance})
    return type(baseline).model_validate(_with_trigger_rate(baseline, trigger_rate).model_dump())


def _with_cluster_participation(
    assigned: _BuiltinMomentSource,
    analyzed: _BuiltinMomentSource,
    baseline: Baseline,
    *,
    metric: str,
    control_group: str,
    trigger_rate: float,
) -> Baseline:
    """Attach assigned recruitment moments and represented-cluster evidence."""
    from increment.power.core import _CLUSTER_MEAN_ROUNDOFF, _analyzed_cluster_mean

    assigned_clusters: int | None = None
    analyzed_clusters: int | None = None
    try:
        unit_request = CountsRequest(kind="unit", population="assigned")
        assigned_units = load_counts(assigned, unit_request).counts[control_group]
        assigned_cluster_request = CountsRequest(kind="cluster", population="assigned")
        assigned_clusters = load_counts(assigned, assigned_cluster_request).counts[control_group]
        analyzed_cluster_request = CountsRequest(kind="cluster", population="triggered")
        analyzed_clusters = load_counts(analyzed, analyzed_cluster_request).counts[control_group]
    except (AttributeError, CapabilityError, KeyError):
        _raise(
            "analysis.planning_baseline.trigger_membership_unavailable",
            metric=metric,
            control_group=control_group,
            assigned_clusters=assigned_clusters,
            analyzed_clusters=analyzed_clusters,
            route="retain assigned and triggered unit/cluster counts in the source or artifact",
        )
    if assigned_clusters <= 0 or analyzed_clusters <= 0:
        _raise(
            "analysis.planning_baseline.trigger_membership_unavailable",
            metric=metric,
            control_group=control_group,
            assigned_clusters=assigned_clusters,
            analyzed_clusters=analyzed_clusters,
            route="supply a pilot with assigned and contributing clusters",
        )
    participation = analyzed_clusters / assigned_clusters
    assigned_mean = assigned_units / assigned_clusters
    derived_mean = _analyzed_cluster_mean(assigned_mean, trigger_rate, participation)
    roundoff = _CLUSTER_MEAN_ROUNDOFF * max(derived_mean, baseline.avg_cluster_size)
    if not math.isfinite(derived_mean) or abs(derived_mean - baseline.avg_cluster_size) > roundoff:
        _raise(
            "analysis.planning_baseline.trigger_population_inconsistent",
            metric=metric,
            derived_mean=derived_mean,
            observed_mean=baseline.avg_cluster_size,
            assigned_units=assigned_units,
            assigned_clusters=assigned_clusters,
            analyzed_clusters=analyzed_clusters,
            trigger_rate=trigger_rate,
            route="retain assigned and analyzed memberships from the same pilot",
        )
    return baseline.model_copy(
        update={
            "avg_cluster_size": assigned_mean,
            "cluster_participation": participation,
            "trigger_rate": trigger_rate,
        }
    )


def _with_trigger_rate(baseline: Baseline, trigger_rate: float) -> Baseline:
    if trigger_rate == 1.0:
        return baseline
    return baseline.model_copy(update={"trigger_rate": trigger_rate})


def _with_observed_rate(
    baseline: Baseline,
    source: _BuiltinMomentSource,
    spec: Metric,
    control_group: str,
    *,
    population: Literal["assigned", "triggered"],
    observed: int,
) -> Baseline:
    """*baseline* with the share that control's *observed* units are of those that could
    have a value; unchanged, with a warning, where the source does not tell."""
    eligible = load_eligible_units(source, spec, control_group, population=population)
    units = eligible.units
    if eligible.windows_over:
        if units is None or units == observed:
            return baseline
        update = {"observed_rate": observed / units}
        if eligible.clusters is not None:
            contributing = round(observed / baseline.avg_cluster_size)
            update |= {
                "avg_cluster_size": units / eligible.clusters,
                "cluster_participation": contributing / eligible.clusters,
            }
        return baseline.model_copy(update=update)
    skips = source.context.metric_missingness.get(spec.name) == "skip"
    if skips if units is None else observed < units:
        warn(
            _OBSERVED_RATE_UNKNOWN,
            skip_file_prefixes=PACKAGE_FRAMES,
            context={
                "metric": spec.name,
                "observed_units": observed,
                "assigned_units": units,
            },
        )
    return baseline


def _analyzed_population(
    source: _BuiltinMomentSource,
    *,
    metric: str,
    control_group: str,
    trigger: str | None,
    rates: Callable[[], dict[str, float]],
) -> tuple[_BuiltinMomentSource, Literal["assigned", "triggered"], float]:
    """Return the pinned population source and control arm's trigger rate."""
    if trigger is None:
        return source, "assigned", 1.0
    missing = tuple(
        extension
        for operation, extension in _TRIGGER_EVIDENCE
        if operation not in cast(Any, source).evidence.operations
    )
    if missing:
        _raise(
            "analysis.planning_baseline.trigger_evidence_unavailable",
            metric=metric,
            trigger=trigger,
            missing=missing,
        )
    observed = rates()
    validate_trigger_fires_in_every_arm(observed, trigger)
    triggered = cast(Any, require_operation(source, "triggered_source")).triggered_source()
    return triggered, "triggered", observed[control_group]


def _quantile_baseline(
    source: _BuiltinMomentSource,
    spec: QuantileMetric,
    control_group: str,
    *,
    population: Literal["assigned", "triggered"],
) -> Baseline:
    """The pilot's real per-unit control-arm values, or a SOURCE refusal
    when the source cannot supply them. No variance bound applies: the
    solvers re-read these values at each candidate size, not ``var``."""
    import narwhals as nw

    from increment.power.core import QuantileBaseline

    if (cluster := source.context.cluster) is not None:
        refuse_unsupported(
            Unsupported("arm.metric.quantile_cluster"),
            metric=spec.name,
            metric_type=spec.type,
            cluster=cluster,
        )
    try:
        request = UnitRowsRequest(metric=spec, population=population)
        rows = load_unit_rows(source, request)
    except CapabilityError as exc:
        if exc.code != "evidence.unit_rows_unavailable":
            raise
        _raise("analysis.planning_baseline.quantile_source_unavailable", metric=spec.name)
    frame = nw.from_native(rows, eager_only=True)
    control_values = frame.filter(nw.col("group_id") == control_group)["y"].to_numpy()
    if control_values.size < 2:
        _raise("analysis.planning_baseline.quantile_insufficient_data", metric=spec.name)
    return _with_observed_rate(
        QuantileBaseline.from_control_values(spec, control_values),
        source,
        spec,
        control_group,
        population=population,
        observed=control_values.size,
    )


def _unit_baseline(
    source: _BuiltinMomentSource,
    spec: Metric,
    control_group: str,
    *,
    wants_cuped: bool,
    population: Literal["assigned", "triggered"],
) -> Baseline:
    """mean/var (and ``cuped_rho``) from the control arm's unit-grain moments,
    the variance at the pilot bound on ``n - 1`` degrees of freedom."""
    from increment.estimation.armstats import SummaryStats
    from increment.estimation.engine import _df_to_arms
    from increment.power import Baseline

    request = MomentsRequest(metric=spec, include_covariate=wants_cuped, population=population)
    rows = cast("list[Mapping[str, Any]]", load_moments(source, request))
    arms = _df_to_arms(rows)
    control = next(a for a in arms if a.group_id == control_group)
    if wants_cuped and control.ref_x is None:
        _raise("analysis.planning_baseline.covariate_source_unavailable", metric=spec.name)
    if spec.type == "ratio":
        baseline = _ratio_baseline(control)
    else:
        baseline = Baseline.from_summary(
            SummaryStats(n=control.n, mean=control.mean_y(), var=control.var_y()),
            metric_type=cast(
                "Literal['mean', 'conversion', 'retention', 'ratio', 'quantile']",
                "mean" if spec.type in ("total", "active") else spec.type,
            ),
        )
    baseline = _with_observed_rate(
        baseline, source, spec, control_group, population=population, observed=control.n
    )
    if not wants_cuped:
        return baseline
    rho = _cuped_rho(arms, control, ratio=spec.type == "ratio", metric=spec.name)
    return baseline.model_copy(update={"cuped_rho": rho})


def _ratio_baseline(control: ArmStats) -> Baseline:
    """The control arm's linearized ratio Baseline, its variance at the pilot
    bound on ``n - 1`` degrees of freedom."""
    from increment.power import Baseline
    from increment.power.core import _pilot_variance_bound

    baseline = Baseline.from_ratio(
        mean_num=control.mean_y(),
        mean_den=control.mean_den(),
        var_num=control.var_y(),
        var_den=control.var_den(),
        cov_num_den=control.cov_yden(),
    )
    return baseline.model_copy(update={"var": _pilot_variance_bound(baseline.var, control.n - 1)})


def _cuped_rho(arms: list[ArmStats], control: ArmStats, *, ratio: bool, metric: str) -> float:
    """``sqrt(1 - adjusted/raw)`` for the control arm's variance under the
    runtime's own CUPED fit over the pilot's arms: exactly ``|corr(Y, X)|``
    when both arms share one slope. A fit that would not reduce the control
    arm's variance plans no reduction, since ``cuped_rho`` cannot express an
    increase. A covariate that reproduces the outcome up to scale drives the
    adjusted variance to (floating-point) zero rather than exactly negative,
    so this refuses whenever the adjusted variance is within
    ``variance_slack`` of zero relative to the terms that cancel in it -- the same
    magnitude-relative rounding tolerance ``clamp_negative_variance`` uses
    for a centered sum of squares -- not only when it rounds below zero."""
    from increment.estimation.armstats import variance_slack
    from increment.estimation.cuped import fit_cuped, fit_ratio_cuped
    from increment.power.core import ratio_linearized_variance

    if ratio:
        adjusted = fit_ratio_cuped(arms).at_fitted_slopes(control)
        adjusted_var = ratio_linearized_variance(
            control.mean_y(),
            control.mean_den(),
            adjusted.var_num,
            adjusted.var_den,
            adjusted.cov_num_den,
        )
        raw_var = ratio_linearized_variance(
            control.mean_y(),
            control.mean_den(),
            control.var_y(),
            control.var_den(),
            control.cov_yden(),
        )
        # Rounding scales with the terms that cancel, not with their small difference.
        r = control.mean_y() / control.mean_den()
        magnitude = (
            control.var_y() + r * r * control.var_den() + 2.0 * abs(r * control.cov_yden())
        ) / control.mean_den() ** 2
    else:
        fit = fit_cuped(arms)
        adjusted_var = fit.residual_var(control, fit.theta)
        raw_var = magnitude = control.var_y()
    if adjusted_var <= variance_slack(magnitude, control.n):
        _raise("analysis.planning_baseline.cuped_no_residual_variance", metric=metric)
    return math.sqrt(max(0.0, 1.0 - adjusted_var / raw_var))


def _clustered_baseline(
    source: _BuiltinMomentSource,
    spec: Metric,
    control_group: str,
    *,
    trigger: str | None,
    population: Literal["assigned", "triggered"],
) -> Baseline:
    """Per-unit mean/var and the design-effect fields from the control arm's
    per-unit rows: a clustered source's moments are cluster totals, not units.
    The variance is at the pilot bound on contributing control clusters - 1
    degrees of freedom."""
    import narwhals as nw
    import numpy as np

    from increment.power import Baseline
    from increment.power.core import _pilot_variance_bound

    request = UnitRowsRequest(metric=spec, population=population)
    frame = nw.from_native(load_unit_rows(source, request), eager_only=True)
    rows = frame.filter(nw.col("group_id") == control_group)
    if trigger is not None:
        count_request = CountsRequest(kind="unit", population="triggered")
        eligible_units = load_counts(source, count_request).counts[control_group]
        if len(rows) != eligible_units:
            _raise(
                "analysis.planning_baseline.trigger_metric_population_unavailable",
                metric=spec.name,
                control_group=control_group,
                trigger=trigger,
                eligible_units=eligible_units,
                observed_units=len(rows),
                route=(
                    "complete unfinished metric windows; for structurally undefined outcomes, "
                    "choose a metric defined for every trigger-eligible unit"
                ),
            )
    with_observed_rate = partial(
        _with_observed_rate,
        source=source,
        spec=spec,
        control_group=control_group,
        population=population,
        observed=len(rows),
    )
    y = rows["y"].to_numpy()
    clusters = rows["cluster_id"].to_numpy()
    if spec.type == "ratio":
        den = rows["y_den"].to_numpy()
        cov = np.cov(y, den, ddof=1)
        baseline = Baseline.from_ratio(
            mean_num=float(y.mean()),
            mean_den=float(den.mean()),
            var_num=float(cov[0, 0]),
            var_den=float(cov[1, 1]),
            cov_num_den=float(cov[0, 1]),
        )
        # The ICC of the linearized score y - R*y_den, whose variance from_ratio carries.
        fields, n_clusters = _one_way_cluster_design(y - baseline.mean * den, clusters)
        var = _pilot_variance_bound(baseline.var, n_clusters - 1)
        return with_observed_rate(baseline.model_copy(update={"var": var, **fields}))
    fields, n_clusters = _one_way_cluster_design(y, clusters)
    baseline = Baseline(
        mean=float(y.mean()),
        var=_pilot_variance_bound(float(y.var(ddof=1)), n_clusters - 1),
        metric_type=cast(
            "Literal['mean', 'conversion', 'retention', 'ratio', 'quantile']",
            "mean" if spec.type in ("total", "active") else spec.type,
        ),
    )
    return with_observed_rate(baseline.model_copy(update=fields))


def _compliance(
    source: _BuiltinMomentSource,
    design: Encouragement,
    *,
    population: Literal["assigned", "triggered"],
) -> float:
    """Read the pilot's scalar compliance from the design-level uptake state.

    Each treatment arm's uptake rate, compared as an exact rational over its
    retained total and unit count, must give the same contrast against the
    control. When the treatment arms' contrasts differ, the scalar compliance
    depends on which arm is used, so the pilot refuses instead of selecting one.
    """
    request = ComplianceRequest(design=design, population=population)
    summary = load_compliance(source, request)
    arms = {arm.group_id: arm for arm in summary.arms}
    control_arm = arms.pop(design.control_group)
    control_rate = Fraction(control_arm.uptake_total) / control_arm.n_units
    stages = {
        group: Fraction(arm.uptake_total) / arm.n_units - control_rate
        for group, arm in arms.items()
    }
    if len(set(stages.values())) > 1:
        ordered = sorted(
            arms.values(),
            key=lambda arm: (stages[arm.group_id], arm.n_units, arm.uptake_total, arm.group_id),
        )
        _raise(
            "analysis.planning_baseline.ambiguous_compliance",
            control_group=design.control_group,
            candidates=[
                {
                    "group_id": arm.group_id,
                    "n_units": arm.n_units,
                    "uptake_total": arm.uptake_total,
                    "contrast": float(stages[arm.group_id]),
                }
                for arm in ordered
            ],
        )
    treatment = next(iter(arms.values()))
    return (
        treatment.uptake_total / treatment.n_units - control_arm.uptake_total / control_arm.n_units
    )


def _one_way_cluster_design(
    values: np.ndarray, cluster_ids: np.ndarray
) -> tuple[dict[str, float], int]:
    """Mean cluster size, Fisher's one-way random-effects ICC with the
    unequal-group-size n0 correction, and the coefficient of variation of
    cluster sizes, from one per-cluster grouping, with the number of clusters."""
    import numpy as np

    unique, inverse, counts = np.unique(cluster_ids, return_inverse=True, return_counts=True)
    k = unique.size
    n_total = values.size
    if k < 2 or n_total <= k:
        _raise(
            "analysis.planning_baseline.cluster_icc_not_estimable",
            control_clusters=k,
            control_units=n_total,
        )
    grand_mean = values.mean()
    cluster_means = np.bincount(inverse, weights=values, minlength=k) / counts
    ssb = float(np.sum(counts * (cluster_means - grand_mean) ** 2))
    ssw = float(np.sum((values - cluster_means[inverse]) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (n_total - k)
    n0 = (n_total - np.sum(counts**2) / n_total) / (k - 1)
    icc = 0.0 if msb <= msw else (msb - msw) / (msb + (n0 - 1) * msw)
    fields = {
        "avg_cluster_size": n_total / k,
        "cluster_icc": max(0.0, min(icc, 0.999)),
        "cluster_size_cv": float(counts.std(ddof=0) / counts.mean()),
    }
    return fields, k


__all__ = ["planning_baseline"]
