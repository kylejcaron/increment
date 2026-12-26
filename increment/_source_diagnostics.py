"""Source-bound integrity, health and planning-baseline reads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, cast

from increment._analysis_config import select_metrics
from increment._binding import SourceBinding, binding_for
from increment._evidence_loaders import build_triggered_srm_provider, load_assignment_diagnostic
from increment._evidence_refusals import INVALID_POPULATION
from increment._health import SrmObservations, check_health, srm_observation_key
from increment._optional import require_warehouse
from increment._planning_baseline import planning_baseline as _arm_planning_baseline
from increment._source_admission import _require_analysis_operation, _require_arm_binding
from increment.errors import CapabilityError, RefusalSpec, refuse
from increment.evidence import evidence_provider
from increment.readouts._evidence import (
    baseline_trigger,
    load_allocation_history,
    load_trigger_rates,
    load_unit_counts,
)
from increment.readouts._srm import srm as _assigned_srm
from increment.readouts._srm import triggered_srm

if TYPE_CHECKING:
    import pyarrow as pa

    from increment._binding import ExperimentReader
    from increment.decision import ContrastContext, ContrastSource
    from increment.estimation.diagnostics import NotApplicable, SRMResult
    from increment.estimation.health import ExperimentHealth
    from increment.kernel.experiment import Experiment
    from increment.power import Baseline
    from increment.power.switchback import SwitchbackBaseline
    from increment.power.switchback_profiles import (
        SwitchbackConversionBaseline,
        SwitchbackTrajectoryBaseline,
    )
    from increment.power.switchback_windows import (
        SwitchbackWindowBaseline,
    )
    from increment.sources import _BuiltinMomentSource
    from increment.switchback import SwitchbackAssignmentDiagnostic

_SWITCHBACK_ONLY = RefusalSpec(
    "facade.analysis.switchback_only",
    CapabilityError,
    template="{method}() is only available for switchback evidence.",
)


def unit_counts(experiment: Experiment, reader: ExperimentReader) -> dict[str, int]:
    """Return enrolled unit counts by canonical group label.

    Excluded unassigned units appear under ``"(unassigned)"``. Sources
    without total-grain count evidence refuse with a coded capability error.
    """
    return _unit_counts_binding(binding_for(experiment, reader))


def _unit_counts_binding(binding: SourceBinding) -> dict[str, int]:
    return dict(load_unit_counts(binding.source).counts)


def srm(
    experiment: Experiment,
    reader: ExperimentReader,
    *,
    expected: dict[str, float] | None = None,
    alpha: float = 0.001,
    inference: Literal["always_valid", "fixed"] = "always_valid",
    population: Literal["assigned", "triggered"] = "assigned",
) -> SRMResult | NotApplicable:
    """Check assigned or triggered counts against a declared allocation.

    The default is an anytime-valid check for cumulative prefixes under a
    known allocation with constant conditional arm probabilities; pass
    ``inference="fixed"`` for one predeclared Pearson look. On a clustered
    experiment, the chi-square runs over distinct cluster counts per arm.
    SRM never assumes equal shares or infers its null from observed counts.
    An unavailable population or a missing target allocation refuses with a
    coded error; declare ``Randomized(control_group=..., allocation={...},
    allocation_scheme=...)`` to check the design allocation.

    Parameters
    ----------
    experiment : Experiment
        Experiment declaration the reader was built for.
    reader : ExperimentReader
        Reader returned with the experiment by its builder.
    expected : dict[str, float] | None
        Target allocation for this call; otherwise the design's ``allocation``.
    alpha : float
        Lifetime significance threshold (default 0.001).
    inference : Literal["always_valid", "fixed"]
        Evidence controlling ``is_srm``. Default ``"always_valid"``.
    population : Literal["assigned", "triggered"]
        ``"assigned"`` (default) checks enrolled counts.
        ``"triggered"`` narrows to the declared trigger population first.

    Returns
    -------
    SRMResult | NotApplicable
        Observational designs return :class:`NotApplicable`, since they
        have no target allocation to test against.
    """
    return _srm_binding(
        binding_for(experiment, reader),
        expected=expected,
        alpha=alpha,
        inference=inference,
        population=population,
    )


def _srm_binding(
    binding: SourceBinding,
    *,
    expected: dict[str, float] | None = None,
    alpha: float = 0.001,
    inference: Literal["always_valid", "fixed"] = "always_valid",
    population: Literal["assigned", "triggered"] = "assigned",
    observations: SrmObservations | None = None,
) -> SRMResult | NotApplicable:
    _require_arm_binding(binding, "srm")
    if population not in ("assigned", "triggered"):
        refuse(INVALID_POPULATION, population=population)
    try:
        if population == "triggered":
            source = _require_analysis_operation(
                binding.source,
                "triggered_counts",
                message=(
                    "srm(population='triggered') needs an experiment built by "
                    "from_definitions; a frame, warehouse or moments experiment "
                    "retains no raw event stream to narrow to a triggered population."
                ),
            )
            result = triggered_srm(
                build_triggered_srm_provider(source, evidence_provider),
                design=binding.design,
                expected=expected,
                alpha=alpha,
                inference=inference,
            )
        else:
            result = _assigned_srm(
                binding.source, expected=expected, alpha=alpha, inference=inference
            )
    except CapabilityError as refusal:
        if observations is not None:
            observations[srm_observation_key(population, expected, alpha, inference)] = (
                None,
                (refusal.code, dict(refusal.context), str(refusal)),
            )
        raise
    if observations is not None:
        observations[srm_observation_key(population, expected, alpha, inference)] = (
            result,
            None,
        )
    return result


def trigger_rates(experiment: Experiment, reader: ExperimentReader) -> dict[str, float]:
    """Observed triggered share per arm.

    Feed a pooled estimate (e.g. the mean of these per-arm rates) into
    ``Baseline(..., trigger_rate=...)``, then ``required_sample_size(...)``,
    to plan a follow-up at the right size.
    """
    require_warehouse("trigger_rates")
    return _trigger_rates_binding(binding_for(experiment, reader))


def _trigger_rates_binding(binding: SourceBinding) -> dict[str, float]:
    return dict(load_trigger_rates(binding.source))


def allocation_history(
    experiment: Experiment,
    reader: ExperimentReader,
    *,
    population: Literal["assigned", "triggered"] = "assigned",
) -> pa.Table:
    """Daily and cumulative enrollment history for one named population.

    Columns are ``experiment_id``, ``ds`` (the declared day boundary),
    ``group_id``, ``n_daily``, ``n_cumulative`` and ``analysis_population``.
    Assigned histories use first-exposure dates; triggered histories use
    first eligible trigger dates and count only trigger-eligible units.
    Counts are independent of metric maturity.

    Sources without raw enrollment events and clustered experiments refuse
    this unit-grain timeline with a coded capability error.
    """
    return _allocation_history_binding(binding_for(experiment, reader), population=population)


def _allocation_history_binding(
    binding: SourceBinding, *, population: Literal["assigned", "triggered"] = "assigned"
) -> pa.Table:
    return load_allocation_history(binding.source, population=population)


def health_check(
    experiment: Experiment,
    reader: ExperimentReader,
    *,
    expected_allocation: Mapping[str, float] | None = None,
) -> ExperimentHealth:
    """Report assignment balance, trigger evidence and declared trigger assumptions.

    Every check reads one source snapshot; the report carries that snapshot's
    fingerprint and cutoff. A check the source cannot answer is unavailable
    with its refusal code, and a check the design does not call for is not
    applicable; neither is a pass. A non-rejected allocation check does not
    prove valid assignment, and balanced trigger rates do not establish the
    declared trigger assumptions.

    Parameters
    ----------
    experiment : Experiment
        Experiment declaration the reader was built for.
    reader : ExperimentReader
        Reader returned with the experiment by its builder.
    expected_allocation : Mapping[str, float] | None
        Target arm shares for the allocation checks when the design declares none.

    Returns
    -------
    ExperimentHealth
        Every check in stable order, with the source fingerprint and cutoff.
    """
    return _health_check_binding(
        binding_for(experiment, reader), expected_allocation=expected_allocation
    )


def _health_check_binding(
    binding: SourceBinding,
    *,
    expected_allocation: Mapping[str, float] | None = None,
    observations: SrmObservations | None = None,
) -> ExperimentHealth:
    expected = None if expected_allocation is None else dict(expected_allocation)
    return check_health(
        binding,
        expected_allocation=expected_allocation,
        srm=lambda target, population: _srm_binding(
            target, expected=expected, population=population, observations=observations
        ),
        trigger_rates=_trigger_rates_binding,
        observations=observations,
    )


def assignment_diagnostic(
    experiment: Experiment, reader: ExperimentReader
) -> SwitchbackAssignmentDiagnostic:
    """Return switchback assignment integrity evidence."""
    return _assignment_diagnostic_binding(binding_for(experiment, reader))


def _assignment_diagnostic_binding(binding: SourceBinding) -> SwitchbackAssignmentDiagnostic:
    if binding.state.family != "contrast":
        refuse(_SWITCHBACK_ONLY, method="assignment_diagnostic")
    return load_assignment_diagnostic(binding.source)


def planning_baseline(
    experiment: Experiment, reader: ExperimentReader, metric: str
) -> (
    Baseline
    | SwitchbackBaseline
    | SwitchbackTrajectoryBaseline
    | SwitchbackConversionBaseline
    | SwitchbackWindowBaseline
):
    """The planning input a power solver needs, computed from this experiment's data.

    The experiment is a prior or pilot experiment (or an in-flight experiment's
    pre-treatment data), not the future test being planned. Without one, build
    a ``Baseline`` directly (``Baseline(mean=, var=)``,
    ``Baseline.from_proportion``, ``Baseline.from_absorption``,
    ``Baseline.from_ratio``).

    An arm experiment returns a :class:`~increment.power.Baseline` for
    ``required_sample_size``/``achieved_power``/``minimum_detectable_effect``.
    Outcome moments describe the analyzed population: under a declared trigger,
    the triggered population, with ``trigger_rate`` its observed share of the
    assigned control arm; with no trigger declared, the assigned population and
    ``trigger_rate=1.0``. From that population's control arm: mean/var (a ratio
    metric's linearized moments; a quantile metric returns a
    ``QuantileBaseline`` over its per-unit control values); cuped_rho, when the
    metric's decision method is CUPED, as the control arm's variance reduction
    under the runtime's own CUPED fit (CUPED among the sensitivity methods
    leaves it 0); compliance from the pilot's single treatment-control
    uptake contrast when the design is Encouragement, refusing with
    analysis.planning_baseline.ambiguous_compliance unless every treatment arm
    shows the same exact contrast; and cluster_icc/cluster_size_cv from
    contributing clusters, with ICC on the analyzed score. avg_cluster_size
    retains assigned units per randomized cluster; cluster_participation is the
    pilot fraction of assigned clusters contributing analyzed units.

    ``var`` is not the plain control-arm variance: it is raised to its 80%
    one-sided chi-square upper bound, ``df / chi2.isf(0.80, df)`` times the
    ddof=1 variance, so a small pilot plans conservatively. ``df`` is control
    units - 1, or contributing control clusters - 1 under a declared cluster.
    A quantile baseline is not bounded: its solvers re-read the pilot values at
    each candidate size. ``Baseline.model_validate_json(baseline.model_dump_json())``
    restores an arm baseline as the class it was, a quantile baseline included.

    A per-window coin-flip pilot returns a ``SwitchbackWindowBaseline`` for
    ``switchback_achieved_power``, ``switchback_minimum_detectable_effect`` and
    ``switchback_required_blocks_or_units``. Its SDs are 80% upper bounds on the
    pooled window spread.

    A several-arm window pilot returns a ``SwitchbackWindowBaseline`` with a value per
    treated arm; name the treated arm with ``arm=``.

    A paired switchback mean returns a ``SwitchbackBaseline`` for the moment-based
    solvers. A fixed-count mean returns whole pilot trajectories. A conversion
    metric returns retained-window control risk. Use ``switchback_profile_plan``
    for these last two designs; its power includes unavailable experiments.

    Refuses by source, naming which, where the source cannot supply what the
    metric type or declared design needs -- including a declared trigger whose
    evidence the source does not carry.
    """
    return _planning_baseline_binding(binding_for(experiment, reader), metric)


def _planning_baseline_binding(
    binding: SourceBinding, metric: str
) -> (
    Baseline
    | SwitchbackBaseline
    | SwitchbackTrajectoryBaseline
    | SwitchbackConversionBaseline
    | SwitchbackWindowBaseline
):
    source = binding.source
    if binding.state.family == "contrast":
        context = cast("ContrastContext", binding.context)
        spec = select_metrics(context.metrics, [metric], caller="planning_baseline")[0]
        return cast("ContrastSource", source).planning_baseline(spec)
    trigger = baseline_trigger(
        source,
        getattr(getattr(binding, "experiment", None), "trigger", None),
        getattr(binding.context, "trigger_name", None),
    )
    return _arm_planning_baseline(
        cast("_BuiltinMomentSource", source),
        metric,
        trigger=trigger,
        trigger_rates=lambda: _trigger_rates_binding(binding),
    )
