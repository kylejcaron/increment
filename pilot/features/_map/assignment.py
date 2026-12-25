"""Where every file under increment/ goes, and which runs exercise each unit.

Every .py file under increment/ is named exactly once in ASSIGN (a directory
entry ending in "/" covers the files in it not named elsewhere). `place`
refuses a file that is unassigned or assigned twice.
"""

import sys
from collections.abc import Iterable

# bucket -> files (relative to increment/). "u:" unit, "s:" shared machinery, "o:" other.
ASSIGN: dict[str, str] = {
    # ---------------------------------------------------------------- units
    "u:plain": """
        estimation/engine.py estimation/armstats.py estimation/variance.py estimation/inference.py
        estimation/_fixed_horizon.py estimation/_student_t.py estimation/_tails.py
        impute.py summaries.py
    """,
    "u:conversion-exact": """
        estimation/binomial_rr.py estimation/conversion_route.py estimation/conversion_delta.py
        estimation/_binomial_support.py estimation/risk_difference.py _bernoulli_moments.py
        _finite_sample_refusals.py power/_binomial.py
    """,
    "u:quantile": "estimation/quantile.py",
    "u:segments": """
        breakout/__init__.py breakout/estimates.py _breakout_readouts.py readouts/_breakout.py
    """,
    "u:days": """
        _day_axis.py _day_axis_labels.py _lift_options.py readouts/_daily.py readouts/_asof.py
        _frame_panel.py _window.py query/_native_day_source.py query/_day_offsets.py
    """,
    "u:custom-comparisons": "comparisons.py readouts/_comparisons.py",
    "u:cuped": """
        estimation/cuped/ _cuped_evidence.py query/_cuped_cells.py query/_cuped_qr.py query/cuped.py
    """,
    "u:winsor": """
        winsor.py _winsor_rank.py _winsor_errors.py estimation/winsor.py
        estimation/_winsor_bootstrap.py estimation/_winsor_influence.py
        estimation/_winsor_permutation.py estimation/_rank_bands.py
    """,
    "u:sequential": """
        sequential_state.py sequential_source.py semantics/sequential.py semantics/rational.py
        estimation/sequential.py estimation/sequential_result.py estimation/sequential_runtime.py
        estimation/_sequential_inversion.py estimation/_sequential_likelihood.py
        estimation/asymptotic_mean.py estimation/asymptotic_joint.py estimation/_certified.py
        readouts/_sequential_scope.py readouts/_line3.py _sequential_readouts.py
        _source_sequential.py _frame_sequential.py query/sequential_capture.py
        _predeclared_adjustment.py
        power/sequential.py power/_sequential_certificate.py power/_sequential_inverse.py
    """,
    "u:decisions": """
        decision.py decision_wire.py plan.py decide/ estimation/decision_types.py
        estimation/family.py estimation/multiplicity.py _multiplicity.py
        readouts/_multiplicity_scope.py estimation/_fcr_reinterval.py
        estimation/exploratory_family.py _exploratory.py _policy_alpha.py _plan_compatibility.py
        store/decision_log.py
    """,
    "u:bayes": """
        estimation/priors.py estimation/_relative_conjugate.py estimation/_relative_posterior.py
        _posterior_projection.py
    """,
    "u:planning": """
        power/__init__.py power/core.py power/curve.py power/_noncentral_t.py power/_search.py
        power/_shared.py power/_validation.py _planning_baseline.py
    """,
    "u:switchback": """
        switchback.py _frame_switchback_calendar.py _frame_switchback_metrics.py
        _frame_switchback_observations.py _frame_switchback_schedule.py _switchback_draw.py
        _switchback_metric_admission.py _switchback_procedures.py _switchback_refusals.py
        _switchback_small_design.py estimation/contrast.py estimation/contrast_results.py
        estimation/switchback_metrics.py estimation/switchback_windows.py
        readouts/_contrast_scope.py _study.py semantics/assignment.py _unit_cycle.py
        _unit_cycle_references.py semantics/unit_cycle.py _assignment_ledger_contract.py
        _frame_ledger.py query/switchback_source.py query/_switchback_calendar.py query/ledger.py
        query/_assignment_identity.py
    """,
    "u:switchback-planning": """
        power/switchback.py power/switchback_planning.py power/switchback_profile_search.py
        power/switchback_profiles.py power/switchback_schedule.py power/switchback_windows.py
        power/_switchback_guards.py power/_planning_rule.py power/unit_cycle.py
    """,
    "u:encouragement": "estimation/encouragement.py readouts/_encouragement.py",
    "u:observational": """
        estimation/_adjust/ estimation/adjust.py estimation/crossfit.py estimation/confounding.py
        readouts/_observational.py
    """,
    "u:logged-policy": "logged_policy/",
    "u:assignment": "assignment/ estimation/_bandit_weights.py",
    "u:heterogeneity": """
        breakout/heterogeneity.py breakout/rollout.py estimation/meta.py estimation/rollout.py
        power/pairwise.py
    """,
    "u:cate-targeting": """
        cate.py estimation/cate.py estimation/targeting.py estimation/_score_design.py
        estimation/_deployment.py
    """,
    "u:sitewide": "_sitewide.py estimation/sitewide.py",
    "u:overlap": """
        overlap.py _frame_overlap.py _overlap_evidence.py _overlap_moments.py _overlap_refusals.py
        _overlap_sdk.py _interaction_binding.py _interaction_capture.py _interaction_types.py
        semantics/overlap.py semantics/interaction_scan.py semantics/interaction_history.py
        estimation/overlap.py estimation/interaction_scan.py power/overlap.py query/overlap.py
        query/interaction_history.py assignment/_archive.py dashboard/_interaction_html.py
    """,
    "u:srm-health": """
        estimation/diagnostics.py estimation/health.py _health.py readouts/_srm.py
        _source_diagnostics.py estimation/assignment_integrity.py _trigger_integrity.py
    """,
    "u:specification": "kernel/experiment.py kernel/resolver.py kernel/schema.py _runnability.py",
    "u:warehouse": """
        query/ semantics/loader.py semantics/shared.py _warehouse_namespace.py _compile_gaps.py
        _fact_resolution_refusals.py
    """,
    "u:metric-trends": "reporting.py query/calendar.py",
    "u:artifacts": """
        query/artifact_contract.py query/artifact_digest.py query/artifact_extensions.py
        query/artifact_ports.py query/artifact_publish.py query/artifact_reader.py
        query/_artifact_float.py semantics/artifact.py artifacts/ digest/ _artifact_identity.py
    """,
    "u:store": "store/",
    "u:dashboard": "dashboard/ _dashboard_capture.py query/_native_dashboard.py",
    "u:absorption": "absorption.py estimation/absorption.py",
    "u:simulate": "simulate/",
    # ---------------------------------------------------- shared machinery
    "s:run engine": """
        _run.py _execute.py _run_spines.py _analysis_config.py _readout_request.py
        _evidence_dispatch.py estimators/registry.py
        kernel/__init__.py kernel/context.py kernel/contracts.py kernel/ports.py
        readouts/
    """,
    "s:result shapes and frames": """
        estimation/results.py estimation/readout_types.py estimation/_result_types.py
        estimation/advisory.py breakout/projection.py _labels.py results.py
    """,
    "s:rendering": "tables.py _readout_html.py _display.py _interpretation.py",
    "s:error catalogue": """
        errors.py _evidence_refusals.py _assignment_refusals.py estimation/_readout_refusals.py
        kernel/program_refusals.py
    """,
    "s:declarations and validation": """
        declarations.py semantics/__init__.py semantics/models.py semantics/design.py
        _metric_specs.py compatibility.py estimation/arm_contract.py _frame_validation.py
        _literals.py _immutable.py _optional.py
    """,
    "s:readers": """
        builders.py _binding.py frame.py _frame_moments.py sources.py evidence.py
        _evidence_loaders.py _evidence_scopes.py _evidence_types.py _source_admission.py
        _source_identity.py _source_operations.py _source_types.py _source_workflows.py
        workflows.py
    """,
    "s:saved formats and identity hashes": """
        result_envelope.py _moment_plan.py _canonical.py _identity.py
    """,
    "s:public facades": "__init__.py estimation/__init__.py estimators/__init__.py",
    # ---------------------------------------------------------------- other
    "o:persistent holdout comparison (not exported; reached only from tests)": """
        _holdout_exposure.py _holdout_look.py _holdout_records.py _holdout_roster.py
        power/holdout.py
    """,
    "o:documentation tooling (compatibility page generator support)": "_compatibility_inspector.py",
    "o:empty namespace": "experimental/__init__.py",
}

# The runs that exercise each unit on its own: its guide's examples, its
# reference page, its example script, or a probe written for it under probes/.
# "name:first" means only the first example of that page.
RUNS: dict[str, list[str]] = {
    "plain": ["guide-quickstart", "guide-reading-results", "doc-README"],
    "conversion-exact": ["probe-conversion_exact", "guide-power-analysis-noskip:first"],
    "quantile": ["guide-quantile-metrics"],
    "segments": ["probe-segments"],
    "days": ["probe-days"],
    "custom-comparisons": ["guide-custom-comparisons"],
    "cuped": ["guide-cuped", "guide-cupac", "ref-variance-reduction", "ex-cuped"],
    "winsor": ["probe-winsor"],
    "sequential": [
        "guide-sequential-inference",
        "ref-sequential-contracts",
        "guide-power-analysis",
    ],
    "decisions": ["guide-multiplicity", "ref-family-inference"],
    "bayes": ["guide-priors-and-decisions", "ref-bayesian-results"],
    "planning": ["guide-power-analysis", "ref-planning-methods", "ex-power"],
    "switchback": ["guide-switchback"],
    "switchback-planning": ["guide-switchback"],
    "encouragement": ["guide-encouragement"],
    "observational": ["guide-observational", "ex-observational"],
    "logged-policy": ["guide-logged-policy"],
    "assignment": ["ex-assignment-server", "guide-bandit-weights"],
    "heterogeneity": ["guide-heterogeneity-and-rollout"],
    "cate-targeting": ["ex-hte"],
    "sitewide": ["ref-sitewide-calculation"],
    "overlap": ["ex-overlap", "ex-overlap_power", "ref-overlap-warehouse"],
    "srm-health": ["guide-srm-diagnostics"],
    "specification": ["guide-experiment-specifications"],
    "warehouse": ["guide-data-model", "ref-warehouse-definitions"],
    "metric-trends": ["probe-metric_trends"],
    "artifacts": ["ref-artifacts-and-replay"],
    "store": ["guide-experiment-specifications"],
    "dashboard": ["guide-dashboard", "ref-dashboard-output"],
    "absorption": ["probe-absorption"],
    "simulate": ["probe-simulate"],
}


def place(files: Iterable[str]) -> dict[str, str]:
    """Bucket of each file (paths start with "increment/"), or exit on a gap or a clash."""
    known = set(files)
    exact: dict[str, str] = {}
    prefixes: list[tuple[str, str]] = []
    for bucket, spec in ASSIGN.items():
        for token in spec.split():
            if token.endswith("/"):
                prefixes.append((token, bucket))
                continue
            path = "increment/" + token
            if path not in known:
                sys.exit(f"named file does not exist: {token}")
            if path in exact:
                sys.exit(f"file named twice: {token} ({exact[path]} and {bucket})")
            exact[path] = bucket
    owner: dict[str, str] = {}
    for path in sorted(known):
        if path in exact:
            owner[path] = exact[path]
            continue
        rel = path[len("increment/") :]
        hits = sorted(
            ((p, b) for p, b in prefixes if rel.startswith(p)), key=lambda pb: -len(pb[0])
        )
        if not hits:
            sys.exit(f"unassigned file: {rel}")
        if len(hits) > 1 and len(hits[0][0]) == len(hits[1][0]):
            sys.exit(f"file covered by two directory entries: {rel}")
        owner[path] = hits[0][1]
    return owner
