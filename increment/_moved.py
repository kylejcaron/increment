"""What took the place of the names and the files of 0.1. `import increment` does not load it: the
first name does that is not there, or the first file. docs/moving.md has every public name.
"""

from collections.abc import Mapping

from increment.errors import refuse

PAGE = "https://github.com/kylejcaron/increment/blob/main/docs/moving.md"
STAY = 'pip install "increment<0.2"'

# What to write now -> the names of 0.1, below `increment.`, that it stands for.
_INSTEAD = {
    "incr.analyze(df, arm=, control=, unit=, metrics=), one call": (
        "from_frame run Experiment ExperimentReader SourceReference frame"
    ),
    "trend='daily', trend='cumulative' or by= in incr.analyze": "View",
    "incr.warehouse.load(path, con), or incr.Exposures in Python": (
        "from_definitions load_definitions Definitions ExperimentDefinition semantics"
    ),
    "exposures.units(spec) of an incr.Exposures, written where you like": (
        "from_unit_day_artifact artifacts"
    ),
    "incr.Summary.from_stats(stats, metrics=)": "from_moments EvidenceProvider evidence",
    "incr.analyze(df, design=<an incr.switchback.Schedule>)": "from_switchback_frame",
    "incr.switchback.draw": "draw_switchback_schedule",
    "incr.switchback.Schedule": "SwitchbackObservationSchedule",
    "incr.mean('<column>'), or incr.conversion, incr.ratio, incr.quantile": "MetricSpec",
    "covariate= on the metric, such as incr.mean('y', covariate='x')": (
        "Method MethodSpec CupedCovariate CupedCovariateBinding"
    ),
    "cap= and floor= on the metric, such as incr.mean('y', cap=500)": "Winsorization winsor",
    "role=, margin_lift= and margin_diff= on the metric; fdr= in incr.analyze": (
        "AnalysisPlan ExperimentMetric MultiplicitySpec"
    ),
    "design=incr.Randomized(...), incr.Observational(...) or incr.Encouragement(...)": "Design",
    "incr.Encouragement(uptake=, uptake_days=, exclusion='<why>')": (
        "UptakeSpec ExclusionRestriction"
    ),
    "incr.Observational(adjust=, min_overlap=, max_imbalance=)": "AdjustmentSet IdentificationGate",
    "sequential=incr.Sequential(method='exact') or method='asymptotic'": "InferenceSpec sequential_source sequential_state",
    "incr.Result, what incr.analyze gives; print(result)": "RunResult render",
    "incr.Spec(...), which refuses what cannot run": "Runnable runnable",
    "nothing: there is no such warning": "UnverifiedWarehouseWarning errors.UnverifiedWarehouseWarning",
    "the functions incr.sample_size, incr.power and incr.mde, with an incr.Baseline": "power",
    "incr.sample_size(<an incr.Baseline>, lift=)": "power.required_sample_size",
    "incr.power(<an incr.Baseline>, lift=, n_total=)": "power.achieved_power",
    "incr.mde(<an incr.Baseline>, n_total=)": "power.minimum_detectable_effect",
    "incr.Baseline to plan with, incr.bayes for priors, incr.switchback, incr.targeting, "
    "incr.heterogeneity, incr.sitewide, incr.logged_policy, incr.custom": "estimators",
    "incr.health.check, incr.Baseline.from_data, or incr.summarize(...).save(path)": "workflows",
    "the columns of a row of incr.analyze(...).rows: row.lift, row.lift_lower, row.finding": (
        "results"
    ),
    "incr.warehouse.sql(exposures, spec), exposures.units(spec)": "query",
    "nothing: no call takes a digest": "digest",
    "nothing: the generators are not in the package": "simulate",
    "incr.targeting.fit(...)": "cate",
    "missing= and covariate_missing= on the metric": "impute",
    "incr.analyze and the calls beside it; this file was never public": (
        "absorption breakout builders comparisons compatibility decide decision decision_wire "
        "declarations estimation experimental kernel readouts reporting result_envelope sources "
        "summaries"
    ),
    "print(result), result.to_frame()": (
        "tables.readout_table tables.estimates_to_readout tables.contrast_results_to_readout"
    ),
    "nothing: one group-by on the events table": "tables.trend_table",
    "incr.Store('<a folder>')": (
        "store store.ParquetResultsStore store.ResultsStore store.RunHandle store.HistorySelector"
    ),
    "incr.Store(con, schema=)": "store.WarehouseResultsStore",
    "a row of incr.Store(...).runs()": "store.Run",
    "decided= and decided_by= in incr.Store(...).save": (
        "store.DecisionLog store.DecisionEvent store.DecisionReference"
    ),
    "incr.InvalidArgument": "errors.InvalidRequestError",
    "incr.Unsupported": "errors.CapabilityError errors.UnsupportedRequestError",
    "incr.InvalidDefinition": "errors.DefinitionError",
    "incr.InvalidData": "errors.IdentificationError",
    "incr.InvalidData or incr.StaleArtifact": "errors.WireFormatError",
    "incr.IncrementError, with .code and .route": "errors.CodedError errors.unwrap_coded",
    "result.notes": (
        "errors.IncrementWarning errors.IncrementRuntimeWarning errors.IncrementDeprecationWarning"
    ),
    "incr.assignment.compile(config).assign(...)": (
        "assignment.compile_allocation assignment.AllocationEvaluator assignment.Decision"
    ),
    "incr.assignment.compile(config).holdout('<holdout>', '<user>')": "assignment.Membership",
    "incr.dashboard.show(data, spec, by=)": (
        "dashboard.prepare_dashboard dashboard.render_dashboard dashboard.DashboardConfig "
        "dashboard.DashboardSnapshot dashboard.MIDNIGHT"
    ),
    "incr.dashboard.html(data, spec, path=)": "dashboard.dashboard_html",
    "incr.overlap.analyze or incr.overlap.scan": (
        "overlap.analyze_overlap overlap.prepare_interactions overlap.InteractionHistory "
        "overlap.InteractionTable"
    ),
    "incr.overlap.simulate": "overlap.simulate_overlap",
}
NOW = {f"increment.{name}": now for now, names in _INSTEAD.items() for name in names.split()}

# Modules that kept their name, with names in 0.1 that are not all listed above.
_IN_PART = (
    *("assignment", "dashboard", "errors", "logged_policy"),
    *("overlap", "plan", "store", "switchback", "tables"),
)

# The keywords that a class of 0.1 took and the one of the same name does not -> why, and what to
# write in the same call, "" where nothing is.
_CONTROL = ("the control is named in incr.analyze(..., control='<arm>')", "")
_SCHEME = ("it is scheme= now", "scheme={!r}")
_CLASS = ("the class says it", "")
KEYWORDS: dict[str, dict[str, tuple[str, str]]] = {
    "Randomized": {
        "control_group": _CONTROL,
        "allocation_scheme": _SCHEME,
        "mechanism": _CLASS,
    },
    "Encouragement": {
        "control_group": _CONTROL,
        "allocation_scheme": _SCHEME,
        "exclusion_restriction": (
            "it is exclusion= now",
            "exclusion='<why it works only through uptake>'",
        ),
        "mechanism": _CLASS,
    },
    "Observational": {
        "control_group": _CONTROL,
        "adjustment": ("it is adjust= and missing= now", "adjust=['<column>']"),
        "gate": ("it is min_overlap=, trim= and max_imbalance= now", ""),
        "mechanism": _CLASS,
    },
    "Metric": dict.fromkeys(
        (
            "type fact filters aggregation window_days winsorization threshold_days quantile "
            "numerator denominator entity description preferred_direction margin margin_abs "
            "rollout_cost"
        ).split(),
        ("a metric is made by the function of its kind", ""),
    ),
}

# What a file of 0.1 holds and no other: a run, totals, the rows of a result, a look, an experiment.
_MARKS = (
    b"increment.run_manifest",
    b"increment.moments_format",
    b'"increment.readout"',
    b'"prefix_id"',
    b'"source_refs"',
)


def told(name: str) -> str | None:
    """What to write in place of a name of 0.1; None for any other. A name of `_IN_PART` that is not
    listed here may be one of 0.1, and gets the page.
    """
    if name not in NOW:
        module, _, own = name.removeprefix("increment.").partition(".")
        if module not in _IN_PART or not own or own.startswith("_"):
            return None
        there = f"module 'increment.{module}' has no attribute {own!r}"
        return f"{there}; if this is a name of 0.1: {PAGE}"
    lines = (
        f"{name} was in increment 0.1 and is gone",
        f"  now:   {NOW[name]}",
        "         (after import increment as incr)",
        f"  all:   {PAGE}",
        f"  stay:  {STAY}",
    )
    return "\n".join(lines)


def refuse_keywords(name: str, given: Mapping[str, object]) -> None:
    """Refuse the keywords of 0.1 given to a class that kept its name, if there are any."""
    old = {word: KEYWORDS[name][word] for word in given if word in KEYWORDS[name]}
    if not old:
        return
    first, change = next(iter(old)), [new.format(given[word]) for word, (_, new) in old.items()]
    route = f"{', '.join(filter(None, change))} without {' and '.join(f'{word}=' for word in old)}"
    if name == "Metric":
        route = (
            "incr.mean('<column>'), or incr.conversion, incr.ratio, incr.quantile, incr.retention"
        )
    reasons = dict.fromkeys(reason for reason, _ in old.values())
    why = "; ".join(
        f"{', '.join(word for word, (own, _) in old.items() if own == reason)}: {reason}"
        for reason in reasons
    )
    refuse(
        "invalid_option",
        field=first,
        value=given[first],
        route=route.strip(),
        reason=f"increment 0.1 took it in {name}, and this release does not",
        details={"now": why, "all": PAGE, "stay": STAY},
    )


def is_old(written: str | bytes) -> bool:
    """Whether 0.1 saved this file."""
    written = written.encode() if isinstance(written, str) else written
    return any(mark in written for mark in _MARKS)
