"""Stable refusal registry for readout requests.

Owned below the readout facade so estimators and the request validator share
one spec object per code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, NoReturn

from increment.errors import (
    PERCENTILE_WINSOR_SPEC,
    CapabilityError,
    InvalidRequestError,
    RefusalSpec,
    UnsupportedRequestError,
    refusals,
    refuse,
)


def _quantile_subject(metric: str | None) -> str:
    return "a quantile metric" if metric is None else f"quantile metric {metric!r}"


def _with_route(message: str, route: str | None) -> str:
    return message if route is None else f"{message}; {route}"


# A segment contrast needs a Normal reference for each segment's variance, and a
# finite-sample confidence set encodes none. Breakout's segment_contrast and the
# planning solvers raise this one shared spec.
SEGMENT_CONTRAST_REFERENCE_FIXED_HORIZON = RefusalSpec(
    "breakout.segment_contrast_reference_fixed_horizon",
    InvalidRequestError,
    lambda *, dimension_value, dof, inference, reference_kind, reference_df, planning=False: (
        "Planning a segment comparison: conversion_inference='finite_sample' gives a segment "
        "contrast no Normal variance to compare at any size; plan with the default "
        "conversion_inference='auto' and a design whose segment cells are dense"
        if planning
        else f"segment_contrast: dimension_value={dimension_value!r} has "
        f"dof={dof!r}, inference={inference!r}, "
        f"reference_kind={reference_kind!r}, reference_df={reference_df!r}; "
        + (
            "a finite-sample confidence set does not encode the Normal "
            "variance this contrast requires. A segment whose success and "
            "failure counts are all dense takes the delta-method route under the "
            "default conversion_inference='auto' and can be contrasted; this one "
            "took the finite-sample route (sparse counts, or "
            "conversion_inference='finite_sample'). "
            "Re-run run_breakout with a fixed-horizon Normal-reference method "
            "(for example, CUPED with valid covariate moments) before calling "
            "segment_contrast."
            if reference_kind == "binomial"
            else "a sequential width is a boundary crossing, not a critical value "
            "times a standard error, so no variance can be recovered from it. "
            "Re-run run_breakout without `inference` before calling "
            "segment_contrast."
            if inference != "fixed"
            else "a t sampling reference (cluster-robust or Welch) cuts its "
            "endpoints at t quantiles, so recovering the variance from lb/ub "
            "would inflate it by the t/z ratio; this contrast reads "
            "lift.log_mean/lift.log_se instead, and this row carries neither a "
            "log_mean nor a positive log_se. Re-run run_breakout so they are "
            "persisted, or exclude this segment."
        )
    ),
)

# The table is deliberately small: it owns stable identifiers and exception
# modality, while axis validators decide when a condition applies.  Renderers
# are functions rather than a global condition matrix.
_REFUSALS: dict[str, RefusalSpec] = refusals(
    InvalidRequestError,
    {
        "readout.design.required": "{view}() requires a source with a declared design; this source was constructed without one (design=None). Pass design= at construction (or control=/control_group= to derive Randomized).",
        "readout.metric.percentile_winsorization": PERCENTILE_WINSOR_SPEC,
        # The code predates its shared home: day-axis callers catch it by name.
        "breakout.retention.unbounded": RefusalSpec(
            "breakout.retention.unbounded",
            InvalidRequestError,
            template="{fn_name}: retention metric(s) {names!r} declare an unbounded band, so their outcome never completes; on this view every value would be a lower bound on itself, biased hardest for the least-observed units. {remedy}",
            keys=frozenset({"supported_view"}),
        ),
        "breakout.retention.completion": RefusalSpec(
            "breakout.retention.completion",
            InvalidRequestError,
            template="{fn_name}: completed_windows_only=True is contradictory for retention metric(s) {names!r}; their bands are open on the right, so no unit's window ever completes and the gate would admit nothing. Drop completed_windows_only to get the cumulative monitoring series, or declare threshold_days: [a, b] to bound the band.",
        ),
        "readout.assignment.estimands": RefusalSpec(
            "readout.assignment.estimands",
            InvalidRequestError,
            lambda *, estimands, mechanism: (
                f"estimands={list(estimands)} requires an encouragement design; "
                f"this design ({mechanism}) identifies only itt; declare "
                "design: {mechanism: encouragement, uptake: {fact: ...}} on the "
                "experiment to unlock compliance; LATE additionally requires an "
                "exclusion_restriction declaration (see docs/guides/encouragement.md)"
            ),
        ),
        "readout.estimands.unknown": RefusalSpec(
            "readout.estimands.unknown",
            InvalidRequestError,
            lambda *, unknown, supported: (
                f"unknown estimand(s) {sorted(unknown)}; supported: {supported}. "
                "As-treated / per-protocol comparisons are deliberately not offered."
            ),
        ),
        "readout.randomized.value_scale": RefusalSpec(
            "readout.randomized.value_scale",
            UnsupportedRequestError,
            template="value_scale= is an observational-only reporting selector; the randomized path already reports the absolute axis on every row, and a row whose relative scale is undefined (a non-positive arm mean) is decided on that additive axis automatically.",
        ),
        "readout.margin.breakout": RefusalSpec(
            "readout.margin.breakout",
            UnsupportedRequestError,
            template="metric(s) {names} declare a margin on an encouragement or multi-covariate linear-CUPED breakout; a shifted segment construction is not implemented for these variants. Use the whole-window run() guardrail read, or a supported randomized scalar segment method.",
        ),
        "readout.value_scale.unknown_metric": RefusalSpec(
            "readout.value_scale.unknown_metric",
            InvalidRequestError,
            lambda *, unknown, selected: (
                "value_scale= names metrics this source does not report on this call: "
                f"{sorted(unknown)!r} (selected: {sorted(selected)!r}); refusing rather "
                "than silently dropping the request"
            ),
        ),
        "readout.metric.quantile_breakout": RefusalSpec(
            "readout.metric.quantile_breakout",
            CapabilityError,
            lambda *, metric, route=None, **_: _with_route(
                f"{_quantile_subject(metric)}: breakout dimensions are not supported; "
                "quantiles do not decompose over segment moments",
                route,
            ),
        ),
        "readout.metric.quantile_alternative": RefusalSpec(
            "readout.metric.quantile_alternative",
            UnsupportedRequestError,
            lambda *, metric, route=None, **_: _with_route(
                f"{_quantile_subject(metric)}: one-sided alternative is not supported "
                "for quantile metrics",
                route,
            ),
        ),
        "readout.observational.prior": "mixture priors are only supported on the relative (log-RR) lift scale served by infer_lift/estimate_lift",
        "readout.observational.quantile": RefusalSpec(
            "readout.observational.quantile",
            UnsupportedRequestError,
            template="quantile metric {metric!r} has no observational estimator: the distribution-free order-statistic interval assumes independently randomized arms, so a confounded contrast would be reported as a causal quantile lift. Run a quantile metric under a randomized design",
        ),
        "readout.value_scale.invalid": "value_scale[{metric!r}]={value_scale!r} must be 'relative' or 'absolute'",
        "readout.value_scale.null": "value_scale='absolute' cannot combine with a non-zero or absolute null for metric {metric!r}",
        "readout.adjustment.absolute_unadjusted": "Method(name='unadjusted') cannot honor value_scale='absolute': the unadjusted moments path already reports the absolute pair alongside relative lift, and its rows are confounded",
        "readout.encouragement.margin": RefusalSpec(
            "readout.encouragement.margin",
            UnsupportedRequestError,
            template="metric(s) {names} declare a non-inferiority margin (Metric.margin/margin_abs, or a plan-bound ExperimentMetric.margin), which applies to the ITT row under an encouragement design; this request excludes 'itt', so nothing would apply it; add 'itt' to estimands",
        ),
        "readout.encouragement.outcome_required": RefusalSpec(
            "readout.encouragement.outcome_required",
            InvalidRequestError,
            template="estimands={estimands!r} with no outcome metric selected: an encouragement run that requests itt or late with compliance reads outcomes, so the result would be empty; select an outcome metric, or request estimands=('compliance',) alone for the uptake contrast",
            keys=frozenset({"available_estimands"}),
        ),
        "readout.run.segment_unsupported": RefusalSpec(
            "readout.run.segment_unsupported",
            UnsupportedRequestError,
            template="metric {metric!r}: run(by=...) is not supported; the whole-window lift-cell estimator indexes rows by (metric, arm) only, so multiple segments would silently overwrite one another and the result type carries no segment identity; use breakout() or a View.breakout(...) view of run() for a per-segment split instead",
        ),
        "readout.arms.no_treatment": RefusalSpec(
            "readout.arms.no_treatment",
            InvalidRequestError,
            lambda *, control_group, observed_arms: (
                f"no treatment arm to compare against control {control_group!r}: the "
                f"loaded moments carry only {sorted(observed_arms)!r}. A lift readout "
                "needs at least one non-control arm; use increment.workflows.srm to "
                "monitor a treatment-free prefix."
            ),
        ),
        "readout.arms.none_enrolled": RefusalSpec(
            "readout.arms.none_enrolled",
            InvalidRequestError,
            lambda *, control_group, counts: (
                f"no unit is enrolled in any arm (control {control_group!r}; units by arm: "
                f"{dict(counts)!r}), so there is nothing to compare. Check what selects the "
                "enrolled units: the experiment key and exposure filters, the start and end "
                "dates, or the rows passed in."
            ),
        ),
        "readout.asof.segment_unsupported": RefusalSpec(
            "readout.asof.segment_unsupported",
            UnsupportedRequestError,
            lambda *, by: (
                f"asof_lift(by={list(by)}) is not supported; the as-of series result "
                "type (LiftEstimate) carries no segment identity, so every segment's rows "
                "for a date collapse into one bucket and are estimated against the wrong "
                "segment's control; use a View.asof("
                "segment=BreakoutIdentity(property, None)) view of run() for a "
                "per-segment as-of split instead"
            ),
        ),
        "readout.asof.cluster": RefusalSpec(
            "readout.asof.cluster",
            CapabilityError,
            template="asof_lift() is not supported with a declared cluster ('{cluster}'): the day-axis views have no cluster-robust variance and would silently report unit-grain uncertainty; cluster-robust inference is total-grain only (run()/srm())",
        ),
        "readout.request.readoutrequest_requires_one_resolved": "ReadoutRequest requires one resolved metric configuration per selected metric",
    },
)

READOUT_REFUSALS: Mapping[str, RefusalSpec] = MappingProxyType(_REFUSALS)

# Raised by result rows and checked by readout collections: one spec object for both.
LEGACY_SAMPLING_UNRECONSTRUCTIBLE = refusals(
    InvalidRequestError,
    {
        "readout.legacy.sampling_unreconstructible": "Legacy sampling cannot be reconstructed for {cell_key}: {missing_fields}; {remedy}",
    },
)["readout.legacy.sampling_unreconstructible"]


def refuse_legacy_sampling(row: Any) -> NoReturn:
    """Refuse a prior-bound row whose prior-free sampling reference was not persisted."""
    refuse(
        LEGACY_SAMPLING_UNRECONSTRUCTIBLE,
        cell_key={
            "metric": row.metric,
            "group_id": row.group_id,
            "method": row.method,
            "estimand": row.estimand,
        },
        missing_fields=("prior_free_reference_kind", "prior_free_reference_df"),
        remedy="recompute_from_source",
    )


def refuse_observational_quantile(
    metric: object, *, authenticate: Callable[[Any], Any] | None = None
) -> NoReturn:
    """Refuse observational quantiles, authenticating first when requested."""
    if authenticate is not None:
        authenticate(metric)
    refuse(READOUT_REFUSALS["readout.observational.quantile"], metric=getattr(metric, "name", None))


def refuse_percentile_winsorization(
    view: str, names: Sequence[str] = (), route: str | None = None
) -> NoReturn:
    """Refuse percentile-winsorized inference outside the supported scope.

    ``route`` replaces the default fixed-horizon guidance when the caller can
    name a different route forward.
    """
    extra = {} if route is None else {"route": route}
    refuse(
        READOUT_REFUSALS["readout.metric.percentile_winsorization"],
        view=view,
        names=tuple(names),
        **extra,
    )
