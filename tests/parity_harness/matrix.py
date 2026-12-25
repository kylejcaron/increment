"""The enumerated parity matrix: axes, cells, and the disposition of every cell.

``tests/test_parity_matrix.py`` runs every cell of the cross product

    metric x view x option x day_boundary x missing

through all six ingress constructors and checks the result against the
``Disposition`` that ``classify`` returns for it. This module is the single
machine-readable source of those dispositions; nothing else restates them, and
``tests/parity_harness/COVERAGE.md`` only counts them.

A cell's disposition is one ``Verdict`` per ingress and leg (a day-axis view has two legs,
the value series and the lift, that refuse independently): what it does (``Runs``,
``Refuses(code)`` or ``StructuralAbsence``), the status that explains it, a reason
and an authority independent of the refusal itself. The statuses are

``supported``            runs; a matched-arm ingress also agrees with every other running
                         matched-arm ingress within the runner's 1e-9 relative tolerance, while
                         ``from_switchback_panel`` (a different estimand) runs on its own
``source_limited``       the ingress cannot supply the input (``SOURCE:``)
``construction_limited`` the estimator or readout is not defined for the combination
                         (``CONSTRUCTION:``/``COMBINATION:``)
``not_expressible``      the axis value cannot be declared on that ingress; the outcome is
                         the declaration-time refusal, or, where the constructor has no
                         parameter or schema field for it, a coded model-field refusal
                         (no capability refusal code exists)
``unfinished``           supportable or unifiable but not implemented; carries a tracker
                         (``UNFINISHED(<ref>):``)
``unsound``              mathematically invalid; carries a derivation

The label in a reason is documentation; the runner does not enforce it. The cell's own
status is derived (see ``Disposition.status``).

Rules
-----
Per ingress an ordered ``Box`` tuple names the outcome of each (metric, view, option,
missing) region; the first matching box wins and no box matches only what runs. The order
is the order in which that ingress's validators look at a request, so an earlier box can
shadow a later one. ``day_boundary`` never selects a box: it moves day labels and window
days, never whether a request is accepted, and the executor runs both boundaries.

An ingress that runs while another refuses is valid only where the refuser is
``source_limited``/``not_expressible``/``construction_limited``/``unfinished`` with a
reason and an authority. Construction-limited refusals of one hazard must carry one code:
within a declaration surface (frame ``MetricSpec`` versus warehouse ``Definitions``), and
across every ingress for a request-stage refusal. ``check_disposition`` enforces both, so a
divergence is either explained as ``unfinished`` with a tracker or fails.

No I/O at import; builders live in ``matrix_cases``.
"""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Literal

from increment.errors import InvalidRequestError
from tests.capability_contracts import CONSTRUCTORS

INGRESSES = CONSTRUCTORS

BASE_METRICS = ("mean", "conversion", "ratio", "retention", "quantile", "total", "active")
METRICS = (*BASE_METRICS, *(f"windowed_{base}" for base in BASE_METRICS))
VIEWS = ("run", "breakout", "daily", "asof")
OPTIONS = (
    "none",
    "cuped",
    "winsor_fixed",
    "winsor_percentile",
    "cluster",
    "sequential",
    "observational",
    "ni_margin",
)
DAY_BOUNDARIES = ("utc", "fixed_offset")
MISSING = ("error", "zero", "skip", "impute")


def parity_matrix_scope() -> Literal["cover", "full"]:
    """The generated scope: the pull-request cells by default, every cell when
    ``INCREMENT_PARITY_MATRIX=full`` (the exhaustive gate and full local runs)."""
    scope = os.environ.get("INCREMENT_PARITY_MATRIX", "cover")
    if scope not in ("cover", "full"):
        raise ValueError("INCREMENT_PARITY_MATRIX must be 'cover' or 'full'")
    return scope


Status = Literal[
    "supported",
    "source_limited",
    "construction_limited",
    "not_expressible",
    "unfinished",
    "unsound",
]
Stage = Literal["declaration", "request"]

LINEAR_CUPED_INGRESSES = (
    "from_definitions",
    "from_unit_day_artifact",
    "from_unit_summary",
    "from_unit_panel",
)
LINEAR_CUPED_SOURCE_REFUSALS = {
    "from_switchback_panel": "source.frame.switchback.metric",
    "from_moments": "facade.analysis_config.cuped_linear_moments",
}
LINEAR_CUPED_DISPOSITIONS = {
    **dict.fromkeys(LINEAR_CUPED_INGRESSES, "supported"),
    **dict.fromkeys(LINEAR_CUPED_SOURCE_REFUSALS, "source_limited"),
}
LINEAR_CUPED_INTERACTIONS = {
    "scalar_cuped": ("supported", None),
    "ratio": ("supported", None),
    "clustering": ("unfinished", "estimation.engine.cuped_linear_cluster"),
    "sequential": ("unfinished", "estimation.engine.cuped_linear_sequential"),
    "winsorization": ("unfinished", "estimation.engine.cuped_linear_winsorization"),
    "breakouts": ("supported", None),
    "multiplicity_roles": ("supported", None),
    "triggered_population": ("supported", None),
}

# Dedicated T7 QR acceptance rows are outside the scalar-option cross product below.
QR_CUPED_ROWS = (
    "mixed-cuped-multicovariate-fixed-horizon",
    "categorical-cuped-moments-format-13",
)
QR_CUPED_INGRESSES = (
    "from_definitions",
    "from_unit_day_artifact",
    "from_unit_summary",
    "from_unit_panel",
    "from_switchback_panel",
    "from_moments",
)
QR_CUPED_SOURCE_REFUSALS = {
    "from_switchback_panel": "source.frame.switchback.metric",
}


@dataclass(frozen=True)
class SwitchbackVerdict:
    """One switchback route's measured outcome for one method interaction."""

    status: Status
    code: str | None
    reason: str
    evidence: str
    stage: Stage = "declaration"
    tracker: str | None = None

    def __post_init__(self) -> None:
        if (self.status == "supported") != (self.code is None):
            raise ValueError("a switchback verdict refuses exactly when it is not supported")
        if self.status == "unfinished" and not self.tracker:
            raise ValueError("an unfinished verdict needs a tracker")


@dataclass(frozen=True)
class SwitchbackInteraction:
    """A method interaction on ``from_definitions`` with a switchback design beside its
    ``from_switchback_panel`` peer: a matrix cell's switchback leg, or ``frame`` for an
    interaction outside the matrix axes. Both routes share the period-summary reducers."""

    label: str
    warehouse: SwitchbackVerdict
    frame_cell: str | None = None
    frame: SwitchbackVerdict | None = None

    def __post_init__(self) -> None:
        if (self.frame_cell is None) == (self.frame is None):
            raise ValueError("name the frame peer by exactly one of frame_cell and frame")


_WAREHOUSE_SWITCHBACK_TESTS = "tests/test_switchback_warehouse_declaration.py"
_SWITCHBACK_METRIC_TESTS = "tests/test_switchback_metric_inputs.py"
_WAREHOUSE_SWITCHBACK_REFUSALS = (
    f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_switchback_method_interactions_refuse"
)
# Backlog for warehouse switchback evidence beyond the default unadjusted contrast.
_T_WAREHOUSE_SWITCHBACK = "w4az"

_SEVERAL_ARMS_TERMS = (
    "each treatment arm is compared with control as its own two-arm design, with any number of "
    "arms, periods, units, cycles and primary metrics and at any alpha"
)
_ONE_TREATMENT_ORDER = (
    "an order with a single treated count or probability describes one treatment arm; several "
    "arms need a treated_periods count or a probability_treated value for each arm"
)

WAREHOUSE_SWITCHBACK_INTERACTIONS: Mapping[str, SwitchbackInteraction] = {
    "unadjusted": SwitchbackInteraction(
        "Mean, default Student-t reference",
        SwitchbackVerdict(
            "supported",
            None,
            "matches the dataframe route's point, interval, side and independent draws",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_switchback_parity_for_independent_and_fixed_count",
            "request",
        ),
        frame_cell="mean-run-none-utc-error",
    ),
    "ratio": SwitchbackInteraction(
        "Ratio",
        SwitchbackVerdict(
            "supported",
            None,
            "numerator and denominator period totals reduce jointly as on the dataframe route",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_ratio_matches_frame_fact_columns_and_missingness",
            "request",
        ),
        frame_cell="ratio-run-none-utc-error",
    ),
    "cuped": SwitchbackInteraction(
        "Forecast adjustment (CUPED)",
        SwitchbackVerdict(
            "supported",
            None,
            "one continuous covariate from the declared forecasts relation adjusts a mean as on the dataframe route; pre-period CUPED still refuses",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_forecast_adjusted_mean_matches_frame_route",
            "request",
        ),
        frame_cell="mean-run-cuped-utc-error",
    ),
    "cuped_without_forecasts": SwitchbackInteraction(
        "Forecast adjustment without a forecasts relation",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.metric",
            "a CUPED metric on a warehouse switchback needs a pre-assignment forecasts relation",
            _WAREHOUSE_SWITCHBACK_REFUSALS,
        ),
        frame=SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.metric",
            "a CUPED mean on a switchback frame needs a separate pre-assignment forecast table",
            f"{_SWITCHBACK_METRIC_TESTS}::test_only_complete_pre_assignment_measurements_can_adjust_a_mean",
        ),
    ),
    "clustering": SwitchbackInteraction(
        "Clustered assignment",
        SwitchbackVerdict(
            "construction_limited",
            "source.frame.switchback.assignment",
            "a switchback contrast's independent draw is the unit or unit-cycle order, so an "
            "arm-cluster declaration has no meaning",
            _WAREHOUSE_SWITCHBACK_REFUSALS,
        ),
        frame_cell="mean-run-cluster-utc-error",
    ),
    "sequential": SwitchbackInteraction(
        "Sequential inference",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "switchback contrasts support fixed inference only",
            _WAREHOUSE_SWITCHBACK_REFUSALS,
        ),
        frame_cell="mean-run-sequential-utc-error",
    ),
    "winsorization": SwitchbackInteraction(
        "Winsorization",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.metric",
            "switchback aggregation applies no winsorization",
            _WAREHOUSE_SWITCHBACK_REFUSALS,
        ),
        frame_cell="mean-run-winsor_fixed-utc-error",
    ),
    "breakouts": SwitchbackInteraction(
        "Breakouts",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "switchback contrast evidence has no breakout view",
            _WAREHOUSE_SWITCHBACK_REFUSALS,
        ),
        frame_cell="mean-breakout-none-utc-error",
    ),
    "multiplicity_roles": SwitchbackInteraction(
        "Several primary metrics",
        SwitchbackVerdict(
            "supported",
            None,
            "each metric keeps its own fixed-horizon decision and availability",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_missing_response_is_metric_local_against_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each metric keeps its own fixed-horizon decision and availability",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_missing_response_is_metric_local_against_frame_route",
            "request",
        ),
    ),
    "multiplicity_policy": SwitchbackInteraction(
        "Explicit multiplicity policy",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "a switchback contrast splits a primary's alpha across its arm comparisons, as a "
            "randomized experiment does, and supplies no plan-level family correction",
            _WAREHOUSE_SWITCHBACK_REFUSALS,
        ),
        frame=SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "a switchback contrast splits a primary's alpha across its arm comparisons, as a "
            "randomized experiment does, and supplies no plan-level family correction",
            "tests/test_readouts_switchback.py::test_switchback_plan_multiplicity_refusals_precede_frame_access",
        ),
    ),
    "contrast_references": SwitchbackInteraction(
        "Prospective variance-envelope reference",
        SwitchbackVerdict(
            "unfinished",
            "source.switchback.contrast_reference",
            "inference parity covers the default Student-t reference only; pass a consistent "
            "extract to from_switchback_frame with contrast_references",
            _WAREHOUSE_SWITCHBACK_REFUSALS,
            tracker=_T_WAREHOUSE_SWITCHBACK,
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "with an independent coin-flip order and one treatment arm, a declared envelope "
            "replaces the Student-t reference",
            "tests/test_frame_switchback.py::test_same_order_zero_sample_se_has_finite_envelope_inference",
            "request",
        ),
    ),
    "several_arms_t_reference": SwitchbackInteraction(
        "Several treatment arms, declared t-approximation reference",
        SwitchbackVerdict(
            "unfinished",
            "source.switchback.contrast_reference",
            "the default Student-t interval already applies to each pair on several arms, so "
            "omit contrast_references",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_references_refuse_every_arm_count",
            tracker=_T_WAREHOUSE_SWITCHBACK,
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "on each treatment arm a declared t-approximation applies per pair",
            "tests/test_switchback_multi_arm_pairs.py::test_declared_t_approximation_matches_omitted_on_several_arms",
            "request",
        ),
    ),
    "several_arms_variance_envelope": SwitchbackInteraction(
        "Several treatment arms, declared variance-envelope reference",
        SwitchbackVerdict(
            "construction_limited",
            "source.switchback.contrast_reference",
            "a declared variance envelope needs an independent coin-flip order with one "
            "treatment arm, so it refuses on several arms, as on every fixed-count design",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_references_refuse_every_arm_count",
        ),
        frame=SwitchbackVerdict(
            "construction_limited",
            "unit_cycle.reference_mismatch",
            "a declared variance envelope needs an independent coin-flip order with one "
            "treatment arm, so it refuses on several arms, as on every fixed-count design",
            "tests/test_switchback_multi_arm_pairs.py::test_variance_envelope_refuses_on_every_fixed_count_design",
            "declaration",
        ),
    ),
    "clock_time": SwitchbackInteraction(
        "Events placed by clock time",
        SwitchbackVerdict(
            "supported",
            None,
            "a declared calendar places timestamped events in steps as the dataframe route does",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_calendar_placement_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "a declared calendar places timestamped events and combines events in one step",
            "tests/test_frame_switchback.py::test_calendar_route_matches_the_integer_route_on_the_same_events",
            "request",
        ),
    ),
    "burnout": SwitchbackInteraction(
        "Discard at the end of each period",
        SwitchbackVerdict(
            "supported",
            None,
            "burn-out steps are validated and never retained",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_burnout_rows_match_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "burn-out steps are validated and never retained",
            "tests/test_switchback_observations.py::test_logged_responses_in_burnout_steps_are_accepted_and_never_retained",
            "request",
        ),
    ),
    "several_arms": SwitchbackInteraction(
        "Several treatment arms",
        SwitchbackVerdict(
            "supported",
            None,
            _SEVERAL_ARMS_TERMS,
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_multi_arm_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            _SEVERAL_ARMS_TERMS,
            "tests/test_switchback_multi_arm_pairs.py::test_several_arm_design_runs_on_the_same_terms_as_two_arms",
            "request",
        ),
    ),
    "several_arms_one_treatment_order": SwitchbackInteraction(
        "Several treatment arms, order without a count or probability per arm",
        SwitchbackVerdict(
            "not_expressible",
            "facade.study.switchback_study.identification_exactly_one",
            _ONE_TREATMENT_ORDER,
            _WAREHOUSE_SWITCHBACK_REFUSALS,
        ),
        frame=SwitchbackVerdict(
            "not_expressible",
            "source.frame.switchback.identification",
            _ONE_TREATMENT_ORDER,
            "tests/test_switchback_fixed_count.py::test_scalar_schedule_with_several_arms_refuses_on_the_frame_route",
        ),
    ),
    "several_arms_clock_time": SwitchbackInteraction(
        "Several treatment arms on a clock-time calendar",
        SwitchbackVerdict(
            "supported",
            None,
            "a calendar three-arm design matches the integer-column route on every pair",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_calendar_three_arm_matches_integer_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "a calendar three-arm frame with burnout matches the integer-column route",
            "tests/test_switchback_fixed_count.py::test_three_arm_calendar_frame_with_burnout_matches_integer_columns",
            "request",
        ),
    ),
    "several_arms_ratio": SwitchbackInteraction(
        "Several treatment arms, ratio metric",
        SwitchbackVerdict(
            "supported",
            None,
            "each treatment arm is compared with control as its own two-arm ratio design; "
            "a pair whose denominator is too variable keeps its point estimate only, "
            "with no interval or test",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_multi_arm_ratio_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each treatment arm is compared with control as its own two-arm ratio design; "
            "a pair whose denominator is too variable keeps its point estimate only, "
            "with no interval or test",
            "tests/test_switchback_multi_arm_pairs.py::test_ratio_pair_equals_two_arm_pair_frame",
            "request",
        ),
    ),
    "several_arms_forecast_adjusted": SwitchbackInteraction(
        "Several treatment arms, forecast-adjusted (CUPED) metric",
        SwitchbackVerdict(
            "supported",
            None,
            "each treatment arm is compared with control as its own two-arm "
            "forecast-adjusted design",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_warehouse_multi_arm_forecast_adjusted_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each treatment arm is compared with control as its own two-arm "
            "forecast-adjusted design",
            "tests/test_switchback_multi_arm_pairs.py::test_forecast_adjusted_pair_equals_two_arm_pair_frame",
            "request",
        ),
    ),
}

_WINDOW_LAW_FRAME_TESTS = "tests/test_switchback_window_frame.py"
_WINDOW_LAW_WAREHOUSE_TESTS = "tests/test_switchback_warehouse_window.py"
# Tracker for several-arm window laws on the warehouse route.
_T_SEVERAL_ARM_WINDOW = "fv29"
_WAREHOUSE_SEVERAL_ARM_WINDOW = SwitchbackVerdict(
    "unfinished",
    "source.frame.switchback.assignment",
    "the warehouse route refuses one treated probability per arm before it reads rows, "
    "whatever the metric; use the dataframe route",
    f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
    tracker=_T_SEVERAL_ARM_WINDOW,
)

# Per-window coin-flip law: one record for both routes, keyed like the warehouse record.
WINDOW_LAW_SWITCHBACK_INTERACTIONS: Mapping[str, SwitchbackInteraction] = {
    "unadjusted": SwitchbackInteraction(
        "Unadjusted mean",
        SwitchbackVerdict(
            "supported",
            None,
            "point, standard error and degrees of freedom match the dataframe route under "
            "unit-cycle and shared-block independence",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "the per-window law supplies the mean's point, standard error and degrees of freedom",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_frame_route_reports_hand_derived_two_store_estimate",
            "request",
        ),
    ),
    "ratio": SwitchbackInteraction(
        "Ratio metric",
        SwitchbackVerdict(
            "supported",
            None,
            "a ratio compares each arm's totals across units, weighted by each unit's share of "
            "windows; interval coverage is not calibrated",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_metrics_match_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "a ratio compares each arm's totals across units, weighted by each unit's share of "
            "windows; interval coverage is not calibrated",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_ratio_and_forecast_metrics_run_under_window_law",
            "request",
        ),
    ),
    "cuped": SwitchbackInteraction(
        "Forecast-adjusted mean",
        SwitchbackVerdict(
            "supported",
            None,
            "forecast adjustment fits one slope per arm, shared across units, and needs no more than "
            "the two windows per arm of a kept unit; a single series needs three",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_forecast_adjusted_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "forecast adjustment fits one slope per arm, shared across units, and needs no more than "
            "the two windows per arm of a kept unit; a single series needs three",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_ratio_and_forecast_metrics_run_under_window_law",
            "request",
        ),
    ),
    "cuped_without_forecasts": SwitchbackInteraction(
        "Forecast adjustment without a forecasts relation",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.metric",
            "a CUPED metric on a window switchback needs a pre-assignment forecasts relation",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
        ),
        frame=SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.metric",
            "a CUPED mean on a window switchback needs a pre-assignment forecast table",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_law_interactions_refuse",
        ),
    ),
    "clustering": SwitchbackInteraction(
        "Clustered assignment",
        SwitchbackVerdict(
            "construction_limited",
            "source.frame.switchback.assignment",
            "a window is the randomized unit, so an arm-cluster declaration has no meaning",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
        ),
        frame_cell="mean-run-cluster-utc-error",
    ),
    "sequential": SwitchbackInteraction(
        "Sequential inference",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "switchback contrasts support fixed inference only",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
        ),
        frame=SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "switchback contrasts support fixed inference only",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_law_interactions_refuse",
        ),
    ),
    "winsorization": SwitchbackInteraction(
        "Winsorization",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.metric",
            "switchback aggregation applies no winsorization",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
        ),
        frame=SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.metric",
            "switchback aggregation applies no winsorization",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_law_interactions_refuse",
        ),
    ),
    "breakouts": SwitchbackInteraction(
        "Breakouts",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "switchback contrast evidence has no breakout view",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
        ),
        frame=SwitchbackVerdict(
            "source_limited",
            "facade.analysis.contrast_unavailable",
            "switchback contrast evidence has no breakout view",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_law_interactions_refuse",
            "request",
        ),
    ),
    "multiplicity_roles": SwitchbackInteraction(
        "Several primary metrics",
        SwitchbackVerdict(
            "supported",
            None,
            "each metric keeps its own fixed-horizon decision and availability",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_two_primaries_keep_their_own_decisions",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each metric keeps its own fixed-horizon decision and availability",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_two_primary_metrics_keep_their_own_decisions",
            "request",
        ),
    ),
    "multiplicity_policy": SwitchbackInteraction(
        "Explicit multiplicity policy",
        SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "a switchback contrast splits a primary's alpha across its arm comparisons, as a "
            "randomized experiment does, and supplies no plan-level family correction",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
        ),
        frame=SwitchbackVerdict(
            "source_limited",
            "source.frame.switchback.plan",
            "a switchback contrast splits a primary's alpha across its arm comparisons, as a "
            "randomized experiment does, and supplies no plan-level family correction",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_law_interactions_refuse",
        ),
    ),
    "contrast_references": SwitchbackInteraction(
        "Declared contrast reference, for any number of arms",
        SwitchbackVerdict(
            "not_expressible",
            "source.switchback.contrast_reference",
            "a per-window coin flip has no unit-cycle reference to declare; every comparison "
            "keeps its default Student-t interval",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_interactions_refuse",
        ),
        frame=SwitchbackVerdict(
            "not_expressible",
            "source.switchback.contrast_reference",
            "a per-window coin flip has no unit-cycle reference to declare; every comparison "
            "keeps its default Student-t interval",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_law_interactions_refuse",
        ),
    ),
    "clock_time": SwitchbackInteraction(
        "Events placed by clock time",
        SwitchbackVerdict(
            "supported",
            None,
            "a declared calendar places timestamped events in windows as the dataframe route does",
            f"{_WAREHOUSE_SWITCHBACK_TESTS}::test_calendar_placement_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "a declared calendar places timestamped events in windows as the integer route does",
            "tests/test_frame_switchback.py::test_calendar_route_matches_the_integer_route_on_the_same_events",
            "request",
        ),
    ),
    "burnout": SwitchbackInteraction(
        "Discard at the end of each window",
        SwitchbackVerdict(
            "supported",
            None,
            "burn-out steps are validated and never retained",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::test_warehouse_window_law_matches_frame_route",
            "request",
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "burn-out steps are validated and never retained",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_washout_and_burnout_steps_are_discarded_in_every_window",
            "request",
        ),
    ),
    "several_arms_shared_block": SwitchbackInteraction(
        "Several arms on shared blocks",
        SwitchbackVerdict(
            "unfinished",
            "source.frame.switchback.assignment",
            "the warehouse route refuses a per-arm probability mapping before it reads rows; "
            "use the dataframe route",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::"
            "test_warehouse_several_arm_shared_block_refuses_before_reading",
            "declaration",
            _T_SEVERAL_ARM_WINDOW,
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each arm pair equals the two-arm window analysis of that pair's windows",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_pair_counts_match_two_arm_window_frame",
            "request",
        ),
    ),
    "several_arms_per_arm_law": SwitchbackInteraction(
        "Several arms with per-arm treated probabilities",
        _WAREHOUSE_SEVERAL_ARM_WINDOW,
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each treatment arm is compared with control as its own two-arm window design, with "
            "any number of arms, units, windows and primary metrics and at any alpha",
            f"{_WINDOW_LAW_FRAME_TESTS}::"
            "test_several_arm_window_law_is_runnable_and_estimates_on_the_frame_route",
            "request",
        ),
    ),
    "several_arms_ratio": SwitchbackInteraction(
        "Several arms, ratio metric",
        _WAREHOUSE_SEVERAL_ARM_WINDOW,
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each arm pair compares its two arms' totals across units as the two-arm ratio does",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_ratio_pair_equals_two_arm_window_frame",
            "request",
        ),
    ),
    "several_arms_forecast_adjusted": SwitchbackInteraction(
        "Several arms, forecast-adjusted (CUPED) mean",
        _WAREHOUSE_SEVERAL_ARM_WINDOW,
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each arm pair fits one slope per arm, shared across units, as the two-arm "
            "adjustment does",
            f"{_WINDOW_LAW_FRAME_TESTS}::test_window_cuped_pair_equals_two_arm_window_frame",
            "request",
        ),
    ),
    "several_arms_planning": SwitchbackInteraction(
        "Several-arm window planning",
        SwitchbackVerdict(
            "unfinished",
            "source.frame.switchback.assignment",
            "the warehouse route has no planning baseline for a several-arm window law; "
            "plan from the dataframe route",
            f"{_WINDOW_LAW_WAREHOUSE_TESTS}::"
            "test_warehouse_several_arm_window_law_refuses_before_reading",
            "declaration",
            _T_SEVERAL_ARM_WINDOW,
        ),
        frame=SwitchbackVerdict(
            "supported",
            None,
            "each arm is planned from its own window pair, on unit or shared schedules",
            f"{_WINDOW_LAW_FRAME_TESTS}::"
            "test_several_arm_window_planning_plans_each_arm_from_its_own_pair",
            "request",
        ),
    ),
}

_PERCENT_LIFT_TESTS = "tests/test_switchback_percent_lift.py"
_PERCENT_LIFT_EVIDENCE = (
    f"{_PERCENT_LIFT_TESTS}::test_percent_lift_record_matches_measured_behaviour"
)
_PERCENT_LIFT_UNAVAILABLE = "estimation.contrast.percent_lift_unavailable"
# Tracker for each switchback percent-lift row that is not yet supported.
_T_PERCENT_LIFT = "2v8r"
_PERCENT_LIFT_ADDITIVE = "the additive effect is unchanged"


def _percent_lift_supported(reason: str) -> SwitchbackVerdict:
    return SwitchbackVerdict("supported", None, reason, _PERCENT_LIFT_EVIDENCE, "request")


def _percent_lift_unfinished(code: str, reason: str, stage: Stage) -> SwitchbackVerdict:
    return SwitchbackVerdict(
        "unfinished", code, reason, _PERCENT_LIFT_EVIDENCE, stage, _T_PERCENT_LIFT
    )


# Percent of the control level on a switchback contrast, by method interaction. Both routes
# are named for every row.
SWITCHBACK_PERCENT_LIFT: Mapping[str, SwitchbackInteraction] = {
    "unadjusted_mean": SwitchbackInteraction(
        "Percent of control: unadjusted mean",
        _percent_lift_supported(
            "the percent of the control level is reported where it is positive"
        ),
        frame=_percent_lift_supported(
            "the percent of the control level is reported where it is positive"
        ),
    ),
    "conversion": SwitchbackInteraction(
        "Percent of control: conversion",
        _percent_lift_supported(
            "the percent of the control rate is reported when control has events"
        ),
        frame=_percent_lift_supported(
            "the percent of the control rate is reported when control has events"
        ),
    ),
    "several_arms": SwitchbackInteraction(
        "Percent of control: several treatment arms",
        _percent_lift_supported(
            "for means and conversions, the percent of the control level is reported for each "
            "arm, from that pair's own control level"
        ),
        frame=_percent_lift_supported(
            "for means and conversions, the percent of the control level is reported for each "
            "arm, from that pair's own control level"
        ),
    ),
    "ratio": SwitchbackInteraction(
        "Percent of control: ratio metric",
        _percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a ratio metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
        frame=_percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a ratio metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
    ),
    "cuped": SwitchbackInteraction(
        "Percent of control: CUPED-adjusted mean",
        _percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a CUPED-adjusted metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
        frame=_percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a CUPED-adjusted metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
    ),
    "contrast_references": SwitchbackInteraction(
        "Percent of control: declared variance envelope",
        _percent_lift_unfinished(
            "source.switchback.contrast_reference",
            "the warehouse route refuses a declared variance envelope before any estimate",
            "declaration",
        ),
        frame=_percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            "the percent is withheld when a declared variance envelope replaces the reference",
            "request",
        ),
    ),
    "relative_margin": SwitchbackInteraction(
        "Percent of control: margin",
        _percent_lift_unfinished(
            "source.frame.switchback.plan",
            "a margin stated as a percent of control is not accepted",
            "declaration",
        ),
        frame=_percent_lift_unfinished(
            "source.frame.switchback.plan",
            "a margin stated as a percent of control is not accepted",
            "declaration",
        ),
    ),
    "window_mean": SwitchbackInteraction(
        "Percent of control: per-window mean",
        _percent_lift_supported(
            "the per-window law reports the percent of the control level where it is positive"
        ),
        frame=_percent_lift_supported(
            "the per-window law reports the percent of the control level where it is positive"
        ),
    ),
    "window_conversion": SwitchbackInteraction(
        "Percent of control: per-window conversion",
        _percent_lift_supported(
            "the per-window law reports the percent of the control rate when control has events"
        ),
        frame=_percent_lift_supported(
            "the per-window law reports the percent of the control rate when control has events"
        ),
    ),
    "window_several_arms": SwitchbackInteraction(
        "Percent of control: several treatment arms, per-window coin flip",
        replace(_WAREHOUSE_SEVERAL_ARM_WINDOW, evidence=_PERCENT_LIFT_EVIDENCE),
        frame=_percent_lift_supported(
            "for means and conversions, the percent of the control level is reported for each "
            "arm, from that pair's own control level"
        ),
    ),
    "window_ratio": SwitchbackInteraction(
        "Percent of control: per-window ratio metric",
        _percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a ratio metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
        frame=_percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a ratio metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
    ),
    "window_cuped": SwitchbackInteraction(
        "Percent of control: per-window CUPED-adjusted mean",
        _percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a CUPED-adjusted metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
        frame=_percent_lift_unfinished(
            _PERCENT_LIFT_UNAVAILABLE,
            f"the percent is withheld for a CUPED-adjusted metric; {_PERCENT_LIFT_ADDITIVE}",
            "request",
        ),
    ),
}


@dataclass(frozen=True)
class Cell:
    metric: str
    view: str
    option: str
    day_boundary: str
    missing: str
    # The inference route of a `sequential` cell. "default" is the route `matrix_cases` chooses
    # per metric (exact Bernoulli monitoring for conversion and retention, asymptotic mean
    # otherwise); a variant cell names another route and is enumerated by a function below.
    inference: str = "default"

    @property
    def id(self) -> str:
        parts = (self.metric, self.view, self.option, self.day_boundary, self.missing)
        return "-".join(parts if self.inference == "default" else (*parts, self.inference))

    @property
    def windowed(self) -> bool:
        return self.metric.startswith("windowed_")

    @property
    def base(self) -> str:
        return self.metric.removeprefix("windowed_")


def iter_cells() -> Iterator[Cell]:
    """Every cell of the cross product, in a fixed order."""
    for metric, view, option, boundary, missing in itertools.product(
        METRICS, VIEWS, OPTIONS, DAY_BOUNDARIES, MISSING
    ):
        yield Cell(metric, view, option, boundary, missing)


ASYMPTOTIC_RETENTION = "asymptotic_mean"


def iter_asymptotic_retention_cells() -> Iterator[Cell]:
    """Every retention and windowed-retention `sequential` cell, re-run under the asymptotic
    scalar-mean route instead of exact Bernoulli monitoring.

    A bounded observation band is the only retention shape either route accepts, and both
    routes are recorded against the same per-ingress disposition: `classify` of a variant cell
    is `classify` of its default cell, and the test executes each one to hold it to that.
    """
    for cell in iter_cells():
        if cell.base == "retention" and cell.option == "sequential":
            yield replace(cell, inference=ASYMPTOTIC_RETENTION)


@dataclass(frozen=True)
class Runs:
    """The ingress produces rows. A matched-arm ingress's rows are compared with every other
    running matched-arm ingress; ``from_switchback_panel`` (a different estimand with its own
    reference) is run on its own and its rows are only required to exist."""


@dataclass(frozen=True)
class Refuses:
    """The ingress raises ``CodedError`` with exactly this code."""

    code: str


@dataclass(frozen=True)
class StructuralAbsence:
    """The constructor or schema cannot express the request.

    The runner attempts the declaration with the unsupported field or keyword and expects
    exactly ``error`` (``TypeError`` for a keyword or ``InvalidRequestError`` for a schema
    field) naming ``field`` as the thing it cannot express. A keyword must be absent from the
    constructor's signature. The model-field refusal is still coded as an invalid request.
    """

    fact: str
    field: str
    error: type[Exception] = TypeError


Outcome = Runs | Refuses | StructuralAbsence


@dataclass(frozen=True)
class Verdict:
    outcome: Outcome
    status: Status
    reason: str
    authority: str
    stage: Stage = "request"
    tracker: str | None = None
    derivation: str | None = None
    hazard: str | None = None

    def __post_init__(self) -> None:
        if not self.reason or not self.authority:
            raise ValueError("a verdict needs a reason and an authority")
        if self.status == "unfinished" and not self.tracker:
            raise ValueError("an unfinished verdict needs a tracker")
        if self.status == "unsound" and not self.derivation:
            raise ValueError("an unsound verdict needs a cited derivation")
        if isinstance(self.outcome, Runs) != (self.status == "supported"):
            raise ValueError("only a running ingress is supported")


def methods(cell: Cell) -> tuple[str, ...]:
    """The independently executed legs of a cell.

    ``run`` and ``breakout`` read one method (``rows``). A day-axis view reads two that
    refuse independently: the value series (``values``: ``run_daily``/``run_asof``) and the
    lift (``lift``: ``run_daily_lift``/``run_asof_lift``).
    """
    return ("rows",) if cell.view in ("run", "breakout") else ("values", "lift")


@dataclass(frozen=True)
class Disposition:
    """Per leg (``methods``) and ingress, the verdict."""

    legs: Mapping[str, Mapping[str, Verdict]]

    def __post_init__(self) -> None:
        for method, verdicts in self.legs.items():
            if set(verdicts) != set(INGRESSES):
                raise ValueError(f"{method}: verdicts must cover exactly the six ingresses")

    def outcomes(self, method: str) -> dict[str, Outcome]:
        return {name: v.outcome for name, v in self.legs[method].items()}

    @property
    def all_verdicts(self) -> list[Verdict]:
        return [v for verdicts in self.legs.values() for v in verdicts.values()]

    @property
    def status(self) -> Status:
        """The cell's status: the most significant verdict over every leg and ingress.

        ``unfinished`` or ``unsound`` anywhere wins; else ``supported`` when anything
        runs; else ``not_expressible`` when every refusal is a declaration the axis value
        cannot make; else ``construction_limited`` when any refusal is, else
        ``source_limited``.
        """
        statuses = {v.status for v in self.all_verdicts}
        for ranked in ("unfinished", "unsound", "supported"):
            if ranked in statuses:
                return ranked
        if statuses == {"not_expressible"}:
            return "not_expressible"
        if "construction_limited" in statuses:
            return "construction_limited"
        return "source_limited"

    @property
    def trackers(self) -> tuple[str, ...]:
        return tuple(sorted({v.tracker for v in self.all_verdicts if v.tracker}))


@dataclass(frozen=True)
class Box:
    """A region of (metric, view, option, missing); ``None`` on an axis matches every value.

    ``why`` is the observed signature the region records (``RUNS``, ``REF:<code>[#reason]`` or
    ``EXC:<type>[#field]``); ``_SPECS`` explains it.
    """

    why: str
    metric: tuple[str, ...] | None = None
    view: tuple[str, ...] | None = None
    option: tuple[str, ...] | None = None
    missing: tuple[str, ...] | None = None
    method: str = "rows"

    def matches(self, cell: Cell, method: str) -> bool:
        return (
            self.method == method
            and (self.metric is None or cell.metric in self.metric)
            and (self.view is None or cell.view in self.view)
            and (self.option is None or cell.option in self.option)
            and (self.missing is None or cell.missing in self.missing)
        )


def box(
    why: str,
    metric: str = "*",
    view: str = "*",
    option: str = "*",
    missing: str = "*",
    method: str = "rows",
) -> Box:
    """A ``Box`` from space-separated axis values; ``*`` matches every value."""

    def axis(text: str) -> tuple[str, ...] | None:
        return None if text == "*" else tuple(text.split())

    return Box(why, axis(metric), axis(view), axis(option), axis(missing), method)


@dataclass(frozen=True)
class Spec:
    """Why a region has the outcome it has: status, stage, reason and authority."""

    status: Status
    reason: str
    authority: str
    stage: Stage = "request"
    tracker: str | None = None
    fact: str = ""


_FRAMES = ("from_unit_summary", "from_unit_panel", "from_moments", "from_switchback_panel")
_WAREHOUSE = ("from_definitions", "from_unit_day_artifact")

_CATALOG = "tests/compatibility_catalog.py::MATRIX"
_CAPABILITIES = 'docs/reference/capabilities-by-entry-point.md "What runs where"'
_METRIC_SPECS = "increment/_metric_specs.py"
_DAY_AXIS = "increment/_day_axis.py"
_RUN_ASOF_LIFT = "increment/_day_axis.py::run_asof_lift"
_RUN_DAILY_LIFT = "increment/_day_axis.py::run_daily_lift"
_PMP3 = "pmp3 policy-home ledger (kata comment on pmp3, S15)"
_RUNNER = "tests/parity_harness/comparison.py::TOLERANCE (1e-9 relative)"

# Tracker ids of the unfinished cells; each cell carries the code it raises now.
_T_QUANTILE_DAY_AXIS = "0f6d"
_T_WINDOWED_QUANTILE = "6z2f"
_T_ARTIFACT_QUANTILE_CUPED = "66mg"
_T_SEQUENTIAL_UNBOUNDED = "1cr4"
_T_QUANTILE_ONE_SIDED = "r3bg"

_SPECS: dict[str, Spec] = {
    # -- declaration surfaces: nothing is built from these axis values ---------------------
    "REF:frame.metric_unknown_type": Spec(
        "not_expressible",
        "total and active are report-layer metric types: a frame names no such type",
        f"{_METRIC_SPECS}::_as_type; {_CATALOG} _NA_REPORT_LAYER",
        "declaration",
    ),
    "REF:definition.invalid#report_only": Spec(
        "not_expressible",
        "a report-only metric (total, active) has no per-unit outcome, so an experiment "
        "cannot name it",
        "increment/semantics/models.py::Definitions consistency check; "
        f"{_CATALOG} _NA_REPORT_LAYER",
        "declaration",
    ),
    "REF:definition.total.metric_window_days": Spec(
        "not_expressible",
        "window_days is meaningless for a report-only metric: the calendar period is the window",
        "increment/semantics/models.py::TotalMetric",
        "declaration",
    ),
    "REF:definition.active.metric_window_days": Spec(
        "not_expressible",
        "window_days is meaningless for a report-only metric: the calendar period is the window",
        "increment/semantics/models.py::ActiveMetric",
        "declaration",
    ),
    "REF:definition.retention.metric_window_days": Spec(
        "not_expressible",
        "a retention metric carries both edges of its observation band in threshold_days; "
        "window_days is not a retention field",
        "increment/semantics/models.py::RetentionMetric",
        "declaration",
    ),
    "EXC:InvalidRequestError#winsorization": Spec(
        "not_expressible",
        "the Definitions schema declares winsorization on type: mean only",
        "increment/semantics/models.py::MeanMetric (the only metric model with the field)",
        "declaration",
        fact="a non-mean Definitions metric has no winsorization field",
    ),
    "EXC:InvalidRequestError#missing": Spec(
        "not_expressible",
        "a warehouse Metric cannot express a missing-value policy: absent events are zero by "
        "construction of the event log",
        f"{_CAPABILITIES}: MetricSpec(missing=...) row, warehouse routes",
        "declaration",
        fact="no Definitions metric has a missing field",
    ),
    "EXC:TypeError#cluster": Spec(
        "not_expressible",
        "from_switchback_panel takes no cluster= parameter: a switchback contrast has no "
        "arm-cluster shape",
        f"increment/builders.py::from_switchback_frame signature; {_CAPABILITIES} clustered rows",
        "declaration",
        fact="from_switchback_panel has no cluster= keyword",
    ),
    "REF:frame.metric.winsorization_applies_type": Spec(
        "construction_limited",
        "winsorization bounds a per-unit outcome and is defined for a mean only",
        f"{_METRIC_SPECS}::MetricSpec._check_winsorization; docs/guides/metric-types.md",
        "declaration",
    ),
    "REF:frame.metric.cuped_does_apply": Spec(
        "construction_limited",
        "a quantile is not a mean of per-unit values: there is no per-unit residual for a "
        "covariate slope to act on",
        f"{_CATALOG}['cuped']['quantile']; {_METRIC_SPECS}::MetricSpec._check_methods",
        "declaration",
    ),
    "REF:frame.metric.missing_impute": Spec(
        "construction_limited",
        "filling an outcome with its pooled mean shrinks variance and biases the estimate",
        f"{_CAPABILITIES}: impute.pooled_mean_outcome row; {_METRIC_SPECS}::MetricSpec",
        "declaration",
    ),
    "REF:frame.metric.window_days_supported": Spec(
        "unfinished",
        "a windowed quantile is declared by the warehouse model and read from per-unit "
        "totals, yet refused on the frame path with no stated statistical reason",
        f"{_CAPABILITIES}: quantile row; {_METRIC_SPECS}::MetricSpec._check_windowing",
        "declaration",
        tracker=_T_WINDOWED_QUANTILE,
    ),
    # -- source-limited: the ingress cannot supply the input ------------------------------
    "REF:frame.missing_policy.panel_skip": Spec(
        "source_limited",
        "a panel is densified to a unit x day spine of zero-filled cells, so a skipped "
        "(unit, day) row would silently mean zero",
        "increment/_frame_validation.py::_PANEL_MISSING_SKIP",
        "declaration",
    ),
    "REF:source.frame.constructor#window": Spec(
        "source_limited",
        "a one-row-per-unit summary carries no dates to window against",
        "increment/_frame_validation.py::CAPABILITY_TABLE['window_days']; "
        "MetricSpec docstring (from_unit_summary carries no dates)",
        "declaration",
    ),
    "REF:source.frame.constructor#retention": Spec(
        "source_limited",
        "a retention band needs an exposure date to count days from; a summary has none",
        f"increment/_frame_validation.py::CAPABILITY_TABLE['type=retention']; {_CATALOG} _SEAM",
        "declaration",
    ),
    "REF:evidence.grain_unavailable": Spec(
        "source_limited",
        "a constructor cannot provide the requested grain (for example, a summary has no day axis or a moments cube did not retain the requested grain)",
        "increment/_evidence_refusals.py::GRAIN_UNAVAILABLE",
    ),
    "REF:evidence.breakout_unavailable": Spec(
        "source_limited",
        "the source carries no breakout catalog: run_breakout needs a native or panel source",
        "declared evidence of the unit-summary and moments loaders "
        "(tests/test_evidence_capabilities.py); "
        f"{_CAPABILITIES}: breakout rows",
    ),
    "REF:evidence.operation_unavailable#daily_winsorization": Spec(
        "construction_limited",
        "winsorization is a whole-window transformation and cannot be decomposed into daily/as-of values",
        "increment/_evidence_refusals.py::OPERATION_UNAVAILABLE",
    ),
    "REF:evidence.operation_unavailable": Spec(
        "source_limited",
        "the source cannot perform the requested operation",
        "increment/_evidence_refusals.py::OPERATION_UNAVAILABLE",
    ),
    "REF:evidence.cluster_unavailable": Spec(
        "source_limited",
        "the source cannot supply cluster identities or cluster counts",
        f"{_CAPABILITIES}: clustered rows",
        "declaration",
    ),
    "REF:evidence.unit_rows_unavailable": Spec(
        "source_limited",
        "unit-level outcomes are unavailable from an aggregated moments source",
        f"{_CAPABILITIES}: quantile rows",
    ),
    "REF:evidence.raw_outcomes_unavailable": Spec(
        "source_limited",
        "the source did not retain pre-winsor unit outcomes",
        f"{_CAPABILITIES}: pooled percentile winsorization",
    ),
    "REF:evidence.covariate_unavailable": Spec(
        "source_limited",
        "the source cannot supply the requested adjustment covariates",
        f"{_CAPABILITIES}: observational rows",
    ),
    "REF:source.frame.unit_frame_panel": Spec(
        "source_limited",
        "a windowed or retention panel has no per-unit collapse to serve a unit frame",
        f"{_CAPABILITIES}: panel covariate paragraph; increment/_frame_validation.py",
    ),
    "REF:source.frame.retention_daily": Spec(
        "source_limited",
        "a frame panel has no independent per-day (cohort) reading of retention",
        f"{_PMP3}: source-limited frame retention_daily; increment/frame.py::_FRAME_RETENTION_DAILY",
    ),
    "REF:estimation.cuped.arm_no_covariate": Spec(
        "source_limited",
        "a dataframe panel carries no pre-period covariate moments on the day axis",
        f"{_RUN_ASOF_LIFT} (CUPED remains refused for dataframe-panel sources)",
    ),
    "REF:frame.validation.from_unit_panel": Spec(
        "construction_limited",
        "a windowed or retention metric has no per-unit collapse a pre-period covariate "
        "can attach to; take the pre-period value into from_unit_summary",
        f"{_CAPABILITIES}: panel covariate paragraph (CONSTRUCTION)",
        "declaration",
    ),
    # -- construction-limited at request time: one hazard, one code -----------------------
    "REF:estimation.adjust_common.supported_ratio_metric": Spec(
        "construction_limited",
        "inverse-propensity adjustment is not defined for a ratio metric",
        f"{_CATALOG}['observational']['ratio']",
    ),
    "REF:arm.metric.quantile_cluster": Spec(
        "construction_limited",
        "a quantile does not decompose over cluster-grain moments",
        f"{_CATALOG}['cluster']['quantile']; increment/compatibility.py ARM_COMPATIBILITY_REFUSALS",
    ),
    "REF:arm.metric.quantile_cuped": Spec(
        "construction_limited",
        "a quantile has no mean to adjust",
        f"{_CATALOG}['cuped']['quantile']; increment/compatibility.py ARM_COMPATIBILITY_REFUSALS",
    ),
    "REF:source.frame.cluster_capability": Spec(
        "construction_limited",
        "a quantile does not decompose over cluster-grain moments",
        f"{_CATALOG}['cluster']['quantile']",
        "declaration",
    ),
    "REF:facade.analysis.clustered_day_axis": Spec(
        "construction_limited",
        "a declared cluster is total-grain only: cluster-robust inference has no per-day form",
        f"{_DAY_AXIS}::_CLUSTERED_DAY_AXIS; {_CAPABILITIES}: clustered rows",
    ),
    "REF:definition.invalid#cluster": Spec(
        "construction_limited",
        "cluster-robust inference is total-grain only, so a declared breakout could never "
        "be served",
        "increment/semantics/models.py::Experiment consistency check; "
        f"{_DAY_AXIS}::_CLUSTERED_DAY_AXIS",
        "declaration",
    ),
    "REF:facade.analysis.observational_day_axis": Spec(
        "construction_limited",
        "confounded day-axis contrasts are refused, not silently emitted",
        f"{_RUN_ASOF_LIFT} (observational designs refuse); {_DAY_AXIS}",
    ),
    "REF:readout.view.observational": Spec(
        "construction_limited",
        "confounded per-segment contrasts are refused, not silently emitted",
        "increment/plan.py (an observational design refuses this view by name)",
    ),
    "REF:readout.margin.breakout": Spec(
        "unfinished",
        "shifted encouragement and multi-covariate linear-CUPED segment hypotheses are not "
        "implemented; randomized unadjusted and scalar-CUPED hypotheses retain their constructions",
        "increment/estimation/engine.py::validate_readout_engine",
    ),
    "REF:readout.metric.percentile_winsorization": Spec(
        "construction_limited",
        "a breakout read of a percentile-winsorized metric needs raw independent units and a "
        "supported two-sided winsor inference specification",
        "docs/guides/metric-types.md; increment/estimation/engine.py::validate_readout_engine",
    ),
    "REF:readout.inference.disjoint_slices": Spec(
        "construction_limited",
        "per-day and per-cohort slices are disjoint, so a sequential guarantee cannot apply",
        f"{_RUN_DAILY_LIFT} (use run_asof_lift for cumulative monitoring)",
    ),
    "REF:readout.metric.quantile_breakout": Spec(
        "construction_limited",
        "quantiles do not decompose over segment moments",
        f"{_CATALOG}['breakout']['quantile']",
    ),
    "REF:sequential.route.unsupported#unbounded": Spec(
        "construction_limited",
        "every observation window must be bounded by the common registered reveal window",
        f"{_CAPABILITIES}: sequential rows; AGENTS.md (a sequential transform must be "
        "predictable when each observation arrives)",
    ),
    "REF:sequential.route.unsupported#panel_unbounded": Spec(
        "construction_limited",
        "panel metrics need bounded windows covered by the common joint-reveal window",
        f"{_CAPABILITIES}: sequential rows; increment/_frame_sequential.py",
        "declaration",
    ),
    "REF:sequential.route.unsupported#metric_type": Spec(
        "construction_limited",
        "automatic sequential inference needs a mean, ratio, conversion or retention metric: "
        "a quantile has no matching sequential sampling proof",
        f"{_CATALOG}['sequential']['quantile']",
        "declaration",
    ),
    "REF:sequential.route.unsupported#skip": Spec(
        "construction_limited",
        "outcome-dependent missing-row deletion breaks the joint reveal",
        "AGENTS.md (a sequential transform must be predictable when each observation arrives)",
        "declaration",
    ),
    "REF:sequential.route.unsupported#breakout": Spec(
        "construction_limited",
        "a breakout readout under sequential inference needs one registered segment "
        "dimension; none is declared",
        f"{_CAPABILITIES}: registered segmented sequential family",
    ),
    "REF:readout.metric.quantile_grain": Spec(
        "construction_limited",
        "quantiles do not decompose into per-day moments",
        f"{_CATALOG}['daily_asof']['quantile']",
    ),
    # -- unfinished: code divergence or an unimplemented route ----------------------------
    "REF:breakout.quantile": Spec(
        "unfinished",
        "the same quantile x day-axis hazard raises the breakout code here, not the catalog's "
        "readout.metric.quantile_grain",
        f"{_CATALOG}['daily_asof']['quantile'] declares readout.metric.quantile_grain",
        tracker=_T_QUANTILE_DAY_AXIS,
    ),
    "REF:query.builders.asof_group_summary_metric_type_not_implemented": Spec(
        "unfinished",
        "an internal not-implemented code surfaces for quantile x asof instead of the "
        "catalog's readout.metric.quantile_grain",
        f"{_CATALOG}['daily_asof']['quantile'] declares readout.metric.quantile_grain",
        tracker=_T_QUANTILE_DAY_AXIS,
    ),
    "REF:frame.asof.quantile_unsupported": Spec(
        "unfinished",
        "the panel raises its own quantile x asof code instead of the catalog's "
        "readout.metric.quantile_grain",
        f"{_CATALOG}['daily_asof']['quantile'] declares readout.metric.quantile_grain",
        tracker=_T_QUANTILE_DAY_AXIS,
    ),
    "REF:readout.observational.quantile#asof_source": Spec(
        "unfinished",
        "the artifact's descriptive as-of value path never reaches the observational readout "
        "seam; the source's observational-quantile guard raises the estimator refusal "
        "instead of the catalog's readout.metric.quantile_grain",
        f"{_CATALOG}['daily_asof']['quantile'] declares readout.metric.quantile_grain; "
        "increment/query/source.py::_ArtifactFacadeSource._refuse_observational_quantile",
        tracker=_T_QUANTILE_DAY_AXIS,
    ),
    "REF:artifact.extension.invalid": Spec(
        "unfinished",
        "publishing the CUPED extension for a quantile raises an artifact code instead of the "
        "arm-compatibility code the other routes raise",
        f"{_CATALOG}['cuped']['quantile']; increment/compatibility.py ARM_COMPATIBILITY_REFUSALS",
        tracker=_T_ARTIFACT_QUANTILE_CUPED,
    ),
    "REF:sequential.source.invalid": Spec(
        "unfinished",
        "an unbounded-window sequential request raises a source code here while the "
        "definitions and panel routes raise sequential.route.unsupported",
        f"{_CAPABILITIES}: sequential rows",
        tracker=_T_SEQUENTIAL_UNBOUNDED,
    ),
    "REF:readout.metric.quantile_alternative": Spec(
        "unfinished",
        "a one-sided alternative (a non-inferiority margin) is not supported for quantile "
        "metrics yet",
        "increment/estimation/engine.py::validate_readout_engine (message: 'yet')",
        tracker=_T_QUANTILE_ONE_SIDED,
    ),
    "REF:readout.observational.quantile": Spec(
        "construction_limited",
        "an observational design has no quantile estimator: the readout seam refuses a quantile "
        "metric before any source read, including one declared over a scalar-moments cube",
        "increment/estimation/_readout_refusals.py::refuse_observational_quantile (called from "
        "estimation/adjust.py::validate_readout_adjustment and estimate_ate); "
        f"{_CATALOG}['observational']['quantile']",
    ),
    # -- switchback: a different estimand, fixed-horizon contrasts only ------------------
    "REF:source.frame.switchback.identification": Spec(
        "source_limited",
        "a switchback frame identifies a Randomized design only: restricted, observational and "
        "encouragement designs are unsupported",
        f"{_CAPABILITIES}: observational rows (not expressible as `design=`; "
        "refused as `identification=`, SOURCE)",
        "declaration",
    ),
    "REF:source.frame.switchback.metric#type": Spec(
        "source_limited",
        "a switchback frame has no retention or quantile contrast",
        f"{_CAPABILITIES}: quantile rows (refused at the metric-type gate)",
        "declaration",
    ),
    "REF:source.frame.switchback.metric#method": Spec(
        "construction_limited",
        "forecast adjustment fits a signed retained-total difference for a mean, not a "
        "conversion probability or a difference of arm rates",
        "docs/reference/switchback-inference.md",
        "declaration",
    ),
    "REF:source.frame.switchback.metric#missing": Spec(
        "source_limited",
        "a dense switchback frame cannot skip retained responses or treat absence as zero",
        "increment/switchback.py::_SWITCHBACK_METRIC",
        "declaration",
    ),
    "REF:source.frame.switchback.metric#window": Spec(
        "source_limited",
        "a switchback retained window is declared by the assignment, not by window_days",
        "increment/switchback.py::_SWITCHBACK_METRIC; increment/builders.py::from_switchback_frame",
        "declaration",
    ),
    "REF:source.frame.switchback.metric#winsor": Spec(
        "source_limited",
        "switchback aggregation applies no winsorization",
        "increment/switchback.py::_SWITCHBACK_METRIC",
        "declaration",
    ),
    "REF:source.frame.switchback.plan#inference": Spec(
        "source_limited",
        "switchback contrasts support fixed inference only",
        f"{_CAPABILITIES}: sequential plan on a switchback panel",
        "declaration",
    ),
    "REF:source.frame.switchback.plan#margin": Spec(
        "source_limited",
        "switchback contrasts do not support relative margins",
        "increment/decision.py (contrast procedure compilation)",
        "declaration",
    ),
    "REF:facade.analysis.contrast_unavailable": Spec(
        "source_limited",
        "switchback contrast evidence has no breakout, daily or as-of view",
        f"{_CAPABILITIES}: switchback panel column (one fixed-horizon contrast)",
    ),
}


def _outcome(why: str, spec: Spec) -> Outcome:
    if why == "RUNS":
        return Runs()
    kind, _, rest = why.partition(":")
    name, _, field = rest.partition("#")
    if kind == "REF":
        return Refuses(name)
    return StructuralAbsence(
        spec.fact, field, {"InvalidRequestError": InvalidRequestError, "TypeError": TypeError}[name]
    )


# The same observed signature is a different thing on one ingress.
_OVERRIDES: dict[tuple[str, str], Spec] = {
    ("from_moments", "REF:frame.validation.from_unit_panel"): Spec(
        "construction_limited",
        "a cube is exported by a producer; under a skip policy the only producer of a windowed "
        "or retention metric is the dataframe panel, which refuses a pre-period covariate (the "
        "warehouse producer that carries one declares no missing policy)",
        f"{_CAPABILITIES}: panel covariate paragraph (CONSTRUCTION)",
        "declaration",
    ),
    ("from_unit_day_artifact", "REF:frame.metric.window_days_supported"): Spec(
        "unfinished",
        "the artifact route reads a windowed quantile through the frame declaration and refuses "
        "it, while the definitions route that published it runs",
        f"{_CAPABILITIES}: quantile row; {_METRIC_SPECS}::MetricSpec._check_windowing",
        tracker=_T_WINDOWED_QUANTILE,
    ),
    ("from_moments", "REF:sequential.source.invalid"): Spec(
        "source_limited",
        "a cube replays an exported checkpoint; it holds no per-unit source to start a "
        "sequential process from",
        f"{_CAPABILITIES}: checkpoint replay",
        "declaration",
    ),
}


# Cell regions that refuse one hazard: the same hazard must raise one code on every route.
_HAZARDS: dict[str, str] = {
    "REF:frame.metric.cuped_does_apply": "quantile-cuped",
    "REF:arm.metric.quantile_cuped": "quantile-cuped",
    "REF:artifact.extension.invalid": "quantile-cuped",
    "REF:arm.metric.quantile_cluster": "quantile-cluster",
    "REF:source.frame.cluster_capability": "quantile-cluster",
    "REF:readout.metric.quantile_grain": "quantile-day-axis",
    "REF:breakout.quantile": "quantile-day-axis",
    "REF:query.builders.asof_group_summary_metric_type_not_implemented": "quantile-day-axis",
    "REF:frame.asof.quantile_unsupported": "quantile-day-axis",
    "REF:sequential.route.unsupported#unbounded": "sequential-unbounded",
    "REF:sequential.route.unsupported#panel_unbounded": "sequential-unbounded",
    "REF:sequential.source.invalid": "sequential-unbounded",
    "REF:sequential.route.unsupported#metric_type": "sequential-quantile",
    "REF:sequential.route.unsupported#skip": "sequential-skip",
    "REF:sequential.route.unsupported#breakout": "sequential-breakout",
    "REF:frame.metric.winsorization_applies_type": "winsorization-non-mean",
    "REF:frame.metric.missing_impute": "impute-outcome",
    "REF:frame.validation.from_unit_panel": "panel-cuped-windowed",
    "REF:estimation.adjust_common.supported_ratio_metric": "observational-ratio",
    "REF:facade.analysis.observational_day_axis": "observational-day-axis",
    "REF:readout.view.observational": "observational-breakout",
    "REF:readout.margin.breakout": "margin-breakout",
    "REF:readout.metric.quantile_breakout": "quantile-breakout",
    "REF:readout.observational.quantile": "quantile-observational",
    "REF:readout.observational.quantile#asof_source": "quantile-day-axis",
    "REF:facade.analysis.clustered_day_axis": "cluster-day-axis",
    "REF:definition.invalid#cluster": "cluster-breakout",
    "REF:evidence.operation_unavailable#daily_winsorization": "winsorization-day-axis",
    "REF:readout.inference.disjoint_slices": "sequential-day-slices",
    "REF:readout.metric.percentile_winsorization": "percentile-breakout",
}
# A hazard that several routes refuse with different codes is unfinished until they agree.
# The tracker named here owns the reconciliation; a hazard absent here may not diverge.
_HAZARD_TRACKERS: dict[str, str] = {
    "quantile-cuped": _T_ARTIFACT_QUANTILE_CUPED,
    "quantile-cluster": _T_ARTIFACT_QUANTILE_CUPED,
    "quantile-day-axis": _T_QUANTILE_DAY_AXIS,
    "sequential-unbounded": _T_SEQUENTIAL_UNBOUNDED,
}


def verdict(ingress: str, why: str) -> Verdict:
    override = _OVERRIDES.get((ingress, why))
    spec = override or _SPECS[why]
    return Verdict(
        _outcome(why, spec),
        spec.status,
        spec.reason,
        spec.authority,
        spec.stage,
        spec.tracker,
        hazard=None if override else _HAZARDS.get(why),
    )


_CATALOG_CAPABILITY = {
    "cuped": "cuped",
    "cluster": "cluster",
    "sequential": "sequential",
    "observational": "observational",
}
_OPTION_AUTHORITY = {
    "none": "",
    "cuped": f"{_CAPABILITIES}: Mean/Ratio CUPED rows",
    "winsor_fixed": f"{_CAPABILITIES}: fixed-threshold winsorization row; docs/guides/metric-types.md",
    "winsor_percentile": "docs/guides/metric-types.md (percentile winsorization on a mean)",
    "cluster": f"{_CAPABILITIES}: clustered rows",
    "sequential": f"{_CAPABILITIES}: sequential rows",
    "observational": f"{_CAPABILITIES}: Observational IPTW row",
    "ni_margin": "increment/semantics/models.py::ExperimentMetric.margin (guardrail margin)",
}
_OPTION_PREREQUISITE = {
    "none": "",
    "cuped": "a pre-period covariate (n_pre_periods on the warehouse, Method.cuped(covariates=...) on a frame)",
    "winsor_fixed": "a mean metric with a declared upper bound",
    "winsor_percentile": "a mean metric with a declared upper percentile and positive outcomes",
    "cluster": "a declared cluster column with at least 40 clusters",
    "sequential": "a registered asymptotic or exact Bernoulli inference, a declared allocation "
    "and windows covered by the common reveal window",
    "observational": "a declared pre-exposure covariate",
    "ni_margin": "a declared relative margin on a guardrail",
}
_INGRESS_AUTHORITY = {
    "from_definitions": "increment/builders.py::from_definitions",
    "from_unit_day_artifact": "increment/builders.py::from_unit_day_artifact",
    "from_unit_summary": 'increment/builders.py::from_frame(shape="summary")',
    "from_unit_panel": 'increment/builders.py::from_frame(shape="panel")',
    "from_moments": "increment/builders.py::from_moments",
    "from_switchback_panel": "increment/builders.py::from_switchback_frame",
}
# Catalog cells that read `refused` for a request the matrix runs, with the reason the
# catalog's probe differs. Any other refused catalog cell contradicts a supported verdict.
_CATALOG_SUPERSEDED: dict[tuple[str, str], str] = {
    ("sequential", "mean"): "the catalog probes a Gaussian registration; the matrix registers "
    "asymptotic_mean over bounded windows (the catalog's own advisory names this route)",
    ("sequential", "ratio"): "the catalog probes the exact Gaussian ratio likelihood; the matrix "
    "registers asymptotic_mean (the catalog's own advisory names this route)",
    ("observational", "retention"): "the catalog probes the frame summary seam; the warehouse "
    "routes read retention through the native unit frame",
    ("cluster", "quantile"): "the catalog probes the frame; see the quantile-cluster hazard",
}


def catalog_capabilities(cell: Cell, method: str) -> tuple[str, ...]:
    """The `tests/compatibility_catalog.py::MATRIX` capabilities a leg exercises.

    A day-axis value series is an absolute per-day mean: no adjustment option applies to it.
    """
    caps = [{"run": "estimate", "breakout": "breakout"}.get(cell.view, "daily_asof")]
    if method != "values" and cell.option in _CATALOG_CAPABILITY:
        caps.append(_CATALOG_CAPABILITY[cell.option])
    return tuple(caps)


def supported_verdict(cell: Cell, ingress: str, method: str) -> Verdict:
    """Why a running region is supported: the capability claims it rests on, and what the
    request must declare for the ingress to run it."""
    caps = catalog_capabilities(cell, method)
    claims = "; ".join(f"{_CATALOG}[{cap!r}][{cell.base!r}]" for cap in caps)
    authorities = [
        claims,
        "" if method == "values" else _OPTION_AUTHORITY[cell.option],
        _INGRESS_AUTHORITY[ingress],
    ]
    if cell.view in ("daily", "asof"):
        doc = _RUN_ASOF_LIFT if cell.view == "asof" else _RUN_DAILY_LIFT
        authorities.append(doc if method == "lift" else f"increment/_day_axis.py::run_{cell.view}")
    needs = [
        "a bounded exposure window and day boundary" if cell.windowed else "",
        "an exposure date and an observation band" if cell.base == "retention" else "",
        "a declared breakout dimension" if cell.view == "breakout" else "",
        (
            "a separate table of retained-window forecasts fixed before assignment"
            if ingress == "from_switchback_panel" and cell.option == "cuped"
            else ""
            if method == "values"
            else _OPTION_PREREQUISITE[cell.option]
        ),
    ]
    prerequisites = "; ".join(n for n in needs if n)
    reason = (
        "runs; its fixed-horizon contrast is a different estimand, exercised on its own and "
        "never row-compared with the matched-arm ingresses"
        if ingress == "from_switchback_panel"
        else "runs and agrees with every other running matched-arm ingress"
    )
    if prerequisites:
        reason += f" once the request declares {prerequisites}"
    superseded = [
        note for cap in caps if (note := _CATALOG_SUPERSEDED.get((cap, cell.base))) is not None
    ]
    if superseded:
        reason += f" (catalog reads refused: {' / '.join(superseded)})"
    return Verdict(
        Runs(),
        "supported",
        reason,
        "; ".join(a for a in authorities if a),
    )


# fmt: off
RULES: dict[str, tuple[Box, ...]] = {
    "from_definitions": (
        box("EXC:InvalidRequestError#winsorization", "conversion ratio retention quantile total active windowed_conversion windowed_ratio windowed_retention windowed_quantile windowed_total windowed_active", "run breakout", "winsor_fixed winsor_percentile", "*", "rows"),
        box("REF:arm.metric.quantile_cluster", "quantile windowed_quantile", "run", "cluster", "error zero", "rows"),
        box("REF:arm.metric.quantile_cuped", "quantile windowed_quantile", "run", "cuped", "error zero", "rows"),
        box("REF:definition.active.metric_window_days", "windowed_active", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("REF:definition.invalid#cluster", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_quantile", "breakout", "cluster", "error zero", "rows"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("REF:definition.total.metric_window_days", "windowed_total", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("REF:estimation.adjust_common.supported_ratio_metric", "ratio windowed_ratio", "run", "observational", "error zero", "rows"),
        box("REF:readout.metric.percentile_winsorization", "mean windowed_mean", "breakout", "winsor_percentile", "error zero", "rows"),
        box("REF:readout.metric.quantile_alternative", "quantile windowed_quantile", "run", "ni_margin", "error zero", "rows"),
        box("REF:readout.metric.quantile_breakout", "quantile windowed_quantile", "breakout", "none cuped ni_margin", "error zero", "rows"),
        box("REF:readout.view.observational", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio windowed_quantile", "breakout", "observational", "error zero", "rows"),
        box("REF:sequential.route.unsupported#breakout", "retention windowed_mean windowed_conversion windowed_ratio", "breakout", "sequential", "error zero", "rows"),
        box("REF:sequential.route.unsupported#metric_type", "quantile windowed_quantile", "run breakout", "sequential", "error zero", "rows"),
        box("REF:sequential.route.unsupported#unbounded", "mean conversion ratio", "run breakout", "sequential", "error zero", "rows"),
        box("REF:readout.observational.quantile", "quantile windowed_quantile", "run", "observational", "error zero", "rows"),
        box("EXC:InvalidRequestError#missing", "*", "run breakout", "*", "skip impute", "rows"),
        box("REF:definition.invalid#report_only", "total active", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("RUNS", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio windowed_quantile", "run breakout", "*", "error zero", "rows"),
        box("EXC:InvalidRequestError#winsorization", "conversion ratio retention quantile total active windowed_conversion windowed_ratio windowed_retention windowed_quantile windowed_total windowed_active", "daily asof", "winsor_fixed winsor_percentile", "*", "values"),
        box("REF:evidence.operation_unavailable#daily_winsorization", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero", "values"),
        box("REF:breakout.quantile", "quantile windowed_quantile", "daily asof", "none cuped observational ni_margin", "error zero", "values"),
        box("REF:definition.active.metric_window_days", "windowed_active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:definition.invalid#report_only", "total active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:definition.total.metric_window_days", "windowed_total", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:facade.analysis.clustered_day_axis", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio windowed_quantile", "daily asof", "cluster", "error zero", "values"),
        box("REF:sequential.route.unsupported#metric_type", "quantile windowed_quantile", "daily asof", "sequential", "error zero", "values"),
        box("REF:sequential.route.unsupported#unbounded", "mean conversion ratio", "daily asof", "sequential", "error zero", "values"),
        box("EXC:InvalidRequestError#missing", "*", "daily asof", "*", "skip impute", "values"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped sequential observational ni_margin", "error zero", "values"),
        box("EXC:InvalidRequestError#winsorization", "conversion ratio retention quantile total active windowed_conversion windowed_ratio windowed_retention windowed_quantile windowed_total windowed_active", "daily asof", "winsor_fixed winsor_percentile", "*", "lift"),
        box("REF:evidence.operation_unavailable#daily_winsorization", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero", "lift"),
        box("REF:breakout.quantile", "quantile windowed_quantile", "daily asof", "none cuped observational ni_margin", "error zero", "lift"),
        box("REF:definition.active.metric_window_days", "windowed_active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:definition.invalid#report_only", "total active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:definition.total.metric_window_days", "windowed_total", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:facade.analysis.clustered_day_axis", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio windowed_quantile", "daily asof", "cluster", "error zero", "lift"),
        box("REF:facade.analysis.observational_day_axis", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "observational", "error zero", "lift"),
        box("REF:readout.inference.disjoint_slices", "retention windowed_mean windowed_conversion windowed_ratio", "daily", "sequential", "error zero", "lift"),
        box("REF:sequential.route.unsupported#metric_type", "quantile windowed_quantile", "daily asof", "sequential", "error zero", "lift"),
        box("REF:sequential.route.unsupported#unbounded", "mean conversion ratio", "daily asof", "sequential", "error zero", "lift"),
        box("EXC:InvalidRequestError#missing", "*", "daily asof", "*", "skip impute", "lift"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped sequential ni_margin", "error zero", "lift"),
    ),
    "from_unit_day_artifact": (
        box("EXC:InvalidRequestError#winsorization", "conversion ratio retention quantile total active windowed_conversion windowed_ratio windowed_retention windowed_quantile windowed_total windowed_active", "run breakout", "winsor_fixed winsor_percentile", "*", "rows"),
        box("REF:arm.metric.quantile_cluster", "quantile windowed_quantile", "run", "cluster", "error zero", "rows"),
        box("REF:artifact.extension.invalid", "quantile windowed_quantile", "run breakout", "cuped", "error zero", "rows"),
        box("REF:definition.active.metric_window_days", "windowed_active", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("REF:definition.invalid#cluster", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_quantile", "breakout", "cluster", "error zero", "rows"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("REF:definition.total.metric_window_days", "windowed_total", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("REF:estimation.adjust_common.supported_ratio_metric", "ratio windowed_ratio", "run", "observational", "error zero", "rows"),
        box("REF:readout.metric.percentile_winsorization", "mean windowed_mean", "breakout", "winsor_percentile", "error zero", "rows"),
        box("REF:readout.metric.quantile_alternative", "quantile windowed_quantile", "run", "ni_margin", "error zero", "rows"),
        box("REF:readout.metric.quantile_breakout", "quantile", "breakout", "none ni_margin", "error zero", "rows"),
        box("REF:readout.view.observational", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "breakout", "observational", "error zero", "rows"),
        box("REF:sequential.route.unsupported#breakout", "retention windowed_mean windowed_conversion windowed_ratio", "breakout", "sequential", "error zero", "rows"),
        box("REF:sequential.route.unsupported#metric_type", "quantile windowed_quantile", "run breakout", "sequential", "error zero", "rows"),
        box("REF:sequential.route.unsupported#unbounded", "mean conversion ratio", "run breakout", "sequential", "error zero", "rows"),
        box("EXC:InvalidRequestError#missing", "*", "run breakout", "*", "skip impute", "rows"),
        box("REF:definition.invalid#report_only", "total active", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero", "rows"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "run breakout", "none ni_margin", "error zero", "rows"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "breakout", "observational", "error zero", "rows"),
        box("REF:readout.observational.quantile", "quantile windowed_quantile", "run", "observational", "error zero", "rows"),
        box("RUNS", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "run breakout", "*", "error zero", "rows"),
        box("EXC:InvalidRequestError#winsorization", "conversion ratio retention quantile total active windowed_conversion windowed_ratio windowed_retention windowed_quantile windowed_total windowed_active", "daily asof", "winsor_fixed winsor_percentile", "*", "values"),
        box("REF:artifact.extension.invalid", "quantile windowed_quantile", "daily asof", "cuped", "error zero", "values"),
        box("REF:evidence.operation_unavailable#daily_winsorization", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero", "values"),
        box("REF:definition.active.metric_window_days", "windowed_active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:definition.invalid#report_only", "total active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:definition.total.metric_window_days", "windowed_total", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "values"),
        box("REF:facade.analysis.clustered_day_axis", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio windowed_quantile", "daily asof", "cluster", "error zero", "values"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "asof", "none observational ni_margin", "error zero", "values"),
        box("REF:query.builders.asof_group_summary_metric_type_not_implemented", "quantile", "asof", "none ni_margin", "error zero", "values"),
        box("REF:readout.observational.quantile#asof_source", "quantile", "asof", "observational", "error zero", "values"),
        box("REF:readout.metric.quantile_grain", "quantile windowed_quantile", "daily", "none observational ni_margin", "error zero", "values"),
        box("REF:sequential.route.unsupported#metric_type", "quantile windowed_quantile", "daily asof", "sequential", "error zero", "values"),
        box("REF:sequential.route.unsupported#unbounded", "mean conversion ratio", "daily asof", "sequential", "error zero", "values"),
        box("EXC:InvalidRequestError#missing", "*", "daily asof", "*", "skip impute", "values"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped sequential observational ni_margin", "error zero", "values"),
        box("EXC:InvalidRequestError#winsorization", "conversion ratio retention quantile total active windowed_conversion windowed_ratio windowed_retention windowed_quantile windowed_total windowed_active", "daily asof", "winsor_fixed winsor_percentile", "*", "lift"),
        box("REF:artifact.extension.invalid", "quantile windowed_quantile", "daily asof", "cuped", "error zero", "lift"),
        box("REF:evidence.operation_unavailable#daily_winsorization", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero", "lift"),
        box("REF:definition.active.metric_window_days", "windowed_active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:definition.invalid#report_only", "total active", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:definition.total.metric_window_days", "windowed_total", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero", "lift"),
        box("REF:facade.analysis.clustered_day_axis", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio windowed_quantile", "daily asof", "cluster", "error zero", "lift"),
        box("REF:facade.analysis.observational_day_axis", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio windowed_quantile", "daily asof", "observational", "error zero", "lift"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "asof", "none ni_margin", "error zero", "lift"),
        box("REF:query.builders.asof_group_summary_metric_type_not_implemented", "quantile", "asof", "none ni_margin", "error zero", "lift"),
        box("REF:readout.inference.disjoint_slices", "retention windowed_mean windowed_conversion windowed_ratio", "daily", "sequential", "error zero", "lift"),
        box("REF:readout.metric.quantile_grain", "quantile windowed_quantile", "daily", "none ni_margin", "error zero", "lift"),
        box("REF:sequential.route.unsupported#metric_type", "quantile windowed_quantile", "daily asof", "sequential", "error zero", "lift"),
        box("REF:sequential.route.unsupported#unbounded", "mean conversion ratio", "daily asof", "sequential", "error zero", "lift"),
        box("EXC:InvalidRequestError#missing", "*", "daily asof", "*", "skip impute", "lift"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped sequential ni_margin", "error zero", "lift"),
    ),
    "from_unit_summary": (
        box("REF:definition.retention.metric_window_days", "windowed_retention", "run breakout", "none cuped cluster sequential observational ni_margin", "*", "rows"),
        box("REF:estimation.adjust_common.supported_ratio_metric", "ratio", "run", "observational", "error zero skip", "rows"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "run breakout", "cuped", "*", "rows"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "run breakout", "none cluster sequential observational ni_margin", "*", "rows"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "run breakout", "winsor_fixed winsor_percentile", "*", "rows"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "run breakout", "*", "*", "rows"),
        box("REF:readout.metric.quantile_alternative", "quantile", "run", "ni_margin", "error zero skip", "rows"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio", "run breakout", "sequential", "skip", "rows"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "run breakout", "sequential", "error zero skip", "rows"),
        box("REF:sequential.source.invalid", "mean conversion ratio", "run breakout", "sequential", "error zero", "rows"),
        box("REF:source.frame.cluster_capability", "quantile", "run breakout", "cluster", "error zero skip", "rows"),
        box("REF:source.frame.constructor#retention", "retention", "run breakout", "none cuped cluster sequential observational ni_margin", "error zero skip", "rows"),
        box("REF:readout.observational.quantile", "quantile", "run", "observational", "error zero skip", "rows"),
        box("REF:evidence.breakout_unavailable", "mean conversion ratio quantile", "breakout", "none cuped winsor_fixed winsor_percentile cluster observational ni_margin", "error zero skip", "rows"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "run breakout", "*", "impute", "rows"),
        box("REF:source.frame.constructor#window", "windowed_mean windowed_conversion windowed_ratio", "run breakout", "*", "error zero skip", "rows"),
        box("RUNS", "mean conversion ratio quantile", "run", "none cuped winsor_fixed winsor_percentile cluster observational ni_margin", "error zero skip", "rows"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "values"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "values"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "values"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "values"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "*", "*", "values"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio", "daily asof", "sequential", "skip", "values"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "daily asof", "sequential", "error zero skip", "values"),
        box("REF:sequential.source.invalid", "mean conversion ratio", "daily asof", "sequential", "error zero", "values"),
        box("REF:source.frame.cluster_capability", "quantile", "daily asof", "cluster", "error zero skip", "values"),
        box("REF:source.frame.constructor#retention", "retention", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero skip", "values"),
        box("REF:evidence.grain_unavailable", "mean conversion ratio quantile", "daily asof", "none cuped winsor_fixed winsor_percentile cluster observational ni_margin", "error zero skip", "values"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "values"),
        box("REF:source.frame.constructor#window", "windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "error zero skip", "values"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "lift"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "lift"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "lift"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "lift"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "*", "*", "lift"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio", "daily asof", "sequential", "skip", "lift"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "daily asof", "sequential", "error zero skip", "lift"),
        box("REF:sequential.source.invalid", "mean conversion ratio", "daily asof", "sequential", "error zero", "lift"),
        box("REF:source.frame.cluster_capability", "quantile", "daily asof", "cluster", "error zero skip", "lift"),
        box("REF:source.frame.constructor#retention", "retention", "daily asof", "none cuped cluster sequential observational ni_margin", "error zero skip", "lift"),
        box("REF:evidence.grain_unavailable", "mean conversion ratio quantile", "daily asof", "none cuped winsor_fixed winsor_percentile cluster observational ni_margin", "error zero skip", "lift"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "lift"),
        box("REF:source.frame.constructor#window", "windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "error zero skip", "lift"),
    ),
    "from_unit_panel": (
        box("REF:definition.retention.metric_window_days", "windowed_retention", "run breakout", "none cuped cluster sequential observational ni_margin", "*", "rows"),
        box("REF:estimation.adjust_common.supported_ratio_metric", "ratio windowed_ratio", "run", "observational", "error zero", "rows"),
        box("REF:evidence.raw_outcomes_unavailable", "mean windowed_mean", "run", "winsor_percentile", "error zero", "rows"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "run breakout", "cuped", "*", "rows"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "run breakout", "none cluster sequential observational ni_margin", "*", "rows"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "run breakout", "winsor_fixed winsor_percentile", "*", "rows"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "run breakout", "none cuped winsor_fixed winsor_percentile sequential observational ni_margin", "*", "rows"),
        box("REF:frame.validation.from_unit_panel", "retention windowed_mean windowed_conversion windowed_ratio", "run breakout", "cuped", "error zero skip", "rows"),
        box("REF:readout.metric.percentile_winsorization", "mean windowed_mean", "breakout", "winsor_percentile", "error zero", "rows"),
        box("REF:readout.metric.quantile_alternative", "quantile", "run", "ni_margin", "error zero", "rows"),
        box("REF:readout.metric.quantile_breakout", "quantile", "breakout", "none ni_margin", "error zero", "rows"),
        box("REF:readout.view.observational", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "breakout", "observational", "error zero", "rows"),
        box("REF:sequential.route.unsupported#breakout", "retention windowed_mean windowed_conversion windowed_ratio", "breakout", "sequential", "error zero", "rows"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "run breakout", "sequential", "skip", "rows"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "run breakout", "sequential", "error zero skip", "rows"),
        box("REF:sequential.route.unsupported#panel_unbounded", "mean conversion ratio", "run breakout", "sequential", "error zero", "rows"),
        box("REF:source.frame.unit_frame_panel", "retention windowed_mean windowed_conversion", "run", "observational", "error zero", "rows"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "run breakout", "*", "impute", "rows"),
        box("REF:frame.missing_policy.panel_skip", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "run breakout", "none cuped winsor_fixed winsor_percentile observational ni_margin", "skip", "rows"),
        box("REF:readout.observational.quantile", "quantile", "run", "observational", "error zero", "rows"),
        box("RUNS", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "run breakout", "none cuped winsor_fixed sequential observational ni_margin", "error zero", "rows"),
        box("REF:evidence.cluster_unavailable", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "run breakout", "cluster", "*", "rows"),
        box("REF:evidence.operation_unavailable#daily_winsorization", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero", "values"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "values"),
        box("REF:frame.asof.quantile_unsupported", "quantile", "asof", "none observational ni_margin", "error zero", "values"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "values"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "values"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "values"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "none cuped winsor_fixed winsor_percentile sequential observational ni_margin", "*", "values"),
        box("REF:frame.validation.from_unit_panel", "retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "cuped", "error zero skip", "values"),
        box("REF:readout.metric.quantile_grain", "quantile", "daily", "none observational ni_margin", "error zero", "values"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "sequential", "skip", "values"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "daily asof", "sequential", "error zero skip", "values"),
        box("REF:sequential.route.unsupported#panel_unbounded", "mean conversion ratio", "daily asof", "sequential", "error zero", "values"),
        box("REF:source.frame.retention_daily", "retention", "daily", "none sequential observational ni_margin", "error zero", "values"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "values"),
        box("REF:frame.missing_policy.panel_skip", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped winsor_fixed winsor_percentile observational ni_margin", "skip", "values"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped sequential observational ni_margin", "error zero", "values"),
        box("REF:evidence.cluster_unavailable", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "cluster", "*", "values"),
        box("REF:evidence.operation_unavailable#daily_winsorization", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero", "lift"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "lift"),
        box("REF:estimation.cuped.arm_no_covariate", "mean conversion ratio", "daily asof", "cuped", "error zero", "lift"),
        box("REF:facade.analysis.observational_day_axis", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "observational", "error zero", "lift"),
        box("REF:frame.asof.quantile_unsupported", "quantile", "asof", "none ni_margin", "error zero", "lift"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "lift"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "lift"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "lift"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "none cuped winsor_fixed winsor_percentile sequential observational ni_margin", "*", "lift"),
        box("REF:frame.validation.from_unit_panel", "retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "cuped", "error zero skip", "lift"),
        box("REF:readout.inference.disjoint_slices", "retention windowed_mean windowed_conversion windowed_ratio", "daily", "sequential", "error zero", "lift"),
        box("REF:readout.metric.quantile_grain", "quantile", "daily", "none ni_margin", "error zero", "lift"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "sequential", "skip", "lift"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "daily asof", "sequential", "error zero skip", "lift"),
        box("REF:sequential.route.unsupported#panel_unbounded", "mean conversion ratio", "daily asof", "sequential", "error zero", "lift"),
        box("REF:source.frame.retention_daily", "retention", "daily", "none ni_margin", "error zero", "lift"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "lift"),
        box("REF:frame.missing_policy.panel_skip", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped winsor_fixed winsor_percentile observational ni_margin", "skip", "lift"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none sequential ni_margin", "error zero", "lift"),
        box("REF:evidence.cluster_unavailable", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "cluster", "*", "lift"),
    ),
    "from_moments": (
        box("REF:definition.retention.metric_window_days", "windowed_retention", "run breakout", "none cuped cluster sequential observational ni_margin", "*", "rows"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "run breakout", "cuped", "*", "rows"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "run breakout", "none cluster sequential observational ni_margin", "*", "rows"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "run breakout", "winsor_fixed winsor_percentile", "*", "rows"),
        box("REF:frame.validation.from_unit_panel", "retention windowed_mean windowed_conversion windowed_ratio", "run breakout", "cuped", "skip", "rows"),
        box("REF:evidence.breakout_unavailable", "retention windowed_mean windowed_conversion windowed_ratio", "breakout", "sequential", "error zero", "rows"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio quantile retention windowed_mean windowed_conversion windowed_ratio", "run breakout", "sequential", "skip", "rows"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "run breakout", "sequential", "error zero", "rows"),
        box("REF:sequential.source.invalid", "mean conversion ratio", "run breakout", "sequential", "error zero", "rows"),
        box("REF:readout.observational.quantile", "quantile", "run", "observational", "error zero skip", "rows"),
        box("REF:readout.metric.quantile_alternative", "quantile", "run", "ni_margin", "error zero skip", "rows"),
        box("REF:evidence.unit_rows_unavailable", "quantile", "run", "none", "error zero skip", "rows"),
        box("REF:evidence.cluster_unavailable", "mean conversion ratio quantile", "run breakout", "cluster", "error zero skip", "rows"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "run breakout", "*", "impute", "rows"),
        box("REF:frame.missing_policy.panel_skip", "retention windowed_mean windowed_conversion windowed_ratio", "run breakout", "none winsor_fixed winsor_percentile observational ni_margin", "skip", "rows"),
        box("REF:estimation.adjust_common.supported_ratio_metric", "ratio windowed_ratio", "run", "observational", "error zero skip", "rows"),
        box("REF:evidence.raw_outcomes_unavailable", "mean windowed_mean", "run", "winsor_percentile", "error zero skip", "rows"),
        box("REF:evidence.breakout_unavailable", "mean conversion ratio quantile retention windowed_mean windowed_conversion windowed_ratio", "breakout", "none cuped winsor_fixed winsor_percentile observational ni_margin", "error zero skip", "rows"),
        box("REF:evidence.cluster_unavailable", "retention windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "run breakout", "cluster", "*", "rows"),
        box("REF:evidence.covariate_unavailable", "mean conversion retention windowed_mean windowed_conversion", "run", "observational", "error zero skip", "rows"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "run", "none cuped winsor_fixed ni_margin", "skip", "rows"),
        box("RUNS", "mean conversion ratio retention windowed_mean windowed_conversion windowed_ratio", "run", "none cuped winsor_fixed sequential ni_margin", "error zero", "rows"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "run breakout", "*", "*", "rows"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "values"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "values"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "values"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "values"),
        box("REF:frame.validation.from_unit_panel", "retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "cuped", "skip", "values"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio quantile retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "sequential", "skip", "values"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "daily asof", "sequential", "error zero", "values"),
        box("REF:sequential.source.invalid", "mean conversion ratio", "daily asof", "sequential", "error zero", "values"),
        box("REF:evidence.cluster_unavailable", "mean conversion ratio quantile", "daily asof", "cluster", "error zero skip", "values"),
        box("REF:evidence.grain_unavailable", "retention windowed_mean windowed_conversion windowed_ratio", "asof", "sequential", "error zero", "values"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "values"),
        box("REF:frame.missing_policy.panel_skip", "retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none winsor_fixed winsor_percentile observational ni_margin", "skip", "values"),
        box("REF:evidence.grain_unavailable", "mean conversion ratio quantile retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped winsor_fixed winsor_percentile sequential observational ni_margin", "error zero skip", "values"),
        box("REF:evidence.cluster_unavailable", "retention windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "cluster", "*", "values"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "*", "*", "values"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "lift"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "lift"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "lift"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "lift"),
        box("REF:frame.validation.from_unit_panel", "retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "cuped", "skip", "lift"),
        box("REF:sequential.route.unsupported#skip", "mean conversion ratio quantile retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "sequential", "skip", "lift"),
        box("REF:sequential.route.unsupported#metric_type", "quantile", "daily asof", "sequential", "error zero", "lift"),
        box("REF:sequential.source.invalid", "mean conversion ratio", "daily asof", "sequential", "error zero", "lift"),
        box("REF:evidence.cluster_unavailable", "mean conversion ratio quantile", "daily asof", "cluster", "error zero skip", "lift"),
        box("RUNS", "retention windowed_mean windowed_conversion windowed_ratio", "asof", "sequential", "error zero", "lift"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "lift"),
        box("REF:frame.missing_policy.panel_skip", "retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none winsor_fixed winsor_percentile observational ni_margin", "skip", "lift"),
        box("REF:evidence.grain_unavailable", "mean conversion ratio quantile retention windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped winsor_fixed winsor_percentile sequential observational ni_margin", "error zero skip", "lift"),
        box("REF:evidence.cluster_unavailable", "retention windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "cluster", "*", "lift"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "*", "*", "lift"),
    ),
    "from_switchback_panel": (
        box("REF:definition.retention.metric_window_days", "windowed_retention", "run breakout", "none cuped cluster sequential observational ni_margin", "*", "rows"),
        box("REF:facade.analysis.contrast_unavailable", "mean conversion ratio", "breakout", "none", "error", "rows"),
        box("REF:facade.analysis.contrast_unavailable", "mean", "breakout", "cuped", "error", "rows"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "run breakout", "cuped", "*", "rows"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "run breakout", "none cluster sequential observational ni_margin", "*", "rows"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "run breakout", "winsor_fixed winsor_percentile", "*", "rows"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "run breakout", "none cuped winsor_fixed winsor_percentile sequential ni_margin", "*", "rows"),
        box("REF:source.frame.switchback.metric#method", "conversion ratio windowed_conversion windowed_ratio", "run breakout", "cuped", "error", "rows"),
        box("REF:source.frame.switchback.metric#missing", "mean conversion ratio windowed_mean windowed_conversion windowed_ratio", "run breakout", "none cuped sequential ni_margin", "zero skip", "rows"),
        box("REF:source.frame.switchback.metric#window", "windowed_mean windowed_conversion windowed_ratio", "run breakout", "none sequential ni_margin", "error", "rows"),
        box("REF:source.frame.switchback.metric#window", "windowed_mean", "run breakout", "cuped", "error", "rows"),
        box("REF:source.frame.switchback.metric#winsor", "mean windowed_mean", "run breakout", "winsor_fixed winsor_percentile", "error zero skip", "rows"),
        box("REF:source.frame.switchback.plan#inference", "mean conversion ratio", "run breakout", "sequential", "error", "rows"),
        box("REF:source.frame.switchback.plan#margin", "mean conversion ratio", "run breakout", "ni_margin", "error", "rows"),
        box("RUNS", "mean conversion ratio", "run", "none", "error", "rows"),
        box("RUNS", "mean", "run", "cuped", "error", "rows"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "run breakout", "*", "impute", "rows"),
        box("REF:source.frame.switchback.metric#type", "retention quantile", "run breakout", "none cuped sequential ni_margin", "error zero skip", "rows"),
        box("EXC:TypeError#cluster", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "run breakout", "cluster", "*", "rows"),
        box("REF:source.frame.switchback.identification", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "run breakout", "observational", "*", "rows"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "values"),
        box("REF:facade.analysis.contrast_unavailable", "mean conversion ratio", "daily asof", "none", "error", "values"),
        box("REF:facade.analysis.contrast_unavailable", "mean", "daily asof", "cuped", "error", "values"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "values"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "values"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "values"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "none cuped winsor_fixed winsor_percentile sequential ni_margin", "*", "values"),
        box("REF:source.frame.switchback.metric#method", "conversion ratio windowed_conversion windowed_ratio", "daily asof", "cuped", "error", "values"),
        box("REF:source.frame.switchback.metric#missing", "mean conversion ratio windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped sequential ni_margin", "zero skip", "values"),
        box("REF:source.frame.switchback.metric#window", "windowed_mean windowed_conversion windowed_ratio", "daily asof", "none sequential ni_margin", "error", "values"),
        box("REF:source.frame.switchback.metric#window", "windowed_mean", "daily asof", "cuped", "error", "values"),
        box("REF:source.frame.switchback.metric#winsor", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero skip", "values"),
        box("REF:source.frame.switchback.plan#inference", "mean conversion ratio", "daily asof", "sequential", "error", "values"),
        box("REF:source.frame.switchback.plan#margin", "mean conversion ratio", "daily asof", "ni_margin", "error", "values"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "values"),
        box("REF:source.frame.switchback.metric#type", "retention quantile", "daily asof", "none cuped sequential ni_margin", "error zero skip", "values"),
        box("EXC:TypeError#cluster", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "cluster", "*", "values"),
        box("REF:source.frame.switchback.identification", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "observational", "*", "values"),
        box("REF:definition.retention.metric_window_days", "windowed_retention", "daily asof", "none cuped cluster sequential observational ni_margin", "*", "lift"),
        box("REF:facade.analysis.contrast_unavailable", "mean conversion ratio", "daily asof", "none", "error", "lift"),
        box("REF:facade.analysis.contrast_unavailable", "mean", "daily asof", "cuped", "error", "lift"),
        box("REF:frame.metric.cuped_does_apply", "quantile windowed_quantile", "daily asof", "cuped", "*", "lift"),
        box("REF:frame.metric.window_days_supported", "windowed_quantile", "daily asof", "none cluster sequential observational ni_margin", "*", "lift"),
        box("REF:frame.metric.winsorization_applies_type", "conversion ratio retention quantile windowed_conversion windowed_ratio windowed_retention windowed_quantile", "daily asof", "winsor_fixed winsor_percentile", "*", "lift"),
        box("REF:frame.metric_unknown_type", "total active windowed_total windowed_active", "daily asof", "none cuped winsor_fixed winsor_percentile sequential ni_margin", "*", "lift"),
        box("REF:source.frame.switchback.metric#method", "conversion ratio windowed_conversion windowed_ratio", "daily asof", "cuped", "error", "lift"),
        box("REF:source.frame.switchback.metric#missing", "mean conversion ratio windowed_mean windowed_conversion windowed_ratio", "daily asof", "none cuped sequential ni_margin", "zero skip", "lift"),
        box("REF:source.frame.switchback.metric#window", "windowed_mean windowed_conversion windowed_ratio", "daily asof", "none sequential ni_margin", "error", "lift"),
        box("REF:source.frame.switchback.metric#window", "windowed_mean", "daily asof", "cuped", "error", "lift"),
        box("REF:source.frame.switchback.metric#winsor", "mean windowed_mean", "daily asof", "winsor_fixed winsor_percentile", "error zero skip", "lift"),
        box("REF:source.frame.switchback.plan#inference", "mean conversion ratio", "daily asof", "sequential", "error", "lift"),
        box("REF:source.frame.switchback.plan#margin", "mean conversion ratio", "daily asof", "ni_margin", "error", "lift"),
        box("REF:frame.metric.missing_impute", "mean conversion ratio retention quantile windowed_mean windowed_conversion windowed_ratio", "daily asof", "*", "impute", "lift"),
        box("REF:source.frame.switchback.metric#type", "retention quantile", "daily asof", "none cuped sequential ni_margin", "error zero skip", "lift"),
        box("EXC:TypeError#cluster", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "cluster", "*", "lift"),
        box("REF:source.frame.switchback.identification", "mean conversion ratio retention quantile total active windowed_mean windowed_conversion windowed_ratio windowed_total windowed_active", "daily asof", "observational", "*", "lift"),
    ),
}
# fmt: on


def classify(cell: Cell) -> Disposition:
    """The disposition of *cell*; ``LookupError`` for a value outside the axes."""
    if (
        cell.metric not in METRICS
        or cell.view not in VIEWS
        or cell.option not in OPTIONS
        or cell.day_boundary not in DAY_BOUNDARIES
        or cell.missing not in MISSING
    ):
        raise LookupError(f"{cell.id} lies outside the enumerated axes")
    legs: dict[str, dict[str, Verdict]] = {}
    for method in methods(cell):
        verdicts = {}
        for ingress in INGRESSES:
            rule = next((b for b in RULES[ingress] if b.matches(cell, method)), None)
            if rule is None:
                raise LookupError(f"no {ingress} rule classifies {cell.id} ({method})")
            verdicts[ingress] = (
                supported_verdict(cell, ingress, method)
                if rule.why == "RUNS"
                else verdict(ingress, rule.why)
            )
        legs[method] = _reconcile_hazards(verdicts)
    return Disposition(legs)


def iter_request_refusals():
    """Enumerate refused read requests of every cell and its variants, in a fixed order."""
    for cell in (*iter_cells(), *iter_asymptotic_retention_cells()):
        for method, leg in classify(cell).legs.items():
            for ingress, verdict in leg.items():
                if isinstance(verdict.outcome, Refuses) and verdict.stage == "request":
                    yield cell, method, ingress, verdict.outcome.code


def preflight_refusal_groups() -> dict[tuple[Cell, str], list[tuple[str, str]]]:
    """The refused ``(method, code)`` read requests of each cell and ingress, in order."""
    groups: dict[tuple[Cell, str], list[tuple[str, str]]] = {}
    for cell, method, ingress, code in iter_request_refusals():
        groups.setdefault((cell, ingress), []).append((method, code))
    return groups


@dataclass(frozen=True)
class PreflightHazard:
    """One refusal hazard of the preflight contract: a code with the keys of its context,
    raised by one ingress at one stage, and the cell (``<cell id>-<ingress>``) that runs it
    on every pull request."""

    cell: str
    ingress: str
    code: str
    context: tuple[str, ...]
    stage: str


PREFLIGHT_HAZARDS = Path(__file__).with_name("preflight_hazards.json")


@cache
def preflight_hazards() -> tuple[PreflightHazard, ...]:
    """The recorded hazards; ``scripts/record_preflight_hazards.py`` regenerates the record."""
    payload = json.loads(PREFLIGHT_HAZARDS.read_text(encoding="utf-8"))
    return tuple(
        PreflightHazard(
            item["cell"], item["ingress"], item["code"], tuple(item["context"]), item["stage"]
        )
        for item in payload["hazards"]
    )


def _cheapest_cells_per_capability(cells: tuple[Cell, ...], test_name: str) -> tuple[Cell, ...]:
    durations = json.loads(
        (Path(__file__).resolve().parents[2] / ".github/slow-test-durations.json").read_text()
    )
    candidates: dict[tuple[str, str, str], list[Cell]] = {}
    for cell in cells:
        for method in methods(cell):
            if not any(
                isinstance(outcome, Runs) for outcome in classify(cell).outcomes(method).values()
            ):
                continue
            candidates.setdefault((cell.metric, method, cell.option), []).append(cell)

    def duration(cell: Cell) -> float:
        nodeid = f"tests/test_parity_matrix.py::{test_name}[{cell.id}]"
        return durations.get(nodeid, float("inf"))

    selected = {min(group, key=duration) for group in candidates.values()}
    return tuple(cell for cell in cells if cell in selected)


@cache
def pr_matrix_cells() -> tuple[Cell, ...]:
    """Cheapest running cell per supported (metric, method, design) capability, plus hazards.

    Missing duration weights sort after measured cells. Ties follow matrix iteration order.
    """
    cells = tuple(iter_cells())
    selected = set(_cheapest_cells_per_capability(cells, "test_cell"))
    hazard_cell_ids = {hazard.cell.rsplit("-", 1)[0] for hazard in preflight_hazards()}
    selected.update(cell for cell in cells if cell.id in hazard_cell_ids)
    return tuple(cell for cell in cells if cell in selected)


@cache
def pr_asymptotic_retention_cells() -> tuple[Cell, ...]:
    """Cheapest asymptotic-retention cell per metric/method code path."""
    return _cheapest_cells_per_capability(
        tuple(iter_asymptotic_retention_cells()), "test_asymptotic_retention_cell"
    )


def parity_matrix_cells() -> tuple[Cell, ...]:
    """The primary cells the selected scope generates."""
    return tuple(iter_cells()) if parity_matrix_scope() == "full" else pr_matrix_cells()


def _hazard_codes(verdicts: Mapping[str, Verdict]) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {}
    for v in verdicts.values():
        if v.hazard and isinstance(v.outcome, Refuses):
            groups.setdefault(v.hazard, set()).add(v.outcome.code)
    return groups


def _reconcile_hazards(verdicts: dict[str, Verdict]) -> dict[str, Verdict]:
    """One hazard refused with several codes is unfinished on every route that raises it.

    The divergence is the defect, not any single route's code, so each route of the hazard
    becomes ``unfinished`` under the hazard's tracker. A diverging hazard with no tracker
    is a fault of the matrix (``LookupError``), never silently classified.
    """
    out = dict(verdicts)
    for hazard, codes in _hazard_codes(verdicts).items():
        if len(codes) < 2:
            continue
        tracker = _HAZARD_TRACKERS.get(hazard)
        if tracker is None:
            raise LookupError(f"hazard {hazard!r} raises several codes {sorted(codes)}: no tracker")
        for name, v in verdicts.items():
            if v.hazard == hazard and v.status == "construction_limited":
                out[name] = replace(
                    v,
                    status="unfinished",
                    tracker=tracker,
                    reason=f"{v.reason}; the hazard raises {len(codes)} codes across routes "
                    f"({', '.join(sorted(codes))}), one hazard needs one code",
                )
    return out


def check_disposition(cell: Cell, disposition: Disposition) -> None:
    """Raise ``AssertionError`` when a disposition breaks the matrix's own contract.

    Per leg: a refuser beside a runner needs an explanatory status; one hazard refused with
    several codes, across stages and ingresses alike, is unfinished everywhere it is raised;
    and a supported verdict cannot contradict a capability the compatibility catalog marks
    not applicable or refused without a recorded supersession.
    """
    for method, verdicts in disposition.legs.items():
        runners = [n for n, v in verdicts.items() if isinstance(v.outcome, Runs)]
        for name, v in verdicts.items():
            if runners and not isinstance(v.outcome, Runs):
                assert v.status in _EXPLAINS_SPLIT, (
                    f"{cell.id}/{method}: {name} {v.status} cannot explain a split"
                )
        for hazard, codes in _hazard_codes(verdicts).items():
            if len(codes) > 1:
                for name, v in verdicts.items():
                    if v.hazard == hazard:
                        assert v.status == "unfinished" and v.tracker, (
                            f"{cell.id}/{method}: hazard {hazard!r} raises {sorted(codes)} "
                            f"but {name} is {v.status} without a tracker"
                        )
        if runners:
            _check_supported_against_catalog(cell, method)


def _check_supported_against_catalog(cell: Cell, method: str) -> None:
    from tests.compatibility_catalog import MATRIX

    for cap in catalog_capabilities(cell, method):
        status = MATRIX[cap][cell.base].status
        assert status != "na", f"{cell.id}: runs where the catalog says {cap} is not applicable"
        assert status != "refused" or (cap, cell.base) in _CATALOG_SUPERSEDED, (
            f"{cell.id}: runs where the catalog refuses {cap} x {cell.base} (no recorded reason)"
        )


_EXPLAINS_SPLIT = frozenset(
    {"source_limited", "not_expressible", "construction_limited", "unfinished", "unsound"}
)
