"""Tests for increment.tables' estimate adapters and CoefTable renderers.

installed in the default dev environment. ``estimates_to_readout`` and
``_liftestimate_to_row`` are dependency-free and must work without the extra.
Tests that exercise rendering are guarded with
``pytest.importorskip("coeftable")`` so they skip cleanly without it.
"""

from __future__ import annotations

import re
import warnings
from datetime import date
from fractions import Fraction
from functools import cache
from html.parser import HTMLParser
from typing import Any, TypedDict, get_args

import pytest

from increment.breakout.estimates import (
    BreakoutEstimate,
    DailyLiftEstimate,
    _copy_common_fields,
)
from increment.breakout.projection import to_frame
from increment.estimation.inference import _joint_additive_bounds
from increment.estimation.results import Estimate, LiftEstimate, RelativeConfidenceSet
from increment.estimators import AlwaysValid, estimate_sequential
from increment.semantics.unit_cycle import UnitCycleTApproximation
from increment.tables import (
    _result_presentation,
    contrast_results_to_readout,
    estimates_to_readout,
    readout_table,
    synthesis_table,
)
from tests.sequential_cases import capture, records, registration


def _certified_row(alpha=0.05):
    reg = registration(alpha=Fraction(alpha).limit_denominator())
    snapshot = capture(
        reg,
        records([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24),
    )
    return estimate_sequential(snapshot, AlwaysValid(registration=reg)).results[0]


def _estimate(metric, group_id, method, value, lb=None, ub=None, estimand="itt"):
    level = 0.95 if lb is not None else None
    return LiftEstimate(
        metric=metric,
        group_id=group_id,
        method=method,
        method_role="decision",
        lift=Estimate(value=value, lb=lb, ub=ub, level=level),
        estimand=estimand,
    )


def _breakout_estimate(
    metric,
    group_id,
    method,
    dimension,
    dimension_value,
    value,
    lb=None,
    ub=None,
    source=None,
    excluded=None,
):
    level = 0.95 if lb is not None else None
    return BreakoutEstimate(
        metric=metric,
        group_id=group_id,
        method=method,
        method_role="decision",
        dimension=dimension,
        dimension_value=dimension_value,
        source=source,
        lift=None if excluded is not None else Estimate(value=value, lb=lb, ub=ub, level=level),
        excluded=excluded,
    )


def _daily_estimate(
    metric,
    group_id,
    method,
    ds,
    value,
    lb=None,
    ub=None,
    dimension=None,
    dimension_value=None,
    source=None,
    ds_basis="calendar",
    estimand="itt",
):
    level = 0.95 if lb is not None else None
    unavailable = "few_units" if value != value else None
    return DailyLiftEstimate(
        metric=metric,
        group_id=group_id,
        method=method,
        method_role="decision",
        ds=ds,
        sampling_available=True,
        lift=None if unavailable is not None else Estimate(value=value, lb=lb, ub=ub, level=level),
        unavailable=unavailable,
        dimension=dimension,
        dimension_value=dimension_value,
        source=source,
        ds_basis=ds_basis,
        estimand=estimand,
    )


def _normalize_table_id(html):
    """Strip great_tables' per-``.gt()``-call random table id from *html*.

    Each render gets a fresh id in both an ``id="..."`` attribute and every
    CSS selector - call-count noise, not render content, so equality
    comparisons between two separately-rendered HTML strings normalize it out first.
    """
    match = re.search(r'id="([a-zA-Z0-9]+)"', html)
    if match is None:
        return html
    return html.replace(match.group(1), "TABLEID")


def _group_headers(html):
    """Extract visible coeftable group-heading cell text."""
    cells = re.findall(
        r"<(?:td|th)[^>]*\bgt_group_heading\b[^>]*>(.*?)</(?:td|th)>",
        html,
        flags=re.DOTALL,
    )
    return [re.sub(r"<[^>]+>", "", cell).strip() for cell in cells]


def test_liftestimate_to_row_maps_fields():
    """value/lb/ub/metric map to lift/lower/higher/method per the brief's adapter spec."""
    est = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)
    row = estimates_to_readout([est])[0]
    assert row["metric"] == "revenue"
    assert row["method"] == "unadjusted"
    assert row["lift"] == 0.12
    assert row["lower"] == 0.02
    assert row["higher"] == 0.22
    assert row["group_id"] == "T"


def test_liftestimate_to_row_preserves_analysis_population():
    assigned = _estimate("revenue", "T", "unadjusted", 0.12)
    triggered = assigned.model_copy(update={"analysis_population": "triggered"})

    assert [row["analysis_population"] for row in estimates_to_readout([assigned, triggered])] == [
        "assigned",
        "triggered",
    ]


def test_readout_table_disambiguates_assigned_and_triggered_rows():
    pytest.importorskip("coeftable")
    assigned = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)
    triggered = assigned.model_copy(
        update={
            "analysis_population": "triggered",
            "lift": Estimate(value=0.50, lb=0.30, ub=0.70, level=0.95),
        }
    )
    html = readout_table(estimates_to_readout([assigned, triggered])).gt().as_raw_html()

    assert "(assigned)" in html
    assert "(triggered)" in html


def test_readout_table_population_labels_align_trend_keys():
    pytest.importorskip("coeftable")
    import pandas as pd

    assigned = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)
    triggered = assigned.model_copy(
        update={
            "analysis_population": "triggered",
            "lift": Estimate(value=0.50, lb=0.30, ub=0.70, level=0.95),
        }
    )
    assigned_trend = [
        _daily_estimate(
            "revenue",
            "T",
            "unadjusted",
            date(2024, 1, day),
            value,
            lb=value - 0.05,
            ub=value + 0.05,
        )
        for day, value in ((1, 0.08), (2, 0.12))
    ]
    triggered_trend = [
        _daily_estimate(
            "revenue",
            "T",
            "unadjusted",
            date(2024, 1, day),
            value + 0.30,
            lb=value + 0.25,
            ub=value + 0.35,
        )
        for day, value in ((1, 0.08), (2, 0.12))
    ]
    assigned_trend_frame = to_frame(assigned_trend, model=DailyLiftEstimate)
    triggered_trend_frame = to_frame(triggered_trend, model=DailyLiftEstimate)
    assert isinstance(assigned_trend_frame, pd.DataFrame)
    assert isinstance(triggered_trend_frame, pd.DataFrame)
    assert assigned_trend_frame["analysis_population"].eq("assigned").all()
    triggered_trend_frame["analysis_population"] = "triggered"
    trend_frame = pd.concat(
        [assigned_trend_frame, triggered_trend_frame],
        ignore_index=True,
    )

    html = (
        readout_table(
            estimates_to_readout([assigned, triggered]),
            trend=trend_frame,
        )
        .gt()
        .as_raw_html()
    )

    assert "revenue (assigned)" in html
    assert "revenue (triggered)" in html


def test_readout_table_rejects_duplicate_rows_without_population_identity():
    pytest.importorskip("coeftable")
    row = estimates_to_readout([_estimate("revenue", "T", "unadjusted", 0.12)])[0]
    duplicate = dict(row)
    duplicate.pop("analysis_population")

    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table([duplicate, duplicate])
    assert exc_info.value.code == "tables.readout_table_ambiguous"


def test_liftestimate_to_row_stat_sig_excludes_zero():
    """stat_sig is True iff the interval excludes 0."""
    sig = _estimate("m", "T", "unadjusted", 0.1, lb=0.02, ub=0.18)
    not_sig = _estimate("m", "T", "unadjusted", 0.1, lb=-0.05, ub=0.25)
    assert estimates_to_readout([sig])[0]["stat_sig"] is True
    assert estimates_to_readout([not_sig])[0]["stat_sig"] is False


def test_liftestimate_to_row_stat_sig_one_sided_greater_checks_only_lower_tail():
    """The bug excludes() has for one-sided results: an interval entirely
    BELOW 0 'excludes' it (both tails clear), but a 'greater' test must
    fail - the metric moved the wrong way."""
    from increment.estimation.inference import infer_lift

    # Deliberately construct a harm case: treatment worse than control,
    # tested one-sided "greater" (asking "did it improve?").
    est = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.05 - 0.15,
        se_t=0.03,
        se_c=0.04,
        alternative="greater",
    )
    lift = est.require_lift()
    assert lift.ub is not None and lift.ub < 0.0  # interval entirely below 0
    assert est.require_lift().excludes(0.0) is True  # the old (wrong) check would say "significant"
    assert estimates_to_readout([est])[0]["stat_sig"] is False  # the fixed check says no


@pytest.mark.parametrize(
    "estimate",
    [
        _breakout_estimate(
            "revenue", "T", "unadjusted", "country", "US", 0.2, lb=0.1, ub=0.3
        ).model_copy(update={"prior_shrunk": True}),
        _daily_estimate(
            "revenue", "T", "unadjusted", date(2025, 1, 1), 0.2, lb=0.1, ub=0.3
        ).model_copy(update={"sampling_available": None}),
    ],
)
def test_legacy_prior_bound_breakout_and_unknown_daily_sampling_refuse(estimate):
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as raised:
        estimates_to_readout([estimate])
    assert raised.value.code == "readout.legacy.sampling_unreconstructible"
    assert raised.value.context["remedy"] == "recompute_from_source"


def test_prior_free_legacy_breakout_sampling_remains_readable():
    estimate = _breakout_estimate(
        "revenue", "T", "unadjusted", "country", "US", 0.2, lb=0.1, ub=0.3
    ).model_copy(update={"sampling_available": None, "prior_shrunk": False})
    (row,) = estimates_to_readout([estimate])
    assert row["stat_sig"] is True


def test_liftestimate_to_row_stat_sig_one_sided_less_checks_only_upper_tail():
    from increment.estimation.inference import infer_lift

    est = infer_lift(
        metric="latency",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.15 - 0.05,
        se_t=0.03,
        se_c=0.04,
        alternative="less",
    )
    lift = est.require_lift()
    assert lift.lb is not None and lift.lb > 0.0  # interval entirely above 0
    assert est.require_lift().excludes(0.0) is True
    assert estimates_to_readout([est])[0]["stat_sig"] is False


def test_liftestimate_to_row_null_lift_shifts_the_decision():
    """A shifted null_lift moves stat_sig even though the interval itself
    is unchanged - the guardrail case: not significant vs 0 two-sided,
    but confidently non-inferior vs -1% one-sided greater."""
    from increment.estimation.inference import infer_lift

    two_sided = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.02 - 0.0,
        se_t=0.01,
        se_c=0.01,
    )
    assert estimates_to_readout([two_sided])[0]["stat_sig"] is False

    guardrail = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.02 - 0.0,
        se_t=0.01,
        se_c=0.01,
        alternative="greater",
        null_lift=-0.01,
    )
    row = estimates_to_readout([guardrail])[0]
    assert row["null_lift"] == -0.01
    assert row["stat_sig"] is True


def test_liftestimate_to_row_null_abs_decision_uses_abs_endpoints():
    """When null_abs is set, stat_sig reads the ADDITIVE interval against
    it - never the relative one: a relative interval comfortably above 0
    still fails when the abs interval crosses the absolute boundary."""
    from increment.estimation.inference import infer_lift

    crossing = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.15 - 0.05,
        se_t=0.01,
        se_c=0.01,
        alternative="greater",
        abs_diff=-0.5,
        abs_se=0.1,
        null_abs=-0.01,
    )
    # The relative branch would say True - proving the abs branch decides.
    lift = crossing.require_lift()
    assert lift.lb is not None and lift.lb > 0.0
    assert crossing.abs_lb is not None and crossing.abs_lb < -0.01
    row = estimates_to_readout([crossing])[0]
    assert row["null_abs"] == -0.01
    assert row["stat_sig"] is False

    clear = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.15 - 0.05,
        se_t=0.01,
        se_c=0.01,
        alternative="greater",
        abs_diff=0.02,
        abs_se=0.005,
        null_abs=-0.01,
    )
    assert clear.abs_lb is not None and clear.abs_lb > -0.01
    assert estimates_to_readout([clear])[0]["stat_sig"] is True


def test_stat_sig_abs_unavailable_when_abs_se_none_is_false_not_crash():
    """D4: no abs_se means the additive decision is UNAVAILABLE - stat_sig
    is False, never a crash and never a silent fallback to the relative
    interval (which here would read True)."""
    from increment.estimation.inference import infer_lift

    est = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.15 - 0.05,
        se_t=0.01,
        se_c=0.01,
        alternative="greater",
        null_abs=-0.01,
    )
    assert est.abs_lb is None and est.abs_ub is None
    lift = est.require_lift()
    assert lift.lb is not None and lift.lb > -0.01
    row = estimates_to_readout([est])[0]
    assert row["null_abs"] == -0.01
    assert row["stat_sig"] is False


def test_liftestimate_to_row_null_lift_defaults_to_zero_for_breakout_estimate():
    """BreakoutEstimate never carries null_lift/alternative (flat model,
    one-sided testing not built for that path yet) - defaults preserve
    today's two-sided-vs-0 behavior."""
    est = _breakout_estimate("revenue", "T", "unadjusted", "country", "US", 0.12, lb=0.02, ub=0.22)
    row = estimates_to_readout([est])[0]
    assert row["null_lift"] == 0.0
    assert row["stat_sig"] is True


def test_liftestimate_to_row_point_only_gives_null_bounds():
    """A point-only Estimate (no lb/ub) maps to nullable bounds."""
    est = _estimate("m", "T", "unadjusted", 0.1)
    row = estimates_to_readout([est])[0]
    assert row["lower"] is None
    assert row["higher"] is None


def _binomial_conversion_row(n, successes, *, group_id, metric="conv", experiment_id="exp1"):
    """A centered group_summary row for a genuinely binary (0/1)
    conversion arm, ``successes`` out of ``n``."""
    from increment.estimation.armstats import centered_row_from_raw_sums

    return centered_row_from_raw_sums(
        {
            "experiment_id": experiment_id,
            "metric": metric,
            "group_id": group_id,
            "n": n,
            "sum_y": float(successes),
            "sum_y2": float(successes),  # y in {0, 1}: y**2 == y
            "successes": successes,
            "sum_x": None,
            "sum_x2": None,
            "sum_xy": None,
            "sum_den": None,
            "sum_den2": None,
            "sum_yden": None,
        }
    )


def _binomial_lift_estimate(x_c, n_c, x_t, n_t, **kwargs):
    """A real ``LiftEstimate`` from the exact binomial risk-ratio
    method, via ``estimate_lift`` on a genuinely binary conversion
    metric - never hand-assembled, so its ``binomial_set`` is exactly
    what production code persists."""
    from increment.estimation.engine import estimate_lift
    from increment.semantics.models import ConversionMetric

    rows = [
        _binomial_conversion_row(n_c, x_c, group_id="control"),
        _binomial_conversion_row(n_t, x_t, group_id="treatment"),
    ]
    computation = estimate_lift(
        metrics=[ConversionMetric(name="conv", entity="user", fact="conv")],
        summary=rows,
        control_group="control",
        **kwargs,
    )
    assert not computation.failures, computation.failures
    return computation.results[0]


class TestLiftEstimateToRowBinomialSetOnly:
    """A set-only exact-binomial row (``lift=None``, an observed
    zero-control-count cell) must carry its persisted confidence set's
    bounds, level and significance verdict, not flatten to
    lower=higher=level=None, stat_sig=False - that discards a real
    confidence set that may well exclude the null."""

    def test_zero_control_count_emits_the_sets_own_bounds_and_level(self):
        est = _binomial_lift_estimate(x_c=0, n_c=200, x_t=100, n_t=200)
        assert est.lift is None
        assert est.binomial_set is not None
        row = estimates_to_readout([est])[0]
        assert row["lift"] is None
        assert row["lower"] == pytest.approx(est.binomial_set.lower)
        assert row["higher"] == est.binomial_set.upper
        assert row["level"] == pytest.approx(est.binomial_set.level)

    @pytest.mark.parametrize(
        ("alternative", "role", "coverage"),
        [("two-sided", None, "95% "), ("greater", "guardrail", "95% one-sided")],
    )
    def test_zero_control_count_table_discloses_binomial_set_coverage(
        self, alternative, role, coverage
    ):
        pytest.importorskip("coeftable")
        from increment.tables import _format_confidence_set

        est = _binomial_lift_estimate(
            x_c=0, n_c=200, x_t=100, n_t=200, alternative=alternative
        ).model_copy(update={"role": role})
        rows = estimates_to_readout([est])
        before = dict(rows[0])

        table = readout_table(rows)
        html = table.gt().as_raw_html()

        assert coverage in html
        complete = _format_confidence_set(
            None,
            relative=None,
            binomial=est.binomial_set,
            unavailable=None,
            scale="relative",
            lift=est.lift,
        )
        assert complete.startswith("95% ")
        if role == "guardrail":
            shown = _rendered_column(table, "Confidence set")[0].replace("\\", "")
            assert shown.startswith("95% one-sided:")
            assert shown.endswith(", ∞)")
            assert est.abs_reference_kind == "score"
            assert est.abs_lb is not None
            assert f"[{est.abs_lb:.3g}, ∞)" in html
        assert rows[0] == before
        assert rows[0]["level"] == pytest.approx(0.9 if role == "guardrail" else 0.95)

    def test_routine_numerical_assumption_stays_in_evidence_without_a_result_marker(self):
        pytest.importorskip("coeftable")
        est = _binomial_lift_estimate(x_c=0, n_c=200, x_t=100, n_t=200)

        table = readout_table(estimates_to_readout([est]))
        html = table.gt().as_raw_html()

        assert "conditional on deployed SciPy/Boost special-function error model" in html
        assert "¹" not in _rendered_column(table, "Result")[0]
        assert "<tfoot>" not in html
        assert isinstance(table, __import__("coeftable").CoefTable)
        assert any(getattr(column, "label", None) == "Result" for column in table.columns)
        assert not any(
            getattr(column, "label", None) == "Qualification" for column in table.columns
        )

    def test_zero_control_count_confident_separation_is_stat_sig(self):
        """Control never converted (0/200); treatment converted at 50%
        (100/200) - the confidence set clears the null even with no
        finite point. This used to hard-code stat_sig=False."""
        est = _binomial_lift_estimate(x_c=0, n_c=200, x_t=100, n_t=200)
        assert est.stat_sig() is True
        assert estimates_to_readout([est])[0]["stat_sig"] is True

    def test_zero_control_count_thin_data_is_not_stat_sig(self):
        """A thin zero-control-count cell (n=5 each arm) has a confidence
        set wide enough to include the null - stat_sig stays False, not
        flipped to True just because a set exists."""
        est = _binomial_lift_estimate(x_c=0, n_c=5, x_t=1, n_t=5)
        assert est.stat_sig() is False
        assert estimates_to_readout([est])[0]["stat_sig"] is False

    def test_breakout_estimate_set_only_row_matches_the_liftestimate_verdict(self):
        """The table adapter reports the breakout cell's own binomial-aware verdict,
        derived from its persisted binomial_set, and it equals the LiftEstimate's."""
        lift_est = _binomial_lift_estimate(x_c=0, n_c=200, x_t=100, n_t=200)
        breakout_est = BreakoutEstimate(
            metric=lift_est.metric,
            group_id=lift_est.group_id,
            method=lift_est.method,
            method_role=lift_est.method_role,
            dimension="country",
            dimension_value="US",
            reference_kind="binomial",
            lift=None,
            binomial_set=lift_est.binomial_set,
        )
        row = estimates_to_readout([breakout_est])[0]
        assert row["stat_sig"] is True
        assert row["stat_sig"] is breakout_est.stat_sig() is lift_est.stat_sig()
        assert row["lower"] == pytest.approx(lift_est.binomial_set.lower)
        assert row["higher"] == lift_est.binomial_set.upper
        assert row["level"] == pytest.approx(lift_est.binomial_set.level)

    def test_a_set_admitted_at_a_structural_null_refuses_another_null_in_every_adapter(self):
        """At a billion units per arm and ``alpha = 1e-7`` the float margin dominates the tail
        level; a control arm of all successes still rejects a null ratio of two on its
        Clopper-Pearson bound alone, so production cuts and persists that row. Re-read at the
        unshifted null -- a ``LiftEstimate`` copy, or a ``BreakoutEstimate`` twin carrying the
        same set -- every adapter raises the refusal a fresh inversion at that null raises,
        rather than reporting the margin-floored non-rejection its tails would read."""
        from increment.estimation.binomial_rr import FINITE_SAMPLE_MAX_ARM_SIZE, BinomialDataError

        n = FINITE_SAMPLE_MAX_ARM_SIZE
        est = _binomial_lift_estimate(
            x_c=n, n_c=n, x_t=5, n_t=n, alpha=1e-7, alternative="less", null_lift=1.0
        )
        assert est.binomial_set is not None and est.binomial_set.decision_alpha == 1e-7
        assert est.stat_sig() is True
        assert estimates_to_readout([est])[0]["stat_sig"] is True

        retested = est.model_copy(update={"null_lift": 0.0})
        twin = BreakoutEstimate(
            metric=est.metric,
            group_id=est.group_id,
            method=est.method,
            method_role=est.method_role,
            alternative="less",
            dimension="country",
            dimension_value="US",
            reference_kind="binomial",
            lift=est.lift,
            binomial_set=est.binomial_set,
        )
        codes = set()
        for consumer in (retested.stat_sig, retested.p_value):
            with pytest.raises(BinomialDataError) as exc_info:
                consumer()
            codes.add(exc_info.value.code)
        for row in (retested, twin):
            with pytest.raises(BinomialDataError) as exc_info:
                estimates_to_readout([row])
            codes.add(exc_info.value.code)
        assert codes == {"estimation.binomial.tail_unrepresentable"}


class TestNullAbsPrecedesBinomialSet:
    """A row can carry BOTH a persisted ``binomial_set`` (exact-binomial
    reference) and a ``null_abs`` guardrail (an absolute-margin
    secondary estimated on a binomial-eligible metric) -- production
    populates both on the same ``DailyLiftEstimate``
    (``breakout/estimates.py``'s ``_daily_lift_rows_for_slice``, from
    ``policy.null_abs`` and ``estimate.binomial_set``). ``LiftEstimate.
    stat_sig()`` decides such a row on ``null_abs`` first and never
    reaches the binomial branch; the table adapter must reach the exact
    same verdict for the flat ``DailyLiftEstimate``/``BreakoutEstimate``
    twin of that row, not flip it by testing ``binomial_set`` first."""

    def test_daily_lift_estimate_matches_liftestimate_null_abs_verdict(self):
        """20/200 vs 60/200 with null_abs=0.2: the additive interval
        [0.124, 0.276] straddles 0.2, so the null_abs guardrail reports
        not-significant even though the relative binomial set clears its
        own (unshifted) null comfortably -- the two branches disagree,
        so getting the precedence right is the only way to pass."""
        lift_est = _binomial_lift_estimate(x_c=20, n_c=200, x_t=60, n_t=200, null_abs=0.2)
        assert lift_est.null_abs is not None
        assert lift_est.binomial_set is not None
        assert lift_est.stat_sig() is False

        daily_est = DailyLiftEstimate(
            metric=lift_est.metric,
            group_id=lift_est.group_id,
            method=lift_est.method,
            method_role=lift_est.method_role,
            ds=date(2024, 1, 1),
            lift=lift_est.lift,
            binomial_set=lift_est.binomial_set,
            null_abs=lift_est.null_abs,
            abs_lb=lift_est.abs_lb,
            abs_ub=lift_est.abs_ub,
            abs_diff=lift_est.abs_diff,
            abs_se=lift_est.abs_se,
            alternative=lift_est.alternative,
            null_lift=lift_est.null_lift,
            reference_kind=lift_est.reference_kind,
            sampling_available=True,
        )
        assert daily_est.stat_sig() is lift_est.stat_sig()
        assert estimates_to_readout([daily_est])[0]["stat_sig"] is lift_est.stat_sig()


def _nonpositive_cuped_breakout_segment(*, mean_shift: float) -> BreakoutEstimate:
    """One CUPED-adjusted breakout segment whose adjusted arm means are negative, cut
    from a real ``estimate_lift`` row; ``mean_shift`` sets the treatment contrast."""
    from increment.estimation.armstats import ArmStats
    from increment.estimation.engine import Method, estimate_lift
    from increment.semantics.models import MeanMetric
    from tests.estimation.test_engine import _summary_df

    n, var_x, var_y = 1000, 1.0, 25.0
    cov_xy = 0.5 * (var_x * var_y) ** 0.5

    def arm(mean_y: float, mean_x: float, group_id: str) -> ArmStats:
        sum_y, sum_x = n * mean_y, n * mean_x
        return ArmStats.from_raw_sums(
            study_id="e",
            metric="rev",
            group_id=group_id,
            n=n,
            sum_y=sum_y,
            sum_y2=var_y * (n - 1) + sum_y**2 / n,
            sum_x=sum_x,
            sum_x2=var_x * (n - 1) + sum_x**2 / n,
            sum_xy=cov_xy * (n - 1) + sum_x * sum_y / n,
        )

    (row,) = estimate_lift(
        [MeanMetric(name="rev", entity="user", fact="rev")],
        _summary_df([arm(-2.0, 0.0, "control"), arm(-2.0 + mean_shift, 0.1, "treatment")]),
        control_group="control",
        methods=[Method(name="cuped", variance_reduction="cuped")],
    ).results
    assert row.relative_unavailable_reason == "nonpositive_arm_mean" and row.null_abs is None
    from increment.breakout.estimates import _breakout_estimate_row

    return _breakout_estimate_row(
        row,
        dimension="country",
        dimension_value="US",
        source=None,
        n_treat=1000,
        n_control=1000,
        low_reliability=False,
    )


def _rendered_column(table: Any, label: str) -> list[str]:
    """The per-row display strings behind the table column labelled ``label``."""
    (column,) = [c for c in table.columns if getattr(c, "label", None) == label]
    return list(table.data[column.column].tolist())


class TestAdditiveZeroDecisionsThroughTheAdapter:
    """A nonpositive-mean cell with no margin decides on its additive interval; the
    adapter and its consumers read that decision, its scale and its availability."""

    def test_significant_cuped_segment_reports_its_verdict(self):
        cell = _nonpositive_cuped_breakout_segment(mean_shift=1.0)
        assert cell.stat_sig() is True
        (row,) = estimates_to_readout([cell])
        assert row["stat_sig"] is True
        assert row["decision_scale"] == "absolute"
        assert row["decision_available"] is True

    def test_non_rejecting_cuped_segment_is_an_available_non_rejection(self):
        cell = _nonpositive_cuped_breakout_segment(mean_shift=0.05)
        assert cell.stat_sig() is False
        (row,) = estimates_to_readout([cell])
        assert row["stat_sig"] is False
        assert row["decision_scale"] == "absolute"
        assert row["decision_available"] is True

    def test_unavailable_verdict_renders_as_unavailable(self):
        est = _binomial_lift_estimate(x_c=0, n_c=200, x_t=100, n_t=200).model_copy(
            update={"sampling_available": False}
        )
        assert est.stat_sig() is None
        (row,) = estimates_to_readout([est])
        assert row["stat_sig"] is None and row["decision_available"] is False


def test_estimates_to_readout_preserves_order_and_count():
    """estimates_to_readout maps 1:1, preserving order."""
    ests = [
        _estimate("a", "T", "unadjusted", 0.1, lb=0.0, ub=0.2),
        _estimate("b", "T", "unadjusted", -0.05, lb=-0.1, ub=0.0),
    ]
    rows = estimates_to_readout(ests)
    assert len(rows) == 2


def test_estimates_to_readout_preserves_lift_family_metadata():
    est = _estimate("revenue", "T", "unadjusted", 0.1, lb=0.0, ub=0.2).model_copy(
        update={
            "role": "secondary",
            "discovery": True,
            "family_axes": ("metric", "arm"),
            "family_q": 0.1,
            "family_threshold": 0.05,
        }
    )
    (row,) = estimates_to_readout([est])
    assert row["role"] == "secondary"
    assert row["discovery"] is True
    assert row["family_axes"] == ("metric", "arm")
    assert row["family_q"] == pytest.approx(0.1)
    assert row["family_threshold"] == pytest.approx(0.05)


def test_estimates_to_readout_preserves_breakout_family_metadata():
    est = _breakout_estimate(
        "revenue", "T", "unadjusted", "country", "US", 0.1, lb=0.0, ub=0.2
    ).model_copy(
        update={
            "role": "exploratory",
            "discovery": False,
            "family_axes": ("metric", "arm", "segment"),
            "family_q": 0.05,
            "family_threshold": 0.025,
        }
    )
    (row,) = estimates_to_readout([est])
    assert row["role"] == "exploratory"
    assert row["discovery"] is False
    assert row["family_axes"] == ("metric", "arm", "segment")
    assert row["family_q"] == pytest.approx(0.05)
    assert row["family_threshold"] == pytest.approx(0.025)


def _valid_estimate(
    metric="revenue", group_id="T", prior=None, preferred_direction=None, null_lift=0.0
):
    """A well-formed Normal estimate for posterior-qualified readout tests."""
    from increment.estimation.inference import infer_lift

    return infer_lift(
        metric=metric,
        group_id=group_id,
        method="unadjusted",
        method_role="decision",
        log_rr=_VALID_LOG_T - _VALID_LOG_C,
        se_t=_VALID_SE_T,
        se_c=_VALID_SE_C,
        prior=prior,
        preferred_direction=preferred_direction,
        null_lift=null_lift,
    )


_VALID_LOG_T = 0.15
_VALID_SE_T = 0.03
_VALID_LOG_C = 0.05
_VALID_SE_C = 0.04


def test_estimates_to_readout_qualifies_only_stored_posterior_values():
    from increment.estimation.inference import Normal

    no_prior = _valid_estimate()
    (no_prior_row,) = estimates_to_readout([no_prior])
    assert no_prior_row["posterior_chance_to_beat"] is None
    assert no_prior_row["posterior_risk_if_shipped"] is None
    assert no_prior_row["posterior_prob_favorable"] is None
    assert no_prior_row["posterior_components"] is None
    assert not {"chance_to_beat", "risk_if_shipped", "prob_favorable"} & no_prior_row.keys()

    posterior = _valid_estimate(prior=Normal(mu=0.0, sigma=0.1))
    (row,) = estimates_to_readout([posterior])
    assert row["posterior_chance_to_beat"] == pytest.approx(posterior.chance_to_beat())
    assert row["posterior_risk_if_shipped"] == pytest.approx(posterior.risk_if_shipped())
    assert row["posterior_prob_favorable_reason_code"] == (
        "estimation.posterior.favorable_direction_required"
    )
    assert "chance_to_beat" not in row
    assert "risk_if_shipped" not in row


def test_legacy_unrepresentable_loss_preserves_independent_table_queries():
    import json
    import math

    from increment.estimation.inference import infer_lift
    from increment.estimation.priors import Normal

    row = infer_lift(
        metric="legacy",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=709.75,
        se_t=0.28,
        se_c=0.28,
        alpha=0.99,
        prior=Normal(mu=709.75, sigma=100),
        preferred_direction="decrease",
    )
    assert row.risk_if_shipped_favorable() == math.inf
    assert all(
        value is not None and math.isfinite(value)
        for value in (
            row.posterior_estimate,
            row.posterior_lb,
            row.posterior_ub,
        )
    )
    saved = row.model_dump_json()
    sibling = _valid_estimate(
        metric="sibling", prior=Normal(mu=0, sigma=0.1), preferred_direction="increase"
    )
    projected, other = estimates_to_readout([row, sibling])
    assert projected["lift"] == row.require_lift().value
    assert projected["posterior_available"] is True
    assert projected["posterior_chance_to_beat"] == row.chance_to_beat_favorable()
    assert projected["posterior_risk_if_shipped"] is None
    assert projected["posterior_risk_if_shipped_reason_code"] == (
        "estimation.posterior.numerical_unavailable"
    )
    assert projected["posterior_risk_if_shipped_reason_context"] == {
        "operation": "risk_if_shipped_favorable",
        "reason": "result_unrepresentable",
    }
    encoded = projected["posterior_queries"]
    assert isinstance(encoded, str)
    successful, unavailable = json.loads(encoded)
    assert successful["value"] == projected["posterior_chance_to_beat"]
    assert successful["code"] is None
    assert unavailable["value"] is None
    assert unavailable["context"] == projected["posterior_risk_if_shipped_reason_context"]
    assert other["posterior_risk_if_shipped"] == sibling.risk_if_shipped_favorable()
    assert row.model_dump_json() == saved


def test_readout_uses_stored_posterior_for_clustered_and_binomial_rows():
    from increment.estimation.engine import Method
    from increment.estimation.inference import Normal
    from increment.estimation.results import LiftEstimate

    posterior = _valid_estimate(
        metric="conv",
        prior=Normal(mu=0.0, sigma=0.1),
    )
    clustered = LiftEstimate.model_validate(
        {**posterior.model_dump(mode="python"), "n_clusters": 3}
    )
    exact = _binomial_lift_estimate(
        x_c=10,
        n_c=100,
        x_t=20,
        n_t=100,
        methods=[Method(name="unadjusted", conversion_inference="finite_sample")],
    )
    assert exact.binomial_set is not None
    payload = posterior.model_dump(mode="python")
    payload.update(
        reference_kind="binomial",
        lift=exact.lift,
        binomial_set=exact.binomial_set,
    )
    binomial = LiftEstimate.model_validate(payload)

    (clustered_row, binomial_row) = estimates_to_readout([clustered, binomial])
    for estimate, rendered in (
        (clustered, clustered_row),
        (binomial, binomial_row),
    ):
        assert estimate.posterior_available is True
        assert rendered["posterior_chance_to_beat"] == pytest.approx(estimate.chance_to_beat())
        assert rendered["posterior_risk_if_shipped"] == pytest.approx(estimate.risk_if_shipped())


def test_estimates_to_readout_preserves_direction_aware_stored_posterior():
    from increment.estimation.inference import Normal, infer_lift

    est = infer_lift(
        metric="latency",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=-0.10,
        se_t=0.03,
        se_c=0.04,
        alternative="less",
        preferred_direction="decrease",
        prior=Normal(mu=0.0, sigma=0.1),
    )
    (row,) = estimates_to_readout([est])
    assert row["posterior_chance_to_beat"] == pytest.approx(est.chance_to_beat_favorable())
    assert row["posterior_risk_if_shipped"] == pytest.approx(est.risk_if_shipped_favorable())
    assert row["posterior_prob_favorable"] == pytest.approx(est.prob_favorable())


def test_neutral_metric_with_one_sided_alternative_keeps_chance_to_beat():
    from increment.estimation.inference import Normal, infer_lift

    est = infer_lift(
        metric="latency",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=-0.10,
        se_t=0.03,
        se_c=0.04,
        alternative="less",
        prior=Normal(mu=0.0, sigma=0.1),
    )
    (row,) = estimates_to_readout([est])
    assert row["posterior_chance_to_beat"] == pytest.approx(est.chance_to_beat())
    assert row["posterior_risk_if_shipped"] == pytest.approx(est.risk_if_shipped())


def test_estimates_to_readout_preserves_persisted_favorable_probability_at_shifted_null():
    from increment.estimation.inference import Normal, infer_lift

    est = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.10,
        se_t=0.04,
        se_c=0.03,
        null_lift=0.08,
        preferred_direction="increase",
        prior=Normal(mu=0.0, sigma=0.1),
    )
    assert est.posterior_prob_favorable == pytest.approx(est.prob_favorable())
    assert est.posterior_prob_favorable != pytest.approx(est.chance_to_beat())
    (row,) = estimates_to_readout([est])
    assert row["posterior_prob_favorable"] == est.posterior_prob_favorable


def test_estimates_to_readout_preserves_breakout_and_daily_posterior_probability():

    from increment.estimation.inference import Normal, infer_lift

    lift = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.10,
        se_t=0.04,
        se_c=0.03,
        preferred_direction="increase",
        prior=Normal(mu=0.0, sigma=0.1),
    )
    breakout = BreakoutEstimate(
        **_copy_common_fields(lift),
        dimension="country",
        dimension_value="US",
        source="observed",
    )
    daily = DailyLiftEstimate(
        **_copy_common_fields(lift),
        ds=date(2025, 1, 1),
    )
    for row_model in (breakout, daily):
        (row,) = estimates_to_readout([row_model])
        assert row["posterior_prob_favorable"] == lift.posterior_prob_favorable


def test_readout_rows_keep_canonical_mixture_components_for_every_result_view():
    from increment._canonical import canonical_json_bytes
    from increment.estimation.inference import infer_lift
    from increment.estimation.priors import MixturePrior

    lift = infer_lift(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=0.1,
        se_t=0.04,
        se_c=0.03,
        preferred_direction="increase",
        prior=MixturePrior(weights=(0.4, 0.6), means=(0.0, 0.1), sigmas=(0.02, 0.15)),
    )
    assert lift.posterior_components is not None
    expected = canonical_json_bytes(lift.posterior_components.model_dump(mode="json")).decode()
    breakout = BreakoutEstimate(
        **_copy_common_fields(lift), dimension="country", dimension_value="US", source="observed"
    )
    daily = DailyLiftEstimate(**_copy_common_fields(lift), ds=date(2025, 1, 1))
    for estimate in (lift, breakout, daily):
        (row,) = estimates_to_readout([estimate])
        assert row["posterior_components"] == expected


def test_estimates_to_readout_keeps_posterior_values_missing_without_direction():
    (row,) = estimates_to_readout([_valid_estimate()])
    assert row["posterior_prob_favorable"] is None


def test_estimates_to_readout_leaves_posterior_values_missing_for_breakout_and_sequential():
    breakout = _breakout_estimate(
        "revenue", "T", "unadjusted", "country", "US", 0.12, lb=0.02, ub=0.22
    )
    (breakout_row,) = estimates_to_readout([breakout])
    assert breakout_row["posterior_chance_to_beat"] is None
    sequential = _certified_row()
    (sequential_row,) = estimates_to_readout([sequential])
    assert sequential_row["posterior_chance_to_beat"] is None
    assert sequential_row["posterior_risk_if_shipped"] is None


def test_readout_table_renders_two_metrics_one_method():
    """A two-metric, one-method frame renders and shows both metric labels."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("signups", "T", "unadjusted", -0.05, lb=-0.12, ub=0.03),
    ]
    rows = estimates_to_readout(ests)
    table = readout_table(rows)
    html = table.gt().as_raw_html()
    assert "revenue" in html
    assert "signups" in html
    assert "Lift %" in html


def test_readout_table_marks_known_multiplicity_when_other_status_is_missing():
    pytest.importorskip("coeftable")
    known, missing = estimates_to_readout(
        [
            _estimate("m", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
            _estimate("other", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        ]
    )
    known["multiplicity_status"] = "exploratory_unadjusted"
    missing["multiplicity_status"] = None

    html = readout_table([known, missing]).gt().as_raw_html()

    assert "m¹" in html
    assert "other¹" not in html


def test_readout_table_treats_pandas_na_as_missing_multiplicity_status():
    pytest.importorskip("coeftable")
    import pandas as pd

    rows: list[dict[str, object]] = [
        dict(row)
        for row in estimates_to_readout(
            [
                _estimate("m", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
                _estimate("other", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
            ]
        )
    ]
    rows[0]["multiplicity_status"] = "exploratory_unadjusted"
    rows[1]["multiplicity_status"] = pd.NA

    html = readout_table(rows).gt().as_raw_html()

    assert "m¹" in html
    assert "other¹" not in html


def test_readout_table_disambiguates_metric_colliding_with_status_marker():
    pytest.importorskip("coeftable")
    exploratory, declared = estimates_to_readout(
        [
            _estimate("m", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
            _estimate("m¹", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        ]
    )
    exploratory["multiplicity_status"] = "exploratory_unadjusted"
    declared["multiplicity_status"] = "declared_plan"

    html = readout_table([exploratory, declared]).gt().as_raw_html()

    assert "m¹ (Exploratory, unadjusted for multiplicity)" in html
    assert "m¹ (Declared plan)" in html


def test_readout_table_marks_declared_plan_when_other_status_is_missing():
    pytest.importorskip("coeftable")
    declared, missing = estimates_to_readout(
        [
            _estimate("planned", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
            _estimate("unknown", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        ]
    )
    declared["multiplicity_status"] = "declared_plan"
    missing["multiplicity_status"] = None

    html = readout_table([declared, missing]).gt().as_raw_html()

    assert "planned¹" in html
    assert "unknown¹" not in html


def test_readout_table_disambiguates_metric_matching_generated_suffix():
    pytest.importorskip("coeftable")
    rows = estimates_to_readout(
        [
            _estimate("m", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
            _estimate("m¹", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
            _estimate(
                "m¹ (Unknown multiplicity status)",
                "T",
                "unadjusted",
                0.12,
                lb=0.02,
                ub=0.22,
            ),
        ]
    )
    rows[0]["multiplicity_status"] = "exploratory_unadjusted"
    rows[1]["multiplicity_status"] = None
    rows[2]["multiplicity_status"] = None

    html = readout_table(rows).gt().as_raw_html()

    assert "m¹ (Exploratory, unadjusted for multiplicity)" in html
    assert "m¹ (Unknown multiplicity status)" in html
    assert "m¹ (Unknown multiplicity status) [row 2]" in html


def test_readout_table_splits_columns_for_two_methods():
    """Two distinct method values produce a split-column table."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("revenue", "T", "adjusted", 0.10, lb=0.03, ub=0.17),
    ]
    rows = estimates_to_readout(ests)
    table = readout_table(rows)
    html = table.gt().as_raw_html()
    assert "unadjusted" in html
    assert "adjusted" in html


def test_readout_table_nest_by_method_stacks_methods():
    """nest_by='method' stacks methods as row values instead of splitting
    them into side-by-side columns - the inverse layout of the default
    'arm' behavior exercised above, for a single-arm, two-method frame."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("revenue", "T", "adjusted", 0.10, lb=0.03, ub=0.17),
    ]
    rows = estimates_to_readout(ests)
    table = readout_table(rows, nest_by="method")
    html = table.gt().as_raw_html()
    # Stacked as row content, not a column-spanner header - the inverse of
    # test_readout_table_splits_columns_for_two_methods above.
    assert 'gt_row gt_center">unadjusted' in html
    assert 'gt_row gt_center">adjusted' in html
    assert 'gt_column_spanner">unadjusted' not in html
    assert 'gt_column_spanner">adjusted' not in html


def test_readout_table_handles_missing_ci_bounds():
    """A row with no CI (NaN lower/higher) renders without raising."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("signups", "T", "unadjusted", 0.05),  # point-only -> NaN bounds
    ]
    rows = estimates_to_readout(ests)
    table = readout_table(rows)
    html = table.gt().as_raw_html()
    assert "signups" in html


def test_readout_table_list_of_dicts_raises_no_warning():
    """The primary list[dict] path (as produced by estimates_to_readout) must
    render without triggering great_tables' pyarrow-experimental warning or
    any other UserWarning - it builds a pandas frame internally."""
    pytest.importorskip("coeftable")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        table = readout_table(rows)
        html = table.gt().as_raw_html()
    assert "revenue" in html


def test_readout_table_accepts_a_prebuilt_pandas_frame():
    """A caller-supplied pandas DataFrame is used as-is, no pandas import in
    the module itself, and rendering it raises no warning."""
    pytest.importorskip("coeftable")
    pd = pytest.importorskip("pandas")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    frame = pd.DataFrame(estimates_to_readout(ests))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        table = readout_table(frame)
        html = table.gt().as_raw_html()
    assert "revenue" in html


def test_readout_table_accepts_a_prebuilt_pyarrow_table():
    """A caller-supplied pyarrow Table is passed through narwhals as-is.
    great_tables warns unconditionally on pyarrow input; that warning is
    upstream and expected here, so it's asserted explicitly."""
    pytest.importorskip("coeftable")
    pa = pytest.importorskip("pyarrow")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    frame = pa.Table.from_pylist(estimates_to_readout(ests))
    table = readout_table(frame)
    with pytest.warns(UserWarning, match="experimental"):
        html = table.gt().as_raw_html()
    assert "revenue" in html


def test_estimates_to_readout_with_breakout_estimate_adds_segment_columns():
    """A BreakoutEstimate row carries `segment` (dimension_value) and
    `dimension` alongside the same keys `_liftestimate_to_row` produces -
    it has every field that function reads, so it flows through the same
    duck-typed path with two extra keys layered on top."""
    est = _breakout_estimate(
        "purchase_rate", "T", "unadjusted", "country", "US", 0.20, lb=0.05, ub=0.35
    )
    rows = estimates_to_readout([est])
    assert len(rows) == 1
    assert rows[0]["segment"] == "US"
    assert rows[0]["dimension"] == "country"
    assert rows[0]["metric"] == "purchase_rate"
    assert rows[0]["method"] == "unadjusted"
    assert rows[0]["lift"] == 0.20
    assert rows[0]["lower"] == 0.05
    assert rows[0]["higher"] == 0.35
    assert rows[0]["group_id"] == "T"
    assert "source" not in rows[0]  # BreakoutEstimate.source defaults to None


def test_estimates_to_readout_with_breakout_estimate_source_column():
    """A BreakoutEstimate carrying a `source` (e.g. from a breakout
    view, which always resolves one) adds a
    `source` column too, disambiguating two breakouts that share a
    `dimension`/`dimension_value` but resolve to different FactSources."""
    est = _breakout_estimate(
        "purchase_rate", "T", "unadjusted", "plan_tier", "pro", 0.20, source="billing_events"
    )
    rows = estimates_to_readout([est])
    assert rows[0]["source"] == "billing_events"


def test_estimates_to_readout_with_breakout_estimate_excluded_none_for_a_live_row():
    """A real, live BreakoutEstimate (from a normal estimated cell) gets an
    `excluded` key set to `None`, meaningful here (the "not excluded" signal),
    so the key is always present, never omitted."""
    est = _breakout_estimate("purchase_rate", "T", "unadjusted", "country", "US", 0.20)
    rows = estimates_to_readout([est])
    assert rows[0]["excluded"] is None


def test_estimates_to_readout_with_breakout_estimate_excluded_reason_column():
    """A dense NaN row `run_breakout` emits for an excluded cell carries
    its `ExclusionReason` through to the readout row; the readout layer
    used to drop it entirely."""
    est = _breakout_estimate(
        "purchase_rate",
        "T",
        "unadjusted",
        "country",
        "MX",
        float("nan"),
        excluded="no_control_arm",
    )
    rows = estimates_to_readout([est])
    assert rows[0]["excluded"] == "no_control_arm"


def test_estimates_to_readout_lift_estimate_has_no_excluded_key():
    """A plain `LiftEstimate` row has no `excluded` concept at all: the
    key is absent, not `None`, same as `segment`/`dimension`/`source`."""
    est = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)
    rows = estimates_to_readout([est])
    assert "excluded" not in rows[0]


def test_estimates_to_readout_daily_estimate_carries_ds():
    """A DailyLiftEstimate row keeps the type's defining axis: each row
    carries its own `ds`, so a 2-day list stays distinguishable by day
    rather than only by order."""
    ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 2), 0.08, lb=0.01, ub=0.15),
    ]
    rows = estimates_to_readout(ests)
    assert [row["ds"] for row in rows] == [date(2024, 1, 1), date(2024, 1, 2)]


def test_estimates_to_readout_daily_estimate_has_no_excluded_key():
    """DailyLiftEstimate has no `excluded` field, so its row omits the key
    entirely - a defaulted `None` would falsely read as "real estimate" for
    a NaN daily row, breaking the documented `excluded` contract."""
    est = _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11)
    rows = estimates_to_readout([est])
    assert "excluded" not in rows[0]


def test_estimates_to_readout_mixed_list_of_lift_and_breakout_estimates():
    """A mixed list of LiftEstimate and BreakoutEstimate converts correctly:
    the LiftEstimate row has no segment/dimension keys (absent, not None),
    while the BreakoutEstimate row does - detected per-row by duck-typing
    on `dimension_value` (the two share no base class to `isinstance` on)."""
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _breakout_estimate("revenue", "T", "unadjusted", "country", "US", 0.20, lb=0.05, ub=0.35),
    ]
    rows = estimates_to_readout(ests)
    assert len(rows) == 2
    assert "segment" not in rows[0]
    assert "dimension" not in rows[0]
    assert rows[1]["segment"] == "US"
    assert rows[1]["dimension"] == "country"


def test_estimates_to_readout_mixed_list_frame_has_nan_for_missing_segment():
    """Downstream, `pd.DataFrame(data)` - exactly what readout_table's
    list-input branch builds internally - turns the LiftEstimate row's
    absent segment/dimension keys into NaN instead of raising."""
    pd = pytest.importorskip("pandas")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _breakout_estimate("revenue", "T", "unadjusted", "country", "US", 0.20, lb=0.05, ub=0.35),
    ]
    frame = pd.DataFrame(estimates_to_readout(ests))
    assert frame.loc[0, "segment"] != frame.loc[0, "segment"]  # NaN != NaN
    assert frame.loc[1, "segment"] == "US"


def test_readout_table_nest_by_segment_builds_for_single_method():
    """nest_by='segment' nests by the `segment` column and splits by
    `group_id` (arm) - the per-segment lift breakdown for one method."""
    pytest.importorskip("coeftable")
    ests = [
        _breakout_estimate(
            "purchase_rate", "T", "unadjusted", "country", "US", 0.12, lb=0.02, ub=0.22
        ),
        _breakout_estimate(
            "purchase_rate", "T", "unadjusted", "country", "GB", 0.05, lb=-0.02, ub=0.12
        ),
    ]
    rows = estimates_to_readout(ests)
    table = readout_table(rows, nest_by="segment")
    html = table.gt().as_raw_html()
    assert "US" in html
    assert "GB" in html


def test_readout_table_nest_by_segment_with_trend_renders_per_segment_sparklines():
    """The headline use case (`examples/breakout.py`): `nest_by='segment'`
    plus a dimensioned trend renders one sparkline per segment row - the
    success-path counterpart to
    `test_readout_table_trend_dimensioned_frame_raises_for_default_nest_by`,
    which only exercises the raise branch."""
    pytest.importorskip("coeftable")
    ests = [
        _breakout_estimate(
            "purchase_rate", "T", "unadjusted", "country", "US", 0.12, lb=0.02, ub=0.22
        ),
        _breakout_estimate(
            "purchase_rate", "T", "unadjusted", "country", "GB", 0.05, lb=-0.02, ub=0.12
        ),
    ]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate(
            "purchase_rate",
            "T",
            "unadjusted",
            date(2024, 1, 1),
            0.10,
            lb=0.00,
            ub=0.20,
            dimension="country",
            dimension_value="US",
        ),
        _daily_estimate(
            "purchase_rate",
            "T",
            "unadjusted",
            date(2024, 1, 2),
            0.12,
            lb=0.02,
            ub=0.22,
            dimension="country",
            dimension_value="US",
        ),
        _daily_estimate(
            "purchase_rate",
            "T",
            "unadjusted",
            date(2024, 1, 1),
            0.03,
            lb=-0.05,
            ub=0.11,
            dimension="country",
            dimension_value="GB",
        ),
        _daily_estimate(
            "purchase_rate",
            "T",
            "unadjusted",
            date(2024, 1, 2),
            0.05,
            lb=-0.02,
            ub=0.12,
            dimension="country",
            dimension_value="GB",
        ),
    ]
    table = readout_table(rows, nest_by="segment", trend=trend_ests, trend_label="Trend")
    html = table.gt().as_raw_html()
    assert "US" in html
    assert "GB" in html
    assert "Trend" in html


def test_readout_table_nest_by_segment_raises_for_multiple_methods():
    """nest_by='segment' has nowhere to put a method axis - CoefTable is
    inherently 2-axis, and segment/arm already occupy both slots. `data`
    spanning more than one method must raise loudly."""
    pytest.importorskip("coeftable")
    ests = [
        _breakout_estimate(
            "purchase_rate", "T", "unadjusted", "country", "US", 0.12, lb=0.02, ub=0.22
        ),
        _breakout_estimate("purchase_rate", "T", "cuped", "country", "US", 0.10, lb=0.03, ub=0.17),
    ]
    rows = estimates_to_readout(ests)
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(rows, nest_by="segment")
    assert exc_info.value.code == "tables.readout_table_nest"


@pytest.fixture(scope="module")
def country_breakout():
    """A run breakout readout over US, CA and a missing country, plus MX, which
    has one unit per arm and so stays as a count-excluded row."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    from increment import AnalysisPlan, MetricSpec, Randomized, View, from_frame, run
    from increment.errors import IncrementWarning

    rng = np.random.default_rng(7)
    rows = [
        {"u": f"{seg}{arm}{i}", "arm": arm, "country": seg, "revenue": float(rng.normal(10, 2))}
        for seg in ("US", "CA", None)
        for arm in ("control", "treatment")
        for i in range(60)
    ]
    rows += [
        {"u": f"MX{arm}", "arm": arm, "country": "MX", "revenue": 10.0}
        for arm in ("control", "treatment")
    ]
    experiment, reader = from_frame(
        pl.DataFrame(rows),
        shape="summary",
        unit="u",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="revenue")],
        breakouts=["country"],
        plan=AnalysisPlan(primary="revenue"),
    )
    view = View(view="breakout", grain="total")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IncrementWarning)
        return run(experiment.with_views(view), reader).readout(view)


def test_readout_table_nests_a_breakout_readout_by_segment_by_default(country_breakout):
    pytest.importorskip("coeftable")

    table = readout_table(country_breakout)
    table.gt().as_raw_html()

    assert table.nest == "segment"
    assert len(table.data) == 4


def test_readout_table_breakout_nested_by_arm_refusal_routes_to_segment(country_breakout):
    pytest.importorskip("coeftable")
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(country_breakout, nest_by="arm")

    assert exc_info.value.code == "tables.readout_table_ambiguous"
    assert "nest_by" in exc_info.value.context["route"]  # ty: ignore[unsupported-operator]


def test_readout_table_shows_the_missing_segment_label_as_written(country_breakout):
    """``__null__`` reads as written."""
    pytest.importorskip("coeftable")

    html = readout_table(country_breakout, nest_by="segment").gt().as_raw_html()

    assert "__null__" in html
    assert "<strong>null</strong>" not in html


def test_readout_table_keeps_empty_and_literal_quote_segments_distinct():
    """A whole-window row, which has no segment, an empty-string segment and a
    segment written as two quote characters each keep their own row and trend."""
    pytest.importorskip("coeftable")

    cells = ((None, None, 0.11, 2), ("country", "", 0.22, 3), ("country", '""', 0.33, 4))
    rows = estimates_to_readout(
        [
            _estimate("revenue", "T", "unadjusted", lift, lb=lift - 0.05, ub=lift + 0.05)
            if dimension is None
            else _breakout_estimate(
                "revenue",
                "T",
                "unadjusted",
                dimension,
                segment,
                lift,
                lb=lift - 0.05,
                ub=lift + 0.05,
            )
            for dimension, segment, lift, _days in cells
        ]
    )
    # Each segment's trend covers its own number of days, so a sparkline's points say whose it is.
    trend = [
        _daily_estimate(
            "revenue",
            "T",
            "unadjusted",
            date(2024, 1, day),
            0.05,
            lb=0.0,
            ub=0.1,
            dimension=dimension,
            dimension_value=segment,
        )
        for dimension, segment, _lift, days in cells
        for day in range(1, days + 1)
    ]

    html = readout_table(rows, nest_by="segment", trend=trend).gt().as_raw_html()

    shown = []
    for row in re.findall(r"<tr.*?</tr>", html, flags=re.S):
        text = " ".join(_Dom(row).text.split())
        for _dimension, _segment, lift, _days in cells:
            effect = f"+{lift * 100:.1f}%"
            if effect in text:
                (points,) = re.findall(r'<polyline points="([^"]*)"', row)
                label = text.partition(effect)[0].removeprefix("revenue").strip()
                shown.append((lift, label, len(points.split())))
    assert sorted((lift, days) for lift, _label, days in shown) == [(0.11, 2), (0.22, 3), (0.33, 4)]
    labels = {lift: label for lift, label, _days in shown}
    assert len(set(labels.values())) == 3
    assert labels[0.11] == "" and labels[0.22] == '""'


def test_readout_table_trend_renders_sparkline_column():
    """A breakout frame plus a matching trend frame renders a sparkline
    column labelled `trend_label`, containing at least one inline SVG."""
    pytest.importorskip("coeftable")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 2), 0.08, lb=0.01, ub=0.15),
    ]
    table = readout_table(rows, trend=trend_ests)
    html = table.gt().as_raw_html()
    assert "Trend" in html
    assert "<svg" in html


def test_readout_table_trend_none_matches_omitting_the_argument():
    """`trend=None` (explicit) renders byte-identical HTML to a call that
    omits `trend` entirely - both build off the same shared rows list.
    great_tables assigns a fresh random id per `.gt()` call, so that
    token is normalized out before comparing (see `_normalize_table_id`)."""
    pytest.importorskip("coeftable")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    html_default = _normalize_table_id(readout_table(rows).gt().as_raw_html())
    html_explicit_none = _normalize_table_id(readout_table(rows, trend=None).gt().as_raw_html())
    assert html_default == html_explicit_none


def test_readout_table_trend_accepts_daily_lift_estimates_sequence():
    """A raw `Sequence[DailyLiftEstimate]` and its `to_frame()` equivalent
    produce identical HTML, modulo great_tables' per-call random id (see
    `_normalize_table_id`)."""
    pytest.importorskip("coeftable")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 2), 0.08, lb=0.01, ub=0.15),
    ]
    html_from_list = _normalize_table_id(readout_table(rows, trend=trend_ests).gt().as_raw_html())
    trend_frame = to_frame(trend_ests, model=DailyLiftEstimate)
    html_from_frame = _normalize_table_id(readout_table(rows, trend=trend_frame).gt().as_raw_html())
    assert html_from_list == html_from_frame


def test_readout_table_trend_missing_key_column_raises():
    """A trend frame missing a required key column (here `group_id`, the
    nest column unsegmented rows default to) raises ValueError naming it."""
    pytest.importorskip("coeftable")
    pd = pytest.importorskip("pandas")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    trend_frame = pd.DataFrame(
        {
            "metric": ["revenue"],
            "ds": [date(2024, 1, 1)],
            "lift": [0.05],
            "lb": [-0.01],
            "ub": [0.11],
        }
    )
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(rows, trend=trend_frame)
    assert exc_info.value.code == "tables.readout_table_trend_missing_key_columns"
    assert exc_info.value.context["missing"] == ("group_id",)


def test_readout_table_trend_dimensioned_frame_raises_for_default_nest_by():
    """A dimensioned trend frame (carrying `segment`) passed with the
    default nest_by, which is 'arm' for unsegmented rows, raises: `segment`
    isn't a nest_by='arm' grouping key, so per-day segment rows would
    collapse onto the same (metric, group_id, ds) key - the highest-value
    misuse case."""
    pytest.importorskip("coeftable")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate(
            "revenue",
            "T",
            "unadjusted",
            date(2024, 1, 1),
            0.05,
            lb=-0.01,
            ub=0.11,
            dimension="country",
            dimension_value="US",
        ),
        _daily_estimate(
            "revenue",
            "T",
            "unadjusted",
            date(2024, 1, 1),
            0.03,
            lb=-0.02,
            ub=0.08,
            dimension="country",
            dimension_value="GB",
        ),
    ]
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(rows, trend=trend_ests)
    assert exc_info.value.code == "tables.readout_table_trend_duplicate_rows"
    assert "segment" in exc_info.value.context["varying"]  # ty: ignore[unsupported-operator]


def test_readout_table_trend_collapsed_split_column_raises():
    """`data`'s split column (`method`) has one distinct value so
    `split_columns=None`, but the trend frame carries two - those merge
    under the reduced key set. The message names `method`, the column
    that actually varies, not a hardcoded label."""
    pytest.importorskip("coeftable")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate("revenue", "T", "adjusted", date(2024, 1, 1), 0.07, lb=0.01, ub=0.13),
    ]
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(rows, trend=trend_ests)
    assert exc_info.value.code == "tables.readout_table_trend_duplicate_rows"
    assert "method" in exc_info.value.context["varying"]  # ty: ignore[unsupported-operator]


def test_readout_table_trend_duplicate_rows_same_key_raises():
    """Two trend rows sharing every active grouping key (metric, group_id,
    method, ds) raise ValueError, independent of any dimension/collapsed-split cause."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("revenue", "T", "adjusted", 0.10, lb=0.03, ub=0.17),
    ]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.06, lb=-0.02, ub=0.12),
        _daily_estimate("revenue", "T", "adjusted", date(2024, 1, 1), 0.04, lb=-0.03, ub=0.10),
    ]
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(rows, trend=trend_ests)
    assert exc_info.value.code == "tables.readout_table_trend_duplicate_rows"
    assert exc_info.value.context["key"]["metric"] == "revenue"  # ty: ignore[not-subscriptable]


def test_readout_table_trend_missing_metric_renders_blank_without_raising():
    """A metric present in `data` but absent from `trend` (e.g. a newly
    added `d7_retention` metric with no daily history yet) renders a
    blank sparkline cell for that row instead of raising."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("d7_retention", "T", "unadjusted", 0.05, lb=-0.01, ub=0.11),
    ]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 2), 0.08, lb=0.01, ub=0.15),
    ]
    html = readout_table(rows, trend=trend_ests).gt().as_raw_html()
    assert "d7_retention" in html


def test_readout_table_trend_nan_point_renders_without_raising():
    """A NaN point in the middle of an otherwise-present series renders as
    a gap, not a crash - not asserted pixel-exact, just no raise and the
    metric still shows up in the output."""
    pytest.importorskip("coeftable")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate(
            "revenue",
            "T",
            "unadjusted",
            date(2024, 1, 2),
            float("nan"),
            lb=float("nan"),
            ub=float("nan"),
        ),
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 3), 0.09, lb=0.02, ub=0.16),
    ]
    html = readout_table(rows, trend=trend_ests).gt().as_raw_html()
    assert "revenue" in html


def test_readout_table_trend_mixed_ds_basis_raises():
    """A trend frame mixing a calendar-indexed and a cohort-indexed series
    raises, naming the mixed bases and each basis's metrics: a shared
    'ds' tick would name an observation date for one series and a unit's
    exposure date for the other."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("d7_retention", "T", "unadjusted", 0.05, lb=-0.01, ub=0.11),
    ]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate("revenue", "T", "unadjusted", date(2024, 1, 1), 0.05, lb=-0.01, ub=0.11),
        _daily_estimate(
            "d7_retention",
            "T",
            "unadjusted",
            date(2024, 1, 1),
            0.03,
            lb=-0.02,
            ub=0.08,
            ds_basis="cohort",
        ),
    ]
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(rows, trend=trend_ests)
    assert exc_info.value.code == "tables.readout_table_trend_mixed_ds_basis"
    assert exc_info.value.context["bases"] == ("calendar", "cohort")
    affected = exc_info.value.context["affected"]
    assert "d7_retention" in affected and "revenue" in affected  # ty: ignore[unsupported-operator]


def test_readout_table_trend_all_cohort_ds_basis_passes():
    """Every row 'cohort' is a SINGLE basis - the guard rejects mixing,
    not the cohort basis itself. A pure cohort-view trend renders."""
    pytest.importorskip("coeftable")
    ests = [_estimate("d7_retention", "T", "unadjusted", 0.05, lb=-0.01, ub=0.11)]
    rows = estimates_to_readout(ests)
    trend_ests = [
        _daily_estimate(
            "d7_retention",
            "T",
            "unadjusted",
            date(2024, 1, 1),
            0.03,
            lb=-0.02,
            ub=0.08,
            ds_basis="cohort",
        ),
        _daily_estimate(
            "d7_retention",
            "T",
            "unadjusted",
            date(2024, 1, 2),
            0.06,
            lb=0.01,
            ub=0.11,
            ds_basis="cohort",
        ),
    ]
    html = readout_table(rows, trend=trend_ests).gt().as_raw_html()
    assert "d7_retention" in html
    assert "<svg" in html


def test_readout_table_trend_without_ds_basis_column_passes():
    """A trend frame that never carried ds_basis at all (e.g. a hand-built
    frame) passes the guard unchanged - the column is optional."""
    pytest.importorskip("coeftable")
    pd = pytest.importorskip("pandas")
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    rows = estimates_to_readout(ests)
    trend_frame = pd.DataFrame(
        {
            "metric": ["revenue", "revenue"],
            "group_id": ["T", "T"],
            "ds": [date(2024, 1, 1), date(2024, 1, 2)],
            "lift": [0.05, 0.08],
            "lb": [-0.01, 0.01],
            "ub": [0.11, 0.15],
        }
    )
    html = readout_table(rows, trend=trend_frame).gt().as_raw_html()
    assert "revenue" in html
    assert "<svg" in html


def test_trend_table_renders_html():
    pytest.importorskip("coeftable")
    import datetime as dt

    import pandas as pd

    from increment.tables import trend_table

    frame = pd.DataFrame(
        {
            "metric": ["purchase_rate"] * 3,
            "grain": ["week"] * 3,
            "period": [dt.date(2026, 1, 5), dt.date(2026, 1, 12), dt.date(2026, 1, 19)],
            "period_complete": [True, True, False],
            "n": [100, 110, 40],
            "value": [0.10, 0.12, 0.11],
            "ci_lb": [0.08, 0.10, 0.06],
            "ci_ub": [0.12, 0.14, 0.16],
        }
    )
    table = trend_table(frame)
    html = table.gt().as_raw_html()
    assert "purchase_rate" in html


def test_trend_table_rejects_missing_columns():
    pytest.importorskip("coeftable")
    import pandas as pd

    from increment.errors import InvalidRequestError
    from increment.tables import trend_table

    with pytest.raises(InvalidRequestError) as exc_info:
        trend_table(pd.DataFrame({"metric": ["m"], "period": [None], "value": [1.0]}))
    assert exc_info.value.code == "tables.trend_table_missing"
    assert exc_info.value.context["missing"] == ("period_complete",)


def test_trend_table_headline_falls_back_per_metric_not_globally():
    # Metric A has a complete period; metric B has none. The fallback-to-
    # latest-period rule applies per metric, so B must not vanish from the headline.
    pytest.importorskip("coeftable")
    import pandas as pd

    from increment.tables import trend_table

    frame = pd.DataFrame(
        {
            "metric": ["metric_a", "metric_a", "metric_b", "metric_b"],
            "grain": ["week"] * 4,
            "period": [
                date(2026, 1, 5),
                date(2026, 1, 12),
                date(2026, 1, 5),
                date(2026, 1, 12),
            ],
            "period_complete": [True, False, False, False],
            "n": [100, 90, 50, 55],
            "value": [0.10, 0.11, 0.20, 0.22],
            "ci_lb": [0.08, 0.09, 0.18, 0.20],
            "ci_ub": [0.12, 0.13, 0.22, 0.24],
        }
    )
    html = trend_table(frame).gt().as_raw_html()
    assert "metric_a" in html
    assert "metric_b" in html


def test_trend_table_nests_by_dimension_column():
    pytest.importorskip("coeftable")
    import pandas as pd

    from increment.tables import trend_table

    frame = pd.DataFrame(
        {
            "metric": ["purchase_rate"] * 4,
            "grain": ["week"] * 4,
            "segment": ["US", "US", "DE", "DE"],
            "period": [
                date(2026, 1, 5),
                date(2026, 1, 12),
                date(2026, 1, 5),
                date(2026, 1, 12),
            ],
            "period_complete": [True, False, True, False],
            "n": [50, 45, 30, 28],
            "value": [0.15, 0.16, 0.25, 0.26],
            "ci_lb": [0.12, 0.13, 0.20, 0.21],
            "ci_ub": [0.18, 0.19, 0.30, 0.31],
        }
    )
    html = trend_table(frame).gt().as_raw_html()
    assert "US" in html
    assert "DE" in html


# Decision-stat polarity: dispatch keys on preferred_direction, not the
# test's tail. Constants named so expected values derive from the numbers.

# A decisive latency improvement: log lift -0.10 with posterior sd 0.02
# (z = -5), monitored under the DEFAULT two-sided test.
_LATENCY_LOG_LIFT = -0.10
_LATENCY_SE = 0.02


def _latency_estimate():
    """A decrease-preferred LiftEstimate under the default two-sided test,
    built via infer_lift so the posterior is recoverable. The SE is split
    evenly across arms (a zero-SE arm is refused by the degenerate-arm
    guard) so the combined log-scale SE is exactly _LATENCY_SE."""
    import math

    from increment.estimation.inference import infer_lift

    per_arm_se = _LATENCY_SE / math.sqrt(2.0)
    est = infer_lift(
        metric="latency_p50",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        log_rr=_LATENCY_LOG_LIFT - 0.0,
        se_t=per_arm_se,
        se_c=per_arm_se,
    )
    return est.model_copy(update={"preferred_direction": "decrease"})


def test_estimates_to_readout_does_not_recommend_unavailable_posterior():
    (row,) = estimates_to_readout([_latency_estimate()])
    assert row["posterior_chance_to_beat"] is None
    assert row["posterior_risk_if_shipped"] is None


# Absolute-scale rows (value_scale="absolute": LATE, compliance) must not
# render as percent under "Lift %".


def _late_estimate(value=2.5, lb=1.2, ub=3.8):
    return LiftEstimate(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        estimand="late",
        value_scale="absolute",
        scale="linear",
        lift=Estimate(value=value, lb=lb, ub=ub, level=0.95),
    )


def test_liftestimate_to_row_carries_estimand_and_value_scale():
    row = estimates_to_readout([_late_estimate()])[0]
    assert row["estimand"] == "late"
    assert row["value_scale"] == "absolute"
    # the metric column stays the raw name - render-side labels only
    assert row["metric"] == "revenue"


def test_liftestimate_to_row_estimand_defaults_for_breakout_estimate():
    row = estimates_to_readout(
        [_breakout_estimate("revenue", "T", "unadjusted", "country", "US", 0.12)]
    )[0]
    assert row["estimand"] == "itt"
    assert row["value_scale"] == "relative"


def test_readout_table_absolute_row_not_rendered_as_percent():
    """A $2.50 LATE must render as an absolute quantity, never '+250.0%'."""
    pytest.importorskip("coeftable")
    rows = estimates_to_readout(
        [_late_estimate().model_copy(update={"preferred_direction": "increase"})]
    )
    table = readout_table(rows)
    html = table.gt().as_raw_html()
    assert _rendered_column(table, "Result") == ["Improvement detected"]
    assert "+250.0%" not in html
    assert "+120.0%" not in html
    assert "2.50" in html
    assert "1.20" in html
    assert "3.80" in html


def test_readout_table_mixed_scales_render_each_row_on_its_own_scale():
    """A relative itt row and an absolute late row in one table: the itt
    row renders as percent, the late row as an absolute quantity."""
    pytest.importorskip("coeftable")
    itt = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)
    rows = estimates_to_readout([itt, _late_estimate()])
    html = readout_table(rows).gt().as_raw_html()
    assert "+12.0%" in html
    assert "+250.0%" not in html
    assert "2.50" in html


# Encouragement pipeline: run() -> estimates_to_readout -> readout_table
# must not collide itt/compliance/late rows.


def test_readout_table_encouragement_pipeline_renders_three_distinct_rows():
    """The documented pipeline on a real encouragement run(): itt,
    compliance, and late rows must land as three distinct table rows
    instead of crashing coeftable with a duplicate-row SpecError."""
    pytest.importorskip("coeftable")
    import pyarrow as pa

    from increment import readouts
    from increment.frame import from_unit_summary
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    units = [
        ("u01", "control", 10.0, 0),
        ("u02", "control", 12.0, 0),
        ("u03", "control", 9.0, 0),
        ("u04", "control", 20.0, 1),
        ("u05", "treatment", 25.0, 1),
        ("u06", "treatment", 30.0, 1),
        ("u07", "treatment", 28.0, 1),
        ("u08", "treatment", 15.0, 0),
    ]
    cols = list(zip(*units, strict=True))
    table = pa.table(dict(zip(["user_id", "variant", "revenue", "clicked"], cols, strict=True)))
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment only moves revenue via uptake"
        ),
        min_first_stage_z=0.5,
    )
    src = from_unit_summary(
        table,
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
        uptake="clicked",
        design=design,
    )
    results = readouts.run(src)
    assert {r.estimand for r in results} == {"itt", "compliance", "late"}
    rows = estimates_to_readout(results)
    html = readout_table(rows).gt().as_raw_html()
    assert "revenue (late)" in html
    assert "uptake (compliance)" in html
    assert "revenue" in html


def test_readout_table_disambiguates_same_estimand_on_both_scales():
    """An estimand emitted on BOTH scales for the same metric (late
    additive + late relative) must still land as two distinct rows."""
    pytest.importorskip("coeftable")
    late_abs = _late_estimate()
    late_rel = LiftEstimate(
        metric="revenue",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        estimand="late",
        value_scale="relative",
        lift=Estimate(value=0.25, lb=0.12, ub=0.38, level=0.95),
    )
    rows = estimates_to_readout([late_abs, late_rel])
    html = readout_table(rows).gt().as_raw_html()
    assert "revenue (late)" in html
    assert "+25.0%" in html
    assert "2.50" in html


# Forest coloring follows the metric's declared preferred_direction.


def test_readout_table_decrease_preferred_improvement_colored_favorable():
    """A significant latency drop must render in the favorable color, not
    the unfavorable one."""
    pytest.importorskip("coeftable")
    from coeftable.theme import DEFAULT

    html = readout_table(estimates_to_readout([_latency_estimate()])).gt().as_raw_html()
    assert DEFAULT.favorable in html
    assert DEFAULT.unfavorable not in html


def test_readout_table_without_preferred_direction_keeps_default_direction():
    """Rows lacking preferred_direction (None) leave coeftable's default
    higher_is_better untouched."""
    pytest.importorskip("coeftable")
    rows = estimates_to_readout([_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)])
    table = readout_table(rows)
    assert table.direction_for("revenue") == "higher_is_better"


# Rendered decision layer, interval levels, and row metadata.


def _inferred_estimate(
    metric,
    value,
    se,
    *,
    level=0.95,
    alternative="two-sided",
    null_lift=0.0,
    preferred_direction="increase",
    note=None,
    inference="fixed",
    ds=None,
):
    """A LiftEstimate whose interval IS the closed-form Normal quantile
    infer_lift would produce - so decision-stat methods work and rendered
    numbers can be checked against the methods' own output exactly."""
    import math

    from scipy.stats import norm

    log_mean = math.log1p(value)
    z = norm.ppf(0.5 + level / 2.0)
    return LiftEstimate(
        metric=metric,
        group_id="T",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(
            value=value,
            lb=math.expm1(log_mean - z * se),
            ub=math.expm1(log_mean + z * se),
            level=level,
            log_mean=log_mean,
            log_se=se,
        ),
        alternative=alternative,
        null_lift=null_lift,
        preferred_direction=preferred_direction,
        note=note,
        inference=inference,
        ds=ds,
    )


@pytest.mark.parametrize(
    ("scale", "alternative", "upper", "open_side", "alpha", "interval", "coverage"),
    [
        ("relative", "greater", 0.22, None, 0.1, "[+2.0%, ∞)", "95% one-sided"),
        ("absolute", "less", 0.22, None, 0.1, "(−∞, +0.22]", "95% one-sided"),
        ("relative", "greater", None, "upper", 0.02, "[+2.0%, ∞)", "98% one-sided"),
    ],
)
def test_guardrail_table_displays_only_the_tested_bound_without_changing_rows(
    scale, alternative, upper, open_side, alpha, interval, coverage
):
    pytest.importorskip("coeftable")
    estimate = LiftEstimate(
        metric="retention",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        role="guardrail",
        alternative=alternative,
        value_scale=scale,
        scale="linear",
        lift=Estimate(
            value=0.12, lb=0.02, ub=upper, open_side=open_side, alpha=alpha, level=1 - alpha
        ),
        abs_diff=0.12,
        abs_lb=0.02,
        abs_ub=0.22,
        abs_alpha=alpha,
        abs_reference_kind="normal",
    )
    rows = estimates_to_readout([estimate])
    before = dict(rows[0])

    table = readout_table(rows)
    html = table.gt().as_raw_html()

    assert interval in html
    assert coverage in html
    if open_side is not None:
        assert "99% one-sided" in html
        assert "all intervals 98% one-sided" not in html
    assert rows[0] == before
    assert rows[0]["level"] == pytest.approx(1 - alpha)
    assert "Result" in {getattr(column, "label", None) for column in table.columns}


class TestAdapterCarriesLevelNoteInference:
    def test_row_carries_interval_level(self):
        """One-sided/margin rows carry 90% intervals next to default 95%
        ones; dropping `level` made a mixed table render both identically."""
        row = estimates_to_readout([_inferred_estimate("m", 0.03, 0.02, level=0.90)])[0]
        assert row["level"] == pytest.approx(0.90)

    def test_point_only_row_has_none_level(self):
        row = estimates_to_readout([_estimate("m", "T", "unadjusted", 0.12)])[0]
        assert row["level"] is None

    def test_row_carries_note_and_inference(self):
        est = _inferred_estimate("m", 0.03, 0.02, note="guardrail caveat")
        row = estimates_to_readout([est])[0]
        assert row["note"] == "guardrail caveat"
        assert row["inference"] == "fixed"

    def test_ds_emitted_for_plain_liftestimate(self):
        """readouts.asof_lift returns plain LiftEstimates each stamped with
        ds; the adapter previously dropped it (the emission was nested in
        the dimension branch), collapsing an as-of series onto one key."""
        est = _inferred_estimate("m", 0.03, 0.02, ds=date(2025, 1, 3))
        rows = estimates_to_readout([est])
        assert rows[0]["ds"] == date(2025, 1, 3)

    def test_ds_absent_for_undated_liftestimate(self):
        rows = estimates_to_readout([_estimate("m", "T", "unadjusted", 0.12)])
        assert "ds" not in rows[0]


_SHIFTED_NULL_COLOR = "#E17C05"


def _orange_rule_count(table) -> int:
    return table.gt().as_raw_html().count(f'stroke="{_SHIFTED_NULL_COLOR}"')


def _assert_rendered_null_references(table, null_lifts: list[float]):
    html = table.gt().as_raw_html()
    svgs = re.findall(r"<svg\b.*?</svg>", html, flags=re.DOTALL)
    plots = [svg for svg in svgs if f'stroke="{_SHIFTED_NULL_COLOR}"' in svg]
    assert len(plots) == len(null_lifts)
    axis_null = re.search(r'<text x="([0-9.]+)"[^>]*>-5\.0%</text>', html)
    assert axis_null is not None
    axis_x = float(axis_null.group(1))

    rendered: list[tuple[float, float]] = []
    for svg in plots:
        view_box = re.search(r'viewBox="0 0 ([0-9.]+) [0-9.]+"', svg)
        reference = re.search(
            r'<line x1="([0-9.]+)" y1="0" x2="([0-9.]+)" y2="48" '
            r'stroke="#616161"[^>]*stroke-dasharray="2,2"',
            svg,
        )
        annotation = re.search(
            rf'<line x1="([0-9.]+)" y1="[^"]+" x2="([0-9.]+)" y2="[^"]+" '
            rf'stroke="{_SHIFTED_NULL_COLOR}"[^>]*stroke-width="2\.00" '
            r'stroke-dasharray="2,2"',
            svg,
        )
        assert view_box is not None and reference is not None and annotation is not None
        width = float(view_box.group(1))
        reference_x = float(reference.group(1))
        assert float(reference.group(2)) == pytest.approx(reference_x)
        assert reference_x == pytest.approx(width / 2)
        rendered.append((reference_x, float(annotation.group(1))))

    expected = sorted(
        reference_x + (null_lift / -0.05) * (axis_x - reference_x)
        for reference_x, null_lift in zip(
            [reference_x for reference_x, _ in rendered], null_lifts, strict=True
        )
    )
    assert sorted(annotation_x for _, annotation_x in rendered) == pytest.approx(
        expected, abs=0.003
    )


class TestRenderedDecisionStats:
    def test_stored_posterior_statistics_are_opt_in_and_explicitly_qualified(self):
        pytest.importorskip("coeftable")
        from increment.estimation.inference import Normal

        est = _valid_estimate(
            prior=Normal(mu=0.0, sigma=0.1),
            preferred_direction="increase",
            null_lift=-0.01,
        )
        rows = estimates_to_readout([est])
        default = readout_table(rows).gt().as_raw_html()
        assert "Posterior chance to beat" not in default
        assert "Posterior risk if shipped" not in default
        assert "Posterior P(favorable)" not in default

        opted_in = readout_table(rows, advisory=True).gt().as_raw_html()
        assert "Posterior chance to beat" in opted_in
        assert "Posterior risk if shipped" in opted_in
        assert "Posterior P(favorable)" in opted_in
        assert f"{est.chance_to_beat() * 100:.1f}%" in opted_in
        assert f"{est.risk_if_shipped() * 100:.1f}%" in opted_in

    def test_no_per_metric_verdict_column(self):
        pytest.importorskip("coeftable")
        est = _inferred_estimate(
            "retention", 0.001, 0.005, level=0.90, alternative="greater", null_lift=-0.05
        )
        html = readout_table(estimates_to_readout([est])).gt().as_raw_html()
        assert "Decision" not in html
        assert "pass vs" not in html

    def test_margin_met_while_interval_sits_wholly_below_zero(self):
        """A guardrail down 2% has its whole interval below the gray zero
        reference yet above the amber-orange -5% tested-null boundary. It reads
        as a negative effect while still meeting its declared margin."""
        pytest.importorskip("coeftable")
        guardrail = _inferred_estimate(
            "retention", -0.02, 0.004, level=0.90, alternative="greater", null_lift=-0.05
        )
        assert (
            guardrail.require_lift().ub is not None and guardrail.require_lift().ub < 0.0
        )  # wholly below 0
        rows = estimates_to_readout(
            # Contrast the gray zero-tested row with the guardrail's amber boundary.
            [guardrail, _inferred_estimate("conversion", 0.03, 0.004)]
        )
        assert rows[0]["stat_sig"] is True  # margin still met
        table = readout_table(rows)
        _assert_rendered_null_references(table, [-0.05])

    def test_unstored_probability_is_not_rendered(self):
        pytest.importorskip("coeftable")
        plain = _inferred_estimate("revenue", 0.03, 0.02)
        html = readout_table(estimates_to_readout([plain]), advisory=True).gt().as_raw_html()
        assert "Posterior P(favorable)" not in html

    def test_shifted_null_adds_default_orange_rule_and_keeps_zero_ref(self):
        pytest.importorskip("coeftable")
        table = readout_table(
            estimates_to_readout(
                [
                    _inferred_estimate(
                        "retention",
                        -0.02,
                        0.004,
                        level=0.90,
                        alternative="greater",
                        null_lift=-0.05,
                    )
                ]
            )
        )

        _assert_rendered_null_references(table, [-0.05])

    def test_out_of_range_shifted_null_expands_domain_and_renders_rule_in_viewport(self):
        pytest.importorskip("coeftable")
        table = readout_table(
            estimates_to_readout(
                [
                    _inferred_estimate(
                        "retention",
                        0.02,
                        0.004,
                        level=0.90,
                        alternative="greater",
                        null_lift=-0.5,
                    )
                ]
            )
        )
        html = table.gt().as_raw_html()
        assert _orange_rule_count(table) == 1
        (orange_svg,) = [
            svg
            for svg in re.findall(r"<svg\b.*?</svg>", html, flags=re.DOTALL)
            if f'stroke="{_SHIFTED_NULL_COLOR}"' in svg
        ]
        view_box = re.search(r'viewBox="0 0 ([0-9.]+) [0-9.]+"', orange_svg)
        rule = re.search(
            rf'<line x1="([0-9.]+)"[^>]+stroke="{_SHIFTED_NULL_COLOR}"',
            orange_svg,
        )
        assert view_box is not None and rule is not None
        assert 0.0 < float(rule.group(1)) < float(view_box.group(1))

    def test_mixed_nulls_annotate_only_shifted_row(self):
        pytest.importorskip("coeftable")
        rows = estimates_to_readout(
            [
                _inferred_estimate(
                    "retention",
                    -0.02,
                    0.004,
                    level=0.90,
                    alternative="greater",
                    null_lift=-0.05,
                ),
                _inferred_estimate("conversion", 0.03, 0.004),
            ]
        )
        table = readout_table(rows)

        _assert_rendered_null_references(table, [-0.05])

    def test_distinct_shifted_nulls_annotate_each_row(self):
        pytest.importorskip("coeftable")
        rows = estimates_to_readout(
            [
                _inferred_estimate(
                    "retention",
                    -0.02,
                    0.004,
                    level=0.90,
                    alternative="greater",
                    null_lift=-0.05,
                ),
                _inferred_estimate(
                    "latency",
                    -0.01,
                    0.004,
                    level=0.90,
                    alternative="greater",
                    null_lift=-0.03,
                ),
            ]
        )
        _assert_rendered_null_references(readout_table(rows), [-0.05, -0.03])

    def test_zero_and_nonfinite_nulls_add_no_orange_rule(self):
        pytest.importorskip("coeftable")
        rows = estimates_to_readout(
            [
                _inferred_estimate("revenue", 0.03, 0.02),
                _inferred_estimate("signups", 0.02, 0.02),
            ]
        )
        rows[1]["null_lift"] = float("inf")
        table = readout_table(rows)

        assert _orange_rule_count(table) == 0


class TestAsOfTrendPath:
    """readouts.asof_lift returns plain LiftEstimates with ds - previously
    unrenderable both ways (data= collapsed dates onto one key; trend=
    refused the model type)."""

    def test_whole_window_list_with_null_ds_refused_as_trend(self):
        pytest.importorskip("coeftable")
        headline = estimates_to_readout([_inferred_estimate("revenue", 0.05, 0.02)])
        from increment.errors import InvalidRequestError

        with pytest.raises(InvalidRequestError) as exc_info:
            readout_table(headline, trend=[_inferred_estimate("revenue", 0.05, 0.02)])
        assert exc_info.value.code == "tables.readout_table_trend_ds_all_null"


# Role-based grouping: `metric_group` is renamed `method`; `role`/`discovery`
# are adapter columns; `readout_table` groups rows by concise role labels via
# coeftable's `groups=`/`collapsible_groups=`.


def test_liftestimate_to_row_renames_metric_group_to_method():
    """`metric_group` is gone; `method` carries the same value. `role`/
    `discovery` default to None for a plain LiftEstimate."""
    est = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)
    row = estimates_to_readout([est])[0]
    assert row["method"] == "unadjusted"
    assert "metric_group" not in row
    assert row["role"] is None
    assert row["discovery"] is None


def test_liftestimate_to_row_carries_role_and_discovery():
    """A LiftEstimate stamped with a declared-plan role/discovery verdict
    carries both straight through to the row."""
    est = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22).model_copy(
        update={"role": "secondary", "discovery": True}
    )
    row = estimates_to_readout([est])[0]
    assert row["role"] == "secondary"
    assert row["discovery"] is True


def test_liftestimate_to_row_breakout_estimate_role_and_discovery():
    est = _breakout_estimate(
        "purchase_rate", "T", "unadjusted", "country", "US", 0.12, lb=0.02, ub=0.22
    ).model_copy(update={"role": "exploratory", "discovery": False})
    row = estimates_to_readout([est])[0]
    assert row["role"] == "exploratory"
    assert row["discovery"] is False


def test_estimates_to_readout_column_set_has_method_not_metric_group():
    ests = [_estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)]
    (row,) = estimates_to_readout(ests)
    assert "method" in row
    assert "metric_group" not in row
    assert "role" in row
    assert "discovery" in row


def test_readout_table_nest_by_method_still_works_after_rename():
    """nest_by='method' dispatches on the renamed `method` column, not the
    old `metric_group` name."""
    pytest.importorskip("coeftable")
    ests = [
        _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22),
        _estimate("revenue", "T", "adjusted", 0.10, lb=0.03, ub=0.17),
    ]
    rows = estimates_to_readout(ests)
    table = readout_table(rows, nest_by="method")
    html = table.gt().as_raw_html()
    assert 'gt_row gt_center">unadjusted' in html
    assert 'gt_row gt_center">adjusted' in html


def test_readout_table_nest_by_segment_raises_names_method_not_metric_group():
    """The nest_by='segment' single-method guard now names `method`."""
    pytest.importorskip("coeftable")
    ests = [
        _breakout_estimate(
            "purchase_rate", "T", "unadjusted", "country", "US", 0.12, lb=0.02, ub=0.22
        ),
        _breakout_estimate(
            "purchase_rate", "T", "adjusted", "country", "US", 0.11, lb=0.01, ub=0.21
        ),
    ]
    rows = estimates_to_readout(ests)
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        readout_table(rows, nest_by="segment")
    assert exc_info.value.code == "tables.readout_table_nest"


def _role_row(
    metric,
    role,
    *,
    discovery=None,
    level=0.95,
    inference="fixed",
    value=0.1,
    family_threshold=None,
):
    return {
        "metric": metric,
        "group_id": "T",
        "method": "unadjusted",
        "lift": value,
        "lower": value - 0.05,
        "higher": value + 0.05,
        "level": level,
        "stat_sig": True,
        "role": role,
        "discovery": discovery,
        "inference": inference,
        "family_threshold": family_threshold,
    }


class TestRoleGroupedDisclosure:
    """Role labels render as concise section headings."""

    def test_all_none_role_renders_ungrouped(self):
        pytest.importorskip("coeftable")
        rows = [_role_row("revenue", None), _role_row("signups", None)]
        headers = _group_headers(readout_table(rows).gt().as_raw_html())
        assert headers == []

    @pytest.mark.parametrize(
        ("role", "expected"),
        [
            ("primary", "Primary"),
            ("secondary", "Secondaries"),
            ("guardrail", "Guardrails"),
            ("unassigned", "Unassigned"),
            ("exploratory", "Exploratory"),
            (None, "Design-level"),
        ],
    )
    def test_group_heading_is_exact_concise_role_label(self, role, expected):
        pytest.importorskip("coeftable")
        rows = [_role_row("metric", role)]
        if role is None:
            rows.append(_role_row("planned", "primary"))
        headers = _group_headers(readout_table(rows).gt().as_raw_html())
        assert expected in headers
        assert all(" — " not in header for header in headers)
        assert all(
            not any(prose in header for prose in ("q=", "FCR", "BH", "discovery correction"))
            for header in headers
        )

    def test_mixed_table_no_declared_plan_row_gets_design_level_heading(self):
        pytest.importorskip("coeftable")
        rows = [_role_row("revenue", "primary"), _role_row("uptake", None)]
        headers = _group_headers(readout_table(rows).gt().as_raw_html())
        assert headers == ["Primary", "Design-level"]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param(
            {"discovery": False, "family_axes": ("metric",), "stat_sig": True},
            ("inconclusive", "Inconclusive"),
            id="family-false-precedes-stat-sig",
        ),
        pytest.param(
            {
                "discovery": True,
                "family_axes": ("metric",),
                "stat_sig": False,
                "decision_available": True,
                "alternative": "two-sided",
                "preferred_direction": "increase",
                "lift": 0.01,
            },
            ("favorable", "Improvement detected"),
            id="family-true-with-false-row-verdict",
        ),
        pytest.param(
            {"family_axes": ("metric",), "stat_sig": True},
            ("neutral", "Unavailable"),
            id="missing-family-verdict",
        ),
        pytest.param(
            {
                "discovery": True,
                "family_axes": ("metric",),
                "stat_sig": False,
                "decision_available": True,
                "alternative": "less",
                "preferred_direction": "increase",
                "lift": -0.01,
            },
            ("unfavorable", "Decline detected"),
            id="family-true-supported-adverse-direction",
        ),
        pytest.param(
            {"stat_sig": True, "decision_available": True, "lift": 0.1},
            ("detected", "Difference detected"),
            id="no-declared-direction",
        ),
        pytest.param(
            {
                "stat_sig": True,
                "decision_available": True,
                "alternative": "greater",
                "preferred_direction": "increase",
                "null_lift": -0.01,
                "lift": -0.005,
            },
            ("favorable", "Guardrail passed"),
            id="guardrail-pass-small-supported-loss",
        ),
        pytest.param(
            {
                "role": "guardrail",
                "stat_sig": True,
                "decision_available": True,
                "alternative": "less",
                "preferred_direction": "decrease",
                "null_lift": 0.0,
                "lift": -0.05,
            },
            ("favorable", "Guardrail passed"),
            id="guardrail-zero-margin",
        ),
        pytest.param(
            {
                "role": "guardrail",
                "discovery": True,
                "family_procedure": "bh",
                "stat_sig": False,
                "decision_available": True,
                "alternative": "greater",
                "preferred_direction": "increase",
                "null_lift": -0.02,
                "lift": -0.005,
            },
            ("favorable", "Guardrail passed"),
            id="guardrail-family-selected",
        ),
        pytest.param(
            {
                "stat_sig": False,
                "decision_available": True,
                "alternative": "greater",
                "preferred_direction": "increase",
                "null_lift": -0.01,
                "lift": -0.02,
            },
            ("inconclusive", "Inconclusive"),
            id="guardrail-failure-not-red",
        ),
        pytest.param(
            {"stat_sig": None, "decision_available": False},
            ("neutral", "Unavailable"),
            id="unavailable",
        ),
    ],
)
def test_result_presentation(row, expected):

    assert _result_presentation(row) == expected


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            {
                "value_scale": "absolute",
                "decision_scale": "absolute",
                "lift": 2.5,
                "lower": 1.2,
                "higher": 3.8,
            },
            ("favorable", "Improvement detected"),
        ),
        (
            {"null_lift": 0.10, "lift": 0.04, "lower": 0.02, "higher": 0.06},
            ("unfavorable", "Below threshold"),
        ),
        (
            {"decision_scale": "relative", "lift": 9.0, "relative_confidence_set": "disconnected"},
            ("detected", "Difference detected"),
        ),
    ],
)
def test_result_direction_respects_scale_threshold_and_confidence_geometry(extra, expected):
    from increment.estimation.inference import relative_confidence_set
    from increment.estimation.results import JointContrastReference

    if extra.get("relative_confidence_set") == "disconnected":
        extra = {
            **extra,
            "relative_confidence_set": relative_confidence_set(
                JointContrastReference(a=10, c=1, var_a=1, var_c=1, cov_ac=0)
            ),
        }
    row = {
        "stat_sig": True,
        "decision_available": True,
        "alternative": "two-sided",
        "preferred_direction": "increase",
        **extra,
    }
    assert _result_presentation(row) == expected


def test_readout_table_uses_single_result_column_for_all_rows():
    pytest.importorskip("coeftable")
    rows = [
        {**_role_row("m1", "secondary", discovery=True), "preferred_direction": "increase"},
        {**_role_row("m2", "secondary", discovery=False), "preferred_direction": "increase"},
        {
            **_role_row("m3", "primary"),
            "discovery": None,
            "family_axes": None,
            "stat_sig": False,
            "decision_available": True,
            "preferred_direction": "increase",
        },
    ]
    table = readout_table(rows)
    assert _rendered_column(table, "Result") == [
        "Improvement detected",
        "Inconclusive",
        "Inconclusive",
    ]
    assert not any(
        getattr(column, "label", None) in {"Discovery", "Significant"} for column in table.columns
    )


def test_readout_table_forest_color_uses_result_presentation():
    pytest.importorskip("coeftable")
    from dataclasses import replace

    from coeftable.theme import DEFAULT

    cases = (
        ({**_role_row("detected", "primary"), "preferred_direction": None}, "neutral"),
        ({**_role_row("unselected", "secondary", discovery=False)}, "inconclusive"),
        ({**_role_row("inconclusive", "primary"), "stat_sig": False}, "inconclusive"),
        ({**_role_row("unavailable", "primary"), "decision_available": False}, "inconclusive"),
    )
    for theme in (None, replace(DEFAULT, neutral="#124da3", inconclusive="#888888")):
        for row, role in cases:
            table = readout_table([row], theme=theme)
            expected = (
                "#386ba8"
                if theme is None and role == "neutral"
                else getattr(theme or DEFAULT, role)
            )
            plots = re.findall(r"<svg\b.*?</svg>", table.gt().as_raw_html(), re.DOTALL)
            bars = [plot for plot in plots if "<rect" in plot]
            assert any(f'fill="{expected}"' in plot for plot in bars)
            assert not any(f'fill="{(theme or DEFAULT).favorable}"' in plot for plot in bars)


@pytest.mark.integration
def test_switchback_result_preserves_rejection_direction_when_bounds_touch_null():
    from increment.estimation.contrast import estimate_contrast
    from tests.estimation.test_unit_cycle_envelope import envelope, procedure, stats

    # Exact residual (2 + 2**-54) - 3 * (2/3) is positive, unlike the rounded HT point.
    result = estimate_contrast(
        stats(
            probability_ct=0.75,
            ct_cycles=4,
            tc_cycles=0,
            mean_slope=2 / 3,
            reference_delta=2.0,
            exact_delta_total=(8 * 2**52 + 1, 2**52),
        ),
        procedure(envelope(p=0.75, variance=0.0), null_abs=3.0, preferred_direction="increase"),
    ).results[0]
    (row,) = contrast_results_to_readout([result])
    table = readout_table([row])

    assert _rendered_column(table, "Result")[0].startswith("Above threshold")
    assert _result_presentation(row) == ("favorable", "Above threshold")
    assert "Above threshold" in table.gt().as_raw_html()


def test_readout_table_family_selection_true_overrides_row_verdict_for_result():
    pytest.importorskip("coeftable")
    row = {
        **_role_row("m1", "secondary", discovery=True),
        "stat_sig": False,
        "decision_available": True,
        "preferred_direction": "increase",
        "alternative": "two-sided",
        "lift": 0.1,
    }
    assert _rendered_column(readout_table([row]), "Result") == ["Improvement detected"]


def test_readout_table_renders_result_without_confidence_set():
    pytest.importorskip("coeftable")
    row = {
        **_role_row("m", "primary"),
        "stat_sig": True,
        "decision_available": True,
    }
    assert _rendered_column(readout_table([row]), "Result") == ["Difference detected"]


def test_readout_table_keeps_disconnected_sequential_set_neutral():
    pytest.importorskip("coeftable")
    from increment.estimators import AsymptoticMean, SequentialCell
    from tests.asymptotic_cases import mean_capture, mean_model, mean_records, mean_registration

    registration = mean_registration(
        models=(mean_model(start_count=2),),
        cells=(
            SequentialCell(
                metric="outcome",
                group_id="treatment",
                alpha=Fraction(1, 20),
                alternative="greater",
                null_lift=Fraction(0),
            ),
        ),
    )
    snapshot = mean_capture(
        registration,
        mean_records([-2, 1, 2] * 40, [10, 12] * 40),
    )
    estimate = estimate_sequential(snapshot, AsymptoticMean(registration=registration)).results[0]

    assert estimate.stat_sig()
    assert estimate.sequential_result is not None
    assert estimate.sequential_result.bounds.status == "disconnected"

    (row,) = estimates_to_readout([estimate])
    row["preferred_direction"] = "increase"
    components = row["sequential_components"]
    assert isinstance(components, list) and len(components) == 2
    negative, positive = components
    assert isinstance(negative, dict) and isinstance(positive, dict)
    negative_upper, positive_lower = negative["upper"], positive["lower"]
    assert isinstance(negative_upper, str) and isinstance(positive_lower, str)
    assert negative["lower"] is None and Fraction(negative_upper) < 0
    assert Fraction(positive_lower) > 0 and positive["upper"] is None
    assert row["preferred_direction"] == "increase"
    assert row["decision_scale"] == "relative"
    table = readout_table([row])
    assert _rendered_column(table, "Result") == ["Difference detected"]
    assert _Dom(table.gt().as_raw_html()).tags["rect"] == 0


def test_readout_table_handles_nullable_pandas_decision_metadata():
    pytest.importorskip("coeftable")
    pd = pytest.importorskip("pandas")

    rows = [
        {
            **_role_row("missing_metadata", "primary"),
            "family_procedure": pd.NA,
            "preferred_direction": pd.NA,
            "decision_scale": pd.NA,
            "inference": pd.NA,
            "role": pd.NA,
            "alternative": pd.NA,
        },
        {
            **_role_row("missing_decision", "primary"),
            "stat_sig": pd.NA,
            "decision_available": pd.NA,
            "family_procedure": pd.NA,
            "preferred_direction": pd.NA,
            "decision_scale": pd.NA,
            "inference": pd.NA,
            "role": pd.NA,
            "alternative": pd.NA,
        },
        {
            **_role_row("false_decision", "primary"),
            "stat_sig": False,
            "decision_available": True,
            "family_procedure": pd.NA,
            "preferred_direction": pd.NA,
            "decision_scale": pd.NA,
            "inference": pd.NA,
            "role": pd.NA,
            "alternative": pd.NA,
        },
        {
            **_role_row("missing_alternative", "primary"),
            "family_procedure": pd.NA,
            "preferred_direction": "increase",
            "decision_scale": pd.NA,
            "inference": pd.NA,
            "role": pd.NA,
            "alternative": pd.NA,
        },
    ]
    frame = pd.DataFrame(rows)
    for column in (
        "family_procedure",
        "preferred_direction",
        "decision_scale",
        "inference",
        "role",
        "alternative",
    ):
        frame[column] = pd.array(frame[column], dtype="string")
    frame["stat_sig"] = pd.array(frame["stat_sig"], dtype="boolean")
    frame["decision_available"] = pd.array(frame["decision_available"], dtype="boolean")

    table = readout_table(frame)
    table.gt().as_raw_html()

    assert _rendered_column(table, "Result") == [
        "Difference detected",
        "Unavailable",
        "Inconclusive",
        "Improvement detected",
    ]


def test_readout_table_does_not_render_a_separate_discovery_column():
    pytest.importorskip("coeftable")
    rows = [
        {**_role_row("m1", "secondary", discovery=True), "preferred_direction": "increase"},
        {**_role_row("m2", "secondary", discovery=False), "preferred_direction": "increase"},
    ]
    table = readout_table(rows)
    assert _rendered_column(table, "Result") == ["Improvement detected", "Inconclusive"]
    assert not any(getattr(column, "label", None) == "Discovery" for column in table.columns)


@pytest.mark.parametrize("adapter", [contrast_results_to_readout, estimates_to_readout])
@pytest.mark.parametrize(
    (
        "randomization_law",
        "independence_grain",
        "n_blocks",
        "method",
        "reference",
        "carryover_order",
    ),
    [
        (
            "independent_bernoulli_order",
            "unit_cycle",
            None,
            "switchback_unit_t_approximation",
            "unit_t_approximation",
            0,
        ),
        ("shared_schedule", "shared_block", 3, "switchback_block_t", "block_t", 2),
    ],
)
def test_estimates_to_readout_adapts_switchback_contrast_results(
    adapter, carryover_order, randomization_law, independence_grain, n_blocks, method, reference
):
    """Contrast evidence uses the same public table-row adapter as arm evidence."""
    from increment.estimation.contrast_results import ContrastResult, ContrastResults

    result = ContrastResult(
        metric="revenue",
        control_group="control",
        treatment_group="treatment",
        estimand="retained_window_total_difference",
        aggregation="sum",
        probability_ct=0.5,
        randomization_law=randomization_law,
        independence_grain=independence_grain,
        carryover_order=carryover_order,
        observation_steps=3,
        retained_steps=3 - carryover_order,
        method=method,
        reference=reference,
        reference_spec=UnitCycleTApproximation() if n_blocks is None else None,
        estimate=Estimate(value=1.0, lb=0.5, ub=1.5, level=0.95),
        standard_error=0.25,
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
        n_units=2,
        n_cycles=2 if n_blocks is None else 2 * n_blocks,
        n_blocks=n_blocks,
        ct_cycles=1,
        tc_cycles=1 if n_blocks is None else 2,
        dof=1.0 if n_blocks is None else n_blocks - 1.0,
    )
    rows = adapter(ContrastResults([result]))
    assert rows[0]["metric"] == "revenue"
    assert rows[0]["lift"] == 1.0
    assert rows[0]["lower"] == 0.5
    assert rows[0]["higher"] == 1.5
    assert rows[0]["randomization_law"] == randomization_law
    assert rows[0]["independence_grain"] == independence_grain
    assert rows[0]["carryover_order"] == carryover_order
    assert type(rows[0]["carryover_order"]) is int
    assert rows[0]["observation_steps"] == 3
    assert rows[0]["retained_steps"] == 3 - carryover_order
    assert rows[0]["ct_cycles"] == result.ct_cycles == 1
    assert rows[0]["tc_cycles"] == result.tc_cycles
    assert rows[0]["n_blocks"] == n_blocks
    assert type(rows[0]["n_blocks"]) is type(n_blocks)


@pytest.mark.parametrize("model", [BreakoutEstimate, DailyLiftEstimate])
@pytest.mark.parametrize("control_mean", [0.0, 1.0])
def test_flat_joint_rows_preserve_disconnected_set_significance(model, control_mean):
    from datetime import date

    from increment.estimation.results import JointContrastReference, relative_confidence_set

    region = relative_confidence_set(
        JointContrastReference(a=10, c=control_mean, var_a=1, var_c=1, cov_ac=0)
    )
    # Built by the projection the row validator checks against, so only the
    # significance round trip is under test.
    bounds = _joint_additive_bounds(10.0, 1.0, 0.05, "two-sided", None)
    extra = (
        {"dimension": "country", "dimension_value": "US"}
        if model is BreakoutEstimate
        else {"ds": date(2026, 1, 1)}
    )
    estimate = model(
        metric="m",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        lift=region.estimate(),
        relative_confidence_set=region,
        abs_diff=10.0,
        abs_se=1.0,
        abs_lb=bounds[0],
        abs_ub=bounds[1],
        abs_reference_kind="normal",
        sampling_available=True,
        **extra,
    )
    restored = model.model_validate_json(estimate.model_dump_json())
    assert region.geometry == "disconnected"
    assert estimates_to_readout([restored])[0]["stat_sig"] is True
    relative = estimates_to_readout([restored])[0]["relative_confidence_set"]
    assert isinstance(relative, RelativeConfidenceSet)
    assert relative.contains(0) is False


@pytest.mark.parametrize(
    ("control_mean", "expected"),
    [
        (3.0, (2 / 3, 0.5377650827935979, 0.8264657908535663, 0.9)),
        (0.0, (None, None, None, None)),
    ],
)
def test_directional_fieller_readout_retains_central_display_interval(control_mean, expected):

    from increment.estimation.results import JointContrastReference, relative_confidence_set

    region = relative_confidence_set(
        JointContrastReference(a=2, c=control_mean, var_a=0.04, var_c=0.09, cov_ac=0.01),
        alternative="greater",
    )
    bounds = _joint_additive_bounds(2.0, 0.2, 0.05, "greater", None)
    estimate = LiftEstimate(
        metric="ratio",
        group_id="T",
        method="joint",
        method_role="decision",
        scale="linear",
        alternative="greater",
        lift=region.estimate(),
        relative_confidence_set=region,
        abs_diff=2.0,
        abs_se=0.2,
        abs_lb=bounds[0],
        abs_ub=bounds[1],
        abs_reference_kind="normal",
    )
    restored = LiftEstimate.model_validate_json(estimate.model_dump_json())
    row = estimates_to_readout([restored])[0]
    assert (row["lift"], row["lower"], row["higher"], row["level"]) == pytest.approx(
        expected, abs=1e-12
    )
    assert row["open_side"] is None
    relative = row["relative_confidence_set"]
    assert isinstance(relative, RelativeConfidenceSet)
    assert relative.contains(1.0)
    assert relative.contains(0.0) is (control_mean == 0.0)
    assert row["stat_sig"] is (control_mean != 0.0)


@pytest.mark.parametrize("model", [BreakoutEstimate, DailyLiftEstimate])
def test_flat_partial_joint_rows_preserve_additive_margin_decision(model):
    from datetime import date

    extra = (
        {"dimension": "country", "dimension_value": "US"}
        if model is BreakoutEstimate
        else {"ds": date(2026, 1, 1)}
    )
    estimate = model(
        metric="m",
        group_id="T",
        method="unadjusted",
        method_role="decision",
        lift=None,
        relative_unavailable_reason="joint_covariance_indefinite",
        abs_diff=10,
        abs_se=1,
        abs_lb=8,
        abs_ub=12,
        null_abs=0,
        sampling_available=True,
        **extra,
    )
    restored = model.model_validate_json(estimate.model_dump_json())
    assert estimates_to_readout([restored])[0]["stat_sig"] is True
    assert estimates_to_readout([restored])[0]["lift"] is None
    assert (
        estimates_to_readout([restored])[0]["relative_unavailable_reason"]
        == "joint_covariance_indefinite"
    )


_HOSTILE = "<img src=x onerror=alert(1)>"


# Parse browser-visible label output rather than pinning HTML source escapes.
# Label axes include definition/warehouse values and hand-built role strings.

_EXECUTABLE_SCHEMES = frozenset({"javascript", "data", "vbscript"})
_URI_ATTRIBUTES = frozenset(
    {"href", "src", "xlink:href", "action", "formaction", "poster", "data", "background"}
)


class _DomText(TypedDict):
    href: str | None
    text: list[str]


class _Dom:
    """Structure of a rendered table: destinations, anchors, tags and text."""

    def __init__(self, html):
        from collections import Counter
        from html.parser import HTMLParser

        self.tags: Counter[str] = Counter()
        self.destinations: list[tuple[str, str, str]] = []
        self.handlers: list[tuple[str, str]] = []
        self.anchors: list[_DomText] = []
        self.sups: list[_DomText] = []
        self.alts: list[str] = []
        self._text: list[str] = []
        dom = self

        class Parser(HTMLParser):
            def __init__(self):
                super().__init__(convert_charrefs=True)
                self.skip = 0
                self.open: list[tuple[str, _DomText]] = []

            def handle_starttag(self, tag, attrs):
                dom.tags[tag] += 1
                if tag in ("style", "script"):
                    self.skip += 1
                values: dict[str, str] = {}
                for name, value in attrs:
                    name = name.lower()
                    values[name] = value or ""
                    if name in _URI_ATTRIBUTES:
                        dom.destinations.append((tag, name, value or ""))
                    if name.startswith("on"):
                        dom.handlers.append((tag, name))
                    if name == "alt":
                        dom.alts.append(value or "")
                if tag in ("a", "sup"):
                    bucket: _DomText = {"href": values.get("href"), "text": []}
                    (dom.anchors if tag == "a" else dom.sups).append(bucket)
                    self.open.append((tag, bucket))

            def handle_endtag(self, tag):
                if tag in ("style", "script") and self.skip:
                    self.skip -= 1
                for position in range(len(self.open) - 1, -1, -1):
                    if self.open[position][0] == tag:
                        del self.open[position]
                        break

            def handle_data(self, data):
                if self.skip:
                    return
                dom._text.append(data)
                for _tag, bucket in self.open:
                    bucket["text"].append(data)

        parser = Parser()
        parser.feed(html)
        parser.close()

    @property
    def text(self):
        return "".join(self._text)

    @property
    def readable(self):
        return self.text + " " + " ".join(self.alts)

    def executable_destinations(self):
        """Destinations a browser would treat as script/data after stripping
        the control characters and whitespace URL parsing ignores."""
        found = []
        for tag, name, value in self.destinations:
            compact = re.sub(r"[\x00-\x20\x7f-\x9f]+", "", value).lower()
            match = re.match(r"([a-z][a-z0-9+.\-]*):", compact)
            if match and match.group(1) in _EXECUTABLE_SCHEMES:
                found.append((tag, name, value))
        return found

    def percent_tokens(self):
        from collections import Counter

        return Counter(re.findall(r"[+-]?\d+\.\d%", self.text))


_LINK_TEXT = "marker"
_DANGEROUS_LABELS = [
    pytest.param("[marker](javascript:void%280%29)", id="javascript-percent"),
    pytest.param("[marker](javascript:alert(1))", id="javascript"),
    pytest.param("[marker](JaVaScRiPt:alert(1))", id="javascript-mixed-case"),
    pytest.param("[marker](&#106;avascript:alert(1))", id="javascript-decimal-entity"),
    pytest.param("[marker](jav&#x09;ascript:alert(1))", id="javascript-tab-entity"),
    pytest.param("[marker](jav&#x0A;ascript:alert(1))", id="javascript-newline-entity"),
    pytest.param("[marker](&#x6A;&#x61;vascript:alert(1))", id="javascript-hex-entity"),
    pytest.param("[marker](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)", id="data"),
    pytest.param("[marker](DaTa:text/html,<b>x</b>)", id="data-mixed-case"),
    pytest.param("[marker](vbscript:msgbox(1))", id="vbscript"),
    pytest.param("[marker](VbScript:msgbox(1))", id="vbscript-mixed-case"),
    pytest.param("![marker](javascript:alert(1))", id="javascript-image"),
]
_SAFE_LINKS = [
    pytest.param("https://example.com/docs?a=1", id="https"),
    pytest.param("http://example.com/docs", id="http"),
    pytest.param("/docs/readout", id="absolute-path"),
    pytest.param("../docs/readout.html", id="relative-path"),
    pytest.param("mailto:team@example.com", id="mailto"),
]
_RAW_MARKUP = [
    pytest.param(_HOSTILE, id="img-onerror"),
    pytest.param("<script>alert(1)</script>", id="script"),
    pytest.param('<a href="javascript:alert(1)">marker</a>', id="raw-anchor"),
    pytest.param("<svg onload=alert(1)>", id="svg-onload"),
]

# Surfaces that render the label as Markdown (row / nest cells; a segment nest
# label is escaped first, so it reads as written) vs. as a column-spanner or
# group heading.
_MARKDOWN_SURFACES = ["metric", "arm", "segment", "method_nest"]
_SPLIT_SURFACES = ["split_method", "split_arm"]
_READOUT_SURFACES = [*_MARKDOWN_SURFACES, *_SPLIT_SURFACES, "group_heading"]
_ESTIMATE_A = (0.12, 0.02, 0.22)
_ESTIMATE_B = (0.05, -0.02, 0.12)


def _trend_for(keys):
    """Two-day DailyLiftEstimate series for each (metric, arm, method, dim, value)."""
    return [
        _daily_estimate(
            metric,
            arm,
            method,
            date(2024, 1, day),
            value,
            lb=lb,
            ub=ub,
            dimension=dimension,
            dimension_value=dimension_value,
        )
        for metric, arm, method, dimension, dimension_value in keys
        for day, (value, lb, ub) in zip((1, 2), (_ESTIMATE_B, _ESTIMATE_A), strict=True)
    ]


def _readout_case(surface, label):
    """``(rows, readout_table kwargs)`` placing *label* on one axis; the other
    row carries a fixed benign label and a different estimate."""
    a, b = _ESTIMATE_A, _ESTIMATE_B
    if surface == "metric":
        ests = [
            _estimate(label, "T", "unadjusted", *a),
            _estimate("other", "T", "unadjusted", *b),
        ]
        trend = _trend_for(
            [(label, "T", "unadjusted", None, None), ("other", "T", "unadjusted", None, None)]
        )
        return estimates_to_readout(ests), {"trend": trend}
    if surface == "arm":
        ests = [_estimate("m", label, "unadjusted", *a), _estimate("m", "C", "unadjusted", *b)]
        trend = _trend_for(
            [("m", label, "unadjusted", None, None), ("m", "C", "unadjusted", None, None)]
        )
        return estimates_to_readout(ests), {"trend": trend}
    if surface == "segment":
        ests = [
            _breakout_estimate("m", "T", "unadjusted", "country", label, *a),
            _breakout_estimate("m", "T", "unadjusted", "country", "GB", *b),
        ]
        trend = _trend_for(
            [("m", "T", "unadjusted", "country", label), ("m", "T", "unadjusted", "country", "GB")]
        )
        return estimates_to_readout(ests), {"nest_by": "segment", "trend": trend}
    if surface == "method_nest":
        ests = [_estimate("m", "T", label, *a), _estimate("m", "T", "other", *b)]
        return estimates_to_readout(ests), {"nest_by": "method"}
    if surface == "split_method":
        ests = [_estimate("m", "T", label, *a), _estimate("m", "T", "other", *b)]
        return estimates_to_readout(ests), {}
    if surface == "split_arm":
        ests = [_estimate("m", label, "u", *a), _estimate("m", "C", "u", *b)]
        return estimates_to_readout(ests), {"nest_by": "method"}
    if surface == "group_heading":
        return [
            _role_row("m1", label, value=a[0]),
            _role_row("m2", "primary", value=b[0]),
        ], {}
    raise AssertionError(surface)


def _render_readout(surface, label):
    rows, kwargs = _readout_case(surface, label)
    return rows, _Dom(readout_table(rows, **kwargs).gt().as_raw_html())


def _assert_label_inert(dom, control):
    """No executable destination, script, or handler beyond the benign render."""
    assert dom.executable_destinations() == []
    assert dom.tags["script"] == control.tags["script"]
    assert dom.tags["iframe"] == control.tags["iframe"]
    assert len(dom.handlers) == len(control.handlers)


@pytest.mark.integration
@pytest.mark.grid(
    "Each hostile Markdown URL spelling is exercised across each readout label surface to cover distinct HTML parsing contexts."
)
@pytest.mark.parametrize("surface", _READOUT_SURFACES)
@pytest.mark.parametrize("label", _DANGEROUS_LABELS)
def test_readout_table_dangerous_markdown_label_is_inert(surface, label):
    """Dangerous link destinations in any label axis never reach a browser
    as a live destination, while the source identity, the readable label and
    the rendered estimates/intervals and sparkline graphics are untouched."""
    pytest.importorskip("coeftable")
    import copy

    rows, kwargs = _readout_case(surface, label)
    source = copy.deepcopy(rows)
    dom = _Dom(readout_table(rows, **kwargs).gt().as_raw_html())
    control_rows, control_kwargs = _readout_case(surface, _LINK_TEXT)
    control = _Dom(readout_table(control_rows, **control_kwargs).gt().as_raw_html())

    _assert_label_inert(dom, control)
    assert _LINK_TEXT in dom.readable
    assert rows == source
    assert label in {value for row in rows for value in row.values()}
    assert dom.percent_tokens() == control.percent_tokens()
    assert dom.tags["svg"] == control.tags["svg"]


@pytest.mark.integration
@pytest.mark.grid(
    "Each hostile URL spelling is exercised inside units syntax across each split label surface, covering its separate Markdown reparse path."
)
@pytest.mark.parametrize("surface", _SPLIT_SURFACES)
@pytest.mark.parametrize("label", _DANGEROUS_LABELS)
def test_readout_table_units_wrapped_split_label_is_inert(surface, label):
    """A split value is rendered through great_tables' units notation, which
    reparses ``{{...}}`` content as Markdown; wrapping a payload in it must
    not reintroduce a live destination."""
    pytest.importorskip("coeftable")

    wrapped = "{{" + label + "}}"
    rows, dom = _render_readout(surface, wrapped)
    _, control = _render_readout(surface, _LINK_TEXT)

    _assert_label_inert(dom, control)
    assert _LINK_TEXT in dom.readable
    assert wrapped in {value for row in rows for value in row.values()}
    assert dom.percent_tokens() == control.percent_tokens()


@pytest.mark.integration
@pytest.mark.grid(
    "Safe URL schemes are checked across Markdown label surfaces because renderer allowlisting can vary by context."
)
@pytest.mark.parametrize("surface", [s for s in _MARKDOWN_SURFACES if s != "segment"])
@pytest.mark.parametrize("href", _SAFE_LINKS)
def test_readout_table_keeps_safe_markdown_links_and_emphasis(surface, href):
    """Neutralizing dangerous destinations must not disable Markdown: safe
    links keep their exact destination and text, emphasis still renders.
    A segment label is data and renders as written instead."""
    pytest.importorskip("coeftable")

    _, dom = _render_readout(surface, f"**bold** _soft_ [docs]({href})")

    assert [a["href"] for a in dom.anchors if "".join(a["text"]) == "docs"] == [href]
    assert dom.tags["strong"] >= 1
    assert dom.tags["em"] >= 1
    assert "bold" in dom.text
    assert dom.executable_destinations() == []


@pytest.mark.integration
@pytest.mark.grid(
    "Raw markup payload classes are crossed with all label surfaces to cover independent browser parsing contexts."
)
@pytest.mark.parametrize("surface", _READOUT_SURFACES)
@pytest.mark.parametrize("raw", _RAW_MARKUP)
def test_readout_table_raw_markup_in_label_renders_as_literal_text(surface, raw):
    pytest.importorskip("coeftable")

    label = "lbl" + raw
    rows, dom = _render_readout(surface, label)
    _, control = _render_readout(surface, "lbl")

    assert label in dom.text
    assert dom.tags["img"] == control.tags["img"]
    assert dom.tags["script"] == control.tags["script"]
    assert len(dom.handlers) == len(control.handlers)
    assert len(dom.anchors) == len(control.anchors)
    assert dom.executable_destinations() == []
    assert label in {value for row in rows for value in row.values()}


@pytest.mark.integration
@pytest.mark.parametrize("surface", _READOUT_SURFACES)
def test_readout_table_benign_units_label_stays_readable_and_graphics_untouched(surface):
    pytest.importorskip("coeftable")

    _, dom = _render_readout(surface, "{{m/s^2}}")
    _, control = _render_readout(surface, _LINK_TEXT)

    assert "m/s" in dom.text
    assert dom.executable_destinations() == []
    assert dom.tags["svg"] == control.tags["svg"]
    assert dom.percent_tokens() == control.percent_tokens()


def test_readout_table_leaves_pandas_source_frame_unchanged():
    """Rendering hostile identities never rewrites the caller's frame."""
    pytest.importorskip("coeftable")
    import pandas as pd

    hostile = "[marker](javascript:alert(1))"
    rows = estimates_to_readout(
        [
            _breakout_estimate(hostile, hostile, hostile, "country", hostile, *_ESTIMATE_A),
            _breakout_estimate("m", "C", hostile, "country", "GB", *_ESTIMATE_B),
        ]
    )
    frame = pd.DataFrame(rows)
    before = frame.copy(deep=True)
    for nest_by in ("arm", "method"):
        readout_table(frame, nest_by=nest_by).gt().as_raw_html()
    pd.testing.assert_frame_equal(frame, before)
    assert (
        estimates_to_readout(
            [_breakout_estimate(hostile, hostile, hostile, "country", hostile, *_ESTIMATE_A)]
        )[0]["metric"]
        == hostile
    )


def _trend_frame(metric, segment=None):
    import pandas as pd

    data = {
        "metric": [metric] * 2,
        "grain": ["week"] * 2,
        "period": [date(2026, 1, 5), date(2026, 1, 12)],
        "period_complete": [True, True],
        "n": [100, 110],
        "value": [0.10, 0.20],
        "ci_lb": [0.05, 0.10],
        "ci_ub": [0.15, 0.30],
    }
    if segment is not None:
        data["segment"] = [segment] * 2
    return pd.DataFrame(data)


def _trend_value_tokens(dom):
    from collections import Counter

    return Counter(re.findall(r"\d+\.\d\d", dom.text))


@pytest.mark.integration
@pytest.mark.grid(
    "Each dangerous URL class is checked in both trend-table label axes to cover their distinct rendering positions."
)
@pytest.mark.parametrize("surface", ["metric", "segment"])
@pytest.mark.parametrize("label", _DANGEROUS_LABELS)
def test_trend_table_dangerous_markdown_label_is_inert(surface, label):
    pytest.importorskip("coeftable")
    import pandas as pd

    from increment.tables import trend_table

    def frame(value):
        return _trend_frame(value) if surface == "metric" else _trend_frame("m", value)

    source = frame(label)
    before = source.copy(deep=True)
    dom = _Dom(trend_table(source).gt().as_raw_html())
    control = _Dom(trend_table(frame(_LINK_TEXT)).gt().as_raw_html())

    _assert_label_inert(dom, control)
    assert _LINK_TEXT in dom.readable
    pd.testing.assert_frame_equal(source, before)
    assert _trend_value_tokens(dom) == _trend_value_tokens(control)
    assert dom.tags["svg"] == control.tags["svg"]


@pytest.mark.parametrize("surface", ["metric", "segment"])
@pytest.mark.parametrize("href", _SAFE_LINKS)
def test_trend_table_keeps_safe_markdown_links_and_emphasis(surface, href):
    pytest.importorskip("coeftable")

    from increment.tables import trend_table

    label = f"**bold** _soft_ [docs]({href})"
    frame = _trend_frame(label) if surface == "metric" else _trend_frame("m", label)
    dom = _Dom(trend_table(frame).gt().as_raw_html())

    assert [a["href"] for a in dom.anchors if "".join(a["text"]) == "docs"] == [href]
    assert dom.tags["strong"] >= 1
    assert dom.tags["em"] >= 1
    assert dom.executable_destinations() == []


@pytest.mark.parametrize("surface", ["metric", "segment"])
@pytest.mark.parametrize("raw", _RAW_MARKUP)
def test_trend_table_raw_markup_in_label_renders_as_literal_text(surface, raw):
    pytest.importorskip("coeftable")

    from increment.tables import trend_table

    def render(value):
        frame = _trend_frame(value) if surface == "metric" else _trend_frame("m", value)
        return _Dom(trend_table(frame).gt().as_raw_html())

    dom, control = render("lbl" + raw), render("lbl")

    assert "lbl" + raw in dom.text
    assert dom.tags["img"] == control.tags["img"]
    assert dom.tags["script"] == control.tags["script"]
    assert len(dom.handlers) == len(control.handlers)
    assert len(dom.anchors) == len(control.anchors)
    assert dom.executable_destinations() == []


# Non-HTML renderers: the same label axes must stay readable. LaTeX escaping
# differs across great_tables releases, so text is compared after undoing it.

_SPECIAL_LABEL = "a&b_c #d 50%"


def _latex_text(latex):
    text = latex.replace("\\textless{}", "<").replace("\\textgreater{}", ">")
    text = text.replace("{[}", "[").replace("{]}", "]")
    return re.sub(r"\\([&%$#_{}])", r"\1", text)


def _as_latex(table):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Styles are not yet supported in LaTeX output")
        return table.gt().as_latex()


@pytest.mark.parametrize("surface", _READOUT_SURFACES)
def test_readout_table_special_character_labels_are_readable_in_html_and_latex(surface):
    pytest.importorskip("coeftable")

    rows, kwargs = _readout_case(surface, _SPECIAL_LABEL)
    table = readout_table(rows, **kwargs)

    assert _SPECIAL_LABEL in _Dom(table.gt().as_raw_html()).text
    assert _SPECIAL_LABEL in _latex_text(_as_latex(table))


@pytest.mark.parametrize("surface", ["metric", "segment"])
def test_trend_table_special_character_labels_are_readable_in_html_and_latex(surface):
    pytest.importorskip("coeftable")

    from increment.tables import trend_table

    frame = (
        _trend_frame(_SPECIAL_LABEL) if surface == "metric" else _trend_frame("m", _SPECIAL_LABEL)
    )
    table = trend_table(frame)

    assert _SPECIAL_LABEL in _Dom(table.gt().as_raw_html()).text
    assert _SPECIAL_LABEL in _latex_text(_as_latex(table))


@pytest.mark.parametrize("surface", _MARKDOWN_SURFACES)
def test_readout_table_markdown_label_text_is_readable_in_latex(surface):
    pytest.importorskip("coeftable")

    rows, kwargs = _readout_case(surface, "[marker](https://example.com/docs)")

    assert _LINK_TEXT in _latex_text(_as_latex(readout_table(rows, **kwargs)))


def test_readout_table_discloses_retained_alpha_when_level_rounds_to_one():
    pytest.importorskip("coeftable")
    estimate = _estimate("revenue", "T", "unadjusted", 0.12, lb=0.02, ub=0.22)
    estimate = estimate.model_copy(
        update={"lift": estimate.lift.model_copy(update={"level": 1.0, "alpha": 1e-17})}
    )
    row = estimates_to_readout([estimate])[0]
    row["level"] = 1.0
    row["coverage_alpha"] = 1e-17

    html = readout_table([row]).gt().as_raw_html()
    assert "all intervals 100% (α=1e-17)" in html


@pytest.mark.parametrize(
    ("level", "alphas"),
    [(1.0, (1e-17, 1e-18)), (0.9999999999999999, (None, 1e-16))],
)
def test_readout_table_keeps_equal_levels_with_distinct_budgets_separate(level, alphas):
    pytest.importorskip("coeftable")
    estimates = [
        LiftEstimate(
            metric=metric,
            group_id="T",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.12, lb=0.02, ub=0.22, level=level, alpha=alpha),
        )
        for metric, alpha in zip(("first", "second"), alphas, strict=True)
    ]
    text = _Dom(readout_table(estimates_to_readout(estimates)).gt().as_raw_html()).text
    shown = re.findall(r"(\d+(?:\.\d+)?)%(?: \(α=[^)]+\))? CI", text)
    assert len(shown) == 2
    for percentage in map(float, shown):
        assert percentage == pytest.approx(level * 100, rel=1e-15, abs=0)
        if level < 1:
            assert 0 < percentage < 100
    for alpha in alphas:
        if alpha is not None:
            assert f"α={alpha!r}" in text


def test_readout_table_retains_typed_contrast_interval_alpha():
    pytest.importorskip("coeftable")
    from increment.estimation.contrast_results import ContrastResult, ContrastResults

    result = ContrastResult(
        metric="revenue",
        control_group="control",
        treatment_group="treatment",
        estimand="retained_window_total_difference",
        aggregation="sum",
        probability_ct=0.5,
        randomization_law="independent_bernoulli_order",
        independence_grain="unit_cycle",
        carryover_order=0,
        observation_steps=3,
        retained_steps=3,
        estimate=Estimate(value=0.1, lb=0.0, ub=0.2, level=1.0, alpha=1e-17),
        alternative="two-sided",
        null_abs=0.0,
        alpha=1e-17,
        n_units=2,
        n_cycles=2,
        standard_error=0.25,
        dof=1.0,
        reference_spec=UnitCycleTApproximation(),
    )

    html = readout_table(ContrastResults([result])).gt().as_raw_html()

    assert "all intervals 100% (α=1e-17)" in html


def test_readout_table_retains_typed_daily_value_interval_alpha():
    pytest.importorskip("coeftable")
    from datetime import date

    from increment.breakout.estimates import DailyMetricValue, DailyMetricValues

    estimate = DailyMetricValue(
        ds=date(2025, 1, 1),
        metric="revenue",
        group_id="treatment",
        value=Estimate(value=0.1, lb=0.0, ub=0.2, level=1.0, alpha=1e-17),
        n=10,
    )

    html = readout_table(DailyMetricValues([estimate])).gt().as_raw_html()

    assert "all intervals 100% (α=1e-17)" in html


def test_estimates_to_readout_preserves_alpha_for_flat_readout_table_route():
    estimate = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(value=0.1, lb=0.0, ub=0.2, level=1.0, alpha=1e-17),
    )

    (row,) = estimates_to_readout([estimate])

    assert row["coverage_alpha"] == 1e-17
    html = readout_table([row]).gt().as_raw_html()
    assert "all intervals 100% (α=1e-17)" in html


def test_readout_table_discloses_point_free_sequential_budget_when_level_rounds_to_one():
    reg = registration(alpha=Fraction(1, 10**17))
    snapshot = capture(reg, records([0] * 96, [0, 1, 1, 1] * 24))
    estimate = estimate_sequential(snapshot, AlwaysValid(registration=reg)).results[0]
    assert estimate.lift is None
    assert estimate.sequential_result is not None

    (row,) = estimates_to_readout([estimate])

    assert row["level"] == 1.0
    assert row["coverage_alpha"] == pytest.approx(1e-17)
    html = readout_table([row]).gt().as_raw_html()
    assert "all intervals 100% (α=1e-17)" in html


class _ReadoutChecksParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.details_depth = 0
        self.statuses = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "details":
            self.details_depth += 1
        if "data-inc-status" in values:
            self.statuses.append((values["data-inc-status"], self.details_depth))
        if tag == "a":
            self.links.append(values.get("href", ""))

    def handle_endtag(self, tag):
        if tag == "details":
            self.details_depth -= 1


@pytest.mark.integration
@pytest.mark.parametrize(
    ("metadata", "status"),
    [
        (
            {"integrity_status": "not_checked_missing_declaration"},
            "not_checked_missing_declaration",
        ),
        ({"integrity_status": "unsupported_assignment"}, "unsupported_assignment"),
        ({"decision_scope_complete": False}, "decision_scope_complete"),
        ({"coherence": "live"}, "live"),
        ({"provider_owned": True}, "provider_owned"),
        ({"independently_captured": True}, "independently_captured"),
        ({}, "unknown_scope"),
    ],
)
def test_readout_keeps_weakened_checks_visible_outside_closed_evidence(metadata, status):
    rows = estimates_to_readout([_estimate("revenue", "T", "unadjusted", 0.12)])
    rows[0].update(metadata)
    parser = _ReadoutChecksParser()
    parser.feed(readout_table(rows).gt().as_raw_html())

    assert (status, 0) in parser.statuses


@pytest.mark.integration
def test_readout_metadata_keeps_literal_context_and_cannot_create_executable_links():
    from html import unescape

    rows = estimates_to_readout([_estimate("revenue", "T", "unadjusted", 0.12)])
    payload = "{{[leak](javascript:alert(1))}}"
    rows[0].update(
        integrity_status="not_checked_missing_declaration",
        integrity_code="integrity.allocation_scheme_missing",
        integrity_context=('{"literal": "false", "reason": "{{[leak](javascript:alert(1))}}"}'),
        source_snapshot_id="sha256:exact-source-reference",
    )
    markup = readout_table(rows).gt().as_raw_html()
    parser = _ReadoutChecksParser()
    parser.feed(markup)

    assert not any(link.lower().startswith("javascript:") for link in parser.links)
    assert payload in unescape(markup)
    assert "<dd>false</dd>" in markup
    assert "sha256:exact-source-reference" in markup


@pytest.mark.integration
def test_filtered_readout_retains_checks_for_an_entirely_hidden_arm():
    import pandas as pd

    from increment import from_frame, run

    frame = pd.DataFrame(
        {
            "unit": range(12),
            "arm": ["control"] * 4 + ["north"] * 4 + ["south"] * 4,
            "value": [1, 3, 2, 4, 2, 4, 3, 5, 3, 5, 4, 6],
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
    )
    results = run(experiment, reader).readout()
    filtered = results.filter(lambda row: row.group_id == "north")
    markup = readout_table(filtered).gt().as_raw_html()

    assert "south vs control" in markup
    assert "<dt>hidden_by_filter</dt><dd>yes</dd>" in markup
    source_id = results[0].source_snapshot_id
    assert source_id is not None
    assert source_id in markup


@pytest.mark.integration
def test_evidence_qualifications_keep_their_arm_estimand_scale_and_date():
    first = _inferred_estimate("revenue", 0.1, 0.03, note="first_precision", ds=date(2025, 1, 1))
    second = first.model_copy(
        update={
            "group_id": "other_arm",
            "estimand": "tot",
            "note": "second_precision",
            "ds": date(2025, 1, 2),
        }
    )
    rows = estimates_to_readout([first, second])
    markup = readout_table(rows).gt().as_raw_html()
    readings = re.findall(
        r'<section\b[^>]*class="[^"]*\binc-readout-cell-evidence\b[^"]*"[^>]*>(.*?)</section>',
        markup,
        re.S,
    )
    for row in rows:
        (reading,) = [item for item in readings if row["note"] in item]
        for coordinate in ("group_id", "estimand", "value_scale", "ds"):
            assert str(row[coordinate]) in reading


@pytest.mark.parametrize(
    ("inference", "significant", "expected"),
    [
        ("fixed", True, ("favorable", "Improvement detected")),
        ("fixed", False, ("inconclusive", "Inconclusive")),
        ("asymptotic_mean", True, ("neutral", "Unavailable")),
    ],
)
def test_bonferroni_result_uses_its_retained_decision(inference, significant, expected):

    row = {
        "inference": inference,
        "stat_sig": significant,
        "decision_available": True,
        "sampling_available": True,
        "discovery": None,
        "family_axes": ("segment",),
        "family_procedure": "bonferroni",
        "preferred_direction": "increase",
        "lower": 0.07 if significant else -0.4,
        "higher": 0.8,
    }
    assert _result_presentation(row) == expected


@pytest.mark.integration
def test_readout_caveats_are_attributed_deduplicated_and_literal():
    pytest.importorskip("coeftable")
    note = "<img src=x onerror=alert(1)> {{[literal](javascript:alert(1))}}"
    first = {**_role_row("revenue", "primary"), "note": note, "low_reliability": True}
    second = {
        **_role_row("signups", "primary"),
        "numerical_qualification": "scipy_special_function_error_model_conditional_v1",
        "value_scale": "absolute",
        "ds_basis": "cohort",
        "source_snapshot_id": "sha256:source-snapshot",
    }
    table = readout_table([first, second])
    html = table.as_raw_html()
    footer_markup = re.search(r"<tfoot>(.*?)</tfoot>", html, re.DOTALL)
    assert footer_markup is not None
    footer = _Dom(footer_markup.group(1))
    assert not footer.executable_destinations()
    assert not footer.handlers
    assert note in footer.text

    assert _rendered_column(table, "Result") == [
        "Difference detected¹, ²",
        "Difference detected",
    ]
    assert "Affected:" not in footer.text


@pytest.mark.integration
def test_readout_caveat_markers_are_shared_local_and_preserve_themes():
    pytest.importorskip("coeftable")
    import coeftable as ct
    from coeftable.theme import DEFAULT

    rows = [
        {
            **_role_row("revenue", "primary"),
            "note": "same captured note",
            "multiplicity_status": "declared_plan",
        },
        {**_role_row("signups", "primary"), "note": "same captured note"},
    ]
    table = readout_table(rows)
    transformed = (
        table.header("Custom title")
        .with_theme(DEFAULT)
        .estimate("Copy", "lift", fmt=ct.Percent(scale=100.0, decimals=1))
    )
    html = transformed.gt().as_raw_html()

    assert isinstance(transformed, ct.CoefTable)
    assert _rendered_column(transformed, "Result") == [
        "Difference detected²",
        "Difference detected²",
    ]
    assert "revenue¹" in html
    footer_markup = re.search(r"<tfoot>(.*?)</tfoot>", html, re.DOTALL)
    assert footer_markup is not None
    footer = _Dom(footer_markup.group(1)).text
    assert footer.count("same captured note") == 1
    assert "revenue" not in footer and "signups" not in footer
    assert "Affected:" not in footer
    assert "Custom title" in html


@pytest.mark.integration
def test_readout_caveat_numbering_restarts_for_filtered_and_empty_tables():
    pytest.importorskip("coeftable")
    import pandas as pd

    rows = [
        {**_role_row("revenue", "primary"), "note": "first"},
        {**_role_row("signups", "primary"), "note": "second"},
    ]
    full = readout_table(rows)
    filtered = readout_table(pd.DataFrame([rows[1]]))
    empty = readout_table(
        pd.DataFrame(
            columns=["metric", "group_id", "method", "lift", "lower", "higher", "stat_sig"]
        )
    )

    assert "¹" in _rendered_column(full, "Result")[0]
    assert "²" in _rendered_column(full, "Result")[1]
    assert "¹" in _rendered_column(filtered, "Result")[0]
    many = readout_table(
        [
            {**_role_row(f"metric_{index}", "primary"), "note": f"note {index}"}
            for index in range(10)
        ]
    )
    assert _rendered_column(many, "Result")[9] == "Difference detected¹⁰"
    combined = readout_table(
        [{**_role_row("combined", "primary"), "note": "note", "low_reliability": True}]
    )
    assert _rendered_column(combined, "Result")[0] == "Difference detected¹, ²"
    plain = readout_table([_role_row("plain", "primary")])
    assert not any("¹" in result for result in _rendered_column(plain, "Result"))
    assert "Result" in {getattr(column, "label", None) for column in empty.columns}
    assert "¹" not in empty.gt().as_raw_html()


@pytest.mark.integration
def test_numerical_readout_caveats_are_grouped_by_full_detail_in_native_gt():
    pytest.importorskip("coeftable")

    rows = [
        {
            **_role_row("revenue", "primary"),
            "numerical_qualification": 'qualification A <a href="javascript:alert(1)">unsafe</a>',
            "binomial_set": _binomial_lift_estimate(x_c=0, n_c=200, x_t=100, n_t=200).binomial_set,
        },
        {
            **_role_row("signups", "primary"),
            "numerical_qualification": 'qualification A <a href="javascript:alert(1)">unsafe</a>',
        },
        {
            **_role_row("orders", "primary"),
            "numerical_qualification": "qualification B",
        },
    ]

    table = readout_table(rows)
    html = table.gt().as_raw_html()
    evidence = _Dom(html.split("<tfoot>", 1)[0])
    assert evidence.text.count('qualification A <a href="javascript:alert(1)">unsafe</a>') == 2
    footer_markup = re.search(r"<tfoot>(.*?)</tfoot>", html, re.DOTALL)
    assert footer_markup is not None
    footer = _Dom(footer_markup.group(1))

    assert footer_markup.group(1).count("<details") == 2
    assert footer_markup.group(1).count("<summary>") == 2
    assert footer.text.count('qualification A <a href="javascript:alert(1)">unsafe</a>') == 1
    assert "qualification B" in footer.text
    assert not footer.executable_destinations()
    assert not footer.handlers
    assert _rendered_column(table, "Result") == [
        "Difference detected¹",
        "Difference detected¹",
        "Difference detected²",
    ]


@pytest.mark.integration
def test_restored_collection_keeps_recorded_query_failure_in_table_and_csv():
    import io
    import json

    import pandas as pd

    from increment import MetricSpec, from_frame, run
    from increment.estimators import Normal, RelativeLiftPrior
    from increment.results import ReadoutResults

    pytest.importorskip("coeftable")
    result = run(
        *from_frame(
            pd.DataFrame(
                {
                    "unit": list(range(8)),
                    "arm": ["control"] * 4 + ["treatment"] * 4,
                    "value": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
                }
            ),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[
                MetricSpec(
                    name="value",
                    type="mean",
                    prior=RelativeLiftPrior(distribution=Normal(mu=0, sigma=0.1)),
                )
            ],
        )
    )
    saved = json.loads(result.readout().model_dump_json())
    saved["metadata"].update(
        run_id=result.run.run_id, analysis_spec_hash=result.run.analysis_spec_hash
    )
    saved["persisted_cells"] = [cell.to_payload() for cell in result.cells]
    query = {
        "value": None,
        "operation": "quantile",
        "parameters": {"probability": 0.25},
        "code": "estimation.posterior.numerical_unavailable",
        "context": {"operation": "quantile", "reason": "accuracy_unresolved"},
    }
    saved["persisted_cells"][0]["posterior_queries"] = [query]
    restored = ReadoutResults.model_validate_json(json.dumps(saved))

    table = readout_table(restored, advisory=True)
    projected = table.data.iloc[0]
    assert json.loads(projected["posterior_queries"]) == [query]
    assert pd.isna(projected["posterior_query_0_value"])
    assert not any(name.startswith("posterior_query_1_") for name in table.data.columns)
    exported = pd.read_csv(io.StringIO(table.data.to_csv(index=False))).iloc[0]
    assert json.loads(exported["posterior_queries"]) == [query]
    assert pd.isna(exported["posterior_query_0_value"])
    assert json.loads(exported["posterior_query_0_context"]) == query["context"]


_MULTIPLICITY_NOTE = (
    "Each experiment's interval is its own 95% interval, not adjusted for multiple comparisons."
)
_DOTTED_CODE = re.compile(r"\b[a-z_]+\.[a-z_.]+\b")
# Stable reason codes and interval qualifications a combined result can carry.
_SYNTHESIS_REASONS = (
    "synthesis.assignment_integrity_missing",
    "synthesis.assignment_not_checked",
    "synthesis.monitored",
    "synthesis.unfinished_units",
    "synthesis.incomplete_assigned_outcomes",
    "synthesis.incomplete_roster",
    "synthesis.too_few",
    "synthesis.transformation_range",
    "synthesis.not_applicable",
    "synthesis.numeric_range",
    "synthesis.metric_definitions_differ",
    "synthesis.covariate_fill_share_unmeasured",
    "synthesis.assumptions_defaulted",
    "synthesis.study_count_beyond_measured",
    "synthesis.percent_skew",
    "run_not_added",
    "summary_missing",
    "summary_not_adjusted",
    "results.component.unavailable",
    "estimation.tails.unresolvable",
)
_QUALIFICATIONS = (
    "setting_effect_distribution_unspecified",
    "new_setting_not_an_independent_draw",
    "member_checks_not_met",
    "estimated_se_not_qualified",
    "percent_skew_too_large",
)
_NOT_ESTIMATED = "Spread between experiments not estimated: "


@pytest.fixture(scope="module")
def replication_runs():
    """Five small captured runs, one per market, on the difference scale."""
    from increment.synthesis import capture as capture_replication
    from tests.test_replication_evidence import _member, _terminal

    members = tuple(_member(f"checkout-{market}") for market in "abcde")
    return tuple(
        capture_replication(
            member, _terminal(member.experiment_id, effect=effect), scale="difference"
        )
        for member, effect in zip(members, (1.0, 0.0, -2.0, 3.0, 0.5), strict=True)
    )


@pytest.fixture(scope="module")
def checked_runs():
    """Runs of 200 per arm; ``br-1`` (setting ``Brazil_*x*_``) fails its assignment check."""
    from increment.synthesis import capture as capture_replication
    from tests.test_replication_evidence import _member, _terminal

    brazil = _member("br-1").model_copy(update={"setting": "Brazil_*x*_"})
    members = (_member("checkout-a"), _member("checkout-b"), brazil)
    return tuple(
        capture_replication(
            member,
            _terminal(
                member.experiment_id, n_control=200, n_treat=300 if member is brazil else 200
            ),
            scale="difference",
        )
        for member in members
    )


def _synthesis(records, **update):
    from increment.synthesis import synthesize
    from tests.test_replication_evidence import _roster

    roster = _roster(*(record.member for record in records)).model_copy(update=update)
    return synthesize(roster, records)


def _missing_run(member):
    from increment.synthesis import Replication

    return Replication.missing(member, scale="difference", reason="run_not_added")


def _with_spread(result, **update):
    """``result`` with its spread statistics replaced and revalidated."""
    spread = result.heterogeneity
    spread = type(spread).model_validate(spread.model_copy(update=update))
    return result.model_copy(update={"heterogeneity": spread})


@cache
def _reason_text(code: str, qualification: str | None = None) -> str:
    """The table's sentence for a reason, read from the spread note of a withheld set."""
    from increment.synthesis import Replication
    from tests.test_replication_evidence import _member

    members = tuple(_member(f"checkout-{market}") for market in "abc")
    blocked = _synthesis(
        [Replication.missing(m, scale="difference", reason="report.not_archived") for m in members]
    )
    context = {} if qualification is None else {"reason": qualification}
    shown = _with_spread(blocked, reason={"code": code, "context": context})
    notes = _source_notes(synthesis_table(shown).gt().as_raw_html())
    (sentence,) = [n.removeprefix(_NOT_ESTIMATED) for n in notes if n.startswith(_NOT_ESTIMATED)]
    return sentence


def _body_rows(html: str) -> dict[str, tuple[str, list[str]]]:
    """Each body row's label, mapped to the row's HTML and its visible cell texts."""
    body = html.split("<tbody", 1)[1].split("</tbody>", 1)[0]
    rows: dict[str, tuple[str, list[str]]] = {}
    for row in re.findall(r"<tr\b.*?</tr>", body, flags=re.DOTALL):
        cells = [
            " ".join(_Dom(cell).text.split())
            for cell in re.findall(r"<t[dh]\b.*?</t[dh]>", row, flags=re.DOTALL)
        ]
        if cells and cells[0]:
            rows[cells[0]] = (row, cells)
    return rows


def _source_notes(html: str) -> list[str]:
    cells = re.findall(r"<td[^>]*\bgt_sourcenote\b[^>]*>(.*?)</td>", html, flags=re.DOTALL)
    return [" ".join(_Dom(cell).text.split()) for cell in cells]


def _row_label(row: dict[str, Any]) -> str:
    return {"combined": "Combined", "new_setting": "A new setting"}.get(
        row["row_kind"], row["setting"]
    )


@pytest.mark.integration
def test_every_synthesis_reason_reads_as_its_own_sentence():
    pytest.importorskip("coeftable")
    sentences = [_reason_text(code) for code in _SYNTHESIS_REASONS]
    sentences += [_reason_text("synthesis.interval_not_qualified", q) for q in _QUALIFICATIONS]
    assert all(sentences)
    assert len(set(sentences)) == len(sentences)
    labels = (*_SYNTHESIS_REASONS, *_QUALIFICATIONS)
    assert not [s for s in sentences if _DOTTED_CODE.search(s) or any(c in s for c in labels)]


def test_reason_lists_cover_every_reason_synthesis_can_give():
    # Private on purpose: synthesis publishes no list of its reason labels, and a
    # label added without a table sentence would raise KeyError in synthesis_table.
    from increment.synthesis import _SYNTHESIS_REASON_CODES, _ComponentQualification

    interval = {"synthesis.interval_not_qualified"}  # read through its qualification
    assert _SYNTHESIS_REASON_CODES - interval <= set(_SYNTHESIS_REASONS)
    assert set(get_args(_ComponentQualification)) <= set(_QUALIFICATIONS)


@pytest.mark.integration
def test_synthesis_table_shows_every_row_and_no_codes(replication_runs):
    pytest.importorskip("coeftable")
    from increment.synthesis import Replication

    four = _synthesis(replication_runs[:4], model="exchangeable")
    html = synthesis_table(four).gt().as_raw_html()
    notes = _source_notes(html)
    labels = {"checkout-a", "checkout-b", "checkout-c", "checkout-d", "Combined", "A new setting"}
    assert labels <= _body_rows(html).keys()
    assert _MULTIPLICITY_NOTE in notes
    assert "Descriptive: no combined interval qualified." in notes
    assert any("I²" in note for note in notes)

    kept, last = replication_runs[:2], replication_runs[2].member
    absent = (
        _missing_run(last),
        Replication(
            member=last,
            scale="difference",
            status="unavailable",
            reason={
                "code": "synthesis.incomplete_assigned_outcomes",
                "context": {"experiment_id": last.experiment_id},
            },
        ),
        Replication(
            member=last,
            scale="difference",
            status="unavailable",
            reason={
                "code": "results.component.unavailable",
                "context": {"reason": "additive_sampling_not_retained"},
            },
        ),
    )
    codes = (*_SYNTHESIS_REASONS, *_QUALIFICATIONS)
    for result in (four, *(_synthesis((*kept, record)) for record in absent)):
        html = synthesis_table(result).gt().as_raw_html()
        rows = _body_rows(html)
        for row in result.to_frame(backend="polars").to_dicts():
            withheld = row["estimate"] is None or row["lower"] is None
            withheld |= row["display_estimate"] is None
            if row["row_kind"] == "experiment":
                withheld |= row["weight"] is None
                withheld |= row["without_this_experiment_estimate"] is None
            if withheld:
                assert rows[_row_label(row)][1][-1], _row_label(row)
        text = " ".join(_Dom(html)._text)
        assert not [code for code in codes if code in text]
        assert not _DOTTED_CODE.findall(text)

    missing_run = _synthesis((*kept, absent[0]))
    rows = _body_rows(synthesis_table(missing_run).gt().as_raw_html())
    bounded = {
        _row_label(row): row["lower"] is not None
        for row in missing_run.to_frame(backend="polars").to_dicts()
    }
    assert set(bounded.values()) == {True, False}
    for label, has_bounds in bounded.items():
        assert ("<svg" in rows[label][0]) == has_bounds, label


@pytest.mark.integration
def test_note_follows_the_reason_and_the_row_status():
    pytest.importorskip("coeftable")
    from increment.synthesis import Replication
    from tests.test_replication_evidence import _member

    a, b, c = (_member(f"checkout-{market}") for market in "abc")

    def removed(note):
        context = {"removed_at": "2026-03-01T00:00:00+00:00", "note": note}
        return Replication(
            member=b,
            scale="difference",
            status="missing",
            reason={"code": "run_not_added", "context": context},
        )

    def unavailable(code):
        return Replication(
            member=b, scale="difference", status="unavailable", reason={"code": code}
        )

    targets = {
        "never_added": Replication.missing(b, scale="difference", reason="run_not_added"),
        "removed": removed("window misconfigured"),
        "removed_punctuated": removed("was the window wrong?"),
        "removed_trailing_space": removed("window misconfigured "),
        "removed_blank_note": removed("   "),
        "not_archived": Replication.missing(b, scale="difference", reason="report.not_archived"),
        "run_failed": unavailable("readout.metric.failed"),
        "no_estimate": unavailable("results.component.unavailable"),
    }
    others = [
        Replication.missing(m, scale="difference", reason="report.not_archived") for m in (a, c)
    ]
    own = {}
    for case, target in targets.items():
        result = _synthesis((others[0], target, others[1]))
        (row,) = [
            row
            for row in result.to_frame(backend="polars").to_dicts()
            if row["experiment_id"] == b.experiment_id
        ]
        note = _body_rows(synthesis_table(result).gt().as_raw_html())["checkout-b"][1][-1]
        omitted = f" {_reason_text(row['without_this_experiment_reason_code'])}"
        assert note.endswith(omitted), case
        own[case] = note.removesuffix(omitted)

    assert own["never_added"] == _reason_text("run_not_added")
    assert own["no_estimate"] == _reason_text("results.component.unavailable")
    assert own["removed"] == "Run removed on 2026-03-01: window misconfigured."
    assert own["removed_trailing_space"] == own["removed"]
    assert own["removed_punctuated"] == "Run removed on 2026-03-01: was the window wrong?"
    assert own["removed_blank_note"] == "Run removed on 2026-03-01."
    # A code the table has no sentence for reads by status: no result, or a failed run.
    assert own["not_archived"] == "No result is recorded for this experiment."
    assert own["run_failed"] == (
        "This experiment's run gave no estimate for this comparison; its own readout states why."
    )


def _spread_case(case, runs):
    if case == "common_five":
        return _synthesis(runs)
    if case == "blocked":
        return _synthesis((*runs[:2], _missing_run(runs[2].member)))
    if case == "two":
        return _synthesis(runs[:2])
    if case == "q_withheld":
        return _with_spread(_synthesis(runs), q=None, q_p_value=None)
    result = _synthesis(runs[:3], model="exchangeable")
    if case == "tau":
        return result
    return _with_spread(result, tau=None, tau2=None, reason={"code": "synthesis.numeric_range"})


@pytest.fixture(scope="module")
def spread_readings(replication_runs):
    """How the table reads Q, I², a withheld I² and τ, taken from sets that show each."""
    pytest.importorskip("coeftable")

    def captured(case, pattern):
        notes = _source_notes(
            synthesis_table(_spread_case(case, replication_runs)).gt().as_raw_html()
        )
        (reading,) = [m[1] for note in notes if (m := re.fullmatch(pattern, note))]
        return reading

    i2 = captured("common_five", r"I² = \d+% \(95% range \d+% to \d+%\)\. (.+)")
    return {
        "q": captured("common_five", r"Q = [\d.]+ on 4 df(?: \(p [=<] [\d.]+\))?\. (.+)"),
        "i2": i2,
        "i2_withheld": captured(
            "tau",
            r"I² not shown below 5 experiments \(95% range \d+% to \d+%\)\. "
            + re.escape(i2)
            + r" (.+)",
        ),
        "tau": captured("tau", r"τ = \S+ USD\. (.+)"),
    }


@pytest.mark.integration
@pytest.mark.parametrize(
    "case", ["common_five", "tau", "tau_withheld", "blocked", "q_withheld", "two"]
)
def test_spread_note_by_case(case, replication_runs, spread_readings):
    result = _spread_case(case, replication_runs)
    notes = _source_notes(synthesis_table(result).gt().as_raw_html())
    text = " ".join(notes)
    if case == "common_five":
        assert "Q = " in text and "on 4 df" in text
        assert "I² = " in text and "95% range" in text
        assert spread_readings["i2_withheld"] not in text
        assert f"τ: {_reason_text('synthesis.not_applicable')}" in text
        assert "τ =" not in text and spread_readings["tau"] not in text
    elif case == "tau":
        tau = result.heterogeneity.tau
        assert tau is not None
        assert f"τ = {tau:.3g} USD. {spread_readings['tau']}" in text
        assert "I² not shown below 5 experiments (95% range" in text
    elif case == "tau_withheld":
        assert f"τ: {_reason_text('synthesis.numeric_range')}" in text
        assert "τ =" not in text and spread_readings["tau"] not in text
    elif case == "blocked":
        assert f"{_NOT_ESTIMATED}{_reason_text('synthesis.incomplete_roster')}" in notes
        assert not any(marker in text for marker in ("Q =", "I²", "τ"))
    elif case == "q_withheld":
        assert "Q and I² could not be computed" in text
        assert "I² = " not in text and "I² not shown" not in text
        assert spread_readings["i2"] not in text and spread_readings["q"] not in text
    else:
        assert "its range needs at least 3" in text


@pytest.mark.integration
def test_repeated_setting_labels_stay_distinct():
    pytest.importorskip("coeftable")
    from tests.test_replication_evidence import _member

    members = (
        _member("br-1").model_copy(update={"setting": "Brazil"}),
        _member("br-2").model_copy(update={"setting": "Brazil"}),
        _member("cl-1").model_copy(update={"setting": "Chile"}),
    )
    rows = _body_rows(
        synthesis_table(_synthesis([_missing_run(m) for m in members])).gt().as_raw_html()
    )
    assert {"Brazil (br-1)", "Brazil (br-2)", "Chile"} <= rows.keys()


@pytest.mark.integration
def test_two_experiment_table_does_not_call_the_experiments_uncombined(replication_runs):
    pytest.importorskip("coeftable")
    result = _synthesis(replication_runs[:2], model="exchangeable")
    assert result.mean.point is not None
    rows = _body_rows(synthesis_table(result).gt().as_raw_html())
    assert rows["Combined"][1][1].startswith(("+", "−", "-"))
    for member in (record.member for record in replication_runs[:2]):
        cells = rows[member.setting][1]
        assert cells[-3] == "\u2014"
        assert cells[-1]
        assert _reason_text("synthesis.too_few") not in cells[-1]


@pytest.mark.integration
def test_common_difference_table_shows_estimate_without_interval(checked_runs):
    pytest.importorskip("coeftable")
    result = _synthesis(checked_runs[:2])
    reason = result.mean.interval_reason
    assert reason is not None and reason.context["reason"] == "estimated_se_not_qualified"
    assert result.mean.point == pytest.approx(1.0)
    html_row, cells = _body_rows(synthesis_table(result).gt().as_raw_html())["Combined"]
    assert cells[1].startswith("+1.00")
    assert "<svg" not in html_row
    assert cells[-1] == _reason_text(
        "synthesis.interval_not_qualified", "estimated_se_not_qualified"
    )


@pytest.mark.integration
def test_member_check_notes_name_each_failed_check_and_its_experiments(checked_runs):
    pytest.importorskip("coeftable")
    from increment.synthesis import capture as capture_replication
    from tests.test_replication_evidence import _member, _terminal

    undeclared = _member("checkout-u").model_copy(update={"finite_variance": None})
    unchecked = _member("checkout-n")
    records = (
        *checked_runs[1:],
        capture_replication(
            undeclared, _terminal("checkout-u", n_control=200, n_treat=200), scale="difference"
        ),
        capture_replication(
            unchecked,
            _terminal("checkout-n", n_control=200, n_treat=200, check=False),
            scale="difference",
        ),
    )
    result = _synthesis(records)
    reason = result.mean.interval_reason
    assert reason is not None and reason.context["reason"] == "member_checks_not_met"
    html = synthesis_table(result).gt().as_raw_html()
    rows = _body_rows(html)
    assert rows["Combined"][1][-1] == _reason_text(
        "synthesis.interval_not_qualified", "member_checks_not_met"
    )
    assert "Brazil_*x*_" in rows
    notes = _source_notes(html)
    # One note per check, each naming exactly the experiments that miss it.
    named = sorted(
        tuple(name for name in ("Brazil", "checkout-u", "checkout-n") if name in note)
        for note in notes
        if any(name in note for name in ("Brazil", "checkout-u", "checkout-n"))
    )
    assert named == [("Brazil",), ("checkout-n",), ("checkout-u",)]
    (variance,) = [note for note in notes if "checkout-u" in note]
    assert "finite_variance=True" in variance
    assert not any("checkout-b" in note for note in notes)
    assert not [note for note in notes if _DOTTED_CODE.search(note) or "_not_" in note]


@pytest.mark.integration
def test_long_member_lists_name_ten_and_say_where_all_are(tmp_path):
    pytest.importorskip("coeftable")
    from increment.synthesis import capture
    from tests.portfolio.test_track_record import _archive, _id, _rows
    from tests.test_replication_evidence import _member, _terminal

    undeclared = [
        capture(
            _member(eid).model_copy(update={"finite_variance": None}),
            _terminal(eid, n_control=200, n_treat=200),
            scale="difference",
        )
        for eid in map(_id, range(12))
    ]
    from_table = _archive(tmp_path, [_id(i) for i in range(12)]).combine(
        "checkout-v1", scale="difference", summaries=_rows(range(12))
    )
    for where, result in (
        ("qualifications", _synthesis(undeclared)),
        ("summary_rows", from_table),
    ):
        notes = _source_notes(synthesis_table(result).gt().as_raw_html())
        listed = [note for note in notes if f"and 2 more (listed in {where}" in note]
        assert listed
        assert all(_id(9) in note and _id(10) not in note for note in listed)


@pytest.mark.integration
def test_filled_covariate_caution_is_a_note_below_the_table():
    pytest.importorskip("coeftable")
    from increment.synthesis import synthesize
    from tests.test_synthesis import _class_set, _filled, _revenue_record

    records = (
        _revenue_record("checkout-a", method=_filled("zero")),
        _revenue_record("checkout-b", effect=0.0),
    )
    result = synthesize(_class_set(records, "difference", "exchangeable"), records)
    assert [caution.code for caution in result.cautions] == [
        "synthesis.covariate_fill_share_unmeasured"
    ]
    html = synthesis_table(result).gt().as_raw_html()
    caution = _reason_text("synthesis.covariate_fill_share_unmeasured")
    assert caution in _source_notes(html)
    assert not _DOTTED_CODE.findall(" ".join(_Dom(html)._text))


@pytest.mark.integration
def test_assumed_declarations_note_names_only_what_was_assumed():
    pytest.importorskip("coeftable")
    from increment.synthesis import synthesize
    from tests.test_synthesis import _difference_runs

    update = {"model": "exchangeable", "new_setting_independent_draw": False}
    result = synthesize(*_difference_runs(update, (200, 200, 200)))
    assert result.mean.lower is not None and result.prediction.lower is None
    (note,) = [
        note
        for note in _source_notes(synthesis_table(result).gt().as_raw_html())
        if note.startswith("Assumed:")
    ]
    assert note.endswith(_reason_text("synthesis.assumptions_defaulted"))
    assert "Normal distribution" in note.removesuffix(
        _reason_text("synthesis.assumptions_defaulted")
    )
    assert "random draw" not in note


@pytest.mark.integration
def test_percent_table_shows_percent_change_and_withholds_overflow():
    pytest.importorskip("coeftable")
    import math

    import coeftable as ct

    from increment.synthesis import capture
    from tests.test_replication_evidence import _member, _terminal

    members = tuple(_member(f"checkout-{market}") for market in "abc")
    records = tuple(
        capture(member, _terminal(member.experiment_id, effect=effect), scale="percent")
        for member, effect in zip(members, (0.2, 0.1, -0.3), strict=True)
    )
    result = _synthesis(records, scale="percent")
    percent = ct.Percent(scale=100.0, decimals=1)
    frame = {row["experiment_id"]: row for row in result.to_frame(backend="polars").to_dicts()}
    html = synthesis_table(result).gt().as_raw_html()
    assert "Lift (ratio − 1)" in " ".join(_Dom(html)._text)
    rows = _body_rows(html)
    for member in members:
        raw = frame[member.experiment_id]["without_this_experiment_estimate"]
        assert raw is not None
        cells = rows[member.setting][1]
        assert cells[-3] == percent(math.expm1(raw))
        assert _reason_text("synthesis.transformation_range") not in cells[-1]

    overflowing = result.model_copy(
        update={
            "studies": tuple(
                study.model_copy(update={"omission_point": 1000.0}) for study in result.studies
            )
        }
    )
    rows = _body_rows(synthesis_table(overflowing).gt().as_raw_html())
    for member in members:
        cells = rows[member.setting][1]
        assert cells[-3] == "\u2014"
        assert _reason_text("synthesis.transformation_range") in cells[-1]


@pytest.mark.integration
def test_small_differences_keep_their_digits():
    pytest.importorskip("coeftable")
    from increment.synthesis import capture
    from tests.test_replication_evidence import _member, _terminal

    records = [
        capture(_member(eid), _terminal(eid, effect=0.1), scale="difference")
        for eid in ("checkout-a", "checkout-b")
    ]
    small = []
    for record in records:
        assert record.y is not None and record.se is not None
        small.append(record.model_copy(update={"y": record.y * 1e-3, "se": record.se * 1e-3}))
    result = _synthesis(small, model="exchangeable")
    assert result.mean.point == pytest.approx(1e-4)
    rows = _body_rows(synthesis_table(result).gt().as_raw_html())
    assert rows["Combined"][1][1].startswith("+0.0001")


# Every caution a track record can carry, with a context of its shape.
_TRACK_CAUTIONS = {
    "synthesis.metric_definitions_differ": {"experiment_groups": (("t-01",), ("t-02",))},
    "synthesis.assignment_not_checked": {"experiment_ids": ("t-01",)},
    "synthesis.monitored": {"experiment_ids": ("t-02",)},
    "synthesis.unfinished_units": {
        "experiments": (
            {
                "experiment_id": "t-02",
                "assigned": {"control": 2000, "treatment": 2000},
                "analyzed": {"control": 1900, "treatment": 1950},
            },
        )
    },
    "track_record.small_group": {"experiment_ids": ("t-01",), "smaller_group_below": 2000},
    "track_record.covariate_imbalance": {"experiment_ids": ("t-01",)},
    "track_record.cuped_unequal_groups": {"experiment_ids": ("t-01",)},
    "track_record.cuped_unadjusted": {"experiment_ids": ("t-02",)},
    "track_record.recorded_stop": {"experiment_ids": ("t-02",)},
    "track_record.summary_row_undated": {"experiment_ids": ("t-01",)},
    "track_record.average_corrected": {"experiment_ids": ("t-02",)},
    "track_record.many_monitored": {"monitored": 300, "experiments": 500},
    "track_record.finite_variance_assumed": {"metric": "revenue"},
    "track_record.positive_ratio_scale_assumed": {"metric": "revenue"},
    "track_record.few_experiments": {"experiments": 2},
    "track_record.no_decision_rule": {"experiment_ids": ("t-01", "t-02")},
    "track_record.percent_corrected": {"experiment_ids": ("t-01", "t-02")},
    "synthesis.percent_skew": {"leftover_bias": 0.08},
}
# Every reason an experiment can be left out for, with a context of its shape.
_TRACK_LEFT_OUT = {
    "track_record.no_unadjusted_estimate": {"experiment_id": "x"},
    "track_record.different_cap": {
        "experiment_id": "x",
        "caps": (None, 12.0),
        "caps_used": (None, None),
    },
    "synthesis.assignment_integrity_failed": {
        "experiment_id": "x",
        "observed": {"current": 2000, "new": 1600},
        "expected": {"current": 1800.0, "new": 1800.0},
    },
    "synthesis.incomplete_assigned_outcomes": {"experiment_id": "x", "assigned": {"current": 2000}},
    "portfolio.corpus.run_mismatch": {
        "message": "The run changed after it was added; add it again."
    },
    "run_not_added": {},
    "summary_missing": {},
}


def _track_record(
    *, cautions=(), withheld=None, left_out=(), scale=1.0, percent=False, range_withheld=None
):
    from datetime import UTC, datetime

    from increment._replication_evidence import EvidenceReason
    from increment.portfolio.ledger import DecisionSummary
    from increment.portfolio.track_record import AverageLine, ExperimentLine, NextLine, TrackRecord

    when = datetime(2026, 3, 1, tzinfo=UTC)
    reason = None if withheld is None else EvidenceReason(code=withheld[0], context=withheld[1])
    average = (
        (None, None, None, None)
        if reason
        else (0.5 * scale, 0.25 * scale, 0.75 * scale, 0.625 * scale)
    )
    upcoming = (None, None, None) if reason else (0.7, -3.0 * scale, 5.0 * scale)
    if range_withheld is not None:
        reason = EvidenceReason(code=range_withheld[0], context=range_withheld[1])
        average = (average[0], None, None, average[3])
    included = [
        ExperimentLine(f"t-{i:02d}", "included", 0.1 * i, 0.3, None, (), "unknown", None)
        for i in range(1, 29)
    ]
    dropped = [
        ExperimentLine(
            f"x-{i:02d}",
            "left_out",
            None,
            None,
            EvidenceReason(code=code, context=context),
            (),
            "unknown",
            None,
        )
        for i, (code, context) in enumerate(left_out)
    ]
    decisions = DecisionSummary(
        as_of=when,
        rows=(),
        n_win=4,
        n_loss=5,
        n_inconclusive=1,
        n_stopped=0,
        n_missing=0,
        n_launched=3,
        n_not_launched=7,
        n_launch_unknown=0,
        observed_win_fraction=0.4,
        observed_win_fraction_reason=None,
        completed_win_fraction=0.4,
        completed_win_fraction_reason=None,
    )
    return TrackRecord(
        average=AverageLine(*average, n_included=28, n_selected=28 + len(dropped), reason=reason),
        next_experiment=NextLine(*upcoming, reason=reason),
        decisions=decisions,
        experiments=(*included, *dropped),
        cautions=tuple(EvidenceReason(code=c, context=_TRACK_CAUTIONS[c]) for c in cautions),
        as_of=when,
        scale="percent" if percent else "difference",
    )


@pytest.mark.integration
def test_track_record_table_shows_each_line_and_every_reason_in_words():
    pytest.importorskip("coeftable")
    from dataclasses import replace

    from increment.tables import track_record_table

    def render(record):
        html = track_record_table(record).gt().as_raw_html()
        assert not _DOTTED_CODE.findall(" ".join(_Dom(html)._text))
        return [cells for _, cells in _body_rows(html).values()], _source_notes(html)

    left_out = tuple(_TRACK_LEFT_OUT.items())
    rows, plain_notes = render(_track_record(left_out=left_out[:2]))
    texts = [" ".join(cells) for cells in rows]
    assert any("+0.50" in t and "+0.25" in t and "+0.75" in t and "28 of 30" in t for t in texts)
    assert any("70%" in t and "-3.00" in t and "+5.00" in t for t in texts)
    assert any("4 of 10" in t and re.search(r"\b3\b", t) for t in texts)

    # A half-point conversion effect keeps its digits.
    rows, _ = render(_track_record(scale=0.01))
    assert any("+0.0050" in " ".join(cells) and "+0.0025" in " ".join(cells) for cells in rows)

    rows, notes = render(_track_record(cautions=tuple(_TRACK_CAUTIONS), left_out=left_out))
    added = [note for note in notes if note not in plain_notes]
    assert len(set(added)) == len(_TRACK_CAUTIONS)
    reasons = [cells[-1] for cells in rows if cells[0].startswith("x-")]
    assert len(reasons) == len(_TRACK_LEFT_OUT) and len(set(reasons)) == len(reasons)
    assert all(reasons)

    # A note names ten experiments and counts the rest.
    record = _track_record(cautions=("track_record.no_decision_rule",))
    everyone = tuple(line.experiment_id for line in record.experiments)
    crowded = record.cautions[0].model_copy(update={"context": {"experiment_ids": everyone}})
    note = " ".join(render(replace(record, cautions=(crowded,)))[1])
    assert "t-10 and 18 more" in note and "t-11" not in note

    for withheld in (
        ("track_record.too_few", {"experiments": 1}),
        ("track_record.infinite_variance", {"metric": "revenue"}),
        ("track_record.not_positive_ratio_scale", {"metric": "revenue"}),
    ):
        rows, _ = render(_track_record(withheld=withheld))
        (average,) = [cells for cells in rows if any("28 of 28" in c for c in cells)]
        assert not any(re.search(r"\d\.\d\d", cell) for cell in average[1:-1])
        assert average[-1].strip() != "28 of 28 experiments" and len(average[-1]) > 30

    # On the percent scale a log ratio of 0.5 shows as a 64.9% increase.
    rows, _ = render(_track_record(percent=True))
    (average,) = [cells for cells in rows if any("28 of 28" in c for c in cells)]
    assert "64.9%" in average[1] and "28.4%" in average[2] and "111.7%" in average[2]
    skewed = {"reason": "percent_skew_too_large", "leftover_bias": 0.2}
    rows, _ = render(
        _track_record(percent=True, range_withheld=("synthesis.interval_not_qualified", skewed))
    )
    (average,) = [cells for cells in rows if any("28 of 28" in c for c in cells)]
    assert "64.9%" in average[1] and not re.search(r"\d", average[2])
    assert 'scale="difference"' in average[-1]


@pytest.mark.integration
def test_shipped_impact_table_leads_with_the_range_and_says_every_reason_in_words(tmp_path):
    pytest.importorskip("coeftable")
    from datetime import timedelta

    import polars as pl

    from increment.tables import shipped_impact_table
    from tests.portfolio.test_track_record import (
        AS_OF,
        REGISTERED,
        _archive,
        _exposure,
        _id,
        _launch,
        _row,
        _rows,
    )

    def render(impact):
        html = shipped_impact_table(impact).gt().as_raw_html()
        assert not _DOTTED_CODE.findall(" ".join(_Dom(html)._text))
        assert html.index("95% range") < html.index("Best guess")
        return {label: cells for label, (_, cells) in _body_rows(html).items()}, _source_notes(html)

    def program(name, ids):
        (tmp_path / name).mkdir()
        return _archive(tmp_path / name, ids)

    ids = [_id(i) for i in range(6)]
    archive = program("launches", ids)
    for eid in (ids[0], ids[2], ids[5]):
        _launch(archive, eid)
    _launch(archive, ids[1], REGISTERED + timedelta(days=3), launched=False)
    record = archive.track_record("checkout-v1", summaries=_rows([0, 1, 2, 4, 5]), as_of=AS_OF)
    units = {ids[0]: 100_000, ids[1]: 500, ids[3]: 700, ids[4]: 30_000, ids[5]: None}
    impact = record.shipped_impact(_exposure(units | {"elsewhere": 80}))
    rows, notes = render(impact)
    total = rows["Total"]
    assert re.fullmatch(r"\+\d{1,3}(,\d{3})+ to \+\d{1,3}(,\d{3})+", total[1])
    assert re.fullmatch(r"\+\d{1,3}(,\d{3})+", total[2])
    assert "first seven days after assignment" in total[-1]
    reasons = [rows[eid][-1] for eid in (ids[1], ids[2], ids[3], ids[5])]
    assert all(reasons) and len(set(reasons)) == len(reasons)
    # Every caution has its own sentence, beside the one on how effects add up.
    assert len(impact.cautions) == 4 and len(set(notes)) == len(impact.cautions) + 1

    zero = program("zero", ids[:4])
    flat = pl.DataFrame([_row(i, mean_treatment=_row(i)["mean_control"]) for i in range(4)])
    flat_record = zero.track_record("checkout-v1", summaries=flat)
    early = flat_record.shipped_impact(_exposure({ids[0]: 1000}))
    assert "shipped_impact.range_includes_zero" in {c.code for c in early.cautions}
    _, early_notes = render(early)
    assert len(set(early_notes)) == len(early.cautions) + 1

    single = program("single", ids[:1]).track_record("checkout-v1", summaries=_rows([0]))
    for withheld in (
        flat_record.shipped_impact(_exposure({})),
        single.shipped_impact(_exposure({ids[0]: 1000})),
    ):
        rows, _ = render(withheld)
        assert rows["Total"][1:3] == ["\u2014", "\u2014"]
        assert len(rows["Total"][-1]) > 30
