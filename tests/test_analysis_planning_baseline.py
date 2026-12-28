"""planning_baseline computes every derivable Baseline field from the
experiment's own data and declared design, on every builder that can supply
it."""

import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import ibis
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from increment import (
    CupedCovariate,
    Method,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.artifacts import SourceSnapshotEvidence
from increment.errors import CapabilityError, CodedError, IncrementWarning
from increment.estimation.results import LiftEstimate
from increment.kernel.contracts import View
from increment.power import (
    Baseline,
    achieved_power,
    minimum_detectable_effect,
    power_curve,
    required_sample_size,
)
from increment.semantics.models import CupedCovariateBinding, Measure, MethodSpec
from increment.workflows import export_moments, planning_baseline, srm, trigger_rates
from increment.workflows import metrics as workflow_metrics
from tests._override_warnings import allow_declared_overrides
from tests.analysis_factory import bind_pair
from tests.capability_consumers_scalar import PLANNING_BASELINE, completed, refused


def _plan(pilot: tuple[Any, Any], metric, outcome_id=None):
    """An arm pilot's planning Baseline (a switchback one returns a
    SwitchbackBaseline instead). *pilot* is a builder's ``(experiment,
    resolver)`` pair; ``outcome_id`` holds the read to its declared outcome in
    ``PLANNING_BASELINE``."""
    if outcome_id is None:
        baseline = planning_baseline(*pilot, metric)
    else:
        baseline = completed(
            PLANNING_BASELINE, outcome_id, lambda: planning_baseline(*pilot, metric)
        )
    assert isinstance(baseline, Baseline)
    return baseline


def _assert_baselines_match(actual: Baseline, expected: Baseline, *, rel: float) -> None:
    actual_fields = actual.model_dump()
    expected_fields = expected.model_dump()
    assert actual_fields.keys() == expected_fields.keys()
    for field, expected_value in expected_fields.items():
        actual_value = actual_fields[field]
        if expected_value is None:
            assert actual_value is None, field
        elif isinstance(expected_value, float):
            assert actual_value == pytest.approx(expected_value, rel=rel, abs=1e-12), field
        else:
            assert actual_value == expected_value, field


def _abs_se(pilot: tuple[Any, Any]):
    row = run(*pilot).readout()[0]
    assert isinstance(row, LiftEstimate) and row.abs_se is not None
    return row.abs_se


def _pilot_bound(df: int) -> float:
    """The 80% one-sided chi-square upper bound on a pilot variance with *df*
    degrees of freedom, as a multiple of the point estimate."""
    from scipy.stats import chi2

    return df / chi2.isf(0.80, df)


_POPULATION_VIEWS = (
    View(view="run", grain="total", population="assigned"),
    View(view="run", grain="total", population="triggered"),
)


def _population_rows(pair: tuple[Any, Any], **options: Any) -> list[Any]:
    """Whole-window rows of the assigned and then the triggered population of one run."""
    experiment, resolver = pair
    result = run(replace(experiment, views=_POPULATION_VIEWS), resolver, **options)
    return [row for scope in _POPULATION_VIEWS for row in result.readout(scope)]


def _unit_summary_frame(n=400, with_covariate=False, with_cluster=False):
    rows = {
        "unit_id": range(1, n + 1),
        "group_id": (["control"] * (n // 2)) + (["treatment"] * (n // 2)),
        "revenue": [10.0 + (i % 7) + i * 1e-6 for i in range(n)],
    }
    if with_covariate:
        rows["revenue_pre"] = [9.0 + (i % 7) + (i % 2) for i in range(n)]
    if with_cluster:
        rows["household_id"] = [f"h{i // 4}" for i in range(n)]
    return pd.DataFrame(rows)


class TestPlanningBaselineOnDataframeRoutes:
    def test_mean_metric_from_control_arm_data(self):
        pilot = from_frame(
            _unit_summary_frame(),
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[{"name": "revenue", "type": "mean"}],
        )
        baseline = _plan(pilot, "revenue")
        assert isinstance(baseline, Baseline)
        assert baseline.mean == pytest.approx(13.0, rel=0.2)
        assert baseline.var > 0.0

    def test_planning_baseline_bounds_every_moment_route_alike(self):
        """Mean, conversion and ratio pilots share one pilot-uncertainty policy:
        the control arm's variance (a ratio's linearized one) at its 80%
        one-sided chi-square upper bound on n - 1 degrees of freedom."""

        def _residual_ratio_variance(num, den):
            """Var(N - R*D)/E[D]**2 over the unit values, with R = E[N]/E[D] and ddof=1."""
            r = num.mean() / den.mean()
            return float(np.var(num - r * den, ddof=1) / den.mean() ** 2)

        rng = np.random.default_rng(7)
        n = 50
        revenue = rng.gamma(2.0, 10.0, n)
        treated = rng.gamma(2.0, 10.5, n)
        converted = (rng.random(n) < 0.1).astype(float)
        sessions = rng.poisson(3, n) + 1.0
        frame = pd.DataFrame(
            {
                "unit": [f"c{i}" for i in range(n)] + [f"t{i}" for i in range(n)],
                "arm": ["control"] * n + ["treatment"] * n,
                "revenue": np.r_[revenue, treated],
                "converted": np.r_[converted, converted],
                "sessions": np.r_[sessions, sessions],
            }
        )
        pilot = from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[
                {"name": "revenue", "type": "mean"},
                {"name": "converted", "type": "conversion"},
                {"name": "rps", "type": "ratio", "numerator": "revenue", "denominator": "sessions"},
            ],
        )
        raw = {
            "revenue": revenue.var(ddof=1),
            "converted": converted.var(ddof=1),
            "rps": _residual_ratio_variance(revenue, sessions),
        }
        for metric, variance in raw.items():
            assert _plan(pilot, metric).var / variance == pytest.approx(
                _pilot_bound(n - 1), rel=1e-12
            ), metric

    def test_moments_grain_refusal_propagates_unswallowed(self, monkeypatch):
        """An unrelated moments() failure -- injected here by routing the
        source's own moments() at an unsupported grain -- must never be
        coerced into covariate_source_unavailable or silently swallowed."""
        experiment, resolver = from_frame(
            _unit_summary_frame(with_covariate=True),
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    "name": "revenue",
                    "type": "mean",
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="revenue_pre", kind="continuous")
                    ),
                }
            ],
        )
        source = resolver._binding.source
        moments = source.moments
        monkeypatch.setattr(
            source,
            "moments",
            lambda metric, **kwargs: moments(metric, grain="daily"),
        )
        with pytest.raises(CapabilityError) as raised:
            planning_baseline(experiment, resolver, "revenue")
        assert raised.value.code == "evidence.grain_unavailable"

    def test_quantile_metric_from_control_arm_values(self):
        """A quantile baseline's ``var`` is the per-unit variance the readout's
        standard error on the pilot implies, with no pilot-variance bound: its
        solvers re-read the pilot values instead of ``var``."""
        from increment.estimation.quantile import log_quantile_se

        frame = _unit_summary_frame()
        pilot = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[{"name": "revenue", "type": "quantile", "quantile": 0.5}],
        )
        baseline = _plan(pilot, "revenue", "quantile-summary")
        control = frame.loc[frame["group_id"] == "control", "revenue"].to_numpy()
        median = float(np.quantile(control, 0.5))
        _, se = log_quantile_se(np.sort(control), 0.5, 0.05)
        assert (baseline.mean, baseline.var) == pytest.approx(
            (median, control.size * (median * se) ** 2), rel=1e-12
        )

    def test_quantile_metric_from_unit_panel_values(self):
        frame = _unit_summary_frame()
        frame["ds"] = datetime(2025, 1, 1)
        pilot = from_frame(
            frame,
            shape="panel",
            unit="unit_id",
            group="group_id",
            date="ds",
            control="control",
            metrics=[{"name": "revenue", "type": "quantile", "quantile": 0.5}],
        )
        baseline = _plan(pilot, "revenue", "quantile-panel")
        control = frame.loc[frame["group_id"] == "control", "revenue"].to_numpy()
        assert baseline.mean == pytest.approx(float(np.quantile(control, 0.5)), rel=1e-12)
        assert baseline.var > 0.0

    def test_frame_routes_plan_the_assigned_population_without_a_trigger(self):
        """Neither frame constructor accepts an Experiment declaration, so no trigger
        resolves: the assigned control arm is planned at trigger_rate=1.0 and the
        per-unit trigger-evidence operation is absent by name."""
        frame = _unit_summary_frame()
        panel = frame.assign(ds=datetime(2025, 1, 1))
        pilots = {
            "summary": from_frame(
                frame,
                shape="summary",
                unit="unit_id",
                group="group_id",
                control="control",
                metrics=[{"name": "revenue", "type": "mean"}],
            ),
            "panel": from_frame(
                panel,
                shape="panel",
                unit="unit_id",
                group="group_id",
                date="ds",
                control="control",
                metrics=[{"name": "revenue", "type": "mean"}],
            ),
        }
        control = frame.loc[frame["group_id"] == "control", "revenue"].to_numpy()
        for short, pilot in pilots.items():
            baseline = _plan(pilot, "revenue", f"trigger-{short}-assigned-population")
            assert baseline.trigger_rate == 1.0
            assert baseline.mean == pytest.approx(float(control.mean()), rel=1e-12)
            with pytest.raises(CapabilityError) as raised:
                trigger_rates(*pilot)
            assert raised.value.code == "evidence.operation_unavailable"
            assert raised.value.context["requested"] == "triggered_counts"

    def test_cuped_rho_derived_from_a_declared_covariate_on_unit_summary(self):
        """cuped_rho must be derived on the dataframe route the same way
        as every other route: from the resolved metric config's decision
        method, not a definitions-only field."""
        pilot = from_frame(
            _unit_summary_frame(with_covariate=True),
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    "name": "revenue",
                    "type": "mean",
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="revenue_pre", kind="continuous")
                    ),
                }
            ],
        )
        baseline = _plan(pilot, "revenue")
        assert -1.0 < baseline.cuped_rho < 1.0
        assert baseline.cuped_rho != 0.0

    def test_ratio_metric_uses_the_denominator_moments(self):
        frame = _unit_summary_frame()
        frame["revenue_den"] = [1.0 + (i % 3) for i in range(len(frame))]
        pilot = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    "name": "revenue",
                    "type": "ratio",
                    "numerator": "revenue",
                    "denominator": "revenue_den",
                }
            ],
        )
        baseline = _plan(pilot, "revenue")
        # A ratio Baseline's mean is numerator/denominator, not the bare
        # numerator mean -- pins that the ratio branch, not the mean
        # branch, actually ran.
        assert baseline.mean != pytest.approx(13.0, rel=0.05)

    def test_ratio_metric_cuped_rho_matches_the_runtime_ratio_cuped_reduction(self):
        """A ratio metric that declares CUPED must have its variance
        actually reduced -- ``cuped_rho`` must reflect the runtime's own
        ``fit_ratio_cuped`` adjusted variance, not silently stay at the
        unadjusted default of 0.0."""
        frame = _unit_summary_frame()
        frame["revenue_pre"] = 2.0 * frame["revenue"] + 0.5  # genuinely correlated covariate
        frame["revenue_den"] = [1.0 + (i % 3) + i * 1e-6 for i in range(len(frame))]
        pilot = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    "name": "revenue",
                    "type": "ratio",
                    "numerator": "revenue",
                    "denominator": "revenue_den",
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="revenue_pre", kind="continuous")
                    ),
                }
            ],
        )
        baseline = _plan(pilot, "revenue")
        assert -1.0 < baseline.cuped_rho < 1.0
        assert baseline.cuped_rho != 0.0
        assert baseline.effective_var < baseline.var

    def test_ratio_cuped_missing_denominator_cross_moment_surfaces_the_specific_cuped_code(
        self, tmp_path
    ):
        """A covariate that IS present but carries no cross moment with the
        ratio denominator (cxden is None) is a different failure than "no
        covariate at all" -- fit_ratio_cuped's own
        estimation.cuped.ratio_arm_no_denominator_cross must surface
        unswallowed."""
        from increment.errors import InvalidRequestError

        frame = _unit_summary_frame()
        frame["revenue_pre"] = 2.0 * frame["revenue"] + 0.5
        frame["revenue_den"] = [1.0 + (i % 3) + i * 1e-6 for i in range(len(frame))]
        metric = {
            "name": "revenue",
            "type": "ratio",
            "numerator": "revenue",
            "denominator": "revenue_den",
            "decision_method": Method.cuped(
                covariates=CupedCovariate(name="revenue_pre", kind="continuous")
            ),
        }
        direct_experiment, direct_resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[metric],
        )
        export_moments(direct_experiment, direct_resolver, tmp_path / "moments.parquet")
        # A raw-sum (format-1) moment file has no column for
        # Cov(covariate, denominator): the covariate is carried, its cross
        # moment with the denominator never materialises.
        rows = [
            {key: value for key, value in row.items() if key != "cxden"}
            for row in pq.read_table(tmp_path / "moments.parquet").to_pylist()
        ]
        adopted_experiment, adopted_resolver = from_moments(
            rows, metrics=[metric], control="control"
        )
        with pytest.raises(InvalidRequestError) as raised:
            planning_baseline(adopted_experiment, adopted_resolver, "revenue")
        assert raised.value.code == "estimation.cuped.ratio_arm_no_denominator_cross"

    @pytest.mark.parametrize(
        "metric",
        [
            {"name": "revenue", "type": "mean"},
            {
                "name": "revenue",
                "type": "ratio",
                "numerator": "revenue",
                "denominator": "revenue_den",
            },
        ],
        ids=["mean", "ratio"],
    )
    def test_degenerate_covariate_preserves_cuped_code_on_its_unavailable_row(self, metric):
        """Planning and runtime both retain the specific CUPED guard code."""
        frame = _unit_summary_frame()
        frame["revenue_den"] = [1.0 + (i % 3) for i in range(len(frame))]
        frame["revenue_pre"] = 5.0
        experiment, resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    **metric,
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="revenue_pre", kind="continuous")
                    ),
                }
            ],
        )
        with pytest.raises(CodedError) as planned:
            planning_baseline(experiment, resolver, "revenue")
        with pytest.warns(IncrementWarning) as runtime_warnings:
            (row,) = run(experiment, resolver).readout()
        warning = runtime_warnings[0].message
        assert isinstance(warning, IncrementWarning)
        assert warning.code == "readouts.run.cell_refused"
        assert isinstance(row, LiftEstimate)
        assert row.failure_code == "estimation.cuped.covariate_zero_variance"
        assert row.failure_context is not None
        assert row.failure_context["weighted_var_x"] == 0.0
        assert planned.value.code == row.failure_code

    @pytest.mark.parametrize("metric_type", ["mean", "ratio"])
    def test_cuped_reduction_matches_the_runtime_cuped_standard_error(self, metric_type):
        """Quantities computed twice: at matched inputs (both arms share the
        control arm's covariate structure, so the runtime's fitted slopes are
        the control arm's own), the planned variance reduction 1 - rho^2 is
        the runtime's squared ratio of CUPED to unadjusted standard errors."""
        rng = np.random.default_rng(3)
        n = 300
        x = rng.normal(10.0, 2.0, n)
        y = 5.0 + 0.8 * x + rng.normal(0.0, 1.5, n)
        den = 1.0 + rng.poisson(2.0, n)
        num = den * (2.0 + 0.1 * x) + rng.normal(0.0, 1.0, n)
        # A mean keeps its slope under an additive shift; a ratio's adjusted
        # ratios must agree, so its arms are identical.
        shift = 1.0 if metric_type == "mean" else 0.0
        frame = pd.DataFrame(
            {
                "unit_id": range(2 * n),
                "group_id": ["control"] * n + ["treatment"] * n,
                "y": np.concatenate([y, y + shift]),
                "num": np.concatenate([num, num]),
                "den": np.concatenate([den, den]),
                "x": np.concatenate([x, x]),
            }
        )
        spec = (
            {"name": "m", "type": "mean", "value_column": "y"}
            if metric_type == "mean"
            else {"name": "m", "type": "ratio", "numerator": "num", "denominator": "den"}
        )
        adjusted = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    **spec,
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="x", kind="continuous")
                    ),
                }
            ],
        )
        unadjusted = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[spec],
        )
        baseline = _plan(adjusted, "m")
        runtime_reduction = (_abs_se(adjusted) / _abs_se(unadjusted)) ** 2
        assert baseline.cuped_rho > 0.4
        assert baseline.effective_var / baseline.var == pytest.approx(runtime_reduction, rel=1e-12)

    @pytest.mark.parametrize("metric_type", ["mean", "ratio"])
    def test_a_plan_from_a_pilot_credits_cuped_only_when_cuped_decides(self, metric_type):
        """CUPED reported beside an unadjusted decision leaves that decision's
        standard error alone, so every solver plans as if it were not there;
        a pilot that decides on CUPED keeps the reduction."""
        rng = np.random.default_rng(3)
        n = 400
        x = rng.normal(10.0, 2.0, n)
        den = 1.0 + rng.poisson(2.0, n)
        frame = pd.DataFrame(
            {
                "unit_id": range(n),
                "group_id": ["control", "treatment"] * (n // 2),
                "y": 5.0 + 1.5 * x + rng.normal(0.0, 1.0, n),
                "num": den * (2.0 + 0.5 * x) + rng.normal(0.0, 1.0, n),
                "den": den,
                "x": x,
            }
        )
        spec = (
            {"name": "m", "type": "mean", "value_column": "y"}
            if metric_type == "mean"
            else {"name": "m", "type": "ratio", "numerator": "num", "denominator": "den"}
        )
        cuped = Method.cuped(covariates=CupedCovariate(name="x", kind="continuous"))

        def plans(**methods):
            baseline = _plan(
                from_frame(
                    frame,
                    shape="summary",
                    unit="unit_id",
                    group="group_id",
                    control="control",
                    metrics=[{**spec, **methods}],
                ),
                "m",
            )
            return {
                "n_per_arm": required_sample_size(0.02, baseline).n_per_arm,
                "power": achieved_power(200, 0.02, baseline).power,
                "mde": minimum_detectable_effect(200, baseline).mde_relative,
                "curve_power": power_curve(n_per_arm=200, relative_lift=0.02, baseline=baseline)[
                    0
                ].power,
                "curve_mde": power_curve(n_per_arm=200, target_power=0.8, baseline=baseline)[
                    0
                ].mde_relative,
            }

        plain = plans()
        assert plans(sensitivity_methods=(cuped,)) == pytest.approx(plain, rel=1e-12)
        decides = plans(decision_method=cuped)
        assert decides["n_per_arm"] < 0.5 * plain["n_per_arm"]
        assert decides["power"] > plain["power"]
        assert decides["mde"] < plain["mde"]

    def test_cluster_fields_derived_from_a_declared_cluster_on_unit_summary(self):
        """avg_cluster_size/cluster_icc/cluster_size_cv must be derived
        from the source's own declared cluster, on the same route as
        cuped_rho above."""
        pilot = from_frame(
            _unit_summary_frame(with_cluster=True),
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[{"name": "revenue", "type": "mean"}],
            cluster="household_id",
        )
        baseline = _plan(pilot, "revenue")
        assert baseline.avg_cluster_size == pytest.approx(4.0, rel=0.2)
        assert 0.0 <= baseline.cluster_icc < 1.0
        assert baseline.cluster_size_cv >= 0.0

    def test_cluster_icc_refuses_when_not_estimable_from_the_control_arm(self):
        """One unit per cluster in the control arm leaves no within/
        between-cluster split to estimate an ICC from -- refuse by name
        rather than dividing by zero."""
        frame = _unit_summary_frame(with_cluster=True)
        frame["household_id"] = [f"h{i}" for i in range(len(frame))]
        experiment, resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[{"name": "revenue", "type": "mean"}],
            cluster="household_id",
        )
        with pytest.raises(CapabilityError) as raised:
            planning_baseline(experiment, resolver, "revenue")
        assert raised.value.code == "analysis.planning_baseline.cluster_icc_not_estimable"

    def test_a_covariate_that_repeats_the_outcome_refuses_by_name(self):
        """No residual variance leaves nothing to plan; the readout refuses the
        same cell as degenerate, so planning must not return a Baseline for it."""
        rng = np.random.default_rng(0)
        y = rng.normal(10.0, 2.0, 400)
        frame = pd.DataFrame(
            {
                "unit_id": range(400),
                "group_id": ["control", "treatment"] * 200,
                "y": y,
                "y_copy": y,
            }
        )
        experiment, resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    "name": "m",
                    "type": "mean",
                    "value_column": "y",
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="y_copy", kind="continuous")
                    ),
                }
            ],
        )
        with pytest.raises(CapabilityError) as raised:
            planning_baseline(experiment, resolver, "m")
        assert raised.value.code == "analysis.planning_baseline.cuped_no_residual_variance"

    @pytest.mark.parametrize("scale, offset", [(1.0, 0.0), (3.0, 0.0), (0.1, 7.0)])
    def test_a_covariate_that_rescales_the_outcome_refuses_by_name(self, scale, offset):
        """A covariate that is an affine rescaling of the outcome leaves a
        residual variance that only rounds to a tiny positive float, not
        exactly zero or negative -- the refusal must catch that case too,
        not just the one where rounding happens to land at or below zero."""
        rng = np.random.default_rng(0)
        y = rng.normal(10.0, 2.0, 400)
        frame = pd.DataFrame(
            {
                "unit_id": range(400),
                "group_id": ["control", "treatment"] * 200,
                "y": y,
                "x": scale * y + offset,
            }
        )
        experiment, resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    "name": "m",
                    "type": "mean",
                    "value_column": "y",
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="x", kind="continuous")
                    ),
                }
            ],
        )
        with pytest.raises(CapabilityError) as raised:
            planning_baseline(experiment, resolver, "m")
        assert raised.value.code == "analysis.planning_baseline.cuped_no_residual_variance"

    @pytest.mark.parametrize(
        ("seed", "num", "den"),
        [
            (0, (3.0, 0.0), (1.0, 20.0)),
            # Shapes whose linearized variance is far smaller than the terms
            # that cancel in it: the tolerance must scale with those terms.
            (0, (3.0, 5.0), (1.0, 1.0)),
            (3, (3.0, 5.0), (1.0, 1.0)),
            (7, (0.7, 4.0), (2.5, 0.5)),
        ],
    )
    def test_a_ratio_covariate_that_rescales_both_components_refuses_by_name(self, seed, num, den):
        """A ratio whose numerator and denominator are both affine in the
        same covariate has zero residual variance too; the refusal must
        reach ratio metrics, not just mean ones."""
        x = np.random.default_rng(seed).uniform(1.0, 10.0, 400)
        frame = pd.DataFrame(
            {
                "unit_id": range(400),
                "group_id": ["control", "treatment"] * 200,
                "num": num[0] * x + num[1],
                "den": den[0] * x + den[1],
                "x": x,
            }
        )
        experiment, resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {
                    "name": "m",
                    "type": "ratio",
                    "numerator": "num",
                    "denominator": "den",
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="x", kind="continuous")
                    ),
                }
            ],
        )
        with pytest.raises(CapabilityError) as raised:
            planning_baseline(experiment, resolver, "m")
        assert raised.value.code == "analysis.planning_baseline.cuped_no_residual_variance"

    def test_clustered_ratio_icc_is_the_icc_of_its_linearized_score(self):
        """The design effect inflates the ratio's linearized variance, so the
        ICC must be that of y - R*y_den, not of the numerator. Here cluster
        activity drives both components (numerator ICC near 1) while the
        linearized score carries only a modest cluster effect."""
        rows = []
        for arm in ("control", "treatment"):
            for c in range(30):
                for u in range(2 + c % 3):
                    den = (1.0 + c % 5) * (1.0 + 0.1 * u)
                    noise = 0.1 * ((c % 4) - 1.5) + 0.3 * (u % 2)
                    rows.append(
                        {
                            "unit_id": f"{arm}{c}_{u}",
                            "group_id": arm,
                            "store": f"{arm}{c}",
                            "num": 2.0 * den + noise,
                            "den": den,
                        }
                    )
        frame = pd.DataFrame(rows)
        control = frame[frame["group_id"] == "control"]
        ratio = control["num"].sum() / control["den"].sum()
        # The linearized score, shifted positive (an ICC is shift-invariant).
        frame["score"] = frame["num"] - ratio * frame["den"] + 10.0
        pilot = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {"name": "rps", "type": "ratio", "numerator": "num", "denominator": "den"},
                {"name": "score", "type": "mean", "value_column": "score"},
                {"name": "num", "type": "mean", "value_column": "num"},
            ],
            cluster="store",
        )
        ratio_icc = _plan(pilot, "rps").cluster_icc
        assert ratio_icc == pytest.approx(_plan(pilot, "score").cluster_icc, rel=1e-9)
        assert 0.0 < ratio_icc < 0.5 < _plan(pilot, "num").cluster_icc

    def test_clustered_planning_baseline_bounds_with_cluster_df(self):
        """A clustered source's moments are cluster totals; the Baseline's
        mean/var are per unit, the variance at its pilot bound on the
        contributing control clusters' K - 1 degrees of freedom, with the
        clustering otherwise carried by the design effect."""
        frame = _unit_summary_frame(with_cluster=True)
        frame["revenue_den"] = [1.0 + (i % 3) for i in range(len(frame))]
        pilot = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[
                {"name": "revenue", "type": "mean"},
                {
                    "name": "rps",
                    "type": "ratio",
                    "numerator": "revenue",
                    "denominator": "revenue_den",
                },
            ],
            cluster="household_id",
        )
        control = frame[frame["group_id"] == "control"]
        y = control["revenue"].to_numpy()
        den = control["revenue_den"].to_numpy()
        ratio = y.mean() / den.mean()
        per_unit = {
            "revenue": (y.mean(), y.var(ddof=1)),
            "rps": (ratio, np.var(y - ratio * den, ddof=1) / den.mean() ** 2),
        }
        clusters = control["household_id"].nunique()
        for metric, (mean, variance) in per_unit.items():
            baseline = _plan(pilot, metric)
            assert (baseline.mean, baseline.var / variance) == pytest.approx(
                (mean, _pilot_bound(clusters - 1)), rel=1e-12
            ), metric
            assert baseline.avg_cluster_size == 4.0


_TRIGGERED_DEFS = """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [unit_id]
    facts:
      - name: revenue
        column: value
      - name: enrolled
        column: null
      - name: exposure
        column: null
exposures:
  - name: assignment
    fact: enrolled
  - name: exposure
    fact: exposure
metrics:
  - name: revenue
    type: mean
    entity: unit_id
    fact: revenue
    aggregation: sum
    window_days: 7
  - name: revenue_p50
    type: quantile
    quantile: 0.5
    entity: unit_id
    fact: revenue
    aggregation: sum
experiments:
  - name: exp
    exposure: assignment
    trigger: exposure
    unit: unit_id
    start: "2024-01-01T00:00:00"
    control_group: control
    plan:
      primary: revenue
      secondaries: [revenue_p50]
"""


def _triggered_value(i):
    # Triggered units spend far more, so the two populations' moments differ.
    return 40.0 + (i % 7) if i % 5 == 0 else 10.0 + (i % 3)


def _triggered_experiment(
    tmp_path,
    *,
    clustered=False,
    assigned_sizes=None,
    analyzed_sizes=None,
    metric_aggregation="sum",
    source_snapshot_evidence=None,
    staggered=False,
) -> tuple[Any, Any, tuple[Any, Any]]:
    """Selected pilot memberships, or every fifth unit in an IID experiment."""
    con = ibis.duckdb.connect()
    rows = {
        "unit_id": [],
        "group_id": [],
        "ts": [],
        "event": [],
        "value": [],
        "experiment_id": [],
        **({"store_id": []} if clustered else {}),
    }
    if assigned_sizes is None:
        assigned_sizes = [10] * 20
    if analyzed_sizes is None:
        analyzed_sizes = [2] * 20
    members = (
        [(cluster, member) for cluster, size in enumerate(assigned_sizes) for member in range(size)]
        if clustered
        else [(0, member) for member in range(200)]
    )

    def add(uid, arm, event, value, ts, store_id=None):
        base = (uid, arm, ts, event, value, "exp")
        for key, item in zip(
            ("unit_id", "group_id", "ts", "event", "value", "experiment_id"), base, strict=True
        ):
            rows[key].append(item)
        if clustered:
            rows["store_id"].append(store_id)

    for arm in ("control", "treatment"):
        for i, (cluster, member) in enumerate(members):
            uid = f"{arm}{i}"
            store_id = f"{arm}-store-{cluster}"
            add(uid, arm, "enrolled", None, pd.Timestamp("2024-01-01"), store_id)
            triggered = member < analyzed_sizes[cluster] if clustered else i % 5 == 0
            trigger_ts = (
                pd.Timestamp("2024-01-02") + pd.Timedelta(days=cluster % 3)
                if staggered and clustered
                else pd.Timestamp("2024-01-01")
            )
            if triggered:
                add(uid, arm, "exposure", None, trigger_ts, store_id)
            value = (
                20 + 10 * cluster + (-4 if member % 2 == 0 else 4)
                if clustered
                else _triggered_value(i)
            )
            if staggered and clustered and triggered:
                add(
                    uid,
                    arm,
                    "revenue",
                    1000 + value,
                    pd.Timestamp("2024-01-01"),
                    store_id,
                )
            outcome_offset = 6 if staggered and clustered else 1
            outcome_ts = (
                trigger_ts + pd.Timedelta(days=outcome_offset)
                if triggered
                else pd.Timestamp("2024-01-02")
            )
            add(uid, arm, "revenue", value, outcome_ts, store_id)
            # Anchors the observable data extent past the metric window; this
            # event falls outside the window and is never summed.
            add(uid, arm, "revenue", 0.0, pd.Timestamp("2024-01-20"), store_id)
    con.create_table("events", obj=pd.DataFrame(rows))
    path = tmp_path / ("defs_triggered_clustered.yml" if clustered else "defs_triggered.yml")
    defs = _TRIGGERED_DEFS.replace(
        "    trigger: exposure",
        "    trigger: exposure\n    cluster: store_id" if clustered else "    trigger: exposure",
    )
    defs = defs.replace("    aggregation: sum", f"    aggregation: {metric_aggregation}", 1)
    path.write_text(defs)
    evidence = datetime(2030, 1, 1, tzinfo=UTC)
    evidence = source_snapshot_evidence or SourceSnapshotEvidence(evidence, {"events": evidence})
    return (
        con,
        path,
        from_definitions(path, con, experiment_name="exp", source_snapshot_evidence=evidence),
    )


@pytest.mark.integration
def test_triggered_planning_baseline_refuses_when_control_has_no_trigger(tmp_path):
    con, _path, (experiment, resolver) = _triggered_experiment(tmp_path)
    con.raw_sql("DELETE FROM events WHERE event = 'exposure' AND group_id = 'control'")
    try:
        with pytest.raises(CodedError) as raised:
            planning_baseline(experiment, resolver, "revenue")
        assert raised.value.code == "query.integrity.trigger_arm_missing"
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.filterwarnings("always::increment.errors.IncrementRuntimeWarning")
@pytest.mark.parametrize(
    ("assigned_sizes", "analyzed_sizes", "expected_df"),
    [
        ([10] * 10, [2] * 10, 9),
        ([10] * 10, [4] * 5 + [0] * 5, 4),
        ([5, 15], [4, 1], 1),
    ],
    ids=["all-clusters-contribute", "half-clusters-contribute", "unequal-analyzed-sizes"],
)
@pytest.mark.slow
def test_triggered_cluster_source_and_artifact_preserve_assigned_and_analyzed_grains(
    tmp_path, assigned_sizes, analyzed_sizes, expected_df
):

    import warnings
    from fractions import Fraction

    from increment.estimation.arm_contract import ArmPlanningProcedure
    from increment.estimators import IncrementRuntimeWarning
    from increment.power import (
        PowerDesign,
        achieved_power,
        minimum_detectable_effect,
        required_sample_size,
    )
    from increment.semantics.artifact import (
        AssignmentCountsRequest,
        ClusterIdentityRequest,
        TriggerMeasureStatsRequest,
        TriggerPopulationRequest,
    )

    def run_with_small_cluster_advisories(source, n_clusters):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncrementRuntimeWarning)
            results = _population_rows(source, metrics=["revenue"])
        assert [
            (warning.message.code, dict(warning.message.context))
            for warning in caught
            if isinstance(warning.message, IncrementRuntimeWarning)
        ] == [
            (
                "estimation.engine.small_total_clusters",
                {
                    "metric_name": "revenue",
                    "n_clusters": n_clusters,
                    "cluster": "store_id",
                    "floor": 40,
                },
            ),
            (
                "estimation.engine.small_total_clusters",
                {
                    "metric_name": "revenue",
                    "n_clusters": 2 * sum(size > 0 for size in analyzed_sizes),
                    "cluster": "store_id",
                    "floor": 40,
                },
            ),
        ]
        return results

    groups = [
        [Fraction(20 + 10 * cluster + (-4 if member % 2 == 0 else 4)) for member in range(size)]
        for cluster, size in enumerate(analyzed_sizes)
        if size
    ]
    values = [value for group in groups for value in group]
    n, k = len(values), len(groups)
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    group_means = [sum(group) / len(group) for group in groups]
    between = sum(
        len(group) * (group_mean - mean) ** 2
        for group, group_mean in zip(groups, group_means, strict=True)
    )
    within = sum(
        sum((value - group_mean) ** 2 for value in group)
        for group, group_mean in zip(groups, group_means, strict=True)
    )
    msb, msw = between / (k - 1), within / (n - k)
    n0 = (n - Fraction(sum(len(group) ** 2 for group in groups), n)) / (k - 1)
    icc = max(Fraction(0), (msb - msw) / (msb + (n0 - 1) * msw))
    analyzed_mean = Fraction(n, k)
    size_variance = sum((len(group) - analyzed_mean) ** 2 for group in groups) / k
    manual = Baseline(
        mean=float(mean),
        # The pilot bound's degrees of freedom are contributing control clusters - 1.
        var=float(variance) * _pilot_bound(k - 1),
        trigger_rate=n / sum(assigned_sizes),
        avg_cluster_size=sum(assigned_sizes) / len(assigned_sizes),
        cluster_participation=k / len(assigned_sizes),
        cluster_icc=float(icc),
        cluster_size_cv=float(size_variance / analyzed_mean**2) ** 0.5,
    )
    con, path, pilot = _triggered_experiment(
        tmp_path, clustered=True, assigned_sizes=assigned_sizes, analyzed_sizes=analyzed_sizes
    )
    reopened = None
    try:
        native = _plan(pilot, "revenue")
        reopened = _republish(
            con,
            path,
            pilot,
            [
                TriggerPopulationRequest(trigger_name="exposure"),
                AssignmentCountsRequest(populations=("assigned", "triggered")),
                TriggerMeasureStatsRequest(trigger_name="exposure", metric_names=("revenue",)),
                ClusterIdentityRequest(cluster_name="store_id"),
            ],
        )
        artifact = _plan(reopened, "revenue")
        for baseline in (native, artifact):
            _assert_baselines_match(baseline, manual, rel=1e-12)
            assert baseline.design_effect == pytest.approx(
                1 + ((1 + manual.cluster_size_cv**2) * float(analyzed_mean) - 1) * float(icc)
            )
        for source in (pilot, reopened):
            results = {
                row.analysis_population: row
                for row in run_with_small_cluster_advisories(source, 2 * len(assigned_sizes))
            }
            assert set(results) == {"assigned", "triggered"}
            assert results["assigned"].reference_df == len(assigned_sizes) - 1
            result = results["triggered"]
            assert result.reference_df == expected_df
            assert result.lift is not None
            assert result.lift.value == pytest.approx(0)

        standard = ArmPlanningProcedure.standard("mean", clustered=True)
        procedure = standard.model_copy(
            update={"analysis": standard.analysis.model_copy(update={"population": "triggered"})}
        )
        design = PowerDesign(allocation=0.5, power=0.8)
        for baseline in (native, artifact):
            actual = (
                required_sample_size(0.1, baseline, procedure, design),
                achieved_power(1000, 0.1, baseline, procedure, design),
                minimum_detectable_effect(1000, baseline, procedure, design),
            )
            expected = (
                required_sample_size(0.1, manual, procedure, design),
                achieved_power(1000, 0.1, manual, procedure, design),
                minimum_detectable_effect(1000, manual, procedure, design),
            )
            for observed, independent in zip(actual, expected, strict=True):
                observed_fields = observed.model_dump()
                independent_fields = independent.model_dump()
                assert observed_fields.keys() == independent_fields.keys()
                for field, expected_value in independent_fields.items():
                    if expected_value is None:
                        assert observed_fields[field] is None, field
                    elif isinstance(expected_value, float):
                        assert observed_fields[field] == pytest.approx(expected_value, rel=1e-12), (
                            field
                        )
                    else:
                        assert observed_fields[field] == expected_value, field
    finally:
        pilot[1].close()
        if reopened is not None:
            reopened[1].close()
        con.disconnect()


@pytest.mark.filterwarnings("always::increment.errors.IncrementRuntimeWarning")
@pytest.mark.slow
def test_staggered_cluster_triggers_anchor_planning_and_observed_counts(tmp_path):
    import warnings

    from increment.estimation.diagnostics import SRMResult
    from increment.estimators import IncrementRuntimeWarning
    from increment.semantics.artifact import (
        AssignmentCountsRequest,
        ClusterIdentityRequest,
        TriggerMeasureStatsRequest,
        TriggerPopulationRequest,
    )

    assigned_sizes = [6, 6, 6, 6]
    analyzed_sizes = [2, 3, 1, 0]
    con, path, pilot = _triggered_experiment(
        tmp_path,
        clustered=True,
        assigned_sizes=assigned_sizes,
        analyzed_sizes=analyzed_sizes,
        staggered=True,
    )
    reopened = None
    try:
        native = _plan(pilot, "revenue")
        reopened = _republish(
            con,
            path,
            pilot,
            [
                TriggerPopulationRequest(trigger_name="exposure"),
                AssignmentCountsRequest(populations=("assigned", "triggered")),
                TriggerMeasureStatsRequest(trigger_name="exposure", metric_names=("revenue",)),
                ClusterIdentityRequest(cluster_name="store_id"),
            ],
        )
        artifact = _plan(reopened, "revenue")
        _assert_baselines_match(native, artifact, rel=1e-12)
        assert native.mean == pytest.approx(27.0)
        assert native.trigger_rate == pytest.approx(6 / 24)
        assert native.cluster_participation == pytest.approx(3 / 4)
        for source in (pilot, reopened):
            integrity = srm(
                *source,
                expected={"control": 0.5, "treatment": 0.5},
                inference="fixed",
                population="triggered",
            )
            assert isinstance(integrity, SRMResult)
            assert integrity.grain == "cluster"
            assert integrity.observed == {"control": 3, "treatment": 3}
            assert integrity.unit_counts == {"control": 6, "treatment": 6}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", IncrementRuntimeWarning)
                results = _population_rows(source, metrics=["revenue"])
            assert [
                (warning.message.code, dict(warning.message.context))
                for warning in caught
                if isinstance(warning.message, IncrementRuntimeWarning)
            ] == [
                (
                    "estimation.engine.small_total_clusters",
                    {
                        "metric_name": "revenue",
                        "n_clusters": 8,
                        "cluster": "store_id",
                        "floor": 40,
                    },
                ),
                (
                    "estimation.engine.small_total_clusters",
                    {
                        "metric_name": "revenue",
                        "n_clusters": 6,
                        "cluster": "store_id",
                        "floor": 40,
                    },
                ),
            ]
            result = next(row for row in results if row.analysis_population == "triggered")
            assert result.reference_df == 2
    finally:
        pilot[1].close()
        if reopened is not None:
            reopened[1].close()
        con.disconnect()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("late_condition", "metric_aggregation", "observed_units"),
    [
        ("store_id LIKE '%store-9'", "sum", 18),
        ("unit_id IN ('control90', 'treatment90')", "sum", 19),
        (None, "avg_event", 19),
    ],
    ids=["whole-cluster", "one-member", "mature-undefined-outcome"],
)
def test_triggered_cluster_planning_names_incomplete_metric_population(
    tmp_path, late_condition, metric_aggregation, observed_units
):
    import copy
    import pickle

    from increment.semantics.artifact import (
        AssignmentCountsRequest,
        ClusterIdentityRequest,
        TriggerMeasureStatsRequest,
        TriggerPopulationRequest,
    )

    certified_edge = datetime(2024, 1, 20, tzinfo=UTC)
    con, path, pilot = _triggered_experiment(
        tmp_path,
        clustered=True,
        assigned_sizes=[10] * 10,
        analyzed_sizes=[2] * 10,
        metric_aggregation=metric_aggregation,
        source_snapshot_evidence=SourceSnapshotEvidence(certified_edge, {"events": certified_edge}),
    )
    reopened = None
    fully_certified: tuple[Any, Any] | None = None
    try:
        if late_condition is None:
            con.raw_sql(
                "DELETE FROM events WHERE event = 'revenue' "
                "AND unit_id IN ('control90', 'treatment90')"
            )
        else:
            con.raw_sql(
                "UPDATE events SET ts = ts + INTERVAL 17 DAY "
                f"WHERE {late_condition} AND ts < TIMESTAMP '2024-01-20'"
            )
        if late_condition is not None:
            later_edge = datetime(2030, 1, 1, tzinfo=UTC)
            fully_certified = from_definitions(
                path,
                con,
                experiment_name="exp",
                source_snapshot_evidence=SourceSnapshotEvidence(later_edge, {"events": later_edge}),
            )
            _plan(fully_certified, "revenue")
        reopened = _republish(
            con,
            path,
            pilot,
            [
                TriggerPopulationRequest(trigger_name="exposure"),
                AssignmentCountsRequest(populations=("assigned", "triggered")),
                TriggerMeasureStatsRequest(trigger_name="exposure", metric_names=("revenue",)),
                ClusterIdentityRequest(cluster_name="store_id"),
            ],
        )
        for source in (pilot, reopened):
            with pytest.raises(CapabilityError) as raised:
                _plan(source, "revenue")
            for error in (
                raised.value,
                copy.deepcopy(raised.value),
                pickle.loads(pickle.dumps(raised.value)),
            ):
                assert (
                    error.code == "analysis.planning_baseline.trigger_metric_population_unavailable"
                )
                assert error.context["metric"] == "revenue"
                assert error.context["eligible_units"] == 20
                assert error.context["observed_units"] == observed_units
    finally:
        pilot[1].close()
        if reopened is not None:
            reopened[1].close()
        if fully_certified is not None:
            cast(Any, fully_certified[1]).close()
        con.disconnect()


def _republish(con, path, pilot: tuple[Any, Any], extensions) -> tuple[Any, Any]:
    from increment.artifacts import publish_unit_day_artifact
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from increment.semantics.loader import load

    defs = load(str(path))
    experiment = defs.experiment("exp")
    assert experiment is not None
    context = artifact_context(defs, experiment, "error")
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    ref = publish_unit_day_artifact(*pilot, store, extensions=extensions)
    return from_unit_day_artifact(store, ref, expected_context=context)


class TestPlanningBaselineOnWarehouseRoutes:
    @pytest.mark.integration
    def test_declared_trigger_reads_the_triggered_population(self, tmp_path):
        """The solvers read mean/var as the analyzed population and inflate
        assigned n by 1/trigger_rate, so under a declared trigger every field
        comes from the triggered control units -- quantiles included."""
        from increment.estimation.armstats import SummaryStats

        con, _path, pilot = _triggered_experiment(tmp_path)
        try:
            triggered = np.array([_triggered_value(i) for i in range(200) if i % 5 == 0])
            expected = Baseline.from_summary(
                SummaryStats(n=triggered.size, mean=triggered.mean(), var=triggered.var(ddof=1))
            )
            baseline = _plan(pilot, "revenue", "trigger-definitions-complete")
            assert (baseline.mean, baseline.var) == pytest.approx(
                (expected.mean, expected.var), rel=1e-12
            )
            assert baseline.trigger_rate == pytest.approx(0.2, rel=1e-12)
            quantile = _plan(pilot, "revenue_p50", "quantile-triggered-definitions")
            assert quantile.mean == pytest.approx(float(np.quantile(triggered, 0.5)), rel=1e-12)
            assert quantile.trigger_rate == pytest.approx(0.2, rel=1e-12)
        finally:
            con.disconnect()

    @pytest.mark.slow
    @pytest.mark.integration
    def test_artifact_with_trigger_evidence_matches_definitions(self, tmp_path):
        from increment.semantics.artifact import (
            AssignmentCountsRequest,
            TriggerMeasureStatsRequest,
            TriggerPopulationRequest,
        )

        con, path, pilot = _triggered_experiment(tmp_path)
        try:
            native = _plan(pilot, "revenue")
            reopened = _republish(
                con,
                path,
                pilot,
                [
                    TriggerPopulationRequest(trigger_name="exposure"),
                    AssignmentCountsRequest(populations=("assigned", "triggered")),
                    TriggerMeasureStatsRequest(trigger_name="exposure", metric_names=("revenue",)),
                ],
            )
            _assert_baselines_match(
                _plan(reopened, "revenue", "trigger-artifact-complete"), native, rel=1e-12
            )
        finally:
            con.disconnect()

    @pytest.mark.slow
    @allow_declared_overrides
    def test_triggered_cuped_planning_uses_assignment_anchored_preperiod(  # noqa: PLR0915
        self, tmp_path
    ):
        import warnings

        from scipy.optimize import brentq
        from scipy.stats import norm

        from increment.estimation.arm_contract import ArmPlanningProcedure
        from increment.estimation.armstats import SummaryStats
        from increment.estimation.engine import Method
        from increment.estimation.inference import Normal
        from increment.estimation.priors import MixturePrior, StudentTPrior
        from increment.power import PowerDesign, required_sample_size
        from increment.semantics.artifact import (
            AssignmentCountsRequest,
            CupedPreperiodRequest,
            TriggerMeasureStatsRequest,
            TriggerPopulationRequest,
        )

        con = ibis.duckdb.connect()
        rows = {
            "unit_id": [],
            "group_id": [],
            "ts": [],
            "event": [],
            "value": [],
            "sessions": [],
            "experiment_id": [],
        }

        def add(uid, arm, event, value, timestamp, *, sessions=None):
            rows["unit_id"].append(uid)
            rows["group_id"].append(arm)
            rows["ts"].append(pd.Timestamp(timestamp))
            rows["event"].append(event)
            rows["value"].append(value)
            rows["sessions"].append(sessions)
            rows["experiment_id"].append("exp")

        for arm in ("control", "treatment"):
            for i in range(40):
                uid = f"{arm}{i}"
                assignment_day = "2024-01-11" if i % 4 < 2 else "2024-01-12"
                add(uid, arm, "enrolled", None, assignment_day)
                x = float(i % 8)
                pre_day = (pd.Timestamp(assignment_day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                add(uid, arm, "revenue", x, pre_day)
                # This post-assignment signal differs from the pre-period x;
                # it would contaminate a trigger-anchored CUPED covariate.
                add(uid, arm, "revenue", 100.0 if i % 4 == 0 else 50.0, "2024-01-14")
                if i % 2 == 0:
                    add(uid, arm, "exposure", None, "2024-01-17")
                    add(
                        uid,
                        arm,
                        "revenue",
                        20.0 + x + (i % 3) + (2.0 if arm == "treatment" else 0.0),
                        "2024-01-18",
                    )
                    add(
                        uid,
                        arm,
                        "sessions",
                        None,
                        "2024-01-18",
                        sessions=2.0 + i % 3,
                    )
                add(uid, arm, "revenue", 0.0, "2024-02-01")
        con.create_table("events", obj=pd.DataFrame(rows))
        defs = (
            _TRIGGERED_DEFS.replace(
                "      - name: enrolled",
                "      - name: sessions\n        column: sessions\n      - name: enrolled",
            )
            .replace(
                "experiments:\n",
                "  - name: rps\n"
                "    type: ratio\n"
                "    entity: unit_id\n"
                "    numerator:\n"
                "      fact: revenue\n"
                "      aggregation: sum\n"
                "      window_days: 7\n"
                "    denominator:\n"
                "      fact: sessions\n"
                "      aggregation: sum\n"
                "      window_days: 7\n"
                "  - name: fixed_revenue\n"
                "    type: mean\n"
                "    entity: unit_id\n"
                "    fact: revenue\n"
                "    aggregation: sum\n"
                "    window_days: 7\n"
                "    preferred_direction: increase\n"
                "    winsorization: {upper_value: 25}\n"
                "  - name: percentile_revenue\n"
                "    type: mean\n"
                "    entity: unit_id\n"
                "    fact: revenue\n"
                "    aggregation: sum\n"
                "    window_days: 7\n"
                "    preferred_direction: increase\n"
                "    winsorization:\n"
                "      upper_percentile: 0.75\n"
                "      support: {lower: 0, provenance: fixture non-negative revenue}\n"
                "experiments:\n",
            )
            .replace(
                '    start: "2024-01-01T00:00:00"',
                '    start: "2024-01-11T00:00:00"\n'
                '    end: "2024-01-15T00:00:00"\n'
                '    observation_end: "2024-02-01T00:00:00"',
            )
            .replace(
                "    plan:\n      primary: revenue\n      secondaries: [revenue_p50]",
                "    n_pre_periods: 7\n"
                "    plan:\n"
                "      primary:\n"
                "        metric: revenue\n"
                "        decision_method: {name: cuped, variance_reduction: cuped}\n"
                "      secondaries:\n"
                "        - revenue_p50\n"
                "        - metric: rps\n"
                "          decision_method: {name: cuped, variance_reduction: cuped}\n"
                "      guardrails:\n"
                "        - {metric: fixed_revenue, margin: 0.02}\n"
                "        - {metric: percentile_revenue, margin: 0.02}",
            )
        )
        path = tmp_path / "defs_triggered_cuped.yml"
        path.write_text(defs)
        evidence = datetime(2030, 1, 1, tzinfo=UTC)
        pilot: tuple[Any, Any] = from_definitions(
            path,
            con,
            experiment_name="exp",
            source_snapshot_evidence=SourceSnapshotEvidence(evidence, {"events": evidence}),
        )
        reopened = None
        try:
            indices = np.arange(0, 40, 2)
            triggered = 20.0 + indices % 8 + indices % 3
            denominators = 2.0 + indices % 3
            expected = Baseline.from_summary(
                SummaryStats(
                    n=triggered.size,
                    mean=float(triggered.mean()),
                    var=float(triggered.var(ddof=1)),
                )
            )
            expected_ratio = triggered.sum() / denominators.sum()
            expected_ratio_var = (
                np.var(triggered - expected_ratio * denominators, ddof=1) / denominators.mean() ** 2
            )
            bounded_ratio_var = expected_ratio_var * _pilot_bound(triggered.size - 1)
            covariate = indices % 8
            theta_num = np.cov(covariate, triggered, ddof=1)[0, 1] / np.var(covariate, ddof=1)
            theta_den = np.cov(covariate, denominators, ddof=1)[0, 1] / np.var(covariate, ddof=1)
            adjusted_num = triggered - theta_num * (covariate - covariate.mean())
            adjusted_den = denominators - theta_den * (covariate - covariate.mean())
            expected_ratio_adjusted_var = (
                np.var(adjusted_num - expected_ratio * adjusted_den, ddof=1)
                / adjusted_den.mean() ** 2
            )
            expected_ratio_rho = np.sqrt(1 - expected_ratio_adjusted_var / expected_ratio_var)
            expected_rho = 98.0 / np.sqrt(100.0 * 110.0)
            expected_quantile = float(np.quantile(triggered, 0.5))
            native = _plan(pilot, "revenue")
            reopened = _republish(
                con,
                path,
                pilot,
                [
                    CupedPreperiodRequest(metric_name="revenue"),
                    CupedPreperiodRequest(metric_name="rps"),
                    TriggerPopulationRequest(trigger_name="exposure"),
                    AssignmentCountsRequest(populations=("assigned", "triggered")),
                    TriggerMeasureStatsRequest(trigger_name="exposure", metric_names=("revenue",)),
                    TriggerMeasureStatsRequest(
                        trigger_name="exposure", metric_names=("revenue_p50",)
                    ),
                    TriggerMeasureStatsRequest(trigger_name="exposure", metric_names=("rps",)),
                    TriggerMeasureStatsRequest(
                        trigger_name="exposure", metric_names=("fixed_revenue",)
                    ),
                    TriggerMeasureStatsRequest(
                        trigger_name="exposure", metric_names=("percentile_revenue",)
                    ),
                ],
            )
            artifact = _plan(reopened, "revenue")
            _assert_baselines_match(artifact, native, rel=1e-12)
            native_ratio = _plan(pilot, "rps")
            artifact_ratio = _plan(reopened, "rps")
            _assert_baselines_match(artifact_ratio, native_ratio, rel=1e-12)
            assert (native_ratio.mean, native_ratio.var) == pytest.approx(
                (expected_ratio, bounded_ratio_var), rel=1e-12
            )
            assert native_ratio.trigger_rate == pytest.approx(0.5, rel=1e-12)
            native_quantile = _plan(pilot, "revenue_p50")
            artifact_quantile = _plan(reopened, "revenue_p50", "quantile-triggered-artifact")
            for baseline in (native_quantile, artifact_quantile):
                assert baseline.mean == pytest.approx(expected_quantile, rel=1e-12)
                assert baseline.trigger_rate == pytest.approx(0.5, rel=1e-12)
            for baseline in (native, artifact):
                assert (baseline.mean, baseline.var) == pytest.approx(
                    (expected.mean, expected.var), rel=1e-12
                )
                assert baseline.trigger_rate == pytest.approx(0.5, rel=1e-12)
                assert baseline.cuped_rho == pytest.approx(expected_rho, rel=1e-12)
                assert baseline.effective_var == pytest.approx(
                    baseline.var * (1 - expected_rho**2), rel=1e-12
                )
                planned = required_sample_size(
                    0.1, baseline, ArmPlanningProcedure.standard("mean"), PowerDesign()
                )
                assert planned.n_triggered_per_arm == round(
                    planned.n_per_arm * baseline.trigger_rate
                )
                assert planned.n_triggered_total == round(planned.n_total * baseline.trigger_rate)
            assert native_ratio.cuped_rho == pytest.approx(expected_ratio_rho, rel=1e-12)
            assert native_ratio.effective_var == pytest.approx(
                bounded_ratio_var * (1 - expected_ratio_rho**2), rel=1e-12
            )
            assert artifact_ratio.cuped_rho == pytest.approx(expected_ratio_rho, rel=1e-12)
            assert artifact_ratio.effective_var == pytest.approx(
                bounded_ratio_var * (1 - expected_ratio_rho**2), rel=1e-12
            )

            mean_control = float(np.mean(triggered))
            mean_treatment = float(np.mean(triggered + 2.0))
            log_rr = float(np.log(mean_treatment / mean_control))
            se_log_rr = float(
                np.sqrt(
                    np.var(triggered, ddof=1) / (triggered.size * mean_control**2)
                    + np.var(triggered + 2.0, ddof=1) / (triggered.size * mean_treatment**2)
                )
            )

            def expected_posterior(prior):
                if isinstance(prior, Normal):
                    prior_variance = prior.sigma**2
                    sampling_variance = se_log_rr**2
                    posterior_variance = 1.0 / (1.0 / prior_variance + 1.0 / sampling_variance)
                    posterior_mean = posterior_variance * (
                        prior.mu / prior_variance + log_rr / sampling_variance
                    )
                    posterior_sd = float(np.sqrt(posterior_variance))
                    z_975 = float(norm.ppf(0.975))
                    latent = (
                        posterior_mean,
                        posterior_mean - z_975 * posterior_sd,
                        posterior_mean + z_975 * posterior_sd,
                    )
                else:
                    mixture = prior.components() if isinstance(prior, StudentTPrior) else prior
                    prior_means = np.asarray(mixture.means, dtype=float)
                    prior_sigmas = np.asarray(mixture.sigmas, dtype=float)
                    weights = np.asarray(mixture.weights, dtype=float)
                    log_weights = np.log(weights) + norm.logpdf(
                        log_rr,
                        loc=prior_means,
                        scale=np.sqrt(prior_sigmas**2 + se_log_rr**2),
                    )
                    weights = np.exp(log_weights - log_weights.max())
                    weights /= weights.sum()
                    posterior_variances = 1.0 / (1.0 / prior_sigmas**2 + 1.0 / se_log_rr**2)
                    posterior_means = posterior_variances * (
                        prior_means / prior_sigmas**2 + log_rr / se_log_rr**2
                    )
                    posterior_sds = np.sqrt(posterior_variances)

                    def mixture_cdf(value):
                        return float(
                            np.sum(weights * norm.cdf((value - posterior_means) / posterior_sds))
                        )

                    left = float(np.min(posterior_means - 12.0 * posterior_sds))
                    right = float(np.max(posterior_means + 12.0 * posterior_sds))
                    latent = tuple(
                        brentq(
                            lambda value, probability=probability: mixture_cdf(value) - probability,
                            left,
                            right,
                        )
                        for probability in (0.5, 0.025, 0.975)
                    )
                return tuple(float(np.expm1(value)) for value in latent)

            priors = (
                Normal(mu=0.0, sigma=0.2),
                StudentTPrior(nu=5, scale=0.2, k=8),
                MixturePrior(weights=(0.5, 0.5), means=(-0.1, 0.1), sigmas=(0.2, 0.2)),
            )
            for prior in priors:
                posterior_by_ingress = {}
                expected = expected_posterior(prior)
                for ingress, source in (("definitions", pilot), ("artifact", reopened)):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        plain_rows = _population_rows(
                            source,
                            metrics=["revenue"],
                            decision_method=Method(name="unadjusted"),
                            prior=None,
                        )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        informed_rows = _population_rows(
                            source,
                            metrics=["revenue"],
                            decision_method=Method(name="unadjusted"),
                            prior=prior,
                        )
                    plain = next(
                        row for row in plain_rows if row.analysis_population == "triggered"
                    )
                    informed = next(
                        row for row in informed_rows if row.analysis_population == "triggered"
                    )
                    assert informed.lift == plain.lift
                    assert informed.reference_kind == plain.reference_kind
                    assert informed.reference_df == plain.reference_df
                    assert informed.p_value() == pytest.approx(plain.p_value(), rel=1e-12)
                    assert informed.posterior_available is True
                    assert informed.posterior_model == (
                        "normal" if isinstance(prior, Normal) else "mixture"
                    )
                    assert informed.posterior_estimate == pytest.approx(expected[0], rel=1e-8)
                    assert informed.posterior_lb == pytest.approx(expected[1], rel=1e-8)
                    assert informed.posterior_ub == pytest.approx(expected[2], rel=1e-8)
                    posterior_by_ingress[ingress] = (
                        informed.posterior_estimate,
                        informed.posterior_lb,
                        informed.posterior_ub,
                    )
                assert posterior_by_ingress["definitions"] == pytest.approx(
                    posterior_by_ingress["artifact"], rel=1e-12
                )
            from increment.evidence import UnitRowsRequest, evidence_provider, request_evidence

            def unit_rows(source, metric, outcome_stage):
                return cast(
                    Any,
                    request_evidence(
                        evidence_provider(source),
                        UnitRowsRequest(
                            metric,
                            outcome_stage=outcome_stage,
                            population="triggered",
                        ),
                    ),
                )

            expected_percentile_cutoff = float(
                np.quantile(np.concatenate((triggered, triggered + 2.0)), 0.75)
            )
            for source in (pilot, reopened):
                triggered_source = source[1]._binding.source.triggered_source()
                metrics_by_name = {metric.name: metric for metric in workflow_metrics(*source)}
                fixed_metric = metrics_by_name["fixed_revenue"]
                raw_fixed = unit_rows(triggered_source, fixed_metric, "raw").to_pylist()
                clipped_fixed = unit_rows(triggered_source, fixed_metric, "transformed").to_pylist()
                raw_fixed_by_unit = {row["unit_id"]: row["y"] for row in raw_fixed}
                clipped_fixed_by_unit = {row["unit_id"]: row["y"] for row in clipped_fixed}
                assert len(raw_fixed_by_unit) == len(clipped_fixed_by_unit) == 40
                assert clipped_fixed_by_unit == {
                    unit_id: min(value, 25.0) for unit_id, value in raw_fixed_by_unit.items()
                }

                from increment.estimation.winsor import raw_state_from_source

                percentile_metric = metrics_by_name["percentile_revenue"]
                percentile_raw = raw_state_from_source(triggered_source, percentile_metric)
                assert percentile_raw.population == "triggered"
                assert sorted(percentile_raw.arm("control").values) == sorted(triggered)
                assert sorted(percentile_raw.arm("treatment").values) == sorted(triggered + 2.0)
                raw_percentile = unit_rows(triggered_source, percentile_metric, "raw").to_pylist()
                clipped_percentile = unit_rows(
                    triggered_source, percentile_metric, "transformed"
                ).to_pylist()
                raw_percentile_by_unit = {row["unit_id"]: row["y"] for row in raw_percentile}
                clipped_percentile_by_unit = {
                    row["unit_id"]: row["y"] for row in clipped_percentile
                }
                assert clipped_percentile_by_unit == {
                    unit_id: min(value, expected_percentile_cutoff)
                    for unit_id, value in raw_percentile_by_unit.items()
                }
                assert max(clipped_percentile_by_unit.values()) == pytest.approx(
                    expected_percentile_cutoff
                )
                with pytest.raises(CapabilityError) as raised:
                    _population_rows(source, metrics=["percentile_revenue"])
                assert raised.value.code == "readout.metric.percentile_winsorization"
        finally:
            pilot[1].close()
            if reopened is not None:
                reopened[1].close()
            con.disconnect()

    @pytest.mark.integration
    def test_artifact_without_trigger_evidence_refuses_by_name(self, tmp_path):
        """A declared trigger the artifact carries no evidence for refuses by
        SOURCE, naming the missing extensions, instead of planning the
        assigned population at trigger_rate=1.0."""
        con, path, pilot = _triggered_experiment(tmp_path)
        try:
            experiment, resolver = _republish(con, path, pilot, [])
            raised = refused(
                PLANNING_BASELINE,
                "trigger-artifact-missing-evidence",
                lambda: planning_baseline(experiment, resolver, "revenue"),
            )
            assert isinstance(raised, CapabilityError)
            assert raised.context["trigger"] == "exposure"
            assert raised.context["missing"] == ("trigger_population", "assignment_counts")
        finally:
            con.disconnect()

    @pytest.mark.integration
    def test_untriggered_metric_keeps_the_default_trigger_rate(self, tmp_path):
        """No trigger declared -> trigger_rate stays at Baseline's default
        of 1.0, even though this metric's own analyzed count falls short of
        enrollment because of missing rows unrelated to any trigger."""
        con = ibis.duckdb.connect()
        n_per_arm = 175
        rows = {
            "unit_id": [],
            "group_id": [],
            "ts": [],
            "event": [],
            "value": [],
            "experiment_id": [],
        }

        def add(uid, arm, event, value, ts):
            rows["unit_id"].append(uid)
            rows["group_id"].append(arm)
            rows["ts"].append(ts)
            rows["event"].append(event)
            rows["value"].append(value)
            rows["experiment_id"].append("exp")

        for arm in ("control", "treatment"):
            for i in range(n_per_arm):
                uid = f"{arm}{i}"
                add(uid, arm, "enrolled", None, pd.Timestamp("2024-01-01"))
                if i >= 25:  # the first 25 enrolled units per arm never fire the fact
                    add(uid, arm, "revenue", 10.0 + (i % 7), pd.Timestamp("2024-01-02"))
                # Anchors the observable data extent well past the metric's
                # own window so the window has fully matured for every
                # enrolled unit; this event itself falls outside the
                # window and is never summed.
                add(uid, arm, "revenue", 0.0, pd.Timestamp("2024-01-20"))
        con.create_table("events", obj=pd.DataFrame(rows))
        defs = """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [unit_id]
    facts:
      - name: revenue
        column: value
      - name: enrolled
        column: null
exposures:
  - name: assignment
    fact: enrolled
metrics:
  - name: revenue
    type: mean
    entity: unit_id
    fact: revenue
    aggregation: sum
    window_days: 7
experiments:
  - name: exp
    exposure: assignment
    unit: unit_id
    start: "2024-01-01T00:00:00"
    control_group: control
    plan:
      primary: revenue
"""
        p = tmp_path / "defs_untriggered.yml"
        p.write_text(defs)
        baseline = _plan(from_definitions(p, con, experiment_name="exp"), "revenue")
        assert baseline.trigger_rate == 1.0


_CUPED = MethodSpec(
    name="cuped",
    variance_reduction="cuped",
    covariates=(
        CupedCovariateBinding(
            name="pre_revenue",
            kind="continuous",
            missing="zero",
            measure=Measure(fact="purchase", aggregation="sum"),
        ),
    ),
)


def _parity_rows(*, clustered):
    """The parity harness's event shape with a covariate correlated with the
    outcome, varying ratio denominators and, when clustered, single-arm
    stores of unequal size carrying a store effect."""
    import datetime as dt

    from tests.parity_harness import dataset as ds

    rows = []
    for arm, prefix in (("control", "c"), ("treatment", "t")):
        for i in range(60):
            uid = f"{prefix}{i}"
            store = f"{prefix}{i % 13}" if clustered else f"s{i % 3}"
            store_effect = 3.0 * (i % 13) if clustered else 0.0
            rows.append(
                ds._row(
                    uid,
                    ds._EXPOSURE_AT,
                    "exposure",
                    group_id=arm,
                    experiment_id="exp",
                    store_id=store,
                )
            )
            rows.append(
                ds._row(
                    uid,
                    ds._PRE_PURCHASE_AT,
                    "purchase",
                    store_id=store,
                    revenue=2.0 + i % 5 + i % 2,
                )
            )
            if i % 3 != 0:
                revenue = 5.0 + (arm == "treatment") + i % 5 + store_effect
                rows.append(
                    ds._row(uid, ds._PURCHASE_AT, "purchase", store_id=store, revenue=revenue)
                )
            rows.append(ds._row(uid, ds._SESSION_AT, "session_end", store_id=store, sess=1))
            if i % 2:
                later = ds._SESSION_AT + dt.timedelta(minutes=5)
                rows.append(ds._row(uid, later, "session_end", store_id=store, sess=1))
            rows.append(ds._row(uid, ds._FRESHNESS_PAD_AT, "purchase", store_id=store, revenue=0.0))
            rows.append(ds._row(uid, ds._FRESHNESS_PAD_AT, "session_end", store_id=store, sess=0))
    return rows


def _parity_metrics(*, covariate):
    from increment.frame import MetricSpec

    metrics = [
        MetricSpec(name="revenue", type="mean", missing="zero"),
        MetricSpec(name="purchase_rate", type="conversion", value_column="converted"),
        MetricSpec(
            name="rps", type="ratio", numerator="revenue", denominator="sessions", missing="zero"
        ),
    ]
    if covariate:
        cuped = Method.cuped(
            covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing="zero")
        )
        metrics += [
            MetricSpec(
                name="revenue_cuped",
                type="mean",
                value_column="revenue",
                missing="zero",
                decision_method=cuped,
            ),
            MetricSpec(
                name="rps_cuped",
                type="ratio",
                numerator="revenue",
                denominator="sessions",
                missing="zero",
                decision_method=cuped,
            ),
            MetricSpec(
                name="revenue_cuped_beside",
                type="mean",
                value_column="revenue",
                missing="zero",
                sensitivity_methods=(cuped,),
            ),
        ]
    return metrics


def _definitions_pilot(path, con, definitions) -> tuple[Any, Any]:
    """Write in-memory *definitions* to *path* and build experiment ``exp`` on *con*."""
    import yaml

    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    return from_definitions(path, con, experiment_name="exp")


def _artifact_extensions(pilot: tuple[Any, Any]):
    """The parity harness's artifact extension requests for *pilot*'s context."""
    from increment.artifacts import artifact_context
    from increment.query.artifact_contract import unit_day_artifact_extension_catalog
    from tests.parity_harness.cases import _ARTIFACT_EXTENSION_KINDS

    return [
        entry.request
        for entry in unit_day_artifact_extension_catalog(artifact_context(*pilot))
        if entry.request.kind in _ARTIFACT_EXTENSION_KINDS
    ]


def _adopted(con, path, published) -> tuple[Any, Any]:
    """Publish *published* with the parity extensions and adopt the artifact."""
    try:
        return _republish(con, path, published, _artifact_extensions(published))
    finally:
        published[1].close()


def _replayed(pilot: tuple[Any, Any], tmp_path, metrics, **options) -> tuple[Any, Any]:
    """Export *pilot*'s moments and replay them through ``from_moments``."""
    destination = tmp_path / "replayed-moments.parquet"
    try:
        export_moments(*pilot, destination)
    finally:
        pilot[1].close()
    return from_moments(pq.read_table(destination).to_pylist(), metrics=metrics, **options)


def _parity_pilots(tmp_path, *, clustered):
    """One dataset through every arm builder that can read it:
    ``(pilots, connections)``. A clustered pilot has no unit-panel route
    (a panel frame takes no cluster) and no moments export (clustered
    moments transport refuses by SOURCE)."""
    from increment.frame import MetricSpec
    from increment.semantics.models import AnalysisPlan, ExperimentMetric
    from tests.parity_harness import dataset as ds

    rows = _parity_rows(clustered=clustered)
    secondaries: list[str | ExperimentMetric] = ["revenue", "purchase_rate", "rps"]
    if not clustered:
        secondaries += [
            ExperimentMetric(metric="revenue_cuped", decision_method=_CUPED),
            ExperimentMetric(metric="rps_cuped", decision_method=_CUPED),
            ExperimentMetric(metric="revenue_cuped_beside", sensitivity_methods=(_CUPED,)),
        ]
    defs = ds.definitions_dict(plan=AnalysisPlan(secondaries=tuple(secondaries)))
    declared = {m["name"]: m for m in defs["metrics"]}
    defs["metrics"] += [
        {**declared["rps"], "name": "rps_cuped"},
        {**declared["revenue_cuped"], "name": "revenue_cuped_beside"},
    ]
    if clustered:
        defs["experiments"][0]["cluster"] = "store"
    connections = [ds.duckdb_connection(rows), ds.duckdb_connection(rows)]
    path = tmp_path / "parity-definitions.yaml"
    native, published = (_definitions_pilot(path, con, defs) for con in connections)
    frame = ds.unit_summary_frame(connections[0])
    metrics = _parity_metrics(covariate=not clustered)
    plan = AnalysisPlan(secondaries=tuple(m.name for m in metrics))

    def summary(cluster=None):
        return from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=metrics,
            plan=plan,
            cluster=cluster,
        )

    pilots = {
        "from_definitions": native,
        "from_unit_day_artifact": _adopted(connections[1], path, published),
        "from_unit_summary": summary("store" if clustered else None),
    }
    if clustered:
        # The same rows without the cluster: the per-unit oracle for mean/var.
        pilots["unclustered"] = summary()
        return pilots, connections
    pilots["from_unit_panel"] = from_frame(
        ds.unit_panel_frame(frame),
        shape="panel",
        unit="user_id",
        group="variant",
        date="date",
        control="control",
        metrics=metrics,
        plan=plan,
    )
    pilots["from_moments"] = _replayed(
        summary(),
        tmp_path,
        [
            MetricSpec(
                name=m.name,
                type=m.type,
                numerator=m.numerator,
                denominator=m.denominator,
                decision_method=m.decision_method,
                sensitivity_methods=m.sensitivity_methods,
            )
            for m in metrics
        ],
        control="control",
    )
    return pilots, connections


def _encouragement_design():
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    return Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment moves revenue only via uptake"
        ),
        one_sided=True,
        allocation={"control": 0.5, "treatment": 0.5},
    )


def _encouragement_frame_pilot(*, shape) -> tuple[Any, Any]:
    """The parity harness's declared-encouragement unit frame on one builder."""
    from increment.frame import MetricSpec
    from increment.semantics.models import AnalysisPlan
    from tests.parity_harness.cases import (
        _encouragement_oracle_frame_for_parity,
        _encouragement_oracle_panel_frame_for_parity,
    )

    options: dict[str, Any] = {
        "unit": "user_id",
        "group": "group",
        "metrics": [MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
        "design": _encouragement_design(),
        "uptake": "clicked",
        "plan": AnalysisPlan(secondaries=["revenue"]),
    }
    if shape == "summary":
        return from_frame(_encouragement_oracle_frame_for_parity(), shape="summary", **options)
    return from_frame(
        _encouragement_oracle_panel_frame_for_parity(), shape="panel", date="day", **options
    )


def _encouragement_pilots(tmp_path):
    """The declared-encouragement dataset through every arm builder:
    ``(pilots, connections)``."""
    from increment.frame import MetricSpec
    from increment.semantics.models import AnalysisPlan
    from tests.parity_harness import dataset as ds
    from tests.parity_harness.cases import (
        _encouragement_defs_dict,
        _encouragement_rows_for_parity,
    )

    rows = _encouragement_rows_for_parity()
    plan = AnalysisPlan(secondaries=["revenue"])
    connections = [ds.duckdb_connection(rows) for _ in range(3)]
    path = tmp_path / "encouragement-definitions.yaml"
    native, published, exported = (
        _definitions_pilot(path, con, _encouragement_defs_dict(plan)) for con in connections
    )
    pilots = {
        "from_definitions": native,
        "from_unit_day_artifact": _adopted(connections[1], path, published),
        "from_unit_summary": _encouragement_frame_pilot(shape="summary"),
        "from_unit_panel": _encouragement_frame_pilot(shape="panel"),
        "from_moments": _replayed(
            exported,
            tmp_path,
            [MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
            design=_encouragement_design(),
            plan=plan,
        ),
    }
    return pilots, connections


@pytest.mark.slow
class TestPlanningBaselineParity:
    """Identical per-unit data through every arm builder yields the same
    Baseline, field for field, as the unit-summary oracle."""

    def test_every_arm_constructor_matches_the_unit_summary_oracle(self, tmp_path):
        pilots, connections = _parity_pilots(tmp_path, clustered=False)
        mean_outcomes = {
            "from_unit_summary": "mean-summary",
            "from_unit_panel": "mean-panel",
            "from_definitions": "mean-definitions",
            "from_unit_day_artifact": "mean-artifact",
            "from_moments": "mean-moments",
        }
        try:
            oracle = pilots["from_unit_summary"]
            for metric in ("revenue", "purchase_rate", "rps", "revenue_cuped", "rps_cuped"):
                expected = _plan(oracle, metric)
                for name, pilot in pilots.items():
                    outcome_id = mean_outcomes[name] if metric == "revenue" else None
                    actual = _plan(pilot, metric, outcome_id)
                    _assert_baselines_match(actual, expected, rel=1e-9)
            assert _plan(oracle, "revenue_cuped").cuped_rho > 0.2
            assert _plan(oracle, "rps_cuped").cuped_rho > 0.05
            unadjusted = _plan(oracle, "revenue")
            for pilot in pilots.values():
                _assert_baselines_match(_plan(pilot, "revenue_cuped_beside"), unadjusted, rel=1e-9)
        finally:
            for con in connections:
                con.disconnect()

    def test_clustered_constructors_match_the_unit_summary_oracle(self, tmp_path):
        pilots, connections = _parity_pilots(tmp_path, clustered=True)
        cluster_outcomes = {
            "from_definitions": "cluster-definitions",
            "from_unit_day_artifact": "cluster-artifact",
        }
        try:
            oracle = pilots["from_unit_summary"]
            for metric in ("revenue", "purchase_rate", "rps"):
                expected = _plan(oracle, metric, "cluster-summary" if metric == "revenue" else None)
                for name, outcome_id in cluster_outcomes.items():
                    actual = _plan(
                        pilots[name], metric, outcome_id if metric == "revenue" else None
                    )
                    _assert_baselines_match(actual, expected, rel=1e-9)
                unit_level = _plan(pilots["unclustered"], metric)
                # Control holds 60 units in 13 contributing clusters: the clustered
                # variance is bounded on 12 degrees of freedom, the per-unit one on 59.
                assert (expected.mean, expected.var / _pilot_bound(12)) == pytest.approx(
                    (unit_level.mean, unit_level.var / _pilot_bound(59)), rel=1e-12
                )
                assert expected.avg_cluster_size == pytest.approx(60 / 13, rel=1e-12)
            assert _plan(oracle, "revenue").cluster_icc > 0.1
        finally:
            for con in connections:
                con.disconnect()

    def test_clustered_planning_panel_and_moments_sources_refuse(self, tmp_path):
        frame = _unit_summary_frame(with_cluster=True)
        frame["ds"] = datetime(2025, 1, 1)
        panel_refusal = refused(
            PLANNING_BASELINE,
            "cluster-panel-refusal",
            lambda: from_frame(
                frame,
                shape="panel",
                unit="unit_id",
                group="group_id",
                date="ds",
                control="control",
                cluster="household_id",
                metrics=[{"name": "revenue", "type": "mean"}],
            ),
        )
        assert isinstance(panel_refusal, CapabilityError)
        assert panel_refusal.code == "evidence.cluster_unavailable"
        assert set(panel_refusal.context) == {"constructor", "requested", "offered", "route"}
        assert panel_refusal.context["requested"] == "household_id"
        assert panel_refusal.context["offered"] == ()

        clustered = from_frame(
            _unit_summary_frame(with_cluster=True),
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            cluster="household_id",
            metrics=[{"name": "revenue", "type": "mean"}],
        )
        assert _plan(clustered, "revenue").avg_cluster_size == pytest.approx(4.0)
        moments_refusal = refused(
            PLANNING_BASELINE,
            "cluster-moments-refusal",
            lambda: export_moments(*clustered, tmp_path / "clustered-moments.parquet"),
        )
        assert isinstance(moments_refusal, CapabilityError)
        assert moments_refusal.code == "evidence.cluster_unavailable"
        assert set(moments_refusal.context) == {"constructor", "requested", "offered", "route"}
        assert moments_refusal.context["requested"] == "household_id"
        assert moments_refusal.context["offered"] == ()
        assert not (tmp_path / "clustered-moments.parquet").exists()

    def test_encouragement_compliance_matches_across_constructors(self, tmp_path):
        pilots, connections = _encouragement_pilots(tmp_path)
        try:
            baselines = {name: _plan(pilot, "revenue") for name, pilot in pilots.items()}
        finally:
            for con in connections:
                con.disconnect()
        oracle = baselines["from_unit_summary"]
        assert 0.0 < oracle.compliance < 1.0
        for actual in baselines.values():
            _assert_baselines_match(actual, oracle, rel=1e-9)


class TestPlanningBaselineOnSwitchback:
    @staticmethod
    def _panel():
        import polars as pl

        rng = np.random.default_rng(77411)
        rows = []
        for unit in range(12):
            orders = rng.random(5) < 0.75
            unit_trend = rng.normal()
            for cycle in range(5):
                for period in range(2):
                    treated = (period == 1) == bool(orders[cycle])
                    for step in range(5):
                        value = 40 + period * (0.7 + unit_trend) + rng.normal()
                        if step >= 2 and treated:
                            value += 0.5
                        rows.append(
                            {
                                "unit": str(unit),
                                "cycle": cycle,
                                "period": period,
                                "step": step,
                                "group": "treatment" if treated else "control",
                                "orders": value,
                            }
                        )
        return pl.DataFrame(rows)

    @pytest.mark.integration
    def test_delegates_to_the_switchback_source_and_feeds_its_planner(self):
        """A switchback frame's planning_baseline is the source's own
        pilot-fitted SwitchbackBaseline, which the switchback planner consumes
        directly. The same builder refuses a quantile metric at its
        metric-type gate, has no cluster= keyword, and carries no trigger."""
        from increment.frame import MetricSpec, from_switchback_panel
        from increment.power import switchback_required_blocks_or_units
        from increment.power.switchback import SwitchbackBaseline
        from increment.semantics.assignment import (
            IndependentBernoulliOrder,
            SwitchbackAssignment,
            SwitchbackWindow,
        )
        from increment.semantics.design import Randomized

        identification = Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        )
        assignment = SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.75),
            window=SwitchbackWindow(washout_steps=1, observation_steps=4, carryover_order=1),
        )
        panel = self._panel()

        def construct(
            metrics: Mapping[str, str] | list[MetricSpec] | None = None,
        ) -> tuple[Any, Any]:
            return from_switchback_frame(
                panel,
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="group",
                metrics={"orders": "mean"} if metrics is None else metrics,
                identification=identification,
                assignment=assignment,
            )

        source = from_switchback_panel(
            panel,
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"orders": "mean"},
            identification=identification,
            assignment=assignment,
        )
        baseline = completed(
            PLANNING_BASELINE,
            "mean-switchback-planner",
            lambda: planning_baseline(*construct(), "orders"),
        )
        assert isinstance(baseline, SwitchbackBaseline)
        assert baseline == source.planning_baseline(source.metrics[0])
        result = switchback_required_blocks_or_units(2.0, baseline)
        assert result.n is not None and result.n >= 2
        assert result.power is not None and result.power >= 0.8

        quantile_refusal = refused(
            PLANNING_BASELINE,
            "quantile-switchback-refused",
            lambda: construct([MetricSpec(name="orders", type="quantile", quantile=0.5)]),
        )
        assert isinstance(quantile_refusal, CapabilityError)
        assert quantile_refusal.context["reason"] == "unsupported_metric_type"
        assert quantile_refusal.context["metrics"] == ("orders",)

        # The request a clustered pilot would make has no spelling on this constructor:
        # the keyword is absent from the signature, so it is sent as an untyped call.
        unexpressible = cast("Callable[..., object]", from_switchback_frame)
        absence = refused(
            PLANNING_BASELINE,
            "cluster-switchback-absence",
            lambda: unexpressible(
                panel,
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="group",
                metrics={"orders": "mean"},
                identification=identification,
                assignment=assignment,
                cluster="unit",
            ),
        )
        assert isinstance(absence, TypeError)
        assert "cluster" in str(absence)

        no_trigger = completed(
            PLANNING_BASELINE,
            "trigger-switchback-no-trigger",
            lambda: planning_baseline(*construct(), "orders"),
        )
        assert no_trigger == baseline
        assert "trigger_rate" not in SwitchbackBaseline.model_fields

    @staticmethod
    def _independent_example(sign=1.0):
        """The p = 0.8 example: C_a = 16.875, C_b = 6.25."""
        import polars as pl

        cells = {
            ("a", 0): ("CT", (10, 13)),
            ("a", 1): ("TC", (14, 11)),
            ("b", 0): ("CT", (8, 9)),
            ("b", 1): ("CT", (12, 12)),
        }
        rows = []
        for (unit, cycle), (arms, values) in cells.items():
            for period, (arm, value) in enumerate(zip(arms, values, strict=True)):
                rows.append(
                    {
                        "unit": unit,
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "group": "treatment" if arm == "T" else "control",
                        "orders": sign * float(value),
                    }
                )
        return pl.DataFrame(rows)

    @pytest.mark.integration
    def test_pilot_fills_the_control_level_and_its_spread(self):
        from increment.power import switchback_minimum_detectable_effect
        from increment.semantics.assignment import (
            IndependentBernoulliOrder,
            SwitchbackAssignment,
            SwitchbackWindow,
        )
        from increment.semantics.design import Randomized

        identification = Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        )
        assignment = SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.8),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        )

        def pilot(panel):
            return planning_baseline(
                *from_switchback_frame(
                    panel,
                    unit="unit",
                    cycle="cycle",
                    period="period",
                    step="step",
                    group="group",
                    metrics={"orders": "mean"},
                    identification=identification,
                    assignment=assignment,
                ),
                "orders",
            )

        baseline = pilot(self._independent_example())
        assert baseline.mean_control == pytest.approx(11.5625, rel=1e-15)
        assert baseline.sd_control == pytest.approx(5.3125 * math.sqrt(2), rel=1e-15)

        sized = switchback_minimum_detectable_effect(12, baseline)
        assert sized.mde_abs is not None
        assert sized.mde_relative * baseline.mean_control == pytest.approx(sized.mde_abs, rel=1e-15)

        flipped = pilot(self._independent_example(sign=-1.0))
        assert flipped.mean_control is None
        assert flipped.sd_control is None

    @staticmethod
    def _shared_example(roster):
        import polars as pl

        block_order = (
            ("control", "treatment"),
            ("control", "treatment"),
            ("treatment", "control"),
            ("treatment", "control"),
        )
        unit_offset = {"u0": 0.0, "u1": 0.5, "u2": 1.0}
        rows = []
        for unit in roster:
            for cycle, order in enumerate(block_order):
                for period, group in enumerate(order):
                    value = 10.0 + cycle * cycle + unit_offset[unit.removesuffix("-clone")]
                    if group == "treatment":
                        value += 2.0
                    rows.append(
                        {
                            "unit": unit,
                            "cycle": cycle,
                            "period": period,
                            "step": 0,
                            "group": group,
                            "orders": value,
                        }
                    )
        return pl.DataFrame(rows)

    @pytest.mark.integration
    def test_shared_schedule_pilot_spread_counts_blocks_not_units(self):
        from increment.semantics.assignment import (
            SharedScheduleOrder,
            SwitchbackAssignment,
            SwitchbackWindow,
        )
        from increment.semantics.design import Randomized

        identification = Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        )
        assignment = SwitchbackAssignment(
            sequence=SharedScheduleOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        )

        def pilot(roster):
            return planning_baseline(
                *from_switchback_frame(
                    self._shared_example(roster),
                    unit="unit",
                    cycle="cycle",
                    period="period",
                    step="step",
                    group="group",
                    metrics={"orders": "mean"},
                    identification=identification,
                    assignment=assignment,
                ),
                "orders",
            )

        original = pilot(["u0", "u1", "u2"])
        cloned = pilot(["u0", "u1", "u2", "u0-clone", "u1-clone", "u2-clone"])
        assert original.sd_control is not None and original.sd_control > 0
        assert cloned.mean_control == pytest.approx(original.mean_control, rel=1e-12)
        assert cloned.sd_control == pytest.approx(original.sd_control, rel=1e-12)


class TestPlanningBaselineOnMoments:
    """from_moments declares no trigger and carries no per-unit rows."""

    def test_triggered_format13_moments_refuse_assigned_planning(self, tmp_path):
        import json

        from increment.frame import MetricSpec

        method = Method.cuped_multicovariate(
            name="categorical",
            covariates=CupedCovariate(name="segment", kind="categorical"),
        )
        metric = MetricSpec(name="revenue", decision_method=method)
        frame = _unit_summary_frame(with_covariate=True)
        frame["segment"] = [("west", "north", "south")[i % 3] for i in range(len(frame))]
        direct_experiment, direct_resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[metric],
        )
        destination = tmp_path / "triggered-format13.parquet"
        export_moments(direct_experiment, direct_resolver, destination)
        rows = pq.read_table(destination).to_pylist()
        assert {row["moments_format"] for row in rows} == {13}
        for row in rows:
            row["trigger_name"] = "exposure"
            if row.get("record_kind") == "cuped_evidence":
                payload = row["cuped_evidence"]
                json.loads(payload)
                payload = payload.replace('"population":"assigned"', '"population":"triggered"')
                payload = payload.replace('"trigger_name":null', '"trigger_name":"exposure"')
                row["cuped_evidence"] = payload
            else:
                row["population"] = "triggered"
        replayed_experiment, replayed_resolver = from_moments(
            rows, metrics=[metric], control="control", experiment_id="triggered-replay"
        )
        with pytest.raises(CapabilityError) as raised:
            planning_baseline(replayed_experiment, replayed_resolver, "revenue")
        assert raised.value.code == "evidence.operation_unavailable"
        assert raised.value.context["requested"] == {"population": "assigned"}

    def test_from_moments_keeps_the_default_trigger_rate(self, tmp_path):
        """A from_moments source declares no trigger, so trigger_rate stays at
        its Baseline default rather than raising or misreading one."""
        frame = _unit_summary_frame()
        experiment, resolver = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[{"name": "revenue", "type": "mean"}],
        )
        export_moments(experiment, resolver, tmp_path / "moments.parquet")
        rows = pq.read_table(tmp_path / "moments.parquet").to_pylist()
        adopted = from_moments(
            rows, metrics=[{"name": "revenue", "type": "mean"}], control="control"
        )
        baseline = _plan(adopted, "revenue", "trigger-moments-assigned-population")
        assert baseline.trigger_rate == 1.0
        control = frame.loc[frame["group_id"] == "control", "revenue"].to_numpy()
        assert baseline.mean == pytest.approx(float(control.mean()), rel=1e-12)
        with pytest.raises(CapabilityError) as raised:
            trigger_rates(*adopted)
        assert raised.value.code == "evidence.operation_unavailable"

    def test_from_moments_refuses_a_quantile_metric_by_source(self, tmp_path):
        direct_experiment, direct_resolver = from_frame(
            _unit_summary_frame(),
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=[{"name": "revenue", "type": "mean"}],
        )
        export_moments(direct_experiment, direct_resolver, tmp_path / "moments.parquet")
        rows = pq.read_table(tmp_path / "moments.parquet").to_pylist()
        adopted_experiment, adopted_resolver = from_moments(
            rows,
            metrics=[{"name": "revenue", "type": "quantile", "quantile": 0.5}],
            control="control",
        )
        raised = refused(
            PLANNING_BASELINE,
            "quantile-moments-refusal",
            lambda: planning_baseline(adopted_experiment, adopted_resolver, "revenue"),
        )
        assert isinstance(raised, CapabilityError)
        assert raised.context["metric"] == "revenue"


class TestLegacyPlanningSources:
    def test_method_only_encouragement_source_keeps_compliance(self):
        experiment, resolver = _encouragement_frame_pilot(shape="summary")
        expected = planning_baseline(experiment, resolver, "revenue")
        assert planning_baseline(experiment, resolver, "revenue") == expected

    @pytest.mark.integration
    def test_method_only_clustered_source_keeps_cluster_counts(self, tmp_path):

        con, _path, (experiment, resolver) = _triggered_experiment(tmp_path, clustered=True)
        try:
            expected = planning_baseline(experiment, resolver, "revenue")
            assert planning_baseline(experiment, resolver, "revenue") == expected
        finally:
            con.disconnect()

    @pytest.mark.integration
    def test_legacy_triggered_wrapper_refuses_assigned_population(self, tmp_path, monkeypatch):
        from increment.sources import EvidenceSource

        con, _path, pilot = _triggered_experiment(tmp_path)
        try:
            source = cast("EvidenceSource", pilot[1]._binding.source)
            monkeypatch.setattr(type(source), "evidence", property(lambda _source: None))
            triggered = cast("Any", source).triggered_source()
            with pytest.raises(CapabilityError) as raised:
                bind_pair(triggered, design=triggered.context.design, experiment=None)
            assert raised.value.code == "evidence.provider_unavailable"
            assert raised.value.context == {"constructor": "DefinitionsMomentSource"}
        finally:
            con.disconnect()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("clustered", "missing_treatment"), [(False, False), (True, False), (False, True)]
)
def test_triggered_planning_baseline_matches_for_forwarding_provider(
    tmp_path, clustered, missing_treatment
):
    from contextlib import contextmanager

    from increment.errors import CodedError
    from increment.evidence import EvidenceScopeResult, evidence_provider, request_evidence

    con, _path, (native_experiment, native_resolver) = _triggered_experiment(
        tmp_path,
        clustered=clustered,
        assigned_sizes=[2, 8] if clustered else None,
        analyzed_sizes=[2, 2] if clustered else None,
    )
    if missing_treatment:
        con.raw_sql("DELETE FROM events WHERE event = 'exposure' AND group_id = 'treatment'")
    adapter = evidence_provider(native_resolver._binding.source)
    scope_requests = []
    count_requests = []
    moment_requests = []

    class Provider:
        context = adapter.context
        evidence = adapter.evidence

        def moments(self, request):
            moment_requests.append(request)
            return request_evidence(adapter, request)

        def breakout_method_moments(self, request):
            return request_evidence(adapter, request)

        def unit_rows(self, request):
            return request_evidence(adapter, request)

        def method_fit(self, request):
            return request_evidence(adapter, request)

        def compliance(self, request):
            return request_evidence(adapter, request)

        def compliance_series(self, request):
            return request_evidence(adapter, request)

        def counts(self, request):
            count_requests.append(request)
            return request_evidence(adapter, request)

        def capture_sequential(self, request):
            return request_evidence(adapter, request)

        def scope(self, request):
            scope_requests.append(request)

            @contextmanager
            def scoped():
                yield self

            return EvidenceScopeResult(scoped(), request)

        def close(self):
            return None

    forwarded_experiment, forwarded_resolver = bind_pair(Provider())
    try:
        if missing_treatment:
            with pytest.raises(CodedError) as raised:
                planning_baseline(forwarded_experiment, forwarded_resolver, "revenue")
            assert raised.value.code == "query.integrity.trigger_arm_missing"
        else:
            expected = planning_baseline(native_experiment, native_resolver, "revenue")
            actual = planning_baseline(forwarded_experiment, forwarded_resolver, "revenue")
            assert actual == expected
            if clustered:
                assert cast(Any, actual).trigger_rate == pytest.approx(0.4)
        assert {request.kind for request in count_requests} == {
            "unit",
            "triggered",
            *({"cluster"} if clustered and not missing_treatment else set()),
        }
        if missing_treatment:
            assert not moment_requests
        elif not clustered:
            assert moment_requests
            assert all(request.population == "triggered" for request in moment_requests)
        assert [request.population for request in scope_requests] == (
            [] if missing_treatment else ["triggered"]
        )
        if moment_requests:
            assert all(request.population == "triggered" for request in moment_requests)
    finally:
        native_resolver.close()
        con.disconnect()


@pytest.mark.integration
def test_forwarded_planning_baseline_ignores_mixed_assigned_unit_audit_bucket(tmp_path):
    from contextlib import contextmanager

    from increment.evidence import (
        CountEvidence,
        EvidenceScopeResult,
        evidence_provider,
        request_evidence,
    )

    con, _path, (native_experiment, native_resolver) = _triggered_experiment(tmp_path)
    adapter = evidence_provider(native_resolver._binding.source)

    class Provider:
        context = adapter.context
        evidence = adapter.evidence

        def moments(self, request):
            return request_evidence(adapter, request)

        def breakout_method_moments(self, request):
            return request_evidence(adapter, request)

        def unit_rows(self, request):
            return request_evidence(adapter, request)

        def method_fit(self, request):
            return request_evidence(adapter, request)

        def compliance(self, request):
            return request_evidence(adapter, request)

        def compliance_series(self, request):
            return request_evidence(adapter, request)

        def counts(self, request):
            answer = cast(Any, request_evidence(adapter, request))
            if request.kind == "unit" and request.population == "assigned":
                return CountEvidence(
                    answer.population,
                    answer.grain,
                    {**answer.counts, "(mixed assignment)": 1},
                    answer.unit_counts,
                )
            return answer

        def capture_sequential(self, request):
            return request_evidence(adapter, request)

        def scope(self, request):
            @contextmanager
            def scoped():
                yield self

            return EvidenceScopeResult(scoped(), request)

    forwarded_experiment, forwarded_resolver = bind_pair(Provider())
    try:
        assert planning_baseline(
            forwarded_experiment, forwarded_resolver, "revenue"
        ) == planning_baseline(native_experiment, native_resolver, "revenue")
    finally:
        native_resolver.close()
        con.disconnect()


class TestPlanningBaselineCompliancePublicRoute:
    """Three-arm encouragement pilots through ``from_frame`` and the public planning route."""

    @staticmethod
    def _pilot(uptake_by_group):
        import pandas as pd

        from increment.frame import MetricSpec
        from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec
        from increment.semantics.models import AnalysisPlan

        rows = []
        for group, rate in uptake_by_group.items():
            clickers = round(rate * 100)
            for i in range(100):
                rows.append(
                    {
                        "user_id": f"{group}{i}",
                        "group": group,
                        "clicked": int(i < clickers),
                        "revenue": 9.0 if i % 2 == 0 else 11.0,
                    }
                )
        design = Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(
                justification="assignment moves revenue only via uptake"
            ),
            one_sided=True,
            allocation={group: 1 / len(uptake_by_group) for group in uptake_by_group},
        )
        return from_frame(
            pd.DataFrame(rows),
            shape="summary",
            unit="user_id",
            group="group",
            metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
            design=design,
            uptake="clicked",
            plan=AnalysisPlan(secondaries=["revenue"]),
        )

    @classmethod
    def _refusal(cls, uptake_by_group):
        with pytest.raises(CapabilityError) as raised:
            _plan(cls._pilot(uptake_by_group), "revenue")
        context: Any = raised.value.context
        candidates = [dict(candidate) for candidate in context["candidates"]]
        return raised.value.code, context["control_group"], candidates

    def test_heterogeneous_three_arm_pilot_refuses_with_candidate_contrasts(self):
        code, control_group, candidates = self._refusal({"control": 0.0, "a": 0.8, "b": 0.2})
        assert code == "analysis.planning_baseline.ambiguous_compliance"
        assert control_group == "control"
        assert [candidate["group_id"] for candidate in candidates] == ["b", "a"]
        assert [candidate["contrast"] for candidate in candidates] == pytest.approx([0.2, 0.8])
        assert [(candidate["n_units"], candidate["uptake_total"]) for candidate in candidates] == [
            (100, 20.0),
            (100, 80.0),
        ]

    def test_relabeling_the_three_arm_pilot_refuses_with_the_same_context(self):
        original = self._refusal({"control": 0.0, "a": 0.8, "b": 0.2})
        relabeled = self._refusal({"control": 0.0, "a": 0.2, "b": 0.8})
        assert original[0] == relabeled[0]
        assert original[1] == relabeled[1]
        assert [
            {key: value for key, value in candidate.items() if key != "group_id"}
            for candidate in original[2]
        ] == [
            {key: value for key, value in candidate.items() if key != "group_id"}
            for candidate in relabeled[2]
        ]

    def test_equal_stage_three_arm_pilot_still_returns_the_common_contrast(self):
        baseline = _plan(self._pilot({"control": 0.0, "a": 0.5, "b": 0.5}), "revenue")
        assert baseline.compliance == pytest.approx(0.5)
